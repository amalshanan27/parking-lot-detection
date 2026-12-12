import re
import sys
import time
import uuid
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "core" and "db" can be imported

from core.pipeline import ParkingPipeline
from core.visualize import draw_results
from db import database as db

OUT_DIR = ROOT / "outputs" / "api"
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
pipeline = ParkingPipeline()   # loads both models once, at startup


def to_xml(result):
    root = ET.Element("parking_result",
                      camera_id=result["camera_id"], timestamp=result["timestamp"])
    for s in result["slots"]:
        el = ET.SubElement(root, "slot", id=s["slot_id"],
                           status=s["status"], confidence=str(s["confidence"]))
        ET.SubElement(el, "vehicle_type").text = s["vehicle_type"] or ""
        poly = ET.SubElement(el, "polygon")
        for x, y in s["polygon"]:
            ET.SubElement(poly, "point", x=str(x), y=str(y))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)

@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok")


@app.post("/detect")
def detect():
    file = request.files.get("image")
    camera_id = request.form.get("camera_id", "").strip()
    if file is None or not camera_id:
        return jsonify(error="send an 'image' file and a 'camera_id' field"), 400
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", camera_id):
        return jsonify(error="camera_id may only use letters, digits, _ and -"), 400

    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return jsonify(error="could not read the image"), 400

    start = time.time()
    result = pipeline.process(image, camera_id)
    result["processing_seconds"] = round(time.time() - start, 2)

    name = f"{camera_id}_{uuid.uuid4().hex[:8]}.jpg"
    cv2.imwrite(str(OUT_DIR / name), draw_results(image, result))
    result["annotated_image"] = f"/outputs/{name}"

    if request.args.get("format") == "xml":
        return Response(to_xml(result), mimetype="application/xml")
    return jsonify(result)


@app.get("/slots/<camera_id>")
def slots(camera_id):
    rows = db.get_latest_status(camera_id)
    if not rows:
        return jsonify(error=f"no slots stored for camera '{camera_id}'"), 404
    return jsonify(camera_id=camera_id, slots=rows)


@app.delete("/cameras/<camera_id>")
def reset(camera_id):
    db.reset_camera(camera_id)
    return jsonify(status="reset", camera_id=camera_id)


@app.get("/outputs/<path:filename>")
def outputs(filename):
    return send_from_directory(OUT_DIR, filename)


if __name__ == "__main__":
    # one request at a time: the GPU models are not built for parallel calls
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=False)