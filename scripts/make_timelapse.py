import sys
import csv
from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline import ParkingPipeline
from core.visualize import draw_results
from db import database as db

# usage: python scripts\make_timelapse.py [LOT]     (default UFPR05)
LOT = sys.argv[1] if len(sys.argv) > 1 else "UFPR05"
FPS = 3
TEST = ROOT / "data" / "yolo_v2"
OUT = ROOT / "outputs" / "demo"
OUT.mkdir(parents=True, exist_ok=True)


def truth_occupied(xml_path):
    return sum(int(s.get("occupied", 0)) for s in ET.parse(xml_path).getroot().iter("space"))


def put_text(img, text, org):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def variation(frames):
    """How much the true number of occupied slots changes over the day."""
    counts = [truth_occupied(TEST / "xml" / "test" / f"{p.stem}.xml") for p in frames]
    return max(counts) - min(counts)


def main():
    # group this lot's held-out test frames by day
    days = defaultdict(list)
    for p in sorted((TEST / "images" / "test").glob(f"{LOT}_*.jpg")):
        days[p.stem.split("_")[2]].append(p)     # name: LOT_weather_date_hh_mm_ss

    # pick the day where true occupancy changes the most (prefer days with enough frames)
    candidates = {d: f for d, f in days.items() if len(f) >= 15} or days
    day, frames = max(candidates.items(), key=lambda kv: variation(kv[1]))
    print(f"{LOT}: using test day {day} with {len(frames)} frames "
          f"(true occupied count varies by {variation(frames)} slots)")

    cam = f"timelapse_{LOT.lower()}"
    pipe = ParkingPipeline()
    db.reset_camera(cam)          # start clean, slots are set up from the first frame

    writer, rows = None, []
    for p in frames:
        image = cv2.imread(str(p))
        result = pipe.process(image, camera_id=cam)
        n_occ = sum(1 for s in result["slots"] if s["status"] == "occupied")
        truth = truth_occupied(TEST / "xml" / "test" / f"{p.stem}.xml")

        frame = draw_results(image, result)
        hh, mm = p.stem.split("_")[3:5]
        h, w = frame.shape[:2]
        put_text(frame, f"{day}  {hh}:{mm}", (15, h - 20))

        if writer is None:
            writer = cv2.VideoWriter(str(OUT / f"timelapse_{LOT.lower()}.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        writer.write(frame)
        rows.append([f"{hh}:{mm}", len(result["slots"]), n_occ, truth])
        print(f"{hh}:{mm}   occupied predicted {n_occ:3d}   truth {truth:3d}")

    writer.release()
    with open(OUT / f"timelapse_{LOT.lower()}.csv", "w", newline="") as f:
        csv.writer(f).writerows([["time", "slots", "occupied_predicted", "occupied_truth"]] + rows)
    print(f"\nSaved outputs/demo/timelapse_{LOT.lower()}.mp4 and .csv")


if __name__ == "__main__":
    main()