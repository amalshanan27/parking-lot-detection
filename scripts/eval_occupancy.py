import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
from shapely.geometry import Polygon
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))   # so "core" can be imported from this folder

from core.slot_detector import SlotDetector
from core.vehicle_detector import VehicleDetector
from core.occupancy import assign_occupancy

# usage: python scripts\eval_occupancy.py <vehicle_conf> <imgsz> <split>
CONF = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
IMGSZ = int(sys.argv[2]) if len(sys.argv) > 2 else 1280
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "test"

DATA = ROOT / "data" / "yolo_v2"
LOTS = ["UFPR04", "UFPR05", "PUCPR"]
THRESHOLDS = [0.1, 0.2, 0.3]
IOU_MATCH = 0.5


def read_gt(xml_path):
    gt = {}
    for sp in ET.parse(xml_path).getroot().iter("space"):
        pts = [[float(p.get("x")), float(p.get("y"))] for p in sp.find("contour").iter("point")]
        if len(pts) == 4:
            gt[sp.get("id")] = (pts, int(sp.get("occupied", 0)))
    return gt


def make_poly(pts):
    p = Polygon(pts)
    return p if p.is_valid else p.buffer(0)


def iou(a, b):
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def main():
    print(f"Settings: vehicle conf={CONF}, imgsz={IMGSZ}, split={SPLIT}")
    slot_det = SlotDetector()
    veh_det = VehicleDetector(conf=CONF, imgsz=IMGSZ)
    data = {}

    for lot in LOTS:
        images = sorted((DATA / "images" / SPLIT).glob(f"{lot}_*.jpg"))
        if not images:
            continue
        xml_of = lambda p: DATA / "xml" / SPLIT / f"{p.stem}.xml"

        # camera setup: detect the slots once, from the first image
        polys = slot_det.detect(cv2.imread(str(images[0])))
        slots = [{"slot_id": f"{lot}_S{n:03d}", "polygon": p} for n, p in enumerate(polys, 1)]
        slot_shapes = [make_poly(s["polygon"]) for s in slots]

        # match each ground-truth slot to the detected slot it overlaps most
        gt0 = read_gt(xml_of(images[0]))
        mapping = {}
        for gid, (pts, _) in gt0.items():
            gshape = make_poly(pts)
            best_i, best_iou = None, 0.0
            for i, ss in enumerate(slot_shapes):
                v = iou(gshape, ss)
                if v > best_iou:
                    best_i, best_iou = i, v
            if best_iou >= IOU_MATCH:
                mapping[gid] = best_i
        print(f"{lot}: {len(images)} images, {len(slots)} slots detected, "
              f"{len(mapping)} of {len(gt0)} ground-truth slots matched")

        items = []
        for img_path in images:
            vehicles = veh_det.detect(cv2.imread(str(img_path)))
            gt = read_gt(xml_of(img_path))
            truth = [(mapping[g], occ) for g, (_, occ) in gt.items() if g in mapping]
            items.append((vehicles, truth))
        data[lot] = (slots, items)

    report = {}
    for t in THRESHOLDS:
        y_true, y_pred, per_lot = [], [], {}
        for lot, (slots, items) in data.items():
            lt, lp = [], []
            for vehicles, truth in items:
                results = assign_occupancy(slots, vehicles, min_overlap=t)
                for idx, occ in truth:
                    lt.append(occ)
                    lp.append(1 if results[idx]["status"] == "occupied" else 0)
            per_lot[lot] = round(accuracy_score(lt, lp), 4)
            y_true += lt
            y_pred += lp
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0)
        report[t] = {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision_occupied": round(p, 4),
            "recall_occupied": round(r, 4),
            "f1_occupied": round(f1, 4),
            "confusion_matrix [[TN, FP], [FN, TP]]": confusion_matrix(y_true, y_pred).tolist(),
            "accuracy_per_lot": per_lot,
        }
        print(f"\nOverlap threshold {t}")
        for k, v in report[t].items():
            print(f"  {k}: {v}")

    out = ROOT / "eval"
    out.mkdir(exist_ok=True)
    name = f"occupancy_{SPLIT}_conf{CONF}_img{IMGSZ}.json"
    (out / name).write_text(json.dumps(report, indent=2))
    print(f"\nSaved eval/{name}")


if __name__ == "__main__":
    main()