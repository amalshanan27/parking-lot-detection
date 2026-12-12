import sys
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.pipeline import ParkingPipeline
from core.visualize import draw_results

TEST = ROOT / "data" / "yolo_v2"
OUT = ROOT / "outputs" / "demo"
OUT.mkdir(parents=True, exist_ok=True)
LOTS = ["UFPR04", "UFPR05", "PUCPR"]
WEATHER = ["Sunny", "Cloudy", "Rainy", "Sunny"]


def truth_counts(xml_path):
    spaces = list(ET.parse(xml_path).getroot().iter("space"))
    return len(spaces), sum(int(s.get("occupied", 0)) for s in spaces)


def main():
    pipe = ParkingPipeline()
    summary = []
    for lot in LOTS:
        cam = f"demo_{lot.lower()}"
        used = set()
        for k, weather in enumerate(WEATHER):
            cands = [p for p in sorted((TEST / "images" / "test").glob(f"{lot}_{weather}_*.jpg"))
                     if p.name not in used]
            if not cands:
                continue
            img_path = cands[len(cands) // 2 if k < 3 else len(cands) // 4]
            used.add(img_path.name)
            image = cv2.imread(str(img_path))
            result = pipe.process(image, camera_id=cam)

            n_occ = sum(1 for s in result["slots"] if s["status"] == "occupied")
            gt_slots, gt_occ = truth_counts(TEST / "xml" / "test" / f"{img_path.stem}.xml")
            name = f"{lot}_{weather}_{k + 1}.jpg"
            cv2.imwrite(str(OUT / name), draw_results(image, result))
            row = {"image": name, "camera_id": cam, "slots_found": len(result["slots"]),
                   "occupied_predicted": n_occ, "occupied_ground_truth": gt_occ,
                   "labeled_slots_ground_truth": gt_slots}
            summary.append(row)
            print(f"{name:26s} slots {len(result['slots']):3d}   "
                  f"occupied predicted {n_occ:3d} vs truth {gt_occ:3d}")

    (OUT / "demo_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {len(summary)} images and demo_summary.json in outputs/demo/")


if __name__ == "__main__":
    main()