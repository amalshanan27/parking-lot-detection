import sys
import json
import random
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
sys.path.insert(0, str(ROOT))

from core.vehicle_detector import VehicleDetector

TEST_DIR = ROOT / "data" / "yolo_v2" / "images" / "test"
EXTRA_DIR = ROOT / "data" / "extra"
SAMPLES = ROOT / "eval" / f"vehicle_samples{TAG}.json"
LABELS = ROOT / "eval" / f"vehicle_labels{TAG}.json"
KEYS = {ord("c"): "car", ord("m"): "two_wheeler", ord("b"): "truck_bus", ord("x"): "not_vehicle"}
N_TEST_IMAGES, MAX_CARS, MAX_OTHER = 30, 25, 15

random.seed(1 if TAG else 0)


def build_samples():
    detector = VehicleDetector()

    # for the fresh sample (TAG set), skip images used in the first 90 labels
    used = set()
    old = ROOT / "eval" / "vehicle_samples.json"
    if TAG and old.exists():
        used = {Path(s["image"]).name for s in json.loads(old.read_text())}
    pool = [p for p in sorted(TEST_DIR.glob("*.jpg")) if p.name not in used]
    imgs = random.sample(pool, N_TEST_IMAGES)

    # the extra photos (data/extra) were already labeled in the first round,
    # so they are only added when TAG is empty (the original run)
    if not TAG and EXTRA_DIR.exists():
        imgs += sorted(p for p in EXTRA_DIR.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})

    cars, other = [], []
    for p in imgs:
        image = cv2.imread(str(p))
        for v in detector.detect(image):
            item = {"image": str(p), "bbox": [round(x) for x in v["bbox"]],
                    "predicted": v["vehicle_type"], "confidence": v["confidence"]}
            (cars if item["predicted"] == "car" else other).append(item)
    random.shuffle(cars)
    random.shuffle(other)
    samples = cars[:MAX_CARS] + other[:MAX_OTHER]
    random.shuffle(samples)   # mixed order, so the prediction can't be guessed
    SAMPLES.parent.mkdir(exist_ok=True)
    SAMPLES.write_text(json.dumps(samples, indent=1))
    print(f"Sampled {len(samples)} detections ({min(len(cars), MAX_CARS)} predicted car, "
          f"{min(len(other), MAX_OTHER)} predicted other)")
    return samples


def main():
    samples = json.loads(SAMPLES.read_text()) if SAMPLES.exists() else build_samples()
    labels = json.loads(LABELS.read_text()) if LABELS.exists() else {}

    for n, s in enumerate(samples, 1):
        key = f"{Path(s['image']).name}|{s['bbox']}"
        if key in labels:
            continue
        image = cv2.imread(s["image"])
        h, w = image.shape[:2]
        x1, y1, x2, y2 = s["bbox"]
        mx, my = int((x2 - x1) * 0.5) + 10, int((y2 - y1) * 0.5) + 10
        cx1, cy1, cx2, cy2 = max(x1 - mx, 0), max(y1 - my, 0), min(x2 + mx, w), min(y2 + my, h)
        crop = image[cy1:cy2, cx1:cx2].copy()
        cv2.rectangle(crop, (x1 - cx1, y1 - cy1), (x2 - cx1, y2 - cy1), (0, 255, 0), 1)
        scale = min(max(400 / max(crop.shape[:2]), 1), 6)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        title = f"{n}/{len(samples)}   c=car  m=two-wheeler  b=truck/bus  x=not a vehicle  q=quit"
        cv2.imshow("label", crop)
        cv2.setWindowTitle("label", title)
        while True:
            k = cv2.waitKey(0) & 0xFF
            if k == ord("q"):
                cv2.destroyAllWindows()
                print(f"Saved {len(labels)} labels")
                return
            if k in KEYS:
                labels[key] = {"label": KEYS[k], "predicted": s["predicted"]}
                LABELS.write_text(json.dumps(labels, indent=1))
                break

    cv2.destroyAllWindows()
    print(f"All done. {len(labels)} labels saved in eval/vehicle_labels.json")


if __name__ == "__main__":
    main()