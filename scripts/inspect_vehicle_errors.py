import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
labels = json.loads((ROOT / "eval" / "vehicle_labels.json").read_text())
samples = json.loads((ROOT / "eval" / "vehicle_samples.json").read_text())

info = {}
for s in samples:
    key = f"{Path(s['image']).name}|{s['bbox']}"
    x1, y1, x2, y2 = s["bbox"]
    info[key] = {"image": Path(s["image"]).name, "conf": s["confidence"],
                 "w": x2 - x1, "h": y2 - y1}

print("Cars (your label) that the model called truck_bus:\n")
by_lot = Counter()
for key, v in labels.items():
    if v["label"] == "car" and v["predicted"] == "truck_bus":
        i = info[key]
        lot = i["image"].split("_")[0]
        by_lot[lot] += 1
        print(f"{i['image'][:45]:45s} conf={i['conf']:.2f}  size={i['w']}x{i['h']}")

print("\nBy source:", dict(by_lot))
print("\nAll 'car' labels by source:",
      dict(Counter(info[k]["image"].split("_")[0] for k, v in labels.items() if v["label"] == "car")))