import sys
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent

# usage: python scripts\eval_vehicles.py        (first 90 labels)
#        python scripts\eval_vehicles.py _v2    (fresh sample, after the rule)
TAG = sys.argv[1] if len(sys.argv) > 1 else ""
labels = json.loads((ROOT / "eval" / f"vehicle_labels{TAG}.json").read_text())

CLASSES = ["car", "two_wheeler", "truck_bus"]
rows = list(labels.values())

print(f"Total labeled detections: {len(rows)}")
print("Your labels:     ", dict(Counter(r["label"] for r in rows)))
print("Model predicted: ", dict(Counter(r["predicted"] for r in rows)))

# 1) Were the detections real vehicles at all?
false_det = [r for r in rows if r["label"] == "not_vehicle"]
print(f"\nDetections that were not vehicles: {len(false_det)} of {len(rows)}")
for c in CLASSES:
    n = sum(1 for r in rows if r["predicted"] == c)
    bad = sum(1 for r in false_det if r["predicted"] == c)
    if n:
        print(f"  predicted {c}: {n} detections, {bad} were not vehicles")

# 2) Type classification, on real vehicles only
real = [r for r in rows if r["label"] != "not_vehicle"]
y_true = [r["label"] for r in real]
y_pred = [r["predicted"] for r in real]
correct = sum(t == p for t, p in zip(y_true, y_pred))
print(f"\nClassification on {len(real)} real vehicles: accuracy {correct / len(real):.3f} "
      f"({correct} of {len(real)})")

p, r, f1, support = precision_recall_fscore_support(
    y_true, y_pred, labels=CLASSES, zero_division=0)
print("\nPer class (precision, recall, F1, number of true examples):")
for i, c in enumerate(CLASSES):
    print(f"  {c:12s} P={p[i]:.3f}  R={r[i]:.3f}  F1={f1[i]:.3f}  n={support[i]}")

cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
print("\nConfusion matrix (rows = your label, columns = model prediction)")
print(f"{'':14s}" + "".join(f"{c:>13s}" for c in CLASSES))
for i, c in enumerate(CLASSES):
    print(f"{c:14s}" + "".join(f"{v:13d}" for v in cm[i]))

out = {
    "total_labeled": len(rows),
    "not_vehicle": len(false_det),
    "classification_accuracy": round(correct / len(real), 4),
    "per_class": {c: {"precision": round(p[i], 4), "recall": round(r[i], 4),
                      "f1": round(f1[i], 4), "n": int(support[i])}
                  for i, c in enumerate(CLASSES)},
    "confusion_matrix": cm.tolist(),
}
(ROOT / "eval" / f"vehicle_results{TAG}.json").write_text(json.dumps(out, indent=2))
print(f"\nSaved eval/vehicle_results{TAG}.json")