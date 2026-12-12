import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
model = YOLO(str(ROOT / "models" / "slot_obb_best.pt"))

img_path = sorted((ROOT / "data/yolo/images/test").glob("*.jpg"))[100]
img = cv2.imread(str(img_path))
h, w = img.shape[:2]

# ground truth in green
label = ROOT / "data/yolo/labels/test" / f"{img_path.stem}.txt"
for line in label.read_text().splitlines():
    v = list(map(float, line.split()[1:]))
    pts = [(int(v[j] * w), int(v[j + 1] * h)) for j in range(0, 8, 2)]
    cv2.polylines(img, [np.array(pts)], True, (0, 255, 0), 1)

# model predictions in red
res = model.predict(img, imgsz=800, conf=0.25, device=0, verbose=False)[0]
print("Predicted slots:", len(res.obb))
for poly in res.obb.xyxyxyxy.cpu().numpy():
    cv2.polylines(img, [poly.astype(np.int32)], True, (0, 0, 255), 2)

cv2.imwrite(str(ROOT / "outputs/test_check.jpg"), img)
print("Saved outputs/test_check.jpg")