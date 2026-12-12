import cv2
import random
import numpy as np
from pathlib import Path

imgs = list(Path("data/yolo/images/train").glob("*.jpg"))
for i, p in enumerate(random.sample(imgs, 3)):
    img = cv2.imread(str(p))
    h, w = img.shape[:2]
    label_file = Path("data/yolo/labels/train") / f"{p.stem}.txt"
    for line in label_file.read_text().splitlines():
        v = list(map(float, line.split()[1:]))
        pts = [(int(v[j] * w), int(v[j + 1] * h)) for j in range(0, 8, 2)]
        cv2.polylines(img, [np.array(pts)], True, (0, 255, 0), 2)
    cv2.imwrite(f"outputs/label_check_{i}.jpg", img)
print("Saved 3 images in outputs/")