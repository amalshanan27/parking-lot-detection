from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(__file__).resolve().parent.parent


class SlotDetector:
    def __init__(self, weights=None, conf=0.25, imgsz=960):
        weights = weights or ROOT / "models" / "slot_obb_v2_best.pt"
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(weights))
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, image):
        """Returns a list of 4-point polygons: [[x, y], [x, y], [x, y], [x, y]]."""
        res = self.model.predict(
            image, conf=self.conf, imgsz=self.imgsz,
            device=self.device, verbose=False,
        )[0]
        if res.obb is None or len(res.obb) == 0:
            return []
        return [[[round(float(x), 1), round(float(y), 1)] for x, y in poly]
                for poly in res.obb.xyxyxyxy.cpu().numpy()]