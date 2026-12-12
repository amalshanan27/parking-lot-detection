from ultralytics import YOLO
import torch

# COCO class ids -> our vehicle types
COCO_TO_TYPE = {
    1: "two_wheeler",   # bicycle
    2: "car",
    3: "two_wheeler",   # motorcycle
    5: "truck_bus",     # bus
    7: "truck_bus",     # truck
}


class VehicleDetector:
    def __init__(self, weights="models/yolov8s.pt", conf=0.25, imgsz=1280):
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(weights)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, image):
        """image: file path or numpy array (BGR). Returns list of dicts."""
        results = self.model.predict(
            image,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=list(COCO_TO_TYPE.keys()),
            device=self.device,
            verbose=False,
        )[0]

        vehicles = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            vehicles.append({
                "bbox": [x1, y1, x2, y2],
                "coco_class": self.model.names[cls_id],
                "vehicle_type": COCO_TO_TYPE[cls_id],
                "confidence": round(float(box.conf[0]), 3),
            })
        return vehicles