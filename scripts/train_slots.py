from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    model = YOLO("yolov8s-obb.pt")
    model.train(
        data=str(ROOT / "data" / "yolo_v2" / "slots.yaml"),
        imgsz=960,
        epochs=25,
        batch=2,
        workers=0,
        patience=6,
        device=0,
        project=str(ROOT / "runs"),
        name="slot_obb_v2",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()