from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    model = YOLO(str(ROOT / "models" / "slot_obb_best.pt"))
    model.val(
        data=str(ROOT / "data" / "yolo" / "slots.yaml"),
        split="test",
        imgsz=800,
        batch=2,
        workers=0,
        device=0,
        project=str(ROOT / "runs"),
        name="slot_obb_test",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()