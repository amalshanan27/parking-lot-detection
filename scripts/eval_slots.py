import sys
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

# usage: python scripts\eval_slots.py v2   (default)
#        python scripts\eval_slots.py v1   (old model, PUCPR test)
version = sys.argv[1] if len(sys.argv) > 1 else "v2"
cfg = {
    "v1": ("slot_obb_best.pt", "yolo", "slot_obb_test", 800),
    "v2": ("slot_obb_v2_best.pt", "yolo_v2", "slot_obb_v2_test", 960),
}[version]


def main():
    model = YOLO(str(ROOT / "models" / cfg[0]))
    model.val(
        data=str(ROOT / "data" / cfg[1] / "slots.yaml"),
        split="test",
        imgsz=cfg[3],
        batch=2,
        workers=0,
        device=0,
        project=str(ROOT / "runs"),
        name=cfg[2],
        exist_ok=True,
    )


if __name__ == "__main__":
    main()