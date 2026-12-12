from ultralytics import YOLO


def main():
    model = YOLO("yolov8s-obb.pt")   # pretrained oriented-box model
    model.train(
        data="data/yolo/slots.yaml",
        imgsz=800,
        epochs=30,
        batch=2,
        workers=0,
        patience=8,        # stop early if validation stops improving
        device=0,
        project="runs",
        name="slot_obb",
        exist_ok=True,
    )


if __name__ == "__main__":   # required on Windows
    main()