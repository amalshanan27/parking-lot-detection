import shutil
from pathlib import Path
from PIL import Image
from prepare_dataset import read_slots   # reuse the XML reader from the first script

SRC = Path("data/PKLot/PKLot")
OUT = Path("data/yolo_v2")
LOTS = ["PUCPR", "UFPR04", "UFPR05"]
STEP = 6   # keep every 6th image inside each day folder


def split_for_day(i):
    if i % 6 == 0:
        return "val"
    if i % 6 == 3:
        return "test"
    return "train"


def process_day(day_dir, lot, weather, split):
    n = 0
    for img in sorted(day_dir.glob("*.jpg"))[::STEP]:
        xml = img.with_suffix(".xml")
        if not xml.exists():
            continue
        w, h = Image.open(img).size
        slots = read_slots(xml, w, h)
        if not slots:
            continue
        name = f"{lot}_{weather}_{img.stem}"
        shutil.copy(img, OUT / "images" / split / f"{name}.jpg")
        shutil.copy(xml, OUT / "xml" / split / f"{name}.xml")
        with open(OUT / "labels" / split / f"{name}.txt", "w") as f:
            for _, c in slots:
                f.write("0 " + " ".join(f"{v:.6f}" for v in c) + "\n")
        n += 1
    return n


def main():
    for kind in ["images", "labels", "xml"]:
        for split in ["train", "val", "test"]:
            (OUT / kind / split).mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "val": 0, "test": 0}
    for lot in LOTS:
        days = []
        for weather in ["Cloudy", "Rainy", "Sunny"]:
            for d in (SRC / lot / weather).iterdir():
                if d.is_dir():
                    days.append((d.name, weather, d))
        days.sort()   # chronological, so held-out days are spread over time
        for i, (_, weather, d) in enumerate(days):
            split = split_for_day(i)
            counts[split] += process_day(d, lot, weather, split)

    yaml = (f"path: {OUT.resolve().as_posix()}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: slot\n")
    (OUT / "slots.yaml").write_text(yaml)
    print("Images per split:", counts)


if __name__ == "__main__":
    main()