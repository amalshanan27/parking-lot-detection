import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image

SRC = Path("data/PKLot/PKLot")
OUT = Path("data/yolo")

TRAINVAL_LOTS = ["UFPR04", "UFPR05"]
TEST_LOTS = ["PUCPR"]
STEP_TRAINVAL = 6     # keep every 6th image inside each day folder
STEP_TEST = 10
VAL_EVERY = 6         # every 6th day folder goes to validation


def read_slots(xml_path, w, h):
    """Return list of (occupied, [x1,y1,...,x4,y4] normalized)."""
    slots = []
    for space in ET.parse(xml_path).getroot().iter("space"):
        pts = [(float(p.get("x")), float(p.get("y")))
               for p in space.find("contour").iter("point")]
        if len(pts) != 4:
            continue
        coords = []
        for x, y in pts:
            coords += [min(max(x / w, 0), 1), min(max(y / h, 0), 1)]
        slots.append((int(space.get("occupied", 0)), coords))
    return slots


def process_day(day_dir, lot, weather, split, step):
    images = sorted(day_dir.glob("*.jpg"))[::step]
    n = 0
    for img in images:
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
    day_index = 0

    for lot in TRAINVAL_LOTS:
        for weather in ["Cloudy", "Rainy", "Sunny"]:
            for day_dir in sorted((SRC / lot / weather).iterdir()):
                if not day_dir.is_dir():
                    continue
                split = "val" if day_index % VAL_EVERY == 0 else "train"
                counts[split] += process_day(day_dir, lot, weather, split, STEP_TRAINVAL)
                day_index += 1

    for lot in TEST_LOTS:
        for weather in ["Cloudy", "Rainy", "Sunny"]:
            for day_dir in sorted((SRC / lot / weather).iterdir()):
                if day_dir.is_dir():
                    counts["test"] += process_day(day_dir, lot, weather, "test", STEP_TEST)

    yaml = (f"path: {OUT.resolve().as_posix()}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "names:\n  0: slot\n")
    (OUT / "slots.yaml").write_text(yaml)
    print("Images per split:", counts)


if __name__ == "__main__":
    main()