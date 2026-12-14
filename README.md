# Parking Lot Detection

A small service that looks at a photo of a parking lot and reports, for every slot: where it is,
whether it is free or occupied, and what kind of vehicle is in it. Results come back as JSON (or
XML) and are saved in SQLite. There is also a simple web page for trying it.

The short technical note is in [docs/technical_note.md](docs/technical_note.md).

![Web page](docs/web_ui.png)

## How it works

1. **Slot detector.** YOLOv8s-OBB (oriented boxes) trained on PKLot. It gives each slot as a
   tilted four-corner shape, so the boundary follows the angle of the row.
2. **Vehicle detector.** Pretrained YOLOv8s (COCO), no training. COCO classes are mapped to `car`,
   `two_wheeler` and `truck_bus`.
3. **Occupancy.** A slot is occupied if a vehicle box covers at least 20% of it. Each vehicle can
   take only one slot, so a car whose box spills into the next slot does not mark it occupied.
4. **Storage.** The first photo sent for a camera defines that camera's slots. They are saved in
   SQLite with stable IDs (`cam_01_S001`, ...) and reused for every later photo. Each check adds a
   status row with a timestamp.

An empty slot is only painted lines, so it cannot be found by an ordinary object detector. That is
why slots need their own trained model, while vehicles do not.

## Run it

Tested on Windows with Python 3.10 and an NVIDIA GPU. The code falls back to CPU if there is no
GPU, but I have not tested that, and it will be slow.

```
git clone https://github.com/amalshanan27/parking-lot-detection.git
cd parking-lot-detection
python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
```

Install PyTorch first, using the command for your system from https://pytorch.org, then:

```
pip install -r requirements.txt
python app/main.py
```

Open http://127.0.0.1:5000, choose a photo, give it a camera ID and press Detect. Use one camera ID
per parking lot. For the PKLot test images, use `cam_ufpr04`, `cam_ufpr05` and `cam_pucpr` for the
matching lot. The trained slot model is in `models/`. The COCO vehicle weights download
automatically on first run. Run everything from the project root.

### API

| Endpoint | What it does |
|---|---|
| `GET /health` | Service check |
| `POST /detect` | Form fields `image` and `camera_id`. Add `?format=xml` for XML |
| `GET /slots/<camera_id>` | Stored slots with their latest status |
| `DELETE /cameras/<camera_id>` | Forget a camera so its slots are detected again |

```
curl -X POST -F "image=@lot.jpg" -F "camera_id=cam_01" http://127.0.0.1:5000/detect
```

```json
{
  "camera_id": "cam_01",
  "timestamp": "2026-12-12T14:22:52Z",
  "processing_seconds": 0.43,
  "slots": [
    {
      "slot_id": "cam_01_S001",
      "polygon": [[525.6, 151.5], [553.9, 127.0], [517.4, 84.8], [489.1, 109.3]],
      "status": "occupied",
      "vehicle_type": "car",
      "confidence": 0.839
    }
  ],
  "annotated_image": "/outputs/cam_01_1aff3c7e.jpg"
}
```

The first photo for a new camera takes about 11 seconds (model warm-up and slot detection). After
that, about 0.4 seconds on an RTX 2050.

## Data and evaluation

Data is PKLot: 12,417 images from three lots (PUCPR, UFPR04, UFPR05) in sunny, cloudy and rainy
weather. I kept about every 6th frame because neighbouring frames are nearly identical, and split
by whole days so near-copies never sit in both train and test. Result: 1,395 train, 339 validation,
347 test images, all three lots in each.

All numbers below are on the 347 test images, from days the model never saw.

**Slot detection** (all three lots, unseen days)

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 1.0 | 1.0 | 1.0 | 0.886 |

Values of 1.0 are rounded. This measures only PKLot's labeled slots.

**Free / occupied** (vehicle confidence 0.1, image size 1920, overlap 0.2, chosen on validation images)

| Accuracy | Precision (occupied) | Recall (occupied) | F1 (occupied) |
|---|---|---|---|
| 0.860 | 0.980 | 0.744 | 0.846 |

By lot: UFPR05 0.994, UFPR04 0.913, PUCPR 0.817. Confusion matrix (TN, FP / FN, TP):
10,627, 173 / 2,938, 8,518. The system rarely calls a free slot occupied, but it misses about a
quarter of the occupied ones, mostly cars that are small, in shadow or behind trees in PUCPR.

**Vehicle type.** PKLot has no vehicle type labels, so I labeled 123 detections by hand
(one labeler, deliberately including extra photos with motorcycles and trucks).

- Two-wheelers: 16 of 16 correct, but mostly from clear photos, so this is optimistic.
- Cars were often called truck/bus: 21 of 68 (31%) at first. Most were tiny, low-confidence
  boxes. A rule now accepts truck/bus only if the box is clearly larger than the other vehicles
  in the image and confidence is at least 0.5. On 33 fresh detections, 4 of 27 cars were still
  called truck/bus (15%), type accuracy 0.862.
- Truck/bus: only 2 true examples in total, so there is no reliable number for it.

## Demo

- `outputs/demo/`: 11 annotated test images from all three lots, with `demo_summary.json`.
- `outputs/demo/timelapse_ufpr05.mp4`: one test day (2013-04-12) played in time order. Predicted
  occupied count equals the true count in all 16 frames. I picked this day because its occupancy
  changes the most, and UFPR05 is the easiest lot, so treat it as a demo, not as an evaluation.

## Limitations

- **A new camera is not handled.** A first version trained on two lots found about 1% of the slots
  in the third (mAP50 0.0025). The final model is trained on all three lots and works per camera,
  which matches a fixed camera set up once. It will not work on an unseen parking lot without
  retraining.
- **The first photo defines a camera's slots.** A bad first photo gives bad stored slots. Use the
  reset endpoint, or set the camera up from an empty lot.
- **PKLot labels only part of each lot.** Cars outside the labeled slots get no box, and scores are
  measured only against the labeled ones.
- **Missed vehicles are the main error source.** The vehicle detector is a COCO model looking
  at cars from a steep angle. Fine-tuning it on PKLot is the obvious next step; I ran out of time.
- **Overhead boxes spill.** A tall vehicle's box can cover the slot behind it. One-vehicle-per-slot
  fixes most of this, not all.
- **No video tracking.** PKLot has still frames minutes apart, so SORT would have nothing to
  track. A real video would be needed.
- Development server only: no authentication, one request at a time.

## Project layout

```
app/        Flask app and web page
core/       slot detector, vehicle detector, occupancy logic, pipeline, drawing
db/         SQLite code
scripts/    dataset preparation, training, evaluation, demo scripts
eval/       saved evaluation results
models/     trained slot model
docs/       training curves, technical note, screenshot
outputs/    demo images and time-lapse
```

To rebuild from scratch: download PKLot, then run `scripts/prepare_dataset_v2.py`,
`scripts/train_slots.py`, `scripts/eval_slots.py v2` and `scripts/eval_occupancy.py 0.1 1920 test`.