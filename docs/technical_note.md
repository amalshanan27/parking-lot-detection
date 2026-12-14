# Technical note: parking lot detection

## What I built

A Flask web service. You send it a photo of a parking lot and a camera ID. It sends back, for every
slot, the slot's four corners, whether it is free or occupied, the vehicle type, a confidence score
and a timestamp. The results are saved in SQLite and can be returned as JSON or XML. I also added a
small web page and a time-lapse video to show it working.

## How it works

An empty parking slot is just painted lines on the ground, so a normal object detector can't find
it. Because of that, I split the work into three parts.

1. **Finding the slots.** I trained a YOLOv8 model on the PKLot dataset to draw a tilted
   four-corner shape around each slot, so the shape follows the angle of the row.
2. **Finding the vehicles.** I used a YOLOv8 model that is already trained on everyday objects. It
   knows cars, motorcycles, buses and trucks, so I didn't need to train it. I grouped its classes
   into car, two-wheeler and truck/bus.
3. **Deciding free or occupied.** For each slot I check how much of it is covered by a vehicle box.
   If it is 20% or more, the slot is occupied and gets that vehicle's type. One vehicle can only
   take one slot, because from an angled camera a car's box often spills over into its neighbours.

The first photo sent for a camera sets up that camera's slots. They are saved once with fixed IDs
(like `cam_01_S001`) and used again for every later photo. After that, a new photo only needs the
vehicle detection and the free/occupied check.

## Data

I used PKLot: 12,417 photos from three parking lots (PUCPR, UFPR04, UFPR05) in sunny, cloudy and
rainy weather. Photos taken a few minutes apart look almost the same, so I kept about every 6th
one. I also split the data by day, so almost-identical photos can't end up in both the training and
test sets. That gave 1,395 photos for training, 339 for validation and 347 for testing, with all
three lots in each.

PKLot only says whether a slot is occupied or free. It doesn't say what type of vehicle is there. To
check vehicle types, I labeled 123 detections by hand.

## Results

These are all on the 347 test photos, taken on days the model never saw.

| What | Result |
|---|---|
| Finding slots | precision 1.0, recall 1.0, mAP50 1.0, mAP50-95 0.886 |
| Free or occupied | accuracy 0.860, precision 0.980, recall 0.744, F1 0.846 |
| Accuracy by lot | UFPR05 0.994, UFPR04 0.913, PUCPR 0.817 |

The slot scores are very high because each lot always has the same fixed camera. The free/occupied
numbers are the more useful ones. I picked the settings (vehicle confidence 0.1, image size 1920,
overlap 20%) using the validation photos, and I ran the test photos once at the end.

The system almost never calls a free slot occupied (173 times), but it misses about a quarter of
the occupied ones. Most misses are small cars, cars in shadow, or cars behind trees in PUCPR.

For vehicle types, two-wheelers were right 16 times out of 16, but most of those photos were clear
ones I added myself, so that number is probably too good. Cars were often called truck/bus: 31% at
first (21 of 68). After I added a size rule, it dropped to 15% (4 of 27) on a new set of crops. I
only found 2 real trucks or buses in my labeled set, so I can't give a reliable number for that
class.

## What went wrong, and what I did

- **The slot model failed on a new lot.** My first model was trained on only two lots. On the third
  it found about 1% of the slots (mAP50 0.0025). I drew the correct labels on a test photo to check
  for a mistake in my data, and they were right. The model had simply learned two cameras instead
  of learning what a slot looks like. I retrained it on all three lots. This means each camera has
  to be part of the training data.
- **Too many vehicles were missed.** My first free/occupied recall was only 0.465. Changing the
  overlap percentage barely helped, so the real problem was cars the detector never saw. Lowering
  its confidence threshold to 0.1 and using a larger image size (1920) raised recall to 0.69 on the
  validation photos.
- **Cars called trucks.** I first thought SUVs and pickups were the cause. When I checked the
  errors, most were tiny, low-confidence boxes in PUCPR. I added a rule: only accept truck/bus if
  the box is clearly bigger than the other vehicles in the photo.
- **Running out of memory.** Training crashed on my 4 GB GPU the first time, because other programs
  were using memory too. I closed them and used a smaller image size and batch size.

## Limitations

- It doesn't work on a parking lot it wasn't trained on. A new camera needs new training data.
- The first photo for a camera decides its slots. If that photo is bad, the stored slots are bad,
  and the only fix is the reset option.
- PKLot only labels part of each lot. Cars outside the labeled slots get no box, and my scores only
  count the labeled slots.
- About a quarter of occupied slots are missed, mostly in PUCPR.
- From an angled view, a tall vehicle's box can cover the slot behind it.
- The vehicle type results come from one person (me) labeling a small sample.
- I didn't use SORT tracking. PKLot photos are minutes apart, so there was nothing to track. The
  video is a time-lapse of one day, and I picked that day because the number of cars changes a lot.
- The server is only meant for demos: it handles one request at a time and has no login.

## What I would do next

1. Train the vehicle detector on parking lot photos from above. This would fix the biggest error.
2. Cut large photos into overlapping pieces, so small cars are easier to see.
3. Train the slot model on more lots, so a new camera needs little or no extra training.
4. Try real video and add SORT to stop slots from flickering between free and occupied.
5. Let a person check and fix the stored slots after a camera is set up.