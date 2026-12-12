import os
from db.database import init_db, save_slots, get_slots, save_status, get_latest_status

TEST_DB = "test_parking.db"
if os.path.exists(TEST_DB):
    os.remove(TEST_DB)
init_db(TEST_DB)

# three slots, given in scrambled order on purpose
polys = [
    [[300, 100], [400, 100], [400, 200], [300, 200]],
    [[0, 0], [100, 0], [100, 100], [0, 100]],
    [[150, 0], [250, 0], [250, 100], [150, 100]],
]
for s in save_slots("cam_01", polys, TEST_DB):
    print(s["slot_id"], s["polygon"][0])

# a second call must NOT create new slots or change the IDs
save_slots("cam_01", list(reversed(polys)), TEST_DB)
print("Slots after second save:", len(get_slots("cam_01", TEST_DB)))

first = [
    {"slot_id": "cam_01_S001", "status": "occupied", "vehicle_type": "car", "confidence": 0.9},
    {"slot_id": "cam_01_S002", "status": "free", "vehicle_type": None, "confidence": 0.8},
    {"slot_id": "cam_01_S003", "status": "free", "vehicle_type": None, "confidence": 0.95},
]
second = [
    {"slot_id": "cam_01_S001", "status": "free", "vehicle_type": None, "confidence": 0.9},
    {"slot_id": "cam_01_S002", "status": "occupied", "vehicle_type": "truck_bus", "confidence": 0.85},
    {"slot_id": "cam_01_S003", "status": "free", "vehicle_type": None, "confidence": 0.95},
]
save_status(first, "2026-12-12T16:00:00Z", TEST_DB)
save_status(second, "2026-12-12T16:05:00Z", TEST_DB)

print("Latest status:")
for r in get_latest_status("cam_01", TEST_DB):
    print(r["slot_id"], r["status"], r["vehicle_type"], r["confidence"], r["timestamp"])