from core.occupancy import assign_occupancy

slots = [
    {"slot_id": "S001", "polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]},
    {"slot_id": "S002", "polygon": [[120, 0], [220, 0], [220, 100], [120, 100]]},
    {"slot_id": "S003", "polygon": [[240, 0], [340, 0], [340, 100], [240, 100]]},
]

vehicles = [
    {"bbox": [10, 10, 90, 90],   "vehicle_type": "car",         "confidence": 0.90},
    {"bbox": [110, 5, 230, 95],  "vehicle_type": "truck_bus",   "confidence": 0.85},
    {"bbox": [330, 0, 360, 100], "vehicle_type": "two_wheeler", "confidence": 0.70},
]

for r in assign_occupancy(slots, vehicles):
    print(r["slot_id"], r["status"], r["vehicle_type"], r["confidence"], r["overlap"])