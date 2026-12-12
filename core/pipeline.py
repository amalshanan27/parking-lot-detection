from core.slot_detector import SlotDetector
from core.vehicle_detector import VehicleDetector
from core.occupancy import assign_occupancy
from db import database as db


class ParkingPipeline:
    def __init__(self):
        db.init_db()
        self.slot_detector = SlotDetector()
        self.vehicle_detector = VehicleDetector()

    def process(self, image, camera_id, timestamp=None):
        """image: BGR numpy array. Returns the structured result as a dict."""
        db.register_camera(camera_id)

        if not db.has_slots(camera_id):
            db.save_slots(camera_id, self.slot_detector.detect(image))
        slots = db.get_slots(camera_id)

        vehicles = self.vehicle_detector.detect(image)
        results = assign_occupancy(slots, vehicles)
        ts = db.save_status(results, timestamp)

        return {
            "camera_id": camera_id,
            "timestamp": ts,
            "slots": [{
                "slot_id": r["slot_id"],
                "polygon": r["polygon"],
                "status": r["status"],
                "vehicle_type": r["vehicle_type"],
                "confidence": r["confidence"],
            } for r in results],
        }