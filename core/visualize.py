import cv2
import numpy as np

GREEN = (0, 200, 0)
RED = (0, 0, 255)


def draw_results(image, result):
    """Draws each slot: green = free, red = occupied, with ID and vehicle type."""
    out = image.copy()
    for s in result["slots"]:
        colour = RED if s["status"] == "occupied" else GREEN
        pts = np.array(s["polygon"], dtype=np.int32)
        cv2.polylines(out, [pts], True, colour, 2)
        label = s["slot_id"].split("_")[-1]
        if s["vehicle_type"]:
            label += f" {s['vehicle_type']}"
        x, y = pts.mean(axis=0).astype(int)
        cv2.putText(out, label, (int(x) - 25, int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)
    n_occ = sum(1 for s in result["slots"] if s["status"] == "occupied")
    summary = f"{len(result['slots'])} slots: {n_occ} occupied, {len(result['slots']) - n_occ} free"
    cv2.putText(out, summary, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, summary, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out