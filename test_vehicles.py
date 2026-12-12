import cv2
from core.vehicle_detector import VehicleDetector

detector = VehicleDetector()
img = cv2.imread("data/sample.jpg")
vehicles = detector.detect(img)

print(f"Found {len(vehicles)} vehicles")
for v in vehicles:
    print(v["vehicle_type"], v["confidence"])

    x1, y1, x2, y2 = map(int, v["bbox"])
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f'{v["vehicle_type"]} {v["confidence"]}', (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

cv2.imwrite("outputs/vehicles_test.jpg", img)
print("Saved outputs/vehicles_test.jpg")