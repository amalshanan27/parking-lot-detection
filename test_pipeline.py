import json
import cv2
from pathlib import Path
from core.pipeline import ParkingPipeline
from core.visualize import draw_results

img_path = sorted(Path("data/yolo_v2/images/test").glob("UFPR04*.jpg"))[0]
image = cv2.imread(str(img_path))

pipe = ParkingPipeline()
result = pipe.process(image, camera_id="ufpr04_demo")

print(json.dumps(result["slots"][:2], indent=2))
n_occ = sum(1 for s in result["slots"] if s["status"] == "occupied")
print(f"{len(result['slots'])} slots, {n_occ} occupied")

cv2.imwrite("outputs/pipeline_test.jpg", draw_results(image, result))
print("Saved outputs/pipeline_test.jpg")