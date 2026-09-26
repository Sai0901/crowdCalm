from ultralytics import YOLO
from pathlib import Path
import random

# Load best model
model = YOLO(r"C:\Users\imanusan\Desktop\CrowdWatch\models\yolov8m\weights\best.pt")

# Path to test images
test_images = list(Path(r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\crowdhuman\images\test\images_test").glob("*.jpg"))

# Randomly select 5 images for visualization
sample_images = random.sample(test_images, 5)

print("Generating detection samples...")

# Run prediction and save results
for i, img_path in enumerate(sample_images, 1):
    print(f"Processing sample {i}/5: {img_path.name}")
    
    results = model.predict(
        source=img_path,
        save=True,
        conf=0.25,  # confidence threshold
        project=r"C:\Users\imanusan\Desktop\CrowdWatch\outputs",
        name="detection_samples",
        exist_ok=True
    )

print("\n✅ Detection samples saved to: C:\\Users\\imanusan\\Desktop\\CrowdWatch\\outputs\\detection_samples")
print("These images show bounding boxes around detected people.")