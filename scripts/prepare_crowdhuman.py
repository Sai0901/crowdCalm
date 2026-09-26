import os
import json
import zipfile
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR    = Path(r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\crowdhuman")
IMAGES_DIR  = BASE_DIR / "images"
LABELS_DIR  = BASE_DIR / "labels"

# Create folder structure
for split in ["train", "val", "test"]:
    (IMAGES_DIR / split).mkdir(parents=True, exist_ok=True)
    (LABELS_DIR / split).mkdir(parents=True, exist_ok=True)

print("✅ Folder structure created")

# ── Step 1: Extract zip files ───────────────────────────────────────────────
zip_map = {
    "CrowdHuman_train01.zip": IMAGES_DIR / "train",
    "CrowdHuman_train02.zip": IMAGES_DIR / "train",
    "CrowdHuman_train03.zip": IMAGES_DIR / "train",
    "CrowdHuman_val.zip":     IMAGES_DIR / "val",
    "CrowdHuman_test.zip":    IMAGES_DIR / "test",
}

for zip_name, extract_to in zip_map.items():
    zip_path = BASE_DIR / zip_name
    if zip_path.exists():
        print(f"📦 Extracting {zip_name}...")
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(extract_to)
        print(f"✅ Done extracting {zip_name}")
    else:
        print(f"⚠️ {zip_name} not found, skipping")

# ── Step 2: Convert .odgt annotations to YOLO format ───────────────────────
def convert_odgt_to_yolo(odgt_path, labels_out_dir, images_dir):
    print(f"\n🔄 Converting {odgt_path.name} to YOLO format...")
    converted = 0
    skipped   = 0

    with open(odgt_path, 'r') as f:
        lines = f.readlines()

    for line in lines:
        data     = json.loads(line.strip())
        image_id = data["ID"]
        
        # Find image to get dimensions
        img_path = None
        for ext in [".jpg", ".jpeg", ".png"]:
            candidate = images_dir / (image_id + ext)
            if candidate.exists():
                img_path = candidate
                break

        if img_path is None:
            skipped += 1
            continue

        # Get image dimensions
        from PIL import Image
        with Image.open(img_path) as img:
            img_w, img_h = img.size

        # Get full body bounding boxes only
        boxes = data.get("gtboxes", [])
        yolo_lines = []

        for box in boxes:
            if box.get("tag") != "person":
                continue
            if "fbox" not in box:
                continue

            x, y, w, h = box["fbox"]

            # Skip invalid boxes
            if w <= 0 or h <= 0:
                continue

            # Convert to YOLO format (normalised centre x, centre y, w, h)
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h

            # Clamp to [0, 1]
            cx = max(0, min(1, cx))
            cy = max(0, min(1, cy))
            nw = max(0, min(1, nw))
            nh = max(0, min(1, nh))

            yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        if yolo_lines:
            label_file = labels_out_dir / (image_id + ".txt")
            with open(label_file, 'w') as f:
                f.write("\n".join(yolo_lines))
            converted += 1
        else:
            skipped += 1

    print(f"✅ Converted: {converted} | Skipped: {skipped}")

# Convert train and val annotations
convert_odgt_to_yolo(
    BASE_DIR / "annotation_train.odgt",
    LABELS_DIR / "train",
    IMAGES_DIR / "train" / "Images"
)

convert_odgt_to_yolo(
    BASE_DIR / "annotation_val.odgt",
    LABELS_DIR / "val",
    IMAGES_DIR / "val" / "Images"
)

print("\n🎉 Data preparation complete!")
print(f"Images → {IMAGES_DIR}")
print(f"Labels → {LABELS_DIR}")