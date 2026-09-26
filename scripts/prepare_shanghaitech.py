import zipfile
import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import shutil
import random

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech"
TRAIN_ZIP = os.path.join(BASE_DIR, "shanghaitech_train.zip")
TEST_ZIP  = os.path.join(BASE_DIR, "shanghaitech_test.zip")
EXTRACT_DIR = os.path.join(BASE_DIR, "extracted")

TRAIN_FRAMES = os.path.join(EXTRACT_DIR, "train", "frames")
TRAIN_LABELS = os.path.join(EXTRACT_DIR, "train", "label")
TEST_FRAMES  = os.path.join(EXTRACT_DIR, "test", "frames")

OUTPUT_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Step 1: Extract zip files ─────────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Extracting zip files...")
print("=" * 60)

if not os.path.exists(os.path.join(EXTRACT_DIR, "train")):
    print("Extracting training zip...")
    with zipfile.ZipFile(TRAIN_ZIP, 'r') as z:
        for member in z.namelist():
            if 'SHANGHAI_TRAIN' in member:
                target = member.replace('SHANGHAI/SHANGHAI_TRAIN/', '')
                if target:
                    target_path = os.path.join(EXTRACT_DIR, "train", target)
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    if not member.endswith('/'):
                        with z.open(member) as src, open(target_path, 'wb') as dst:
                            dst.write(src.read())
    print("Training zip extracted.")
else:
    print("Training already extracted, skipping.")

if not os.path.exists(os.path.join(EXTRACT_DIR, "test")):
    print("Extracting test zip...")
    with zipfile.ZipFile(TEST_ZIP, 'r') as z:
        for member in z.namelist():
            if 'SHANGHAI_Test' in member:
                target = member.replace('SHANGHAI/SHANGHAI_Test/', '')
                if target:
                    target_path = os.path.join(EXTRACT_DIR, "test", target)
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    if not member.endswith('/'):
                        with z.open(member) as src, open(target_path, 'wb') as dst:
                            dst.write(src.read())
    print("Test zip extracted.")
else:
    print("Test already extracted, skipping.")

# ── Step 2: Read labels ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Reading clip labels...")
print("=" * 60)

def get_clip_label(clip_name, label_dir):
    npy_path = os.path.join(label_dir, clip_name + ".npy")
    if os.path.exists(npy_path):
        labels = np.load(npy_path)
        return int(np.any(labels == 1))
    return 0

all_clips = sorted(os.listdir(TRAIN_FRAMES))
print(f"Total training clips found: {len(all_clips)}")

clip_labels = {}
normal_clips = []
anomalous_clips = []

for clip in all_clips:
    label = get_clip_label(clip, TRAIN_LABELS)
    clip_labels[clip] = label
    if label == 1:
        anomalous_clips.append(clip)
    else:
        normal_clips.append(clip)

print(f"Normal clips:    {len(normal_clips)}")
print(f"Anomalous clips: {len(anomalous_clips)}")

# ── Step 3: 80/20 train/val split ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Splitting train/val (80/20)...")
print("=" * 60)

train_clips, val_clips = train_test_split(
    all_clips,
    test_size=0.2,
    random_state=42,
    stratify=[clip_labels[c] for c in all_clips]
)

print(f"Training clips:   {len(train_clips)}")
print(f"Validation clips: {len(val_clips)}")

# ── Step 4: Save split lists ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Saving split lists...")
print("=" * 60)

splits = {
    "train": train_clips,
    "val":   val_clips
}

for split_name, clips in splits.items():
    split_file = os.path.join(OUTPUT_DIR, f"{split_name}_list.txt")
    with open(split_file, 'w') as f:
        for clip in clips:
            label = clip_labels[clip]
            f.write(f"{clip} {label}\n")
    print(f"Saved {split_name}_list.txt ({len(clips)} clips)")

# Save test list
test_clips = sorted(os.listdir(TEST_FRAMES))
test_file = os.path.join(OUTPUT_DIR, "test_list.txt")
with open(test_file, 'w') as f:
    for clip in test_clips:
        f.write(f"{clip}\n")
print(f"Saved test_list.txt ({len(test_clips)} clips)")

# ── Step 5: Summary ───────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("DONE! Dataset preparation complete.")
print("=" * 60)
print(f"Training clips:   {len(train_clips)}")
print(f"Validation clips: {len(val_clips)}")
print(f"Test clips:       {len(test_clips)}")
print(f"\nSplit lists saved to: {OUTPUT_DIR}")
print(f"Frames location:      {TRAIN_FRAMES}")
print(f"Labels location:      {TRAIN_LABELS}")