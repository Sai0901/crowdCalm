import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from ultralytics import YOLO
import os
import random

def generate_gaussian(shape, center, sigma):
    H, W = shape
    x0, y0 = center  # x0 = horizontal, y0 = vertical
    # ogrid gives (H,1) and (1,W) arrays so broadcasting produces a full (H,W) gaussian
    Y, X = np.ogrid[:H, :W]
    gaussian = np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * sigma**2))
    return gaussian

def generate_heatmap(image_path, model, conf_threshold=0.25, sigma_factor=0.20):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not read image: {image_path}")
        return None, None, 0
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    results = model(img, conf=conf_threshold, verbose=False)[0]
    boxes = results.boxes

    density_map = np.zeros((H, W), dtype=np.float32)

    if boxes is not None and len(boxes) > 0:
        for box in boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = box
            bw = x2 - x1
            bh = y2 - y1

            cx = int((x1 + x2) / 2)
            cy = int(y1 + bh * 0.25)  # 25% from top of box ≈ head position

            sigma = sigma_factor * max(bw, bh)
            # relative minimum avoids over-blurring in dense scenes where boxes are small
            sigma = max(sigma, H * 0.01)

            gaussian = generate_gaussian((H, W), (cx, cy), sigma)
            density_map += gaussian

    # normalize to [0, 1] so colormap and alpha scale consistently across images
    if density_map.max() > 0:
        density_map = density_map / density_map.max()

    traffic_cmap = LinearSegmentedColormap.from_list('traffic', ['green', 'yellow', 'red'])
    heatmap_colored = traffic_cmap(density_map)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    mask = density_map > 0.05
    # power curve makes hotspots stand out while keeping sparse areas subtle
    alpha = (density_map ** 0.6) * 0.75

    blended = img_rgb.copy().astype(np.float32)
    for c in range(3):
        blended[:, :, c] = np.where(
            mask,
            img_rgb[:, :, c] * (1 - alpha) + heatmap_colored[:, :, c] * alpha,
            img_rgb[:, :, c]
        )
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    count = len(boxes) if boxes is not None else 0
    return blended, density_map, count

def save_heatmap(image_path, model, output_dir, label, index):
    blended, density_map, count = generate_heatmap(image_path, model)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    orig = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    axes[0].imshow(orig)
    axes[0].set_title("Original Image", fontsize=13)
    axes[0].axis('off')

    axes[1].imshow(blended)
    axes[1].set_title(f"Density Heatmap — {count} people detected", fontsize=13)
    axes[1].axis('off')

    plt.suptitle(f"CrowdWatch — Crowd Density Mapping\n{label}", fontsize=11, y=1.01)
    plt.tight_layout()

    out_path = os.path.join(output_dir, f"heatmap_{index:02d}_{label}.jpg")
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path} | People detected: {count}")

# ── Config ────────────────────────────────────────────────────────────────────
model = YOLO(r"C:\Users\imanusan\Desktop\CrowdWatch\models\yolov8m\weights\best.pt")

test_dir = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\crowdhuman\images\test\images_test"
output_dir = r"C:\Users\imanusan\Desktop\CrowdWatch\outputs\heatmaps"
os.makedirs(output_dir, exist_ok=True)

# ── Step 1: Preview mode — scan and print filenames with person counts ────────
#PREVIEW_MODE = True  # Set to True first to find good images
PREVIEW_MODE = False

if PREVIEW_MODE:
    print("Scanning test images...\n")
    all_images = [f for f in os.listdir(test_dir) if f.endswith('.jpg')]
    sample = random.sample(all_images, 30)  # scan 30 random images

    results_list = []
    for fname in sample:
        path = os.path.join(test_dir, fname)
        res = model(path, conf=0.25, verbose=False)[0]
        count = len(res.boxes) if res.boxes is not None else 0
        results_list.append((count, fname))
        print(f"  {count:3d} people — {fname}")

    results_list.sort(reverse=True)
    print("\n── Top 10 by person count ──")
    for count, fname in results_list[:10]:
        print(f"  {count:3d} people — {fname}")

else:
    # ── Step 2: Once you've picked images, paste filenames here ──────────────
    selected_images = [
    ("very_dense_crowd",  "1066412,b550c0002fc55b90.jpg"),   # 262 — keep ✅
    ("dense_crowd",       "1066412,28a06000d76e8ff7.jpg"),   # 195 — keep ✅
    ("medium_crowd",      "1074471,a333300098ecd4e9.jpg"),   #  71 — from earlier scan, was the baseball team
    ("sparse_crowd",      "1074488,31ced000fc7cc6a4.jpg"),   #  40 — keep ✅
    ("indoor_crowd",      "1075029,474d300016a1c931.jpg"),   #  40 — the town hall image from earlier, genuinely indoor
]

    for i, (label, fname) in enumerate(selected_images, 1):
        image_path = os.path.join(test_dir, fname)
        if not os.path.exists(image_path):
            print(f"File not found: {fname}")
            continue
        save_heatmap(image_path, model, output_dir, label, i)

    print("\nDone!")