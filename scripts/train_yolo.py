from ultralytics import YOLO
import torch

if __name__ == '__main__':

    # ── Check GPU ──────────────────────────────────────────────────────────
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")

    # ── Config ─────────────────────────────────────────────────────────────
    YAML_PATH = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\crowdhuman\crowdhuman.yaml"
    EPOCHS    = 50
    IMG_SIZE  = 640
    BATCH     = 16
    VARIANT   = 'yolov8m.pt'

    # ── Train ──────────────────────────────────────────────────────────────
    print(f"\n🚀 Starting training with {VARIANT}...")
    model = YOLO(VARIANT)

    results = model.train(
        data     = YAML_PATH,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = BATCH,
        device   = 0,
        project  = r"C:\Users\imanusan\Desktop\CrowdWatch\models",
        name     = VARIANT.replace('.pt', ''),
        exist_ok = True,
        patience = 10,
        save     = True,
        plots    = True,
        workers  = 0,
    )

    print(f"\n✅ Training complete for {VARIANT}!")