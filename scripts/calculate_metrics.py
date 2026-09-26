# Simple script to calculate F1 and FPS from existing validation results

results = {
    'YOLOv8n': {
        'Precision': 0.834,
        'Recall': 0.684,
        'mAP@0.5': 0.776,
        'mAP@0.5:0.95': 0.440,
        'Inference_ms': 1.2
    },
    'YOLOv8s': {
        'Precision': 0.850,
        'Recall': 0.737,
        'mAP@0.5': 0.816,
        'mAP@0.5:0.95': 0.484,
        'Inference_ms': 2.5
    },
    'YOLOv8m': {
        'Precision': 0.861,
        'Recall': 0.765,
        'mAP@0.5': 0.837,
        'mAP@0.5:0.95': 0.511,
        'Inference_ms': 5.5
    }
}

print("="*90)
print("FINAL YOLOV8 RESULTS (Validation Set - 4,370 images)")
print("="*90)
print(f"{'Model':<10} {'Precision':<11} {'Recall':<11} {'F1-Score':<11} {'mAP@0.5':<11} {'mAP50-95':<11} {'ms':<8} {'FPS':<8}")
print("-"*90)

for model, metrics in results.items():
    # Calculate F1-Score
    p = metrics['Precision']
    r = metrics['Recall']
    f1 = 2 * (p * r) / (p + r)
    
    # Calculate FPS
    fps = 1000 / metrics['Inference_ms']
    
    print(f"{model:<10} {p:<11.3f} {r:<11.3f} {f1:<11.3f} {metrics['mAP@0.5']:<11.3f} {metrics['mAP@0.5:0.95']:<11.3f} {metrics['Inference_ms']:<8.1f} {fps:<8.1f}")

print("\n✅ Metrics calculated successfully!")