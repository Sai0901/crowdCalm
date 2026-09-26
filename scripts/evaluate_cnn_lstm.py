import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── Config ────────────────────────────────────────────────────────────────────
FRAMES_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\extracted\train\frames"
LABELS_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\extracted\train\label"
PROCESSED_DIR = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\processed"
MODEL_PATH    = r"C:\Users\imanusan\Desktop\CrowdWatch\models\cnn_lstm\best.pt"
OUTPUT_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\outputs\cnn_lstm"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEQUENCE_LEN = 16
BATCH_SIZE   = 8
HIDDEN_SIZE  = 256
NUM_LAYERS   = 2
DROPOUT      = 0.6
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ── Dataset ───────────────────────────────────────────────────────────────────
class ShanghaiTechDataset(Dataset):
    def __init__(self, list_file, frames_dir, labels_dir, seq_len, transform):
        self.frames_dir = frames_dir
        self.labels_dir = labels_dir
        self.seq_len    = seq_len
        self.transform  = transform
        self.samples    = []

        with open(list_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                clip_name  = parts[0]
                clip_label = int(parts[1])
                self.samples.append((clip_name, clip_label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        clip_name, clip_label = self.samples[idx]
        clip_dir = os.path.join(self.frames_dir, clip_name)

        all_frames = sorted(os.listdir(clip_dir))
        total      = len(all_frames)

        if total >= self.seq_len:
            indices = np.linspace(0, total - 1, self.seq_len, dtype=int)
        else:
            indices = list(range(total))
            while len(indices) < self.seq_len:
                indices.append(indices[-1])

        frames = []
        for i in indices:
            img_path = os.path.join(clip_dir, all_frames[i])
            img      = Image.open(img_path).convert('RGB')
            img      = self.transform(img)
            frames.append(img)

        frames = torch.stack(frames)
        label  = torch.tensor(clip_label, dtype=torch.float32)
        return frames, label, clip_name

# ── Model ─────────────────────────────────────────────────────────────────────
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, dropout):
        super(CNNLSTM, self).__init__()

        resnet   = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])

        for name, param in self.cnn.named_parameters():
            if 'layer3' not in name and 'layer4' not in name:
                param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x        = x.view(B * T, C, H, W)
        features = self.cnn(x)
        features = features.view(B, T, 512)
        lstm_out, _ = self.lstm(features)
        last_hidden  = lstm_out[:, -1, :]
        out = self.classifier(last_hidden)
        return out.squeeze(1)

# ── Load model ────────────────────────────────────────────────────────────────
model = CNNLSTM(HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model loaded successfully")

# ── Evaluate on validation set ────────────────────────────────────────────────
val_dataset = ShanghaiTechDataset(
    os.path.join(PROCESSED_DIR, "val_list.txt"),
    FRAMES_DIR, LABELS_DIR, SEQUENCE_LEN, transform
)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

all_preds  = []
all_labels = []
all_probs  = []
all_clips  = []

with torch.no_grad():
    for frames, labels, clip_names in tqdm(val_loader, desc="Evaluating"):
        frames  = frames.to(DEVICE)
        outputs = model(frames)
        probs   = torch.sigmoid(outputs)
        preds   = (probs > 0.5).float()

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_probs.extend(probs.cpu().numpy())
        all_clips.extend(clip_names)

all_preds  = np.array(all_preds)
all_labels = np.array(all_labels)
all_probs  = np.array(all_probs)

# ── Confusion matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Anomalous'],
            yticklabels=['Normal', 'Anomalous'],
            annot_kws={"size": 16})
plt.title('CNN-LSTM Confusion Matrix — Validation Set', fontsize=14, pad=15)
plt.ylabel('Actual Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=150)
plt.close()
print("Confusion matrix saved")

# ── Sample detection results ──────────────────────────────────────────────────
# Pick 2 correctly classified normal, 2 correctly classified anomalous,
# and show their middle frame with prediction label

def get_middle_frame(clip_name, frames_dir):
    clip_dir   = os.path.join(frames_dir, clip_name)
    all_frames = sorted(os.listdir(clip_dir))
    mid_idx    = len(all_frames) // 2
    img_path   = os.path.join(clip_dir, all_frames[mid_idx])
    return Image.open(img_path).convert('RGB')

# Get correctly classified samples
correct_normal    = []
correct_anomalous = []
wrong_normal      = []
wrong_anomalous   = []

for i, (clip, label, pred, prob) in enumerate(zip(all_clips, all_labels, all_preds, all_probs)):
    if label == 0 and pred == 0 and len(correct_normal) < 2:
        correct_normal.append((clip, label, pred, prob))
    elif label == 1 and pred == 1 and len(correct_anomalous) < 2:
        correct_anomalous.append((clip, label, pred, prob))
    elif label == 0 and pred == 1 and len(wrong_normal) < 1:
        wrong_normal.append((clip, label, pred, prob))
    elif label == 1 and pred == 0 and len(wrong_anomalous) < 1:
        wrong_anomalous.append((clip, label, pred, prob))

samples = correct_normal + correct_anomalous + wrong_normal + wrong_anomalous
titles  = (
    ['Correct — Normal'] * len(correct_normal) +
    ['Correct — Anomalous'] * len(correct_anomalous) +
    ['False Positive'] * len(wrong_normal) +
    ['False Negative'] * len(wrong_anomalous)
)
colors  = (
    ['#28a745'] * len(correct_normal) +
    ['#dc3545'] * len(correct_anomalous) +
    ['#ffc107'] * len(wrong_normal) +
    ['#ffc107'] * len(wrong_anomalous)
)

fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 5))
if len(samples) == 1:
    axes = [axes]

for ax, (clip, label, pred, prob), title, color in zip(axes, samples, titles, colors):
    img = get_middle_frame(clip, FRAMES_DIR)
    ax.imshow(img)
    pred_label = "Anomalous" if pred == 1 else "Normal"
    true_label = "Anomalous" if label == 1 else "Normal"
    ax.set_title(
        f"{title}\nClip: {clip}\nPred: {pred_label} ({prob:.2f})\nTrue: {true_label}",
        fontsize=9, color=color, fontweight='bold'
    )
    ax.axis('off')
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(3)

plt.suptitle("CrowdWatch — CNN-LSTM Anomaly Detection Samples", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'detection_samples.png'), dpi=150, bbox_inches='tight')
plt.close()
print("Detection samples saved")

# ── Print classification report ───────────────────────────────────────────────
print("\n── Classification Report ──")
print(classification_report(all_labels, all_preds, target_names=['Normal', 'Anomalous']))
print(f"\nConfusion Matrix:")
print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
print(f"\nOutputs saved to: {OUTPUT_DIR}")