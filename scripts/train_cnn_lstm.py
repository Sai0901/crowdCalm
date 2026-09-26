import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── Config ────────────────────────────────────────────────────────────────────
FRAMES_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\extracted\train\frames"
LABELS_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\extracted\train\label"
PROCESSED_DIR = r"C:\Users\imanusan\Desktop\CrowdWatch\datasets\shanghaitech\processed"
OUTPUT_DIR    = r"C:\Users\imanusan\Desktop\CrowdWatch\models\cnn_lstm"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEQUENCE_LEN = 16
BATCH_SIZE   = 8
EPOCHS       = 50
LR           = 1e-4
HIDDEN_SIZE  = 256
NUM_LAYERS   = 2
DROPOUT      = 0.6
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

# ── ImageNet normalisation for ResNet-18 ──────────────────────────────────────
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

        print(f"Loaded {len(self.samples)} clips from {list_file}")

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
        return frames, label

# ── Model ─────────────────────────────────────────────────────────────────────
class CNNLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, dropout):
        super(CNNLSTM, self).__init__()

        resnet     = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.cnn   = nn.Sequential(*list(resnet.children())[:-1])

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

# ── Training function ─────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0
    all_preds  = []
    all_labels = []

    for frames, labels in tqdm(loader, desc="Training", leave=False):
        frames = frames.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(frames)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = (torch.sigmoid(outputs) > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(all_labels, all_preds)
    return avg_loss, acc

# ── Validation function ───────────────────────────────────────────────────────
def val_epoch(model, loader, criterion):
    model.eval()
    total_loss = 0
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for frames, labels in tqdm(loader, desc="Validation", leave=False):
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(frames)
            loss    = criterion(outputs, labels)

            total_loss += loss.item()
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc      = accuracy_score(all_labels, all_preds)
    prec     = precision_score(all_labels, all_preds, zero_division=0)
    rec      = recall_score(all_labels, all_preds, zero_division=0)
    f1       = f1_score(all_labels, all_preds, zero_division=0)
    auc      = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0

    return avg_loss, acc, prec, rec, f1, auc

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    train_dataset = ShanghaiTechDataset(
        os.path.join(PROCESSED_DIR, "train_list.txt"),
        FRAMES_DIR, LABELS_DIR, SEQUENCE_LEN, transform
    )
    val_dataset = ShanghaiTechDataset(
        os.path.join(PROCESSED_DIR, "val_list.txt"),
        FRAMES_DIR, LABELS_DIR, SEQUENCE_LEN, transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\nTraining clips:   {len(train_dataset)}")
    print(f"Validation clips: {len(val_dataset)}")

    model     = CNNLSTM(HIDDEN_SIZE, NUM_LAYERS, DROPOUT).to(DEVICE)
    pos_weight = torch.tensor([140/50]).to(DEVICE)  # normal/anomalous ratio = 2.8
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5
    )

    best_val_loss = float('inf')
    best_epoch    = 0
    history = {
        'train_loss': [], 'val_loss':  [],
        'train_acc':  [], 'val_acc':   [],
        'val_prec':   [], 'val_rec':   [],
        'val_f1':     [], 'val_auc':   []
    }

    print(f"\nStarting training for {EPOCHS} epochs...\n")
    print("=" * 70)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc                          = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc, val_prec, val_rec, val_f1, val_auc = val_epoch(model, val_loader, criterion)

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['val_prec'].append(val_prec)
        history['val_rec'].append(val_rec)
        history['val_f1'].append(val_f1)
        history['val_auc'].append(val_auc)

        print(f"Epoch [{epoch:02d}/{EPOCHS}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
              f"F1: {val_f1:.4f} | AUC: {val_auc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best.pt"))
            print(f"  --> Best model saved at epoch {epoch}")

    print("\n" + "=" * 70)
    print(f"Training complete! Best epoch: {best_epoch}")
    print(f"Best val loss:    {best_val_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "last.pt"))
    np.save(os.path.join(OUTPUT_DIR, "history.npy"), history)

    # ── Plot training curves ──────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(history['val_loss'],   label='Val Loss',   color='orange')
    axes[0, 0].set_title('Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    axes[0, 1].plot(history['train_acc'], label='Train Acc', color='blue')
    axes[0, 1].plot(history['val_acc'],   label='Val Acc',   color='orange')
    axes[0, 1].set_title('Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    axes[1, 0].plot(history['val_f1'],  label='F1 Score', color='green')
    axes[1, 0].plot(history['val_auc'], label='AUC-ROC',  color='red')
    axes[1, 0].set_title('F1 Score and AUC-ROC')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    axes[1, 1].plot(history['val_prec'], label='Precision', color='purple')
    axes[1, 1].plot(history['val_rec'],  label='Recall',    color='brown')
    axes[1, 1].set_title('Precision and Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.suptitle('CNN-LSTM Training History', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=150)
    plt.close()
    print(f"Training curves saved to {OUTPUT_DIR}")

    # ── Final evaluation summary ──────────────────────────────────────────────
    print("\n── Final Validation Results (Best Epoch) ──")
    best_idx = best_epoch - 1
    print(f"Accuracy:  {history['val_acc'][best_idx]:.4f}")
    print(f"Precision: {history['val_prec'][best_idx]:.4f}")
    print(f"Recall:    {history['val_rec'][best_idx]:.4f}")
    print(f"F1-Score:  {history['val_f1'][best_idx]:.4f}")
    print(f"AUC-ROC:   {history['val_auc'][best_idx]:.4f}")