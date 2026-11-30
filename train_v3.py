#!/usr/bin/env python3
"""
train_v3.py — Train drone RF classifier on Kaggle dataset.pt (98,705 samples).

Dataset: single dict {x_iq: [N,2,16384], y: [N], snr: [N], duty_cycle: [N]}
Classes: 0=DJI, 1=FutabaT14, 2=FutabaT7, 3=Graupner, 4=Noise, 5=Taranis, 6=Turnigy
"""
import os, sys, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from collections import Counter

# ===================== CONFIG =====================
DATA_PATH = "/home/bat/DroneDetect-work/data/kaggle_drone_rf/dataset.pt"
OUT_PATH  = "/home/bat/DroneDetect-work/best_model_v3.pt"
EPOCHS    = 20
BATCH_SIZE = 64
LR        = 3e-4
WEIGHT_DECAY = 1e-4
SEED      = 42
VAL_FRAC  = 0.1
MAX_PER_CLASS = 5000  # cap per class for CPU speed

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

CLASS_NAMES = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Noise", "Taranis", "Turnigy"]

# ===================== MODEL =====================
class DroneCNN(nn.Module):
    """4-block CNN for 2-channel IQ [B,2,16384] -> 7 classes."""
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 2 -> 32, 16384 -> 8192
            nn.Conv1d(2, 32, 15, stride=2, padding=7), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 11, padding=5), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.1),
            # Block 2: 32 -> 64, 4096 -> 2048
            nn.Conv1d(32, 64, 11, stride=2, padding=5), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.15),
            # Block 3: 64 -> 128, 1024 -> 512
            nn.Conv1d(64, 128, 7, stride=2, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
            # Block 4: 128 -> 256, 256 -> 128
            nn.Conv1d(128, 256, 5, stride=2, padding=2), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

# ===================== DATASET =====================
class DroneDS(Dataset):
    def __init__(self, x_iq, y):
        self.x = x_iq  # [N, 2, 16384]
        self.y = y     # [N]
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.x[i], self.y[i].item()

# ===================== MAIN =====================
def main():
    print("loading dataset (25GB)...")
    t0 = time.time()
    ds = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
    x_iq = ds["x_iq"]  # [98705, 2, 16384]
    y    = ds["y"]     # [98705]
    snr  = ds["snr"]   # [98705]
    print(f"loaded in {time.time()-t0:.1f}s: {x_iq.shape}, {y.shape}")
    print(f"class counts: {dict(Counter(y.tolist()))}")
    print(f"snr range: {snr.min()}..{snr.max()}")

    # Cap per class for CPU speed
    from collections import defaultdict
    by_class = defaultdict(list)
    for i in range(len(y)):
        by_class[y[i].item()].append(i)
    all_idx = []
    for c in sorted(by_class.keys()):
        idxs = by_class[c]
        np.random.shuffle(idxs)
        all_idx.extend(idxs[:MAX_PER_CLASS])
    np.random.shuffle(all_idx)
    print(f"after cap: {len(all_idx)} samples (max {MAX_PER_CLASS}/class)")

    # Train/val split
    n = len(all_idx)
    val_n = int(n * VAL_FRAC)
    val_idx_list = all_idx[:val_n]
    train_idx = all_idx[val_n:]
    print(f"train: {len(train_idx)}, val: {len(val_idx_list)}")

    full_ds = DroneDS(x_iq, y)
    train_ds = Subset(full_ds, train_idx)
    val_ds   = Subset(full_ds, val_idx_list)

    # Class weights
    counts = Counter(y[i].item() for i in train_idx)
    total = len(train_idx)
    cw = torch.tensor([total / (len(train_idx) * max(1, counts.get(c, 1))) for c in range(7)],
                      dtype=torch.float32)
    print(f"class weights: {dict(zip(CLASS_NAMES, cw.tolist()))}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = DroneCNN(7).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(weight=cw.to(device))

    best_val_acc = 0.0
    patience = 5
    patience_counter = 0

    for epoch in range(EPOCHS):
        t0 = time.time()
        # ---- train ----
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for x, yb in train_loader:
            x, yb = x.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * x.size(0)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_total += x.size(0)
        scheduler.step()

        # ---- validate ----
        model.eval()
        v_correct, v_total = 0, 0
        cls_c = Counter(); cls_t = Counter()
        with torch.no_grad():
            for x, yb in val_loader:
                x, yb = x.to(device), yb.to(device)
                logits = model(x)
                pred = logits.argmax(1)
                v_correct += (pred == yb).sum().item()
                v_total += x.size(0)
                for p, l in zip(pred.cpu().tolist(), yb.cpu().tolist()):
                    cls_t[l] += 1
                    if p == l:
                        cls_c[l] += 1

        train_acc = t_correct / max(1, t_total)
        val_acc   = v_correct / max(1, v_total)
        elapsed   = time.time() - t0
        print(f"epoch {epoch+1:2d}/{EPOCHS} | loss={t_loss/t_total:.4f} "
              f"train={train_acc:.4f} val={val_acc:.4f} "
              f"lr={scheduler.get_last_lr()[0]:.6f} t={elapsed:.0f}s")

        cls_str = " ".join(f"{CLASS_NAMES[c]}={cls_c[c]/max(1,cls_t[c]):.2f}" for c in range(7) if cls_t[c])
        print(f"  val per-class: {cls_str}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), OUT_PATH)
            print(f"  *** best saved (val={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  early stop (patience={patience})")
                break

    print(f"\nDONE. best_val_acc={best_val_acc:.4f} -> {OUT_PATH}")

if __name__ == "__main__":
    main()
