#!/usr/bin/env python3
"""verify_v3.py — Verify best_model_v3.py on held-out Kaggle samples."""
import sys, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = "best_model_v3.pt"
DATA_PATH  = "data/kaggle_drone_rf/dataset.pt"
CLASS_NAMES = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Noise", "Taranis", "Turnigy"]

class DroneCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 32, 15, stride=2, padding=7), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 32, 11, padding=5), nn.BatchNorm1d(32), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.1),
            nn.Conv1d(32, 64, 11, stride=2, padding=5), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 64, 7, padding=3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.15),
            nn.Conv1d(64, 128, 7, stride=2, padding=3), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2), nn.Dropout(0.2),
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

print(f"loading model from {MODEL_PATH}...")
m = DroneCNN(7)
sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
m.load_state_dict(sd, strict=True)
m.eval()
print(f"model loaded OK, params: {sum(p.numel() for p in m.parameters()):,}")

print(f"\nloading dataset (25GB)...")
ds = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
x = ds["x_iq"]  # [98705, 2, 16384]
y = ds["y"]     # [98705]
print(f"dataset: {x.shape}, {y.shape}")

# Evaluate on a random 2000-sample subset (fast)
np.random.seed(123)
idx = np.random.choice(len(y), 2000, replace=False)
x_sub = x[idx]
y_sub = y[idx]

print(f"\nevaluating on {len(idx)} random samples...")
t0 = time.time()
correct = 0
cls_c = Counter(); cls_t = Counter()
confidences = []
with torch.no_grad():
    for i in range(0, len(idx), 64):
        xb = x_sub[i:i+64]
        yb = y_sub[i:i+64]
        logits = m(xb)
        probs = F.softmax(logits, dim=1)
        pred = probs.argmax(1)
        conf = probs.max(dim=1).values
        correct += (pred == yb).sum().item()
        for p, l, c in zip(pred.tolist(), yb.tolist(), conf.tolist()):
            cls_t[l] += 1
            if p == l:
                cls_c[l] += 1
            confidences.append(c)

acc = correct / len(idx)
elapsed = time.time() - t0
print(f"\n=== RESULTS ===")
print(f"accuracy on {len(idx)} random samples: {acc:.4f} ({correct}/{len(idx)})")
print(f"mean confidence: {np.mean(confidences):.4f}")
print(f"eval time: {elapsed:.1f}s")
print(f"\nper-class accuracy:")
for c in range(7):
    if cls_t[c] > 0:
        print(f"  {CLASS_NAMES[c]:12s}: {cls_c[c]/cls_t[c]:.4f} ({cls_c[c]}/{cls_t[c]})")

# Check for collapse: does it output only one class?
pred_counts = Counter()
with torch.no_grad():
    for i in range(0, len(idx), 64):
        xb = x_sub[i:i+64]
        pred = m(xb).argmax(1)
        pred_counts.update(pred.tolist())
print(f"\nprediction distribution (collapse check):")
for c in range(7):
    print(f"  {CLASS_NAMES[c]:12s}: {pred_counts.get(c,0)}")
if max(pred_counts.values()) / len(idx) > 0.9:
    print("  *** WARNING: model appears collapsed to one class!")
else:
    print("  OK: predictions distributed across classes")
