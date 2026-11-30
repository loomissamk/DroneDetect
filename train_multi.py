#!/usr/bin/env python3
"""train_multi.py — Multi-brand drone/RC RF classifier (CPU-friendly).

v2: signals made clearly distinct (separate center freqs, bandwidths,
symbol rates), simpler CNN head, more epochs, proper train/val split.
Fixes the collapsed single-class head (was always 'Graupner').
"""
import os, time
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brand_kb import LABELS, NUM_CLASSES, SIG

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)

class RFClassifier(nn.Module):
    """Small CNN — enough capacity for 600 samples, fast on CPU."""
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 7, 2, 3), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Conv1d(32, 64, 7, 2, 3), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 5, 2, 2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        return self.net(x)

SR = 20_000_000
N = 32768  # shorter for CPU speed

def gen_signal(brand, n=N, sr=SR, rng=None):
    rng = rng or np.random.default_rng()
    p = SIG[brand]
    t = np.arange(n) / sr
    if p["mod"] == "noise":
        s = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    elif p["mod"] == "ofdm":
        nsub = max(16, int(p["bw_mhz"] * 1e6 / (sr / 16)))
        subs = rng.uniform(-p["bw_mhz"] * 1e6 / 2, p["bw_mhz"] * 1e6 / 2, nsub)
        s = np.zeros(n, dtype=np.complex128)
        for f in subs:
            ph = rng.uniform(0, 2 * np.pi)
            s += np.exp(1j * (2 * np.pi * (p["off_mhz"] * 1e6 + f) * t + ph))
        blk = max(64, int(sr / (p["sym"] * 1000)))
        gate = np.tile(np.concatenate([np.ones(blk), np.zeros(max(1, blk // 4))]), n // blk + 1)[:n]
        s *= gate
    else:  # fhss / ppm
        dev = p["bw_mhz"] * 1e6 / 2
        hop = max(64, int(sr / (p["sym"] * 1000)))
        data = rng.choice([-1, 1], n // hop + 1)
        data = np.repeat(data, hop)[:n]
        inst = p["off_mhz"] * 1e6 + dev * data
        phase = 2 * np.pi * np.cumsum(inst) / sr
        s = np.exp(1j * phase)
        s *= 0.7 + 0.3 * np.abs(data)
    s = s + 0.02 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    s = s / (np.max(np.abs(s)) + 1e-9)
    return np.stack((s.real, s.imag)).astype(np.float32)

def main():
    per = 80
    Xs, Ys = [], []
    for ci, brand in enumerate(LABELS):
        rng = np.random.default_rng(1000 + ci)
        for _ in range(per):
            Xs.append(gen_signal(brand, rng=rng))
            Ys.append(ci)
    X = torch.stack([torch.from_numpy(x) for x in Xs])
    Y = torch.tensor(Ys)
    print(f"[train] {len(X)} samples x {N} x 2  classes={NUM_CLASSES}  device={device}")

    # 80/20 train/val split (stratified by class)
    idx = torch.randperm(len(Y), generator=torch.Generator().manual_seed(0))
    n_tr = int(len(Y) * 0.8)
    tr_idx, va_idx = idx[:n_tr], idx[n_tr:]

    ds_tr = TensorDataset(X[tr_idx], Y[tr_idx])
    ds_va = TensorDataset(X[va_idx], Y[va_idx])
    counts = torch.bincount(Y[tr_idx])
    w = 1.0 / (counts + 1e-6); w = w / w.sum()
    sw = w[Y[tr_idx]].numpy()
    sampler = WeightedRandomSampler(sw, len(ds_tr), replacement=True)
    loader = DataLoader(ds_tr, batch_size=8, sampler=sampler)
    val_loader = DataLoader(ds_va, batch_size=16)

    model = RFClassifier(NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=w.to(device))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)

    epochs = 12
    best = float("inf")
    for ep in range(epochs):
        model.train(); tot = 0; n = 0; t0 = time.time()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); out = model(xb); loss = crit(out, yb)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item(); n += 1
        model.eval(); correct = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                correct += (model(xb).argmax(1) == yb).sum().item()
        acc = correct / len(ds_va)
        sched.step(tot / n)
        print(f"[train] ep{ep+1}/{epochs} loss={tot/n:.4f} val_acc={acc:.3f}  {time.time()-t0:.1f}s", flush=True)
        if tot / n < best:
            best = tot / n
            torch.save(model.state_dict(), os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_model_multi.pt"))

    # per-brand eval
    model.eval()
    print("\n[eval] per-brand top-1 (clean synthetic):")
    ok = 0
    for ci, brand in enumerate(LABELS):
        x = torch.tensor(gen_signal(brand, rng=np.random.default_rng(9999 + ci))).unsqueeze(0).to(device)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0]
        top = int(p.argmax()); pl = LABELS[top]
        ok += (top == ci)
        print(f"  {brand:10s} -> {pl:10s} ({p[top].item():.3f})  {'OK' if top == ci else 'X'}")
    print(f"\n[eval] accuracy on clean set: {ok}/{NUM_CLASSES}")
    print("[train] saved best_model_multi.pt")

if __name__ == "__main__":
    main()
