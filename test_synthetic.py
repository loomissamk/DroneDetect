#!/usr/bin/env python3
"""Step 7 test: synthetic IQ classify + missing-hardware handling.
Runs as __main__ so the checkpoint pickle (__main__.EnhancedTemporalModel) resolves.
Replicates the EXACT classify pipeline from ScannerWithModel.py (tensor build,
forward, softmax, topk, confidence gate) and the record_iq subprocess path.
"""
import os, sys, subprocess
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.serialization as tser

MODEL_PATH = "best_model.pt"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"[test] device={device}")

# ---- identical model class (must match source for pickle resolution) ----
class EnhancedTemporalModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, stride=1, padding=2), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(64))
        self.rnn = nn.GRU(input_size=256, hidden_size=256, num_layers=3, batch_first=True, dropout=0.3)
        el = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(el, num_layers=3)
        self.fc = nn.Sequential(nn.Linear(256,128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128,num_classes))
    def forward(self, iq_signal):
        x = self.cnn(iq_signal).permute(0,2,1)
        x,_ = self.rnn(x)
        x = self.transformer(x)
        x = torch.mean(x, dim=1)
        return self.fc(x)

drone_labels = ["DJI","FutabaT14","FutabaT7","Graupner","Taranis","Turnigy","Noise"]
CONFIDENCE_MIN, MARGIN_MIN = 0.90, 0.50

model = EnhancedTemporalModel(num_classes=7).to(device)
sd = torch.load(MODEL_PATH, map_location=device, weights_only=False)
if isinstance(sd, nn.Module): sd = sd.state_dict()
model.load_state_dict(sd, strict=True)
model.eval()
print("[test] strict load OK; fc.3.weight shape =", tuple(model.fc[3].weight.shape))

# ---- TEST A: synthetic IQ through the EXACT classify pipeline ----
def classify(iq):
    re = iq.real[:1048576]; im = iq.imag[:1048576]
    tensor = torch.tensor(np.stack((re, im)), dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)
        topk_prob, topk_idx = torch.topk(probs, k=2, dim=1)
        p1 = float(topk_prob[0,0].item()); c1 = int(topk_idx[0,0].item())
        p2 = float(topk_prob[0,1].item())
    if p1 >= CONFIDENCE_MIN and (p1-p2) >= MARGIN_MIN:
        return c1, drone_labels[c1], p1, p2
    return -1, "Uncertain/Unknown", p1, p2

rng = np.random.default_rng(42)
T = int(20e6 * 0.2)  # 4,000,000 complex samples, same as SAMPLE_RATE*RECORD_SECS
results = []
for name, iq in [
    ("white_noise", (rng.standard_normal(T) + 1j*rng.standard_normal(T))/128.0),
    ("strong_tone", (np.sin(2*np.pi*1e6*np.arange(T)/20e6) + 1j*np.cos(2*np.pi*1e6*np.arange(T)/20e6))/128.0),
    ("silence", np.zeros(T, dtype=np.complex64)),
]:
    c, lab, p1, p2 = classify(iq)
    results.append((name, c, lab, round(p1,4), round(p2,4)))
    print(f"[test] {name:12s} -> class={c} label={lab!r} p1={p1:.4f} p2={p2:.4f}")
assert all(len(r)==5 for r in results)
print("[test] TEST A PASS: 7-class pipeline ran, valid label mapping, no crash")

# ---- TEST B: missing-hardware handling (record_iq subprocess path) ----
# Replicate record_iq's exact subprocess call with a NONEXISTENT binary to
# simulate hackrf_transfer being absent.
TMP = "temp_iq_test.raw"
if os.path.exists(TMP): os.remove(TMP)
cmd = ["hackrf_transfer_missing_xyz", "-r", TMP, "-f", "2400000000",
       "-s", "20000000", "-g", "20", "-n", "4000000"]
try:
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raised = None
except Exception as e:
    raised = type(e).__name__
print(f"[test] missing-binary subprocess.run raised: {raised}")
print(f"[test] record_iq has NO try/except around subprocess.run -> "
      f"{'CRASHES thread (not graceful)' if raised else 'returns None (graceful)'}")

# Confirm real hackrf_transfer presence on this box
which = subprocess.run(["which","hackrf_transfer"], capture_output=True, text=True)
print(f"[test] hackrf_transfer present: {bool(which.stdout.strip())} ({which.stdout.strip() or 'NOT FOUND'})")
print("[test] ALL DONE")
