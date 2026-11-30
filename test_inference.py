import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from class_ontology import ONTOLOGY_ID, ONTOLOGY_VERSION, bind_checkpoint, labels, report_label

LABELS = labels()

# GPU0/GPU1 are held by the production inference server (PID 886206).
# Pass --cuda explicitly; CPU is the default so this script cannot steal VRAM.
use_cuda = torch.cuda.is_available() and "--cuda" in sys.argv[1:]
device = torch.device("cuda:0" if use_cuda else "cpu")
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


class EnhancedTemporalModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, 5, 1, 2), nn.ReLU(),
            nn.Conv1d(64, 128, 7, 2, 3), nn.ReLU(),
            nn.Conv1d(128, 256, 9, 2, 4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(64))
        self.rnn = nn.GRU(256, 256, num_layers=3, batch_first=True, dropout=0.3)
        enc = nn.TransformerEncoderLayer(256, nhead=4, dim_feedforward=1024, dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=3)
        self.fc = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.cnn(x).permute(0, 2, 1)
        x, _ = self.rnn(x)
        x = self.transformer(x)
        return self.fc(torch.mean(x, dim=1))


# Load checkpoint (saved as full module by the training script)
obj = torch.load("best_model.pt", map_location="cpu", weights_only=False)
if isinstance(obj, nn.Module):
    sd = obj.state_dict()
    print("Loaded full module:", type(obj).__name__)
else:
    sd = obj

binding = bind_checkpoint(sd, checkpoint_path="best_model.pt")
n_out = binding["num_classes"]
model = EnhancedTemporalModel(n_out)
missing, unexpected = model.load_state_dict(sd, strict=False)
print("Loaded state_dict; missing:", len(missing), "unexpected:", len(unexpected))
print(
    f"num_classes: {n_out} | labels: {binding['labels']} | "
    f"ontology: {ONTOLOGY_ID} v{ONTOLOGY_VERSION} | head: {binding['head_key']}"
)
model = model.to(device).eval()

# Inference on synthetic IQ (2, 1048576) like droneActiveClass.py does
x = torch.randn(1, 2, 1048576, device=device)
with torch.no_grad():
    out = model(x)
    probs = F.softmax(out, dim=1).cpu().numpy()[0]
best = int(np.argmax(probs))
print("output shape:", tuple(out.shape))
print(f"predicted: {report_label(best)} | confidence: {probs[best]:.4f}")
print("all probs:", {LABELS[i]: round(float(p), 4) for i, p in enumerate(probs) if i < len(LABELS)})

# Timing
if device.type == "cuda":
    torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(3):
        model(x)
if device.type == "cuda":
    torch.cuda.synchronize()
print("inference latency: %.1f ms/call" % ((time.time() - t0) / 3 * 1000))
print("OK: model loads and runs inference on", device)
