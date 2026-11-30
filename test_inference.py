import torch, torch.nn as nn, numpy as np, torch.nn.functional as F

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "| device:", device)
if torch.cuda.is_available():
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

labels = ["DJI", "FutabaT14", "FutabaT7", "Graupner", "Taranis", "Turnigy", "Noise"]

# Load checkpoint (saved as full module by training script)
obj = torch.load("best_model.pt", map_location="cpu", weights_only=False)
if isinstance(obj, nn.Module):
    model = obj
    print("Loaded full module:", type(obj).__name__)
    n_out = model.fc[-1].out_features
else:
    sd = obj
    n_out = sd["fc.3.weight"].shape[0]
    model = EnhancedTemporalModel(n_out)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("Loaded state_dict; missing:", len(missing), "unexpected:", len(unexpected))
print("num_classes:", n_out, "| labels:", labels)
model = model.to(device).eval()

# Inference on synthetic IQ (2, 1048576) like droneActiveClass.py does
x = torch.randn(1, 2, 1048576, device=device)
with torch.no_grad():
    out = model(x)
    probs = F.softmax(out, dim=1).cpu().numpy()[0]
best = int(np.argmax(probs))
print("output shape:", tuple(out.shape))
print("predicted:", labels[best] if best < len(labels) else best, "| confidence: %.4f" % probs[best])
print("all probs:", {labels[i]: round(float(p), 4) for i, p in enumerate(probs) if i < len(labels)})

# Timing
import time
torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad():
    for _ in range(3):
        model(x)
torch.cuda.synchronize()
print("inference latency: %.1f ms/call" % ((time.time() - t0) / 3 * 1000))
print("OK: model loads and runs inference on", device)
