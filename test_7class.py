import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np

print(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Define the class in __main__ so pickle can find it
class EnhancedTemporalModel(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, stride=1, padding=2), nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(128, 256, kernel_size=9, stride=2, padding=4), nn.ReLU(),
            nn.AdaptiveMaxPool1d(64)
        )
        self.rnn = nn.GRU(input_size=256, hidden_size=256, num_layers=3, batch_first=True, dropout=0.3)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256, nhead=4, dim_feedforward=1024, dropout=0.3, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.fc = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, num_classes)
        )
    def forward(self, iq_signal):
        x = self.cnn(iq_signal).permute(0, 2, 1)
        x, _ = self.rnn(x)
        x = self.transformer(x)
        x = torch.mean(x, dim=1)
        return self.fc(x)

# Load — pickle stores the full model object
obj = torch.load("best_model.pt", map_location="cpu", weights_only=False)
print(f"\nLoaded type: {type(obj).__name__}")

if isinstance(obj, EnhancedTemporalModel):
    model = obj
    print("Loaded as model instance directly")
elif isinstance(obj, dict):
    model = EnhancedTemporalModel(num_classes=7)
    model.load_state_dict(obj, strict=True)
    print("Loaded as state dict, strict=True OK")
else:
    print(f"Unexpected type: {type(obj)}")
    # Maybe it's a dict with 'model' key
    if 'model' in obj:
        model = obj['model']
    else:
        raise TypeError(f"Cannot handle {type(obj)}")

# Check fc.3 (last linear) shape
fc_last = model.fc[-1]
print(f"fc last layer: in={fc_last.in_features} out={fc_last.out_features}")
assert fc_last.out_features == 7, f"Expected 7 classes, got {fc_last.out_features}"
print("7-class assertion: PASSED")

# Forward pass on CPU
model.eval()
x = torch.randn(1, 2, 1024)
with torch.no_grad():
    out = model(x)
print(f"\nCPU forward: input {x.shape} -> output {out.shape}")
assert out.shape == (1, 7), f"Expected [1,7], got {out.shape}"
probs = F.softmax(out, dim=1)
print(f"Probabilities: {[f'{p:.4f}' for p in probs[0].tolist()]}")
print(f"Sum: {probs[0].sum().item():.6f}")

from class_ontology import labels as _ontology_labels  # canonical ontology: do not maintain a local label array

LABELS = _ontology_labels()
best = int(out.argmax())
print(f"Best class: {LABELS[best]} (idx {best})")

# Forward pass on CUDA
if torch.cuda.is_available():
    model.cuda()
    x_cuda = torch.randn(1, 2, 1024, device="cuda")
    with torch.no_grad():
        out_cuda = model(x_cuda)
    print(f"\nCUDA forward: input {x_cuda.shape} -> output {out_cuda.shape}")
    assert out_cuda.shape == (1, 7)
    probs_cuda = F.softmax(out_cuda, dim=1)
    print(f"CUDA probabilities: {[f'{p:.4f}' for p in probs_cuda[0].cpu().tolist()]}")
    best_cuda = int(out_cuda.argmax())
    print(f"CUDA best class: {LABELS[best_cuda]} (idx {best_cuda})")

print("\nALL CHECKS PASSED")
