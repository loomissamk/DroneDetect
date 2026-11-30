import torch, time, sys
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM total GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9,1))
sys.path.insert(0, "/home/bat/DroneDetect")
from DroneDetectClassifier import EnhancedTemporalModel
device = torch.device("cuda:0")
obj = torch.load("/home/bat/DroneDetect/best_model.pt", map_location=device, weights_only=False)
if isinstance(obj, EnhancedTemporalModel):
    model = obj.to(device)
    print("checkpoint: full model object")
else:
    model = EnhancedTemporalModel(num_classes=7).to(device)
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    model.load_state_dict(sd)
    print("checkpoint: state_dict")
model.eval()
x = torch.randn(1, 2, 1048576, device=device)
with torch.no_grad():
    t0 = time.time()
    out = model(x)
    torch.cuda.synchronize()
    dt = time.time() - t0
print("output shape:", tuple(out.shape))
probs = torch.softmax(out, dim=-1)
from class_ontology import labels as _ontology_labels  # canonical ontology: do not maintain a local label array
labels = _ontology_labels()
top = torch.topk(probs[0], 3)
for i in range(3):
    print(f"  {labels[top.indices[i]]}: {top.values[i].item():.4f}")
print(f"inference: {dt*1000:.1f} ms/call on {device}")
print("OK: model loads + runs on V100")
