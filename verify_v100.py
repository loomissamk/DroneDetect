import torch, time, sys
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM total GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9,1))
sys.path.insert(0, "/home/bat/DroneDetect")
from DroneDetectClassifier import EnhancedTemporalModel
from class_ontology import ONTOLOGY_ID, ONTOLOGY_VERSION, bind_checkpoint, labels
# GPU0/GPU1 are held by the production inference server. Use CUDA only if the
# operator explicitly asks for it; otherwise this verification runs on CPU.
use_cuda = torch.cuda.is_available() and sys.argv[1:2] == ["--cuda"]
device = torch.device("cuda:0" if use_cuda else "cpu")
obj = torch.load("/home/bat/DroneDetect/best_model.pt", map_location=device, weights_only=False)
if isinstance(obj, EnhancedTemporalModel):
    model = obj.to(device)
    print("checkpoint: full model object")
    sd = obj.state_dict()
else:
    sd = obj.get("state_dict", obj) if isinstance(obj, dict) else obj
    binding = bind_checkpoint(sd, checkpoint_path="/home/bat/DroneDetect/best_model.pt")
    model = EnhancedTemporalModel(num_classes=binding["num_classes"]).to(device)
    model.load_state_dict(sd)
    print("checkpoint: state_dict")
model.eval()
x = torch.randn(1, 2, 1048576, device=device)
with torch.no_grad():
    t0 = time.time()
    out = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
print("output shape:", tuple(out.shape))
probs = torch.softmax(out, dim=-1)
# Labels come from the canonical ontology. This file previously hardcoded
# ['DJI','FutabaT14','FutabaT7','Graupner','Taranis','Turnigy','Noise'], which put
# "Taranis" at index 4 -- the noise class -- so this script itself reported noise as
# a Taranis transmitter.
labels = labels()
print(f"ontology: {ONTOLOGY_ID} v{ONTOLOGY_VERSION} labels={labels}")
top = torch.topk(probs[0], 3)
for i in range(3):
    print(f"  {labels[top.indices[i]]}: {top.values[i].item():.4f}")
print(f"inference: {dt*1000:.1f} ms/call on {device}")
print("OK: model loads + runs on", device)
