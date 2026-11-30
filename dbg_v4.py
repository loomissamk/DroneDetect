import torch, importlib.util
spec = importlib.util.spec_from_file_location("tv4", "/work/train_v4.py"); tv4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(tv4)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = tv4.DroneV4(7).to(dev)
iq = torch.randn(64, 2, 16384, device=dev); sp = torch.randn(64, 2, 128, 128, device=dev)
a = model.iq(iq).flatten(1); b = model.spec(sp).flatten(1)
print("a:", tuple(a.shape), "b:", tuple(b.shape))
try:
    out = model(iq, sp); print("fwd ok:", tuple(out.shape))
except Exception as e:
    print("FWD ERR:", e)
