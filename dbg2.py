import torch, importlib.util, time
from torch.utils.data import DataLoader, Subset
spec = importlib.util.spec_from_file_location("tv4", "/work/train_v4.py"); tv4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(tv4)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
ds = tv4.DroneDS(None, None, None)  # placeholder
# Build a tiny real DS using random tensors of the right shape
class MiniDS(tv4.DroneDS):
    def __init__(self):
        import numpy as np
        self.x = torch.randn(200, 2, 16384); self.spec = torch.randn(200, 2, 128, 128); self.y = torch.randint(0,7,(200,))
m = MiniDS()
loader = DataLoader(m, batch_size=64, shuffle=True, drop_last=True)
model = tv4.DroneV4(7).to(dev); model.train()
for iq, sp, yb in loader:
    iq = tv4.augment(iq)
    print("aug iq:", tuple(iq.shape), "sp:", tuple(sp.shape))
    try:
        out = model(iq, sp); print("fwd ok", tuple(out.shape))
    except Exception as e:
        print("FWD ERR:", e)
    break
