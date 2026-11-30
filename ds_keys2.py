import torch
ds = torch.load("/work/data/kaggle_drone_rf/dataset.pt", map_location="cpu", weights_only=False)
print("top-level keys:", list(ds.keys()))
for k,v in ds.items():
    t = type(v).__name__
    try: print(f"  {k}: {t} shape={tuple(v.shape)}")
    except: print(f"  {k}: {t}")
# sample a few values per tensor to see if any looks like center_freq
import numpy as np
for k in ["snr","duty_cycle","y"]:
    if k in ds:
        v = ds[k]
        print(f"  {k} sample[:8]:", v[:8].tolist(), "min", float(v.min()), "max", float(v.max()))
