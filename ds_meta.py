import torch
ds = torch.load("/work/data/kaggle_drone_rf/dataset.pt", map_location="cpu", weights_only=False)
print("keys:", list(ds.keys()))
for k,v in ds.items():
    try: print(f"  {k}: type={type(v).__name__} shape={tuple(v.shape)} dtype={getattr(v,chr(100)+chr(116)+chr(121)+chr(112)+chr(101),None)}")
    except Exception as e: print("  ",k,"err",e)
x = ds["x_iq"][0]
print("x[0] shape", tuple(x.shape), "dtype", x.dtype, "range", float(x.min()), float(x.max()), "std", float(x.std()))
