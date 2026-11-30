import torch, sys
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda_devs", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print("  dev", i, torch.cuda.get_device_name(i),
              f"{torch.cuda.get_device_properties(i).total_memory/1e9:.1f}GB")
print("python", sys.version.split()[0])
import numpy
print("numpy", numpy.__version__)
