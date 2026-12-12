"""Check that PyTorch can use the NVIDIA GPU."""
import sys
try:
    import torch
except Exception as e:  # e.g. a DLL blocked by Windows Smart App Control
    sys.exit(f"FAIL importing torch: {type(e).__name__}: {e}")
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("FAIL: torch can't see a CUDA GPU (CPU-only build, old driver, or blocked DLL)")
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
x = torch.randn(4096, 4096, device="cuda")
y = (x @ x).sum().item()  # real work on the GPU
print(f"GPU OK: {name}, compute capability {cap[0]}.{cap[1]}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
