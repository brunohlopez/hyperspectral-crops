"""Load every library the pipeline uses, and touch the GPU, so that Windows Smart App Control checks
their files now rather than halfway through a long run. Exit 0 when all load, 3 when Windows blocked a file."""
import importlib
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
# torch first: on Windows, loading GDAL and friends before it makes torch's c10.dll fail to start (WinError 1114),
# which is also why the pipeline scripts import torch first
MODULES = ["torch", "numpy", "pandas", "pyarrow.parquet", "matplotlib.pyplot", "rasterio", "pyproj", "pyogrio",
           "shapely", "geopandas", "scipy.ndimage", "sklearn.metrics", "PIL.Image", "yaml"]
bad = []
for name in MODULES:
    try:
        importlib.import_module(name)
    except Exception as e:  # a blocked DLL shows up as an ImportError
        bad.append(f"{name}: {e}")
if not bad:
    try:
        import torch
        if torch.cuda.is_available():
            x = torch.randn(64, 2, 315, device="cuda")
            y = torch.nn.Conv1d(2, 8, 7).cuda()(x)        # loads cuDNN
            (y.flatten(1) @ y.flatten(1).T).sum().item()   # loads cuBLAS
            print("GPU ok:", torch.cuda.get_device_name(0))
        else:
            print("note: torch sees no GPU")
    except Exception as e:
        bad.append(f"torch on the GPU: {e}")
if bad:
    print("could not load:", *bad, sep="\n  ")
    sys.exit(3 if any("Application Control" in b or "blocked" in b for b in bad) else 1)
print("python ok: every library loads")
