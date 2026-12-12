"""Import every library the pipeline needs and report which ones load (Windows can block DLLs)."""
import importlib
mods = ["numpy", "pandas", "pyarrow", "pyarrow.parquet", "shapely", "pyproj", "pyogrio", "geopandas",
        "rasterio", "rasterio.features", "matplotlib.pyplot", "sklearn.ensemble", "earthaccess", "yaml"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK    {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        bad.append(m)
        print(f"FAIL  {m}: {type(e).__name__}: {str(e)[:160]}")
print("ALL OK" if not bad else f"BLOCKED/FAILED: {', '.join(bad)}")
raise SystemExit(1 if bad else 0)
