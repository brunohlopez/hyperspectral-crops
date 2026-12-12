"""Build a fake AVIRIS-NG line + i15 map to test the pipeline without NASA data.

The cube copies the real product's layout: ENVI BIL float32, 425 bands at
~5 nm from 377 to 2500 nm, nodata -9999 outside the swath, and a UTM grid
rotated to the flight heading. The crop map uses the 2016/2018 i15 schema
(CROPTYP1-3, SPECOND, MULTIUSE) and is saved as a zipped shapefile.

python tests/make_synthetic.py <out_dir>
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from shapely.geometry import box
from shapely import affinity

out = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic")
rng = np.random.default_rng(0)

line_id = "ang20181005t222416"
wl = np.linspace(376.9, 2500.0, 425)
H, W, B = 900, 300, wl.size
px = 5.0
x0, y0, rot = 660000.0, 4195000.0, 33.0  # UTM 10N near Ripon, CA
transform = Affine.translation(x0, y0) * Affine.rotation(-rot) * Affine.scale(px, -px)
crs = "EPSG:32610"

# crop "endmembers": soil + vegetation mixtures with different leaf water / pigments
def veg(w, red_edge=715, nir=0.45, water=0.6, green=0.08):
    s = 0.03 + green * np.exp(-((w - 550) / 35) ** 2)
    s += nir / (1 + np.exp(-(w - red_edge) / 12))
    s -= water * 0.25 * np.exp(-((w - 1450) / 60) ** 2) + water * 0.3 * np.exp(-((w - 1940) / 70) ** 2)
    s -= nir * 0.55 * np.clip((w - 1300) / 1200, 0, 1)
    return np.clip(s, 0.01, None)

soil = 0.08 + 0.22 * np.clip((wl - 400) / 1800, 0, 1)
crops = {  # code: (spectrum generator kwargs, cover fraction)
    "D3": (dict(red_edge=712, nir=0.42, water=0.6), 0.75),   # cherries
    "D12": (dict(red_edge=718, nir=0.50, water=0.7), 0.85),  # almonds
    "D13": (dict(red_edge=722, nir=0.55, water=0.8), 0.9),   # walnuts
    "V": (dict(red_edge=708, nir=0.35, water=0.5), 0.55),    # grapes
    "F16": (dict(red_edge=725, nir=0.48, water=0.5, green=0.12), 0.6),  # corn
}
endm = {c: k[1] * veg(wl, **k[0]) + (1 - k[1]) * soil for c, k in crops.items()}

# fields: grid of rectangles in pixel space -> map space
fields, codes = [], []
for i in range(14):
    for j in range(4):
        r0, c0 = 20 + i * 62, 15 + j * 70
        poly_px = box(c0, r0, c0 + 55, r0 + 50)
        poly = affinity.affine_transform(poly_px, [transform.a, transform.b, transform.d, transform.e,
                                                   transform.xoff, transform.yoff])
        fields.append(poly)
        codes.append(list(crops)[(i * 4 + j) % len(crops)])

cube = np.full((B, H, W), -9999.0, dtype=np.float32)
swath = np.zeros((H, W), bool)
swath[:, 8:292] = True
noise = rng.normal(0, 0.006, (B, H, W)).astype(np.float32)
background = (soil[:, None, None] * rng.uniform(0.8, 1.2, (1, H, W))).astype(np.float32)
cube[:, swath] = (background + noise)[:, swath]
from rasterio.features import rasterize
ids = rasterize(((g, k + 1) for k, g in enumerate(fields)), out_shape=(H, W), transform=transform)
for k, code in enumerate(codes):
    m = (ids == k + 1) & swath
    vigor = rng.uniform(0.85, 1.15)
    cube[:, m] = (endm[code][:, None] * vigor * rng.uniform(0.9, 1.1, m.sum())[None, :] + noise[:, m])
cube[:, ~swath] = -9999.0

fdir = out / "data/raw/aviris/2018"
fdir.mkdir(parents=True, exist_ok=True)
img = fdir / f"{line_id}_corr_v2t1_img.bin"
with rasterio.open(img, "w", driver="ENVI", width=W, height=H, count=B, dtype="float32",
                   crs=crs, transform=transform, nodata=-9999, INTERLEAVE="BIL") as dst:
    dst.write(cube)
hdr = img.with_suffix(".hdr")
with open(hdr, "a") as f:
    f.write("wavelength units = Nanometers\n")
    f.write("wavelength = {" + ", ".join(f"{w:.6f}" for w in wl) + "}\n")
    f.write("fwhm = {" + ", ".join("5.5" for _ in wl) + "}\n")
    f.write("data ignore value = -9999\n")

g = gpd.GeoDataFrame({
    "OBJECTID": np.arange(1, len(fields) + 1),
    "County": "San Joaquin",
    "MULTIUSE": ["S"] * len(fields),
    "CROPTYP1": ["****"] * len(fields),
    "CROPTYP2": codes,
    "CROPTYP3": ["****"] * len(fields),
    "SPECOND2": ["Y" if k == 3 else "*" for k in range(len(fields))],  # one young orchard -> excluded
}, geometry=fields, crs=crs).to_crs("EPSG:4326")
idir = out / "data/raw/i15/2018"
idir.mkdir(parents=True, exist_ok=True)
shp_dir = out / "_shp"
shp_dir.mkdir(exist_ok=True)
g.to_file(shp_dir / "i15_Crop_Mapping_2018.shp")
with zipfile.ZipFile(idir / "i15_crop_mapping_2018_shp.zip", "w") as z:
    for p in shp_dir.iterdir():
        z.write(p, f"i15_Crop_Mapping_2018/{p.name}")
print(f"synthetic cube {img} ({img.stat().st_size / 1e6:.0f} MB), {len(fields)} fields")
