"""Read AVIRIS-NG L2 reflectance cubes (ENVI .hdr + binary image).

The orthocorrected AVIRIS-NG files sit on a *rotated* UTM grid that follows
the flight heading (``rotation=`` in the header's ``map info``). GDAL and
rasterio read that rotation into the affine transform, so everything here
works in the cube's own pixel grid: field polygons are reprojected and
rasterized onto it, and the cube itself is never warped or resampled
spatially. That keeps the spectra untouched and memory use small.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import Polygon

LINE_ID_RE = re.compile(r"(ang\d{8}t\d{6})")


def parse_envi_header(hdr_path: str | Path) -> dict:
    """Parse an ENVI header into a dict; {...} lists become lists of strings."""
    text = Path(hdr_path).read_text(errors="ignore")
    out: dict[str, object] = {}
    for m in re.finditer(r"^\s*([^=\n]+?)\s*=\s*(\{.*?\}|[^\n]*)", text, flags=re.M | re.S):
        key = m.group(1).strip().lower()
        val = m.group(2).strip()
        if val.startswith("{"):
            out[key] = [v.strip() for v in val[1:-1].replace("\n", " ").split(",") if v.strip()]
        else:
            out[key] = val
    return out


@dataclass
class Cube:
    line_id: str
    img_path: Path
    hdr_path: Path
    wavelengths: np.ndarray      # nm, one per band
    good_bands: np.ndarray       # bool per band (header bbl, if present)
    nodata: float | None

    @property
    def flight_date(self) -> str:
        d = self.line_id[3:11]
        return f"{d[:4]}-{d[4:6]}-{d[6:]}"

    @property
    def year(self) -> int:
        return int(self.line_id[3:7])

    def open(self):
        return rasterio.open(self.img_path)


def find_image_for_header(hdr: Path) -> Path:
    stem = hdr.with_suffix("")
    for cand in (stem.with_suffix(".bin"), stem.with_suffix(".img"), stem):
        if cand.exists() and cand != hdr:
            return cand
    raise FileNotFoundError(f"No image file next to {hdr}")


def load_cube(hdr_path: str | Path) -> Cube:
    hdr_path = Path(hdr_path)
    h = parse_envi_header(hdr_path)
    m = LINE_ID_RE.search(hdr_path.name)
    if not m:
        raise ValueError(f"Can't find an AVIRIS-NG line id (angYYYYMMDDtHHMMSS) in {hdr_path.name}")
    wl = np.array([float(w) for w in h["wavelength"]], dtype=float)
    units = str(h.get("wavelength units", "")).lower()
    if "micro" in units or wl.max() < 100:  # some products store micrometers
        wl = wl * 1000.0
    bbl = h.get("bbl")
    good = np.array([float(b) > 0 for b in bbl], dtype=bool) if isinstance(bbl, list) else np.ones(wl.size, bool)
    nodata = h.get("data ignore value")
    return Cube(
        line_id=m.group(1),
        img_path=find_image_for_header(hdr_path),
        hdr_path=hdr_path,
        wavelengths=wl,
        good_bands=good,
        nodata=float(nodata) if nodata not in (None, "") else None,
    )


def footprint(ds) -> Polygon:
    """Outline of the (rotated) raster in its own CRS."""
    t, w, hgt = ds.transform, ds.width, ds.height
    return Polygon([t * (0, 0), t * (w, 0), t * (w, hgt), t * (0, hgt)])


def resample_matrix(src_wl: np.ndarray, dst_wl: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """Linear-interpolation weights W so that ``spectra @ W.T`` puts spectra
    sampled at ``src_wl`` onto ``dst_wl``. Only ``usable`` source bands are
    used; grid points outside their range get a row of NaN."""
    idx = np.flatnonzero(usable)
    x = src_wl[idx]
    order = np.argsort(x)
    idx, x = idx[order], x[order]
    W = np.zeros((dst_wl.size, src_wl.size), dtype=np.float32)
    pos = np.searchsorted(x, dst_wl)
    for i, (w, p) in enumerate(zip(dst_wl, pos)):
        if p == 0 or p == x.size:
            if p < x.size and np.isclose(x[p], w):
                W[i, idx[p]] = 1.0
            elif p == x.size and np.isclose(x[-1], w):
                W[i, idx[-1]] = 1.0
            else:
                W[i, :] = np.nan
            continue
        lo, hi = x[p - 1], x[p]
        f = (w - lo) / (hi - lo)
        W[i, idx[p - 1]] = 1.0 - f
        W[i, idx[p]] = f
    return W
