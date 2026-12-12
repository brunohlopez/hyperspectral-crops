"""True-color view of a flight line with the i15 fields drawn on top, plus a zoomed inset.

python scripts/05_scene_preview.py                          # every extracted line
python scripts/05_scene_preview.py --line ang20181005t222416
python scripts/05_scene_preview.py --line ang20181005t222416 --inset-size 400

Top: the whole flight line in RGB (bands nearest 640 / 550 / 470 nm), turned
sideways so the long strip fits the page, with crop fields outlined in color.
Bottom: a full-resolution zoom on the patch with the most crop types. Fields
are outlined and the pixels actually sampled into the training table are dots.
If the outlines sit on the field edges in the image, the georeferencing lines up.

The image is drawn in the cube's own pixel grid (rotated to the flight
heading), so north is not up.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely import affinity

from aviris_io import footprint, load_cube
from config import load_config
from i15 import CA_ALBERS, labeled_fields

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]  # slots 1-7
OTHER = "#bdbdbd"
TEXT, TEXT_2 = "#191919", "#666666"
MAX_OVERVIEW_PX = 2400  # long side of the overview image


def rgb_bands(wl: np.ndarray) -> list[int]:
    return [int(np.argmin(np.abs(wl - t))) + 1 for t in (640, 550, 470)]  # 1-based for rasterio


def stretch_limits(rgb: np.ndarray, valid: np.ndarray, lo=2, hi=98) -> list[tuple[float, float]]:
    return [tuple(np.percentile(rgb[i][valid], [lo, hi])) if valid.any() else (0.0, 1.0) for i in range(3)]


def stretch(rgb: np.ndarray, valid: np.ndarray, limits=None, gamma=0.8) -> np.ndarray:
    """Percentile stretch. Pass the overview's limits so the zoom has the same colors."""
    limits = limits or stretch_limits(rgb, valid)
    out = np.zeros_like(rgb, dtype=float)
    for i, (a, b) in enumerate(limits):
        out[i] = np.clip((rgb[i] - a) / max(b - a, 1e-6), 0, 1) ** gamma
    img = np.moveaxis(out, 0, -1)
    img[~valid] = 1.0  # outside the swath: white
    return img


def to_pixel_polys(geoms, inv, scale=1.0, row0=0, col0=0):
    """Map polygons (cube CRS) to (col, row) pixel coordinates."""
    polys = []
    for g in geoms:
        gp = affinity.affine_transform(g, [inv.a, inv.b, inv.d, inv.e, inv.xoff, inv.yoff])
        parts = gp.geoms if gp.geom_type == "MultiPolygon" else [gp]
        for p in parts:
            xy = np.asarray(p.exterior.coords)
            polys.append(np.column_stack([(xy[:, 0] - col0) / scale, (xy[:, 1] - row0) / scale]))
    return polys


def class_colors(classes_by_count: list[str]) -> dict[str, str]:
    cmap = {c: SERIES[i] for i, c in enumerate(classes_by_count[: len(SERIES)])}
    return {c: cmap.get(c, OTHER) for c in classes_by_count}


def best_inset(fields_px: pd.DataFrame, size: int, H: int, W: int) -> tuple[int, int]:
    """Top-left (row, col) of the size x size window holding the most crop types, then fields."""
    best, best_score = (0, 0), (-1, -1)
    step = max(size // 4, 1)
    for r0 in range(0, max(H - size, 0) + 1, step):
        for c0 in range(0, max(W - size, 0) + 1, max(step, 1)):
            inside = fields_px[(fields_px.r >= r0) & (fields_px.r < r0 + size) &
                               (fields_px.c >= c0) & (fields_px.c < c0 + size)]
            score = (inside.model_class.nunique(), len(inside))
            if score > best_score:
                best, best_score = (r0, c0), score
    return best


def pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def preview(cfg: dict, hdr: Path, inset_size: int, out_dir: Path) -> Path | None:
    cube = load_cube(hdr)
    pix_path = Path(cfg["paths"]["interim_dir"]) / "pixels" / f"{cube.line_id}.parquet"
    sampled = pd.read_parquet(pix_path, columns=["row", "col", "model_class", "field_uid"]) \
        if pix_path.exists() else None
    fields = labeled_fields(cfg, cube.year)

    with cube.open() as ds:
        H, W = ds.height, ds.width
        bands = rgb_bands(cube.wavelengths)
        f = max(1, int(np.ceil(max(H, W) / MAX_OVERVIEW_PX)))
        oh, ow = H // f, W // f
        ov = ds.read(bands, out_shape=(3, oh, ow), resampling=Resampling.nearest).astype(float)
        nod = cube.nodata if cube.nodata is not None else -9999
        ov_valid = (ov > nod + 1).all(0) & np.isfinite(ov).all(0)

        fp = gpd.GeoSeries([footprint(ds)], crs=ds.crs).to_crs(CA_ALBERS).iloc[0]
        flds = fields.iloc[fields.sindex.query(fp, predicate="intersects")].to_crs(ds.crs)
        fp_native = footprint(ds)
        flds = flds.assign(geometry=flds.geometry.intersection(fp_native))
        flds = flds[~flds.geometry.is_empty & flds.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        if flds.empty:
            print(f"{cube.line_id}: no labeled fields in this line")
            return None
        inv = ~ds.transform
        cents = flds.geometry.centroid
        c, r = inv * (cents.x.to_numpy(), cents.y.to_numpy())
        flds_px = pd.DataFrame({"r": r, "c": c, "model_class": flds.model_class.to_numpy()})
        flds_px = flds_px[(flds_px.r >= 0) & (flds_px.r < H) & (flds_px.c >= 0) & (flds_px.c < W)]

        order = (sampled.model_class if sampled is not None else flds.model_class).value_counts().index.tolist()
        colors = class_colors(order + [c for c in flds.model_class.unique() if c not in order])

        size = min(inset_size, H, W)
        r0, c0 = best_inset(flds_px, size, H, W)
        win = ds.read(bands, window=Window(c0, r0, size, size)).astype(float)
        win_valid = (win > nod + 1).all(0) & np.isfinite(win).all(0)

    # --- figure: overview strip on top (turned sideways), zoom + legend below ----------------
    tall = H >= W
    limits = stretch_limits(ov, ov_valid)
    ov_img = stretch(ov, ov_valid, limits)
    if tall:
        ov_img = np.transpose(ov_img, (1, 0, 2))  # rows run left -> right
    aspect = ov_img.shape[1] / ov_img.shape[0]
    fig_w = 13
    top_h = min(4.5, max(1.6, fig_w / aspect))
    fig = plt.figure(figsize=(fig_w, top_h + 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[top_h, 6.0], width_ratios=[1.0, 0.42], hspace=0.12, wspace=0.04)
    ax_ov = fig.add_subplot(gs[0, :])
    ax_in = fig.add_subplot(gs[1, 0])
    ax_lg = fig.add_subplot(gs[1, 1])

    def flip(polys):  # (col,row) -> display (x,y); swap when the strip is turned sideways
        return [p[:, ::-1] if tall else p for p in polys]

    ax_ov.imshow(ov_img, interpolation="nearest")
    for cls in colors:
        sub = flds[flds.model_class == cls]
        if sub.empty:
            continue
        polys = flip(to_pixel_polys(sub.geometry, inv, scale=f))
        ax_ov.add_collection(PolyCollection(polys, facecolors=colors[cls], edgecolors="none", alpha=0.28))
        ax_ov.add_collection(PolyCollection(polys, facecolors="none", edgecolors=colors[cls], linewidths=0.9))
    rx, ry, rw, rh = ((r0 / f, c0 / f, size / f, size / f) if tall else (c0 / f, r0 / f, size / f, size / f))
    ax_ov.add_patch(Rectangle((rx, ry), rw, rh, fill=False, ec=TEXT, lw=1.6))
    ax_ov.set_axis_off()
    ax_ov.set_title(f"{cube.line_id} · {cube.flight_date} · true color (640/550/470 nm) with i15 {cube.year} crop fields",
                    loc="left", fontsize=11, fontweight="bold", color=TEXT)

    # zoom panel: full resolution, outlines + sampled pixels
    ax_in.imshow(stretch(win, win_valid, limits), interpolation="nearest", extent=(-0.5, size - 0.5, size - 0.5, -0.5))
    for cls in colors:
        sub = flds[flds.model_class == cls]
        if sub.empty:
            continue
        polys = to_pixel_polys(sub.geometry, inv, row0=r0, col0=c0)
        polys = [p - 0.5 for p in polys]  # pixel-corner -> pixel-center coordinates
        ax_in.add_collection(PolyCollection(polys, facecolors="none", edgecolors=colors[cls], linewidths=1.6))
    if sampled is not None:
        s = sampled[(sampled.row >= r0) & (sampled.row < r0 + size) & (sampled.col >= c0) & (sampled.col < c0 + size)]
        s = s.sample(frac=1.0, random_state=0)
        s = s[s.groupby("field_uid").cumcount() < 150]  # thin the dots so the image stays visible
        for cls, g in s.groupby("model_class"):
            ax_in.scatter(g.col - c0, g.row - r0, s=4, c=colors.get(cls, OTHER), edgecolors="none", alpha=0.9)
    ax_in.set_xlim(-0.5, size - 0.5)
    ax_in.set_ylim(size - 0.5, -0.5)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor(TEXT)
        sp.set_linewidth(1.6)
    px_m = abs(cube_px_size(hdr))
    ax_in.set_title(f"Zoom: {size} x {size} px (~{size * px_m / 1000:.1f} km), full resolution. "
                    "Outlines = i15 fields, dots = sampled pixels (up to 150 shown per field)",
                    loc="left", fontsize=9.5, color=TEXT_2)

    # legend: every class in this line, colored ones first
    ax_lg.set_axis_off()
    counts = (sampled.model_class.value_counts() if sampled is not None else flds.model_class.value_counts())
    handles = [Line2D([0], [0], marker="s", ls="", ms=9, mfc=colors[c], mec=colors[c],
                      label=f"{pretty(c)}  ({counts.get(c, 0):,} px)" if sampled is not None
                      else f"{pretty(c)}  ({counts.get(c, 0):,} fields)")
               for c in colors if c in counts.index]
    n_named = sum(colors[c] != OTHER for c in counts.index)
    if len(handles) > n_named:
        handles = handles[:n_named] + [Line2D([0], [0], marker="s", ls="", ms=9, mfc=OTHER, mec=OTHER,
                                              label=f"Other crops ({len(handles) - n_named})")]
    ax_lg.legend(handles=handles, loc="upper left", frameon=False, fontsize=9.5, title="Crop (model_class)",
                 title_fontsize=10, alignment="left")
    ax_lg.text(0, 0.02, "Image is in the flight-line pixel grid,\nso north is not up.",
               transform=ax_lg.transAxes, fontsize=8.5, color=TEXT_2, va="bottom")

    out = out_dir / f"scene_{cube.line_id}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def cube_px_size(hdr: Path) -> float:
    import rasterio
    from aviris_io import find_image_for_header
    with rasterio.open(find_image_for_header(hdr)) as ds:
        return float(np.hypot(ds.transform.a, ds.transform.d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", help="angYYYYMMDDtHHMMSS (default: every downloaded line)")
    ap.add_argument("--inset-size", type=int, default=300, help="zoom window in pixels")
    args = ap.parse_args()
    cfg = load_config()
    hdrs = sorted(h for h in Path(cfg["paths"]["flights_dir"]).rglob("*_img.hdr")
                  if "_corr_" in h.name or "_rfl_" in h.name)
    if args.line:
        hdrs = [h for h in hdrs if args.line in h.name]
    if not hdrs:
        sys.exit("No reflectance cubes found; run scripts/01_download.py first")
    out_dir = Path(cfg["paths"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for h in hdrs:
        out = preview(cfg, h, args.inset_size, out_dir)
        if out:
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
