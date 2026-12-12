"""Do the i15 field outlines line up with each flight line's image? (georegistration check)

python scripts/02b_check_alignment.py                          # every downloaded line
python scripts/02b_check_alignment.py --line ang20181010t191456

Fields are uniform units, so when the outlines sit on the right fields, knowing which field a pixel
is in explains much of the image's NDVI pattern. The score is eta squared: the share of NDVI variance
between fields (pixels 6 m inside each outline, fields with >= 30 pixels). It is computed with the
outlines where the files put them and again with the outlines shifted -60..+60 m in x and y:
  eta0       score at the stated position
  eta_best   best score over the shifts, and where it is (best_dx, best_dy, metres)
  eta_far    score with the outlines moved 300 m away (outlines unrelated to the image)
  contrast   eta0 - eta_far: how much better the stated position does than an unrelated one
A line is flagged when its contrast is under half the median contrast of all lines (the outlines barely
match the image anywhere: a distorted or misplaced image), or when a shift of 15 m or more beats the
stated position clearly (eta_best - eta0 > 0.05: a constant offset).
Flagged lines are only reported. To leave one out of training and results, add it to exclude_lines in
config.yaml. Fields made of one crop everywhere give low contrast too, so look before excluding.
Outputs: data/interim/alignment_qa.csv, figures/qa/alignment_contrast.png, figures/qa/alignment_shifts.png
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
from rasterio.features import rasterize
from rasterio.transform import Affine

from aviris_io import footprint, load_cube
from config import excluded_lines, load_config
from i15 import CA_ALBERS, labeled_fields

SHIFTS = [-60, -30, -15, 0, 15, 30, 60]               # metres, along map x and y
FAR = [(300, 0), (-300, 0), (0, 300), (0, -300)]      # outlines moved well off their fields
BLUE, WRONG, GREY, TEXT, TEXT_2 = "#257de0", "#d62728", "#bdbdbd", "#191919", "#666666"


def eta2(ids: np.ndarray, v: np.ndarray, min_px: int = 30) -> float:
    """Share of the NDVI variance that lies between fields (0 = outlines explain nothing, 1 = everything)."""
    m = ids > 0
    k, x = ids[m], v[m]
    n = np.bincount(k)
    keep = n[k] >= min_px
    k, x = k[keep], x[keep].astype(np.float64)
    if x.size < 2000:
        return np.nan
    n = np.bincount(k).astype(float)
    s = np.bincount(k, weights=x)
    ok = n > 0
    mu = x.mean()
    total = float(((x - mu) ** 2).sum())
    between = float((s[ok] ** 2 / n[ok]).sum() - x.size * mu ** 2)
    return between / total if total > 0 else np.nan


def check_line(cfg: dict, hdr: Path) -> dict | None:
    cube = load_cube(hdr)
    fields = labeled_fields(cfg, cube.year)
    with cube.open() as ds:
        H, W, T = ds.height, ds.width, ds.transform
        b = [int(np.argmin(np.abs(cube.wavelengths - t))) + 1 for t in (670, 800)]
        red, nir = ds.read(b).astype(np.float32)
        fp_al = gpd.GeoSeries([footprint(ds)], crs=ds.crs).to_crs(CA_ALBERS).iloc[0]
        flds = fields.iloc[fields.sindex.query(fp_al, predicate="intersects")].to_crs(ds.crs)
    nod = cube.nodata if cube.nodata is not None else -9999
    valid = np.isfinite(red) & np.isfinite(nir) & (red > nod + 1) & (nir > nod + 1) & ((red + nir) > 1e-4)
    ndvi = np.zeros((H, W), np.float32)
    ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
    del red, nir
    geoms = [g for g in flds.geometry.buffer(-6) if g is not None and not g.is_empty]
    if len(geoms) < 10:
        print(f"{cube.line_id}: only {len(geoms)} fields in the footprint, skipped", flush=True)
        return None

    def score(dx: float, dy: float) -> float:
        # Shifting the grid by -d moves the outlines by +d relative to the image
        ids = rasterize(((g, i + 1) for i, g in enumerate(geoms)), out_shape=(H, W),
                        transform=Affine.translation(-dx, -dy) * T, fill=0, dtype="int32")
        ids[~valid] = 0
        return eta2(ids, ndvi)

    ys = SHIFTS[::-1]                                   # rows from +60 (top) to -60 (bottom)
    grid = np.array([[score(dx, dy) for dx in SHIFTS] for dy in ys])
    far = float(np.nanmean([score(dx, dy) for dx, dy in FAR]))
    r0, c0 = ys.index(0), SHIFTS.index(0)
    eta0 = float(grid[r0, c0])
    bi = np.unravel_index(np.nanargmax(grid), grid.shape)
    rec = {"line_id": cube.line_id, "date": cube.flight_date, "n_fields": len(geoms), "eta0": round(eta0, 4),
           "eta_best": round(float(grid[bi]), 4), "best_dx": SHIFTS[bi[1]], "best_dy": ys[bi[0]],
           "eta_far": round(far, 4), "contrast": round(eta0 - far, 4), "grid": grid}
    print(f"{cube.line_id}: eta0 {eta0:.3f}, far {far:.3f}, contrast {eta0 - far:.3f}, best "
          f"{rec['eta_best']:.3f} at dx {rec['best_dx']:+d} m, dy {rec['best_dy']:+d} m", flush=True)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", help="one line id (default: every downloaded line)")
    args = ap.parse_args()
    cfg = load_config()
    hdrs = sorted(h for h in Path(cfg["paths"]["flights_dir"]).rglob("*_img.hdr")
                  if "_corr_" in h.name or "_rfl_" in h.name)
    if args.line:
        hdrs = [h for h in hdrs if args.line in h.name]
    recs = [r for r in (check_line(cfg, h) for h in hdrs) if r]
    if not recs:
        sys.exit("No lines checked")
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "grid"} for r in recs])
    med = float(df.contrast.median())
    low = df.contrast < 0.5 * med
    shifted = ((df.best_dx.abs() >= 15) | (df.best_dy.abs() >= 15)) & (df.eta_best - df.eta0 > 0.05)
    df["flag"] = low | shifted
    df["reason"] = np.where(low, "outlines barely match the image (contrast under half the median)",
                            np.where(shifted, "a shifted position matches better (constant offset?)", ""))
    ex = excluded_lines(cfg)
    df["in_exclude_lines"] = df.line_id.isin(ex)
    out_csv = Path(cfg["paths"]["interim_dir"]) / "alignment_qa.csv"
    df.to_csv(out_csv, index=False)
    with pd.option_context("display.width", 200):
        print(df.drop(columns=["reason"]).to_string(index=False))
    print(f"median contrast {med:.3f}; flagged: {', '.join(df.line_id[df.flag]) or 'none'}")
    print(f"wrote {out_csv}")

    fig_dir = Path(cfg["paths"]["figures_dir"]) / "qa"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "savefig.dpi": 170, "savefig.bbox": "tight",
                         "savefig.facecolor": "white"})
    d = df.sort_values(["date", "line_id"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(d) + 1.4))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.contrast, color=[WRONG if f else BLUE for f in d.flag], height=0.7)
    ax.axvline(0.5 * med, color=TEXT_2, lw=1, ls="--")
    ax.text(0.5 * med, len(d) - 0.3, " flag below", color=TEXT_2, fontsize=8, va="bottom")
    ax.set_yticks(y, [f"{l}  ({dt})" + ("  [excluded]" if e else "") for l, dt, e in
                      zip(d.line_id, d.date, d.in_exclude_lines)], fontsize=8.5)
    ax.set_xlabel("Alignment contrast: NDVI variance explained by the outlines, as placed minus 300 m away")
    ax.set_title("Do the i15 field outlines line up with each flight line's image? (red = flagged)")
    fig.savefig(fig_dir / "alignment_contrast.png")
    plt.close(fig)

    n = len(recs)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.5 * cols, 2.5 * rows + 0.6), squeeze=False)
    flagged = set(df.line_id[df.flag])
    for ax, r in zip(axes.ravel(), sorted(recs, key=lambda r: (r["date"], r["line_id"]))):
        g = r["grid"]
        ax.imshow(g, cmap="viridis", vmin=r["eta_far"], vmax=np.nanmax(g))
        i0 = SHIFTS.index(0)
        ax.add_patch(plt.Rectangle((i0 - 0.5, i0 - 0.5), 1, 1, fill=False, ec="white", lw=1.5))
        ax.set_xticks([0, i0, len(SHIFTS) - 1], [f"{SHIFTS[0]}", "0", f"+{SHIFTS[-1]}"], fontsize=7)
        ax.set_yticks([0, i0, len(SHIFTS) - 1], [f"+{SHIFTS[-1]}", "0", f"{SHIFTS[0]}"], fontsize=7)
        bad = r["line_id"] in flagged
        ax.set_title(f"{r['line_id'][3:11]} {r['line_id'][11:]}\ncontrast {r['contrast']:.2f}" + (" FLAGGED" if bad else ""),
                     fontsize=8, color=WRONG if bad else TEXT)
    for ax in axes.ravel()[n:]:
        ax.set_axis_off()
    fig.suptitle("Score of the outlines shifted by dx (across) and dy (up) in metres; white box = as placed. "
                 "A well-aligned line peaks in the box.", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "alignment_shifts.png")
    plt.close(fig)
    print(f"figures in {fig_dir}")


if __name__ == "__main__":
    main()
