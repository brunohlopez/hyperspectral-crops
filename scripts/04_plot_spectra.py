"""Plot crop spectra: median with the 25th-75th percentile band for every crop.

python scripts/04_plot_spectra.py                                   # all figures
python scripts/04_plot_spectra.py --compare cherries almonds walnuts  # overlay up to 3 crops

Figures (figures/):
  spectra_by_crop.png      small multiples, one panel per crop, same axes
  compare_<a>_vs_<b>.png   up to three crops overlaid
  spectral_angle.png       how different each pair of crop medians is (degrees)
  spectra_art.png          dark ridgeline poster of every crop
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import line_files, load_config

# Reference palette (light surface); categorical slots in fixed order.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
DARK_SURFACE, DARK_TEXT, DARK_TEXT_2, DARK_SERIES = "#191919", "#efefef", "#9c9c9c", "#338ced"
GAP_SHADE = "#f3f3f3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.titlecolor": TEXT, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
})


def pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def load_balanced(files, px_per_field: int) -> pd.DataFrame:
    """Read line tables one at a time, keeping up to N random pixels per field per line."""
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        d = d.sample(frac=1.0, random_state=0)
        d = d[d.groupby("field_uid").cumcount() < px_per_field]
        parts.append(d)
    if not parts:
        sys.exit("No pixel tables found; run the extraction and dataset steps first")
    return pd.concat(parts, ignore_index=True)


def class_profiles(df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    bands = [c for c in df.columns if c.startswith("wl_")]
    wl = np.array([int(c[3:]) for c in bands], dtype=float)
    prof = {}
    for cls, g in df.groupby("model_class"):
        x = g[bands].to_numpy()
        prof[cls] = {
            "q25": np.nanpercentile(x, 25, axis=0), "q50": np.nanmedian(x, axis=0),
            "q75": np.nanpercentile(x, 75, axis=0), "n": len(g), "fields": g.field_uid.nunique(),
        }
    return wl, prof


def with_gaps(wl: np.ndarray, *ys: np.ndarray):
    """Insert NaN where the grid skips the water-vapor bands so lines break there."""
    step = np.median(np.diff(wl))
    cut = np.flatnonzero(np.diff(wl) > 1.5 * step) + 1
    out_wl = np.insert(wl, cut, np.nan)
    return (out_wl, *[np.insert(y, cut, np.nan) for y in ys])


def gap_ranges(wl: np.ndarray):
    step = np.median(np.diff(wl))
    i = np.flatnonzero(np.diff(wl) > 1.5 * step)
    return [(wl[k], wl[k + 1]) for k in i]


def shade_gaps(ax, wl, color=GAP_SHADE):
    for lo, hi in gap_ranges(wl):
        ax.axvspan(lo, hi, color=color, lw=0, zorder=0)


def plot_small_multiples(wl, prof, order, out: Path) -> None:
    n = len(order)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    ymax = max(np.nanmax(prof[c]["q75"]) for c in order) * 1.05
    header_in = 0.85
    fig_h = 2.3 * nrow + header_in
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, fig_h), sharex=True, sharey=True,
                             squeeze=False)
    for ax, cls in zip(axes.flat, order):
        p = prof[cls]
        w, lo, mid, hi = with_gaps(wl, p["q25"], p["q50"], p["q75"])
        shade_gaps(ax, wl)
        ax.fill_between(w, lo, hi, color=SERIES[0], alpha=0.22, lw=0)
        ax.plot(w, mid, color=SERIES[0], lw=2)
        ax.set_title(f"{pretty(cls)}", loc="left", fontsize=10, fontweight="bold", pad=14)
        ax.text(0, 1.02, f"{p['n']:,} px · {p['fields']:,} fields", transform=ax.transAxes,
                fontsize=8, color=TEXT_2, va="bottom")
        ax.set_ylim(0, ymax)
        ax.set_xlim(wl.min(), wl.max())
    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Wavelength (nm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Reflectance")
    fig.tight_layout(rect=(0, 0, 1, 1 - header_in / fig_h))
    fig.text(0.01, 1 - 0.18 / fig_h, "AVIRIS-NG reflectance by crop: median and 25th-75th percentile",
             ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.01, 1 - 0.50 / fig_h, "Gray bands: water-vapor absorption, removed",
             ha="left", va="top", fontsize=8.5, color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


def plot_compare(wl, prof, classes, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    shade_gaps(ax, wl)
    ends = []
    for color, cls in zip(SERIES, classes):
        p = prof[cls]
        w, lo, mid, hi = with_gaps(wl, p["q25"], p["q50"], p["q75"])
        ax.fill_between(w, lo, hi, color=color, alpha=0.18, lw=0)
        ax.plot(w, mid, color=color, lw=2, label=f"{pretty(cls)} ({p['fields']:,} fields)")
        ends.append((p["q50"][-1], cls, color))
    # direct labels at the right end, nudged apart
    ends.sort()
    ymin_gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05
    last = -np.inf
    for y, cls, color in ends:
        y = max(y, last + ymin_gap)
        ax.annotate(pretty(cls), (wl[-1], y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
        ax.plot([wl[-1]], [y], marker="o", ms=4, color=color, clip_on=False)
        last = y
    ax.set_xlim(wl.min(), wl.max())
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax.set_title(" vs ".join(pretty(c) for c in classes) + ": median and 25th-75th percentile",
                 loc="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def spectral_angle_matrix(prof, order) -> pd.DataFrame:
    M = np.array([prof[c]["q50"] for c in order])
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(M @ M.T, -1, 1)))
    return pd.DataFrame(ang, index=order, columns=order)


def plot_angles(ang: pd.DataFrame, out: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list(
        "blue_seq", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    n = len(ang)
    fig, ax = plt.subplots(figsize=(4.2 + 0.45 * n, 2.6 + 0.45 * n))
    im = ax.imshow(ang.to_numpy(), cmap=blues, vmin=0)
    ax.set_xticks(range(n), [pretty(c) for c in ang.columns], rotation=60, ha="right")
    ax.set_yticks(range(n), [pretty(c) for c in ang.index])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if n <= 16:
        vmax = ang.to_numpy().max()
        for i in range(n):
            for j in range(n):
                v = ang.iat[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.55 * vmax else TEXT)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("Spectral angle (degrees)")
    cb.outline.set_visible(False)
    ax.set_title("Spectral angle between crop medians\n(larger = easier to tell apart)", loc="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_art(wl, prof, out: Path) -> None:
    """Ridgeline poster: every crop's median spectrum stacked, IQR as a glow."""
    order = sorted(prof, key=lambda c: np.nanmax(prof[c]["q50"][(wl > 750) & (wl < 1300)]))
    n = len(order)
    peak = max(np.nanmax(prof[c]["q75"]) for c in order)
    offset = peak * 0.42
    fig, ax = plt.subplots(figsize=(10, 2.2 + 0.55 * n))
    fig.patch.set_facecolor(DARK_SURFACE)
    ax.set_facecolor(DARK_SURFACE)
    for k, cls in enumerate(order):
        p = prof[cls]
        base = k * offset
        w, lo, mid, hi = with_gaps(wl, p["q25"], p["q50"], p["q75"])
        z = n - k
        ax.fill_between(w, base, mid + base, color=DARK_SURFACE, lw=0, zorder=z)  # occlude rows behind
        ax.fill_between(w, lo + base, hi + base, color=DARK_SERIES, alpha=0.30, lw=0, zorder=z)
        ax.plot(w, mid + base, color=DARK_SERIES, lw=1.4, zorder=z)
        ax.text(wl.min() - 25, base + 0.01, pretty(cls), ha="right", va="bottom",
                color=DARK_TEXT, fontsize=9, zorder=z)
    ax.set_xlim(wl.min() - 5, wl.max())
    ax.set_ylim(-0.02, (n - 1) * offset + peak * 1.05)
    ax.axis("off")
    ax.set_title("Spectral fingerprints of California crops", color=DARK_TEXT, fontsize=15,
                 fontweight="bold", loc="left", pad=12)
    ax.text(wl.max(), -0.015, "AVIRIS-NG reflectance, 400-2450 nm · median and 25th-75th percentile",
            color=DARK_TEXT_2, fontsize=8, ha="right", va="top")
    fig.tight_layout()
    fig.savefig(out, facecolor=DARK_SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs="+", help="2-3 model_class names to overlay")
    ap.add_argument("--all-crops", action="store_true",
                    help="plot every crop in the per-line tables (data/interim/pixels), not just the ones that pass "
                         "the training minimums; uses --min-fields instead")
    ap.add_argument("--min-fields", type=int, default=3, help="with --all-crops: fields a crop needs to be plotted")
    ap.add_argument("--px-per-field", type=int, default=300,
                    help="pixels drawn per field observation for the plots, so every field counts about equally")
    ap.add_argument("--min-ndvi", type=float, default=None,
                    help="only use pixels with NDVI above this (e.g. 0.3 to skip harvested/bare fields)")
    args = ap.parse_args()
    cfg = load_config()
    src = (Path(cfg["paths"]["interim_dir"]) / "pixels") if args.all_crops \
        else (Path(cfg["paths"]["processed_dir"]) / "pixels")
    df = load_balanced(line_files(src, cfg), args.px_per_field)
    if args.all_crops:
        nf = df.groupby("model_class").field_uid.nunique()
        df = df[df.model_class.isin(nf[nf >= args.min_fields].index)]
    if args.min_ndvi is not None:
        df = df[df.ndvi >= args.min_ndvi]
    figs = Path(cfg["paths"]["figures_dir"]) / ("all_crops" if args.all_crops else "")
    figs.mkdir(parents=True, exist_ok=True)

    wl, prof = class_profiles(df)
    order = sorted(prof, key=lambda c: -prof[c]["n"])

    if args.compare:
        classes = args.compare[: cfg["plots"]["max_classes_per_comparison"]]
        unknown = [c for c in classes if c not in prof]
        if unknown:
            sys.exit(f"Not in the dataset: {unknown}. Available: {', '.join(order)}")
        out = figs / f"compare_{'_vs_'.join(classes)}.png"
        plot_compare(wl, prof, classes, out)
        print(f"wrote {out}")
        return

    plot_small_multiples(wl, prof, order, figs / "spectra_by_crop.png")
    ang = spectral_angle_matrix(prof, order)
    ang.round(2).to_csv(figs / "spectral_angle.csv")
    plot_angles(ang, figs / "spectral_angle.png")
    plot_art(wl, prof, figs / "spectra_art.png")
    if len(order) >= 2:
        plot_compare(wl, prof, order[:3], figs / f"compare_{'_vs_'.join(order[:3])}.png")
    print(f"wrote figures for {len(order)} crops to {figs}")


if __name__ == "__main__":
    main()
