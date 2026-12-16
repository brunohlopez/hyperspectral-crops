"""Crop fingerprints: each crop's spectrum against the average of several, from the labelled pixel tables.

Almonds, walnuts and cherries look alike from the air in visible light; across the full spectrum each crop
departs from the average in its own bands. This draws that for a post or a slide (1080 x 1350 px, the
flyover's colors):

* Top: the average of the chosen crops' median spectra, and the band from the lowest to the highest.
* Rows: each crop's median spectrum against that average, in percent, above in gold and below in blue.

Each field counts once: the median of its green pixels (NDVI above 0.3) in each flight line where it has at
least 20, then the median across lines, then each crop's median across its fields. Flight lines listed under
exclude_lines in config.yaml, and the test flights of holdout_years, are left out. The extra crops are picked,
unless named, by farthest-point sampling: among single crops with at least 30 fields, the one whose median
spectrum lies farthest (RMS difference) from every crop already chosen, until there are enough.

The sentence on almonds, walnuts and cherries uses the bands that both networks use: it leaves out 750-770,
925-975, 1105-1160 and 1260-1280 nm, where oxygen or leftover water vapor in the air disturbs the spectra
(shaded, like the bands removed outright).

python scripts/19_crop_fingerprints.py                             # almonds, walnuts, cherries + 3 picked
python scripts/19_crop_fingerprints.py --crops almonds walnuts grapes --extra 0
python scripts/19_crop_fingerprints.py --out <folder>

Writes figures/crop_fingerprints.png. Fonts: Jost if its TTF files are in data/interim/fonts, else the
default sans-serif.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from config import ROOT, line_files, load_config  # noqa: E402

NDVI_MIN = 0.3          # green pixels only
MIN_PX = 20             # green pixels for a field to count in a line
MIN_FIELDS = 30         # fields for a crop to be picked
LEFT_OUT = ((750, 770), (925, 975), (1105, 1160), (1260, 1280))   # nm, oxygen or leftover water vapor: not used by both networks
MIXED = ("flowers_nursery", "pasture_grass")   # classes that hold many crops; "other_*" too
SPACE, STAR, NEBULA, DUST = "#050817", "#f3f6ff", "#a8b2d6", "#6f7aa3"
ABOVE, BELOW = "#d28e05", "#4c9dff"      # checked for color-vision deficiency on the dark background
BASE, ANN, TICK = 28, 23, 19             # pt at 100 dpi: titles and names, notes, ticks
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def field_spectra(files: list[Path]) -> tuple[pd.DataFrame, list[str]]:
    """One median spectrum per field and crop, from the pixel tables given."""
    import pyarrow.parquet as pq
    wl_cols = [c for c in pq.ParquetFile(files[0]).schema_arrow.names if c.startswith("wl_")]
    parts = []
    for f in files:                                    # green pixels only, filtered as they are read
        t = pq.read_table(f, columns=["line_id", "field_uid", "model_class", "ndvi"] + wl_cols,
                          filters=[("ndvi", ">", NDVI_MIN)])
        df = t.to_pandas()
        del t
        g = df.groupby(["model_class", "field_uid", "line_id"], observed=True)
        med = g[wl_cols].median()
        med["n_px"] = g.size()
        parts.append(med.reset_index())
    obs = pd.concat(parts, ignore_index=True)
    obs = obs[obs["n_px"] >= MIN_PX]
    fields = obs.groupby(["model_class", "field_uid"], observed=True)[wl_cols].median().reset_index()
    return fields, wl_cols


def pick(fields: pd.DataFrame, wl_cols: list[str], chosen: list[str], extra: int) -> list[str]:
    """Add the crops farthest from those chosen, one at a time."""
    n = fields.groupby("model_class").size()
    single = [c for c in n.index if n[c] >= MIN_FIELDS and not c.startswith("other_") and c not in MIXED]
    med = fields[fields.model_class.isin(set(single) | set(chosen))].groupby("model_class")[wl_cols].median()
    chosen = list(chosen)
    rest = [c for c in single if c not in chosen]

    def dist(a: str, b: str) -> float:
        return float(np.sqrt(np.mean((med.loc[a].values - med.loc[b].values) ** 2)))

    for _ in range(min(extra, len(rest))):
        c = max(rest, key=lambda r: min(dist(r, s) for s in chosen))
        chosen.append(c)
        rest.remove(c)
    return chosen


def draw(fields: pd.DataFrame, wl_cols: list[str], crops: list[str], dates: tuple[str, str], n_lines: int,
         out_png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory

    fonts = sorted((ROOT / "data" / "interim" / "fonts").glob("Jost-*.ttf"))
    for f in fonts:
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Jost" if fonts else "sans-serif", "figure.facecolor": SPACE,
                         "axes.facecolor": SPACE, "savefig.facecolor": SPACE, "text.color": STAR,
                         "axes.labelcolor": NEBULA, "axes.labelsize": BASE, "xtick.color": DUST,
                         "ytick.color": DUST, "xtick.labelcolor": NEBULA, "ytick.labelcolor": NEBULA,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "axes.edgecolor": DUST,
                         "axes.spines.top": False, "axes.spines.right": False})
    wl = np.array([int(c[3:]) for c in wl_cols], float)
    sel = fields[fields.model_class.isin(crops)]
    med = sel.groupby("model_class")[wl_cols].median().loc[crops] * 100      # reflectance, %
    nf = sel.groupby("model_class").size().loc[crops]
    avg, lo, hi = med.mean(0).values, med.min(0).values, med.max(0).values
    rel = (med.values / avg - 1) * 100
    lim = max(70.0, float(np.ceil(np.abs(rel).max() / 10) * 10))
    segs = np.split(np.arange(len(wl)), np.flatnonzero(np.diff(wl) > 5) + 1)    # breaks where water vapor absorbs
    gaps = [(wl[s[-1]], wl[t[0]]) for s, t in zip(segs[:-1], segs[1:])] + list(LEFT_OUT)
    used = np.all([(wl < a) | (wl > b) for a, b in LEFT_OUT], axis=0)
    count = NUMBERS[len(crops)] if len(crops) < len(NUMBERS) else str(len(crops))

    def shade(ax) -> None:
        for a, b in gaps:
            ax.axvspan(a, b, color=DUST, alpha=0.16, lw=0)
        for x in (700, 1300):
            ax.axvline(x, color=DUST, lw=1, ls=(0, (2, 3)))
        ax.set_xlim(wl[0] - 20, wl[-1] + 20)

    fig = plt.figure(figsize=(10.8, 13.5), dpi=100)
    left, right = 0.235, 0.915
    fig.text(0.05, 0.968, "Every crop has its own spectral fingerprint", fontsize=BASE, va="top")
    trio, note = [c for c in ("almonds", "walnuts", "cherries") if c in crops], ""
    if len(trio) == 3:
        t = med.loc[trio].values
        vis = np.ptp(t[:, (wl >= 400) & (wl <= 700)], axis=0).max()
        nir = np.ptp(t[:, (wl >= 750) & (wl <= 1300) & used], axis=0).max()
        sub = (f"Almonds, walnuts and cherries reflect within {np.ceil(vis):.0f} percentage point"
               f"{'s' if np.ceil(vis) > 1 else ''} of each other in visible light, but up to {nir:.1f} points "
               "apart in the near infrared.")
        note = f" (not used for the {nir:.1f} points)"
        fig.text(0.05, 0.928, textwrap.fill(sub, 72), fontsize=ANN, color=NEBULA, va="top", linespacing=1.3)

    ax0 = fig.add_axes([left, 0.66, right - left, 0.155])
    for s in segs:
        ax0.fill_between(wl[s], lo[s], hi[s], color=NEBULA, alpha=0.24, lw=0)
        ax0.plot(wl[s], avg[s], color=STAR, lw=2.6)
    shade(ax0)
    ax0.set_ylim(0, max(70.0, float(np.ceil(hi.max() / 10) * 10 + 20)))
    ax0.set_yticks([0, 20, 40, 60])
    ax0.set_ylabel("Reflectance (%)")
    ax0.tick_params(axis="x", labelbottom=False)
    ax0.legend(handles=[Line2D([], [], color=STAR, lw=2.6, label=f"{count.capitalize()}-crop average"),
                        Patch(facecolor=NEBULA, alpha=0.24, label="Their range")],
               loc="upper right", fontsize=ANN, frameon=False, handlelength=1.4, labelcolor=STAR)
    tr = blended_transform_factory(ax0.transData, ax0.transAxes)
    for x, label in ((540, "Visible"), (1000, "Near infrared"), (1880, "Shortwave infrared")):
        ax0.text(x, 1.04, label, transform=tr, ha="center", va="bottom", fontsize=ANN, color=NEBULA)

    fig.text(0.05, 0.615, f"Each crop vs the {count}-crop average", fontsize=BASE, va="top")
    fig.legend(handles=[Patch(facecolor=ABOVE, label="Above"), Patch(facecolor=BELOW, label="Below")],
               loc="upper right", bbox_to_anchor=(right + 0.01, 0.622), ncol=2, fontsize=ANN, frameon=False,
               handlelength=1.0, columnspacing=1.0, labelcolor=STAR)
    top, bottom, gap = 0.565, 0.165, 0.006
    h = (top - bottom - gap * (len(crops) - 1)) / len(crops)
    for i, c in enumerate(crops):
        y0 = top - (i + 1) * h - i * gap
        ax = fig.add_axes([left, y0, right - left, h])
        for s in segs:
            ax.fill_between(wl[s], 0, rel[i, s], where=rel[i, s] >= 0, interpolate=True, color=ABOVE, lw=0)
            ax.fill_between(wl[s], 0, rel[i, s], where=rel[i, s] < 0, interpolate=True, color=BELOW, lw=0)
        ax.axhline(0, color=DUST, lw=0.8)
        shade(ax)
        ax.set_ylim(-lim, lim)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_yticks([])
        fig.text(0.05, y0 + h * 0.46, c.replace("_", " ").capitalize(), fontsize=BASE, va="bottom")
        fig.text(0.05, y0 + h * 0.40, f"{nf[c]} fields", fontsize=TICK, color=NEBULA, va="top")
        if i < len(crops) - 1:
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
        else:
            ax.spines["bottom"].set_visible(True)
            ax.set_xticks([500, 1000, 1500, 2000])
            ax.set_xticklabels(["500", "1,000", "1,500", "2,000"])
            ax.set_xlabel("Wavelength (nm)")
            ax.yaxis.tick_right()
            ax.set_yticks([-50, 50])
            ax.set_yticklabels(["−50%", "+50%"])
    foot = (f"Median spectrum of each field's green pixels (NDVI above {NDVI_MIN}), then the median across "
            f"fields. {n_lines} AVIRIS-NG flight lines, {dates[0]} to {dates[1]}; crop labels from the DWR / Land IQ "
            f"map. Gray: water vapor or oxygen absorbs{note}.")
    fig.text(0.05, 0.083, textwrap.fill(foot, 86), fontsize=TICK, color=DUST, va="top", linespacing=1.35)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--crops", nargs="*", default=["almonds", "walnuts", "cherries"], help="crops to show")
    ap.add_argument("--extra", type=int, default=3, help="crops to add by farthest-point sampling")
    ap.add_argument("--out", help="folder for the picture (default: figures/)")
    args = ap.parse_args()
    cfg = load_config()
    pixels_dir = Path(cfg["paths"]["processed_dir"]) / "pixels"
    files = line_files(pixels_dir, cfg)
    if not files:
        raise SystemExit(f"no pixel tables in {pixels_dir}")
    fields, wl_cols = field_spectra(files)
    crops = pick(fields, wl_cols, args.crops, args.extra)
    import pyarrow.parquet as pq
    lines = pd.concat([pq.read_table(f, columns=["line_id", "flight_date"]).to_pandas().drop_duplicates()
                       for f in files])
    d0, d1 = pd.to_datetime(lines["flight_date"].min()), pd.to_datetime(lines["flight_date"].max())
    dates = (f"{d0.day} {d0:%b}" + ("" if d0.year == d1.year else f" {d0.year}"), f"{d1.day} {d1:%b %Y}")
    out_png = (Path(args.out) if args.out else Path(cfg["paths"]["figures_dir"])) / "crop_fingerprints.png"
    draw(fields, wl_cols, crops, dates, lines["line_id"].nunique(), out_png)
    n = fields.groupby("model_class").size()
    print(f"{len(fields)} fields; crops: " + ", ".join(f"{c} ({n[c]})" for c in crops))
    print(f"wrote {out_png}")


if __name__ == "__main__":
    main()
