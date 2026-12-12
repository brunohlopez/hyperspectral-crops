"""Why do pixels disagree with their field's i15 label? Within-field variability across the flight lines.

python scripts/12_pixel_disagreement.py                    (after 11_line_pixels.py)
python scripts/12_pixel_disagreement.py --patch-cases 10

Two kinds of disagreement are kept apart:
  * field-level: the field's pixel vote is a different crop (a model mistake, or a label/crop change)
  * within-field: the field is called right, but some of its pixels are not
Every disagreeing pixel gets ONE likely reason, first rule that matches (simple, transparent rules;
they suggest a cause, they do not prove one; there is no ground truth for disease here):
  1. whole field called another crop   field vote != i15 crop
  2. low vegetation (gap/soil/harvest)  NDVI more than 0.15 below the field median
  3. unusual patch                      clustered with other disagreeing pixels (>= half its neighbours)
                                        and spectrally far from its own field (top 10% angle in the field)
  4. look-alike crop                    scattered, called a crop of the same group (plum <-> peach)
  5. other scattered                    the rest
(No "field edge" rule: pixels already start 10 m inside the boundary. Disagreement still rises
gradually toward the edge (edge_effect.png), but as a gradient on top of the reasons above, not a
separate cause, so it is shown on its own instead of as a category.)
Clumping per field = (share of a disagreeing pixel's neighbours that also disagree - field disagreement
rate) / (1 - rate): 0 = scattered like noise, 1 = solid blocks. Undefined when nearly all pixels disagree.

Outputs in figures/pixels/:
  disagreement_reasons.png, edge_effect.png, indicators.png, field_patchiness.png
  case_<nn>_<kind>_<crop>_<field>.png   one page per case: true color, CNN per pixel, NDVI, deviation, spectra
  case_gallery.png                      the within-field patch cases side by side
  success_gallery.png                   fields the CNN gets right, one per crop, for contrast
  inputs_<nn>_<crop>_<field>.png        what the CNN sees in a patch: brightness-normalized spectrum and its
                                        first derivative (slope), agreeing vs disagreeing pixels
The deviation maps use one colour scale for every case (98th percentile of all pixels), so a uniform
field looks dark and a patchy one bright.
  fields_ranked.csv, reasons_by_group.csv, reasons_by_crop.csv, cases.csv
Lines listed under exclude_lines in config.yaml are left out.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.windows import Window

from aviris_io import load_cube
from config import ROOT, excluded_lines, load_config

BLUE, ORANGE, YELLOW, VIOLET = "#257de0", "#f47230", "#f2a600", "#6a4ce2"
WRONG, GREY, TEXT, TEXT_2 = "#d62728", "#bdbdbd", "#191919", "#666666"
REASONS = [("whole field called another crop", "#7f7f7f"), ("low vegetation (gap, soil, harvest)", ORANGE),
           ("unusual patch", VIOLET), ("look-alike crop (same group)", BLUE), ("other scattered", GREY)]
GROUP_ORDER = ["tree_deciduous", "tree_citrus_subtropical", "vine", "pasture", "grain_hay", "field", "truck"]
COLS = ["r", "c", "fidx", "truth", "pred", "conf", "ndvi", "ndre", "pri", "ndwi", "bright", "angle_field",
        "dist_edge", "agree", "nb_dis"]
TITLES = {"patch": "Patch inside a correctly called field",
          "check": "Worth a look: the whole field looks like another crop",
          "alike": "Look-alike crops", "clean": "Reference: a clean field"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
                     "savefig.dpi": 170, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def pretty(c) -> str:
    return str(c).replace("_", " ").capitalize()


def line_date(line: str) -> str:
    return f"{line[3:7]}-{line[7:9]}-{line[9:11]}"


# ----------------------------------------------------------------------------- data
def load_all(d: Path, cfg: dict):
    ex = excluded_lines(cfg)
    found = sorted(f.name.split("_")[0] for f in d.glob("*_fields.parquet"))
    lines = [l for l in found if l not in ex and (d / f"{l}_pixels.parquet").exists()]
    if set(found) & set(ex):
        print("Leaving out (exclude_lines in config.yaml): " + ", ".join(sorted(set(found) & set(ex))), flush=True)
    px, fs, codes, classes = [], [], [], None
    for i, line in enumerate(lines):
        cl = [str(c) for c in np.load(d / f"{line}_rasters.npz")["classes"]]
        if classes is None:
            classes = cl
        elif cl != classes:
            sys.exit(f"{line} was classified with a different crop list; re-run 11_line_pixels.py for all lines")
        p = pd.read_parquet(d / f"{line}_pixels.parquet", columns=COLS)
        p["row_id"] = np.arange(len(p), dtype=np.int32)
        codes.append(np.full(len(p), i, dtype=np.int16))
        px.append(p)
        f = pd.read_parquet(d / f"{line}_fields.parquet")
        f["line_id"] = line
        fs.append(f)
        print(f"  {line}: {len(p):,} pixels, {len(f)} fields", flush=True)
    px = pd.concat(px, ignore_index=True)
    px["line_id"] = pd.Categorical.from_codes(np.concatenate(codes), lines)
    return px, pd.concat(fs, ignore_index=True), lines, classes


def field_rows(px: pd.DataFrame, fs: pd.DataFrame, lines: list[str]) -> np.ndarray:
    """Row of the fields table for every pixel (fields are keyed by line and fidx)."""
    out = np.full(len(px), -1, dtype=np.int64)
    lcode = px.line_id.cat.codes.to_numpy()
    fidx = px.fidx.to_numpy()
    for i, line in enumerate(lines):
        sub = np.flatnonzero(fs.line_id.to_numpy() == line)
        lut = np.full(int(fs.fidx.to_numpy()[sub].max()) + 1, -1, dtype=np.int64)
        lut[fs.fidx.to_numpy()[sub]] = sub
        m = lcode == i
        f = fidx[m]
        out[m] = np.where(f < len(lut), lut[np.minimum(f, len(lut) - 1)], -1)
    return out


def assign_reasons(px, fs, fr, classes, groups):
    ok_field = (fs.vote == fs.model_class).to_numpy()
    px["field_ok"] = ok_field[fr]
    for col in ("ndvi", "ndre", "ndwi", "pri"):
        px["d_" + col] = (px[col].to_numpy() - fs[col + "_med"].to_numpy()[fr]).astype(np.float32)
    q90 = px.groupby(fr).angle_field.quantile(0.9)
    a90 = q90.reindex(np.arange(len(fs))).to_numpy()[fr]
    gnames = sorted(set(groups.values()))
    gcode = np.array([gnames.index(groups[c]) if c in groups else -1 for c in classes])
    pred, truth = px.pred.to_numpy().astype(int), px.truth.to_numpy().astype(int)
    dis = ~px.agree.to_numpy()
    af = px.angle_field.to_numpy()
    with np.errstate(invalid="ignore"):
        rules = [~px.field_ok.to_numpy(), px.d_ndvi.to_numpy() < -0.15,
                 (px.nb_dis.to_numpy() >= 0.5) & (af >= a90), gcode[pred] == gcode[truth],
                 np.ones(len(px), bool)]
    code = np.full(len(px), -1, dtype=np.int8)
    for i, rule in enumerate(rules):
        code[dis & (code == -1) & rule] = i
    px["reason"] = pd.Categorical.from_codes(code, [n for n, _ in REASONS])
    px["group"] = pd.Categorical.from_codes(gcode[truth], gnames)
    return px


# ----------------------------------------------------------------------------- summary charts
def fig_reasons(px, n_lines, out):
    d = px.loc[~px.agree.to_numpy(), ["group", "reason"]]
    n_dis = d.group.value_counts()
    present = [g for g in GROUP_ORDER if n_dis.get(g, 0) > 0] + \
              [g for g in n_dis.index if g not in GROUP_ORDER and n_dis[g] > 0]
    tab = pd.crosstab(d.group, d.reason, normalize="index").reindex(
        index=present, columns=[n for n, _ in REASONS], fill_value=0)
    rate = 1 - px.groupby("group", observed=True).agree.mean()
    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(tab) + 1.6))
    left = np.zeros(len(tab))
    y = np.arange(len(tab))[::-1]
    for name, col in REASONS:
        v = tab[name].to_numpy()
        ax.barh(y, v, left=left, color=col, edgecolor="white", linewidth=1, height=0.7, label=name)
        for yi, l, w in zip(y, left, v):
            if w >= 0.07:
                ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if col not in (GREY, YELLOW, ORANGE) else TEXT)
        left += v
    ax.set_yticks(y, [f"{pretty(g)}  ({rate[g]:.0%} of pixels disagree, n={n_dis[g]:,})" for g in tab.index])
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of the disagreeing pixels")
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3)
    ax.set_title(f"Why pixels disagree with their i15 label, by crop group ({n_lines} flight lines, rule-based reasons)")
    fig.savefig(out)
    plt.close(fig)
    return tab


def fig_edge(px, out):
    p = px.loc[px.field_ok.to_numpy(), ["dist_edge", "agree", "perennial_f"]]
    bins = [10, 15, 20, 30, 50, 100, 1e9]
    labels = ["10-15", "15-20", "20-30", "30-50", "50-100", "> 100"]
    p = p.assign(b=pd.cut(p.dist_edge, bins, labels=labels, right=False),
                 kind=np.where(p.perennial_f, "Orchards, vines, alfalfa (perennial)", "Annual crops"))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ends = {}
    for (kind, g), col in zip(p.groupby("kind"), [BLUE, ORANGE]):
        s = g.groupby("b", observed=True).agree.agg(lambda a: 1 - a.mean())
        ends[kind] = (float(s.iloc[0]), float(s.iloc[-1]))
        ax.plot(range(len(s)), s.to_numpy(), "-o", color=col, lw=2, ms=5)
        ax.text(len(s) - 1 + 0.1, s.iloc[-1], kind, color=col, va="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Distance to the field boundary (m)")
    ax.set_ylabel("Pixels that disagree")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, None)
    k = max(ends, key=lambda k: ends[k][0] - ends[k][1])      # the title states what the numbers show
    e, i = ends[k]
    if e - i >= 0.02:
        ax.set_title(f"Pixels near field edges disagree more often\n({k.split(' (')[0].lower()}: {e:.0%} at "
                     f"10-15 m from the edge vs {i:.0%} beyond 100 m; correctly voted fields)")
    else:
        ax.set_title("Beyond the 10 m buffer, disagreement barely changes with distance to the edge\n"
                     "(correctly voted fields; pixels start 10 m inside each field)")
    fig.savefig(out)
    plt.close(fig)


def fig_indicators(px, out):
    ok = np.flatnonzero(px.field_ok.to_numpy())
    rng = np.random.default_rng(0)
    sel = rng.choice(ok, size=min(400_000, len(ok)), replace=False)
    p = px.iloc[np.sort(sel)][["agree", "d_ndvi", "d_ndre", "d_ndwi", "d_pri", "angle_field", "conf"]]
    spec = [("d_ndvi", "NDVI minus field median", (-0.6, 0.3)), ("d_ndre", "NDRE minus field median", (-0.3, 0.15)),
            ("d_ndwi", "NDWI (water) minus field median", (-0.2, 0.1)),
            ("d_pri", "PRI (stress) minus field median", (-0.06, 0.04)),
            ("angle_field", "Spectral angle to own field (deg)", (0, 25)), ("conf", "CNN confidence", (0, 1))]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, (col, lab, (lo, hi)) in zip(axes.ravel(), spec):
        bins = np.linspace(lo, hi, 60)
        for agree, color, name in [(True, BLUE, "agrees"), (False, WRONG, "disagrees")]:
            v = p.loc[p.agree == agree, col].dropna()
            v = v[(v >= lo) & (v <= hi)]   # no clipping: values outside the range are left out, not piled up
            fmt = ".2f" if col in ("conf", "angle_field") else "+.3f"
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.8, color=color,
                    label=f"pixel {name} (median {format(v.median(), fmt)})")
        ax.set_xlabel(lab)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Inside correctly-voted fields: how disagreeing pixels differ from the agreeing ones",
                 x=0.01, ha="left", fontsize=11, y=1.0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_patchiness(fs, out):
    f = fs[(fs.n_px >= 300) & fs.clustering.notna()].copy()
    ok = f.vote == f.model_class
    fig, ax = plt.subplots(figsize=(7.4, 5))
    ax.scatter(1 - f.frac_agree[ok], f.clustering[ok], s=np.sqrt(f.n_px[ok]) / 2, color=BLUE, alpha=0.55,
               edgecolor="none", label="field vote correct")
    ax.scatter(1 - f.frac_agree[~ok], f.clustering[~ok], s=np.sqrt(f.n_px[~ok]) / 2, color=WRONG, alpha=0.7,
               edgecolor="none", label="field vote wrong")
    ax.axhline(0, color=GREY, lw=1, ls="--")
    ax.text(0.99, 0.015, "scattered like noise", color=TEXT_2, fontsize=8, ha="right", va="bottom",
            transform=ax.get_yaxis_transform())
    ax.set_ylim(-0.1, 1)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Pixels in the field that disagree with i15")
    ax.set_ylabel("Clumping of disagreeing pixels (0 = noise, 1 = solid blocks)")
    ax.legend(loc="upper right", markerscale=0.8)
    ax.set_title(f"Each dot is a field ({len(f):,} fields, size = pixels). High = disagreement comes in patches")
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- case studies
def pick_cases(fs, groups, n_patch=8, n_check=3, n_clean=8):
    f = fs[fs.n_px >= 1500].copy()
    f["ok"] = f.vote == f.model_class
    f["same_group"] = f.vote.map(groups) == f.model_class.map(groups)
    cases = []
    patch = f[f.ok & f.frac_agree.between(0.55, 0.95) & (f.clustering >= 0.4)]
    patch = patch.assign(score=patch.clustering * (1 - patch.frac_agree)).sort_values("score", ascending=False)
    per_crop, per_line, n = {}, {}, 0
    for _, r in patch.iterrows():          # variety: at most 2 per crop and 3 per flight line
        if per_crop.get(r.model_class, 0) >= 2 or per_line.get(r.line_id, 0) >= 3:
            continue
        cases.append(("patch", r))
        per_crop[r.model_class] = per_crop.get(r.model_class, 0) + 1
        per_line[r.line_id] = per_line.get(r.line_id, 0) + 1
        n += 1
        if n >= n_patch:
            break
    check = f[~f.ok & ~f.same_group & (f.vote_share >= 0.6)].sort_values(["vote_share", "n_px"], ascending=False)
    seen = set()
    for _, r in check.iterrows():
        if r.line_id in seen:
            continue
        cases.append(("check", r))
        seen.add(r.line_id)
        if len(seen) >= n_check:
            break
    alike = f[~f.ok & f.same_group & (f.vote_share >= 0.6)].sort_values(["vote_share", "n_px"], ascending=False)
    if len(alike):
        cases.append(("alike", alike.iloc[0]))
    clean = f[f.ok & (f.frac_agree >= 0.97)].sort_values("n_px", ascending=False)
    crops, per_line = set(), {}
    for _, r in clean.iterrows():          # the largest clean field of each crop, at most 2 per flight line
        if r.model_class in crops or per_line.get(r.line_id, 0) >= 2:
            continue
        cases.append(("clean", r))
        crops.add(r.model_class)
        per_line[r.line_id] = per_line.get(r.line_id, 0) + 1
        if len(crops) >= n_clean:
            break
    return cases


def spectra_plot(ax, wl, S, color, label, ls="-", band=True):
    def gaps(y):
        brk = np.flatnonzero(np.diff(wl) > 7.5)
        xx, yy = list(wl), list(np.asarray(y, float))
        for b in brk[::-1]:
            xx.insert(b + 1, np.nan)
            yy.insert(b + 1, np.nan)
        return np.array(xx), np.array(yy)
    with warnings.catch_warnings():      # all-NaN columns at the removed water bands are expected
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(S, 0) if S.ndim == 2 else S
        q1 = np.nanpercentile(S, 25, 0) if S.ndim == 2 and len(S) >= 5 else None
        q3 = np.nanpercentile(S, 75, 0) if S.ndim == 2 and len(S) >= 5 else None
    x, m = gaps(med)
    ax.plot(x, m, color=color, lw=1.8, ls=ls, label=label)
    if band and q1 is not None:
        ax.fill_between(x, gaps(q1)[1], gaps(q3)[1], color=color, alpha=0.18, lw=0)


def case_figure(n, kind, r, p, spec, lib, classes, hdr, out_dir, dev_max) -> dict:
    line, truth = r.line_id, r.model_class
    r0, r1, c0, c1 = int(p.r.min()), int(p.r.max()) + 1, int(p.c.min()), int(p.c.max()) + 1
    pad = 12
    cube = load_cube(hdr)
    with cube.open() as ds:
        R0, C0 = max(0, r0 - pad), max(0, c0 - pad)
        R1, C1 = min(ds.height, r1 + pad), min(ds.width, c1 + pad)
        b = [int(np.argmin(np.abs(cube.wavelengths - t))) + 1 for t in (640, 550, 470)]
        rgb = ds.read(b, window=Window(C0, R0, C1 - C0, R1 - R0)).astype(float)
    valid = (rgb > -9000).all(0)
    img = np.zeros(rgb.shape[1:] + (3,))
    for i in range(3):
        lo, hi = np.percentile(rgb[i][valid], [2, 98]) if valid.any() else (0, 1)
        img[..., i] = np.clip((rgb[i] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    rr, cc = p.r.to_numpy() - R0, p.c.to_numpy() - C0
    ctx = np.repeat(0.12 + 0.33 * img.mean(-1, keepdims=True), 3, -1)

    def layer(values=None, cmap=None, vmin=0.0, vmax=1.0, colors=None):
        out = ctx.copy()
        if colors is not None:
            out[rr, cc] = colors
        else:
            v = np.nan_to_num((np.asarray(values, float) - vmin) / (vmax - vmin), nan=0.0)
            out[rr, cc] = plt.get_cmap(cmap)(np.clip(v, 0, 1))[:, :3]
        return out

    conf_crop = r.main_confusion if isinstance(r.main_confusion, str) else None
    pc = np.asarray(classes)[p.pred.to_numpy().astype(int)]
    col = np.tile(np.array([0.74, 0.74, 0.74]), (len(p), 1))
    col[pc == truth] = matplotlib.colors.to_rgb(BLUE)
    if conf_crop:
        col[pc == conf_crop] = matplotlib.colors.to_rgb(ORANGE)
    af = p.angle_field.to_numpy()
    vmax_a = dev_max                      # the same scale on every page, so fields can be compared
    pred_img, dev_img = layer(colors=col), layer(af, "magma", 0, vmax_a)

    fig = plt.figure(figsize=(13, 7.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.32, wspace=0.08, top=0.9)
    maps = [(img, "True color"),
            (pred_img, f"CNN per pixel\nblue {pretty(truth)}" + (f", orange {pretty(conf_crop)}" if conf_crop else "")),
            (layer(p.ndvi.to_numpy(), "YlGn", 0.1, 0.9), "NDVI, 0.1 to 0.9\n(darker green = more biomass)"),
            (dev_img, f"Deviation from the field's median\nspectrum, 0-{vmax_a:.0f} deg (same scale for all)")]
    for i, (im, t) in enumerate(maps):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(t, fontsize=8.5)

    ax = fig.add_subplot(gs[1, :3])
    rows_all, S_all, bands = spec
    wl = np.array([int(b[3:]) for b in bands], dtype=float)
    in_field = np.isin(rows_all, p.row_id.to_numpy())
    a_mask = in_field & np.isin(rows_all, p.row_id.to_numpy()[p.agree.to_numpy()])
    d_mask = in_field & ~a_mask
    if a_mask.sum():
        spectra_plot(ax, wl, S_all[a_mask].astype(np.float32), BLUE, f"pixels that agree (n={a_mask.sum():,} sampled)")
    if d_mask.sum():
        spectra_plot(ax, wl, S_all[d_mask].astype(np.float32), WRONG, f"pixels that disagree (n={d_mask.sum():,} sampled)")
    inputs_file = None
    if kind == "patch" and a_mask.sum() >= 20 and d_mask.sum() >= 20:
        inputs_file = inputs_figure(n, r, S_all[a_mask].astype(np.float32), S_all[d_mask].astype(np.float32),
                                    wl, conf_crop, out_dir)
    lm = lib[lib.stat == "median"].set_index("crop")
    spectra_plot(ax, wl, lm.loc[truth, bands].to_numpy(float), TEXT, f"typical {pretty(truth)} (all fields)", ls="--", band=False)
    if conf_crop and conf_crop in lm.index:
        spectra_plot(ax, wl, lm.loc[conf_crop, bands].to_numpy(float), ORANGE, f"typical {pretty(conf_crop)}", ls=":", band=False)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance")
    ax.set_xlim(400, 2450)
    ax.set_ylim(0, None)
    ax.legend(loc="best", fontsize=8.5)
    ax.set_title("Median spectrum with 25-75% band (shaded)", fontsize=9.5)

    axt = fig.add_subplot(gs[1, 3])
    axt.set_axis_off()
    dis, agr = p[~p.agree], p[p.agree]

    def dlt(c, fmt):
        if len(dis) < 20 or len(agr) < 20:
            return "n/a"
        return format(dis[c].median() - agr[c].median(), fmt)

    lines = [f"i15 crop: {pretty(truth)}", "field vote (all pixels):", f"  {pretty(r.vote)} ({r.vote_share:.0%})",
             f"pixels: {int(r.n_px):,} (agree {r.frac_agree:.0%})",
             f"clumping: {r.clustering:.2f} (0 noise, 1 blocks)" if pd.notna(r.clustering) else "clumping: n/a",
             "", "disagreeing minus agreeing (median):",
             f"  NDVI  {dlt('ndvi', '+.3f')}", f"  NDRE  {dlt('ndre', '+.3f')}", f"  NDWI  {dlt('ndwi', '+.3f')}",
             f"  PRI   {dlt('pri', '+.4f')}", f"  brightness {dlt('bright', '+.3f')}",
             f"  dist. to edge {dlt('dist_edge', '+.0f')} m", "", "main reasons for disagreeing pixels:"]
    vc = dis.reason.value_counts(normalize=True)
    for k, v in vc[vc > 0].head(3).items():
        lines.append(f"  {v:.0%} {k}")
    axt.text(0, 1, "\n".join(lines), va="top", fontsize=8.8, family="monospace", color=TEXT)
    fig.suptitle(f"Case {n}: {TITLES[kind]}. {pretty(truth)}, field {r.field_uid}, flight {line} ({line_date(line)})",
                 x=0.01, ha="left", fontsize=12, y=0.985)
    fig.text(0.01, 0.005, "Image in the flight-line pixel grid (north not up). Reasons are rule-based hints, not a diagnosis.",
             fontsize=8, color=TEXT_2)
    out = out_dir / f"case_{n:02d}_{kind}_{truth}_{r.field_uid}.png"
    fig.savefig(out)
    plt.close(fig)
    if kind == "clean":
        g2 = f"{r.frac_agree:.0%} of {int(r.n_px):,} pixels agree with i15 · field vote {r.vote_share:.0%}"
    else:
        g2 = (f"{1 - r.frac_agree:.0%} of pixels disagree" + (f", mostly as {pretty(conf_crop)}" if conf_crop else "")
              + (f" · clumping {r.clustering:.2f}" if pd.notna(r.clustering) else ""))
    return {"n": n, "kind": kind, "img": img, "pred": pred_img, "dev": dev_img, "file": out.name,
            "inputs": inputs_file, "gtitle": f"{pretty(truth)} · {line_date(line)}\n{g2}"}


def inputs_figure(n, r, Sa, Sd, wl, conf_crop, out_dir):
    """The CNN's two input channels for one field: brightness-normalized spectrum and its first derivative."""
    def channels(S):
        Xn = S / np.clip(S.mean(1, keepdims=True), 1e-4, None)
        step = np.diff(wl)
        d = np.diff(Xn, axis=1) / step
        d[:, step > 1.5 * np.median(step)] = np.nan          # no slope across removed band gaps
        return Xn, d
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    for S, color, name in [(Sa, BLUE, f"pixels called {pretty(r.model_class)} (agree)"),
                           (Sd, WRONG, f"pixels called {pretty(conf_crop) if conf_crop else 'another crop'} (disagree)")]:
        Xn, d = channels(S)
        spectra_plot(axes[0], wl, Xn, color, name)
        spectra_plot(axes[1], (wl[:-1] + wl[1:]) / 2, d, color, name)
    for ax in axes:
        ax.axvspan(680, 750, color=GREY, alpha=0.25, lw=0)
        ax.text(755, 0.97, "red edge", transform=ax.get_xaxis_transform(), ha="left", va="top",
                fontsize=8, color=TEXT_2)
        ax.set_xlim(400, 2450)
        ax.set_xlabel("Wavelength (nm)")
    axes[1].axhline(0, color=GREY, lw=0.8)
    axes[0].set_ylabel("Reflectance / its own mean")
    axes[1].set_ylabel("Slope of that curve (per nm)")
    axes[0].set_title("Channel 1: shape (brightness divided out)", fontsize=10)
    axes[1].set_title("Channel 2: first derivative (how fast it changes)", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8.5)
    fig.suptitle(f"What the CNN sees, case {n}: {pretty(r.model_class)} field {r.field_uid} "
                 f"({line_date(r.line_id)}). Median and 25-75% band of sampled pixels",
                 x=0.01, ha="left", fontsize=11, y=1.03)
    out = out_dir / f"inputs_{n:02d}_{r.model_class}_{r.field_uid}.png"
    fig.savefig(out)
    plt.close(fig)
    return out.name


def gallery(items, out, title, note):
    if not items:
        return
    rows = int(np.ceil(len(items) / 2))
    fig = plt.figure(figsize=(13, 2.7 * rows + 0.6), layout="constrained")
    subs = np.atleast_1d(fig.subfigures(rows, 2, wspace=0.03, hspace=0.04)).ravel()
    for sf, it in zip(subs, items):
        axs = sf.subplots(1, 3)
        for ax, (im, t) in zip(axs, [(it["img"], "True color"), (it["pred"], "CNN per pixel"),
                                     (it["dev"], "Deviation from own field")]):
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(t, fontsize=8.5, color=TEXT_2)
        sf.suptitle(f"Case {it['n']}: {it['gtitle']}", x=0.02, ha="left", fontsize=9.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.text(0.01, -0.01, note, fontsize=8.5, color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-cases", type=int, default=8)
    ap.add_argument("--check-cases", type=int, default=3)
    ap.add_argument("--clean-cases", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config()
    d = Path(cfg["paths"]["interim_dir"]) / "line_pixels"
    out_dir = Path(cfg["paths"]["figures_dir"]) / "pixels"
    out_dir.mkdir(parents=True, exist_ok=True)
    px, fs, lines, classes = load_all(d, cfg)
    if px.empty:
        sys.exit("Run scripts/11_line_pixels.py first")
    codes = pd.read_csv(ROOT / "data" / "i15_crop_codes.csv").drop_duplicates("model_class").set_index("model_class")
    groups = codes.crop_group.to_dict()
    pf = np.array([bool(codes.perennial.get(c, False)) for c in classes])
    truth = px.truth.to_numpy().astype(int)
    px["truth_name"] = pd.Categorical.from_codes(truth, classes)
    px["perennial_f"] = pf[truth]
    fr = field_rows(px, fs, lines)
    px = assign_reasons(px, fs, fr, classes, groups)
    print(f"{len(px):,} pixels on {len(lines)} lines; {1 - px.agree.mean():.1%} disagree; "
          f"{(~fs.vote.eq(fs.model_class)).mean():.1%} of fields voted wrong", flush=True)

    tab = fig_reasons(px, len(lines), out_dir / "disagreement_reasons.png")
    tab.round(3).to_csv(out_dir / "reasons_by_group.csv")
    dm = ~px.agree.to_numpy()
    pd.crosstab(px.truth_name[dm], px.reason[dm], normalize="index").round(3).to_csv(out_dir / "reasons_by_crop.csv")
    fig_edge(px, out_dir / "edge_effect.png")
    fig_indicators(px, out_dir / "indicators.png")

    # clumping per field (see the docstring); NaN when nearly every pixel disagrees
    rate = (1 - fs.frac_agree).to_numpy()
    nb = pd.Series(px.nb_dis.to_numpy()[dm]).groupby(fr[dm]).mean()
    idx = nb.index.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        val = (nb.to_numpy() - rate[idx]) / (1 - rate[idx])
    val[rate[idx] >= 0.95] = np.nan
    clump = np.full(len(fs), np.nan)
    clump[idx] = np.clip(val, -1, 1)
    fs["clustering"] = clump
    fig_patchiness(fs, out_dir / "field_patchiness.png")
    counts = np.zeros((len(fs), len(REASONS)))
    np.add.at(counts, (fr[dm], px.reason.cat.codes.to_numpy()[dm]), 1)
    fs["top_reason"] = [REASONS[i][0] if s > 0 else None for i, s in zip(counts.argmax(1), counts.sum(1))]
    fs.sort_values("frac_agree").to_csv(out_dir / "fields_ranked.csv", index=False)

    lib = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "crop_library.parquet")
    hdrs = {h.name.split("_")[0]: h for h in Path(cfg["paths"]["flights_dir"]).rglob("*_img.hdr")
            if "_corr_" in h.name or "_rfl_" in h.name}
    for old in out_dir.glob("case_*.png"):
        old.unlink()   # earlier case pages (this script's own output; numbering changes between runs)
    af_all = px.angle_field.to_numpy()
    dev_max = float(np.nanpercentile(af_all[np.isfinite(af_all)], 98))
    print(f"deviation colour scale for all cases: 0-{dev_max:.1f} deg (98th percentile of all pixels)", flush=True)
    cases = [(n, k, r) for n, (k, r) in enumerate(
        pick_cases(fs, groups, args.patch_cases, args.check_cases, args.clean_cases), 1)]
    items, rows = {}, []
    for line in sorted({r.line_id for _, _, r in cases}):        # one line's spectra in memory at a time
        sp = np.load(d / f"{line}_spectra.npz")
        spec = (sp["row"], sp["spectra"], [str(b) for b in sp["bands"]])
        pl = px[px.line_id == line]
        for n, kind, r in [c for c in cases if c[2].line_id == line]:
            p = pl[pl.fidx == r.fidx]
            it = case_figure(n, kind, r, p, spec, lib, classes, hdrs[line], out_dir, dev_max)
            items[n] = it
            rows.append({"case": n, "kind": kind, "line_id": line, "date": line_date(line), "field_uid": r.field_uid,
                         "i15_crop": r.model_class, "field_vote": r.vote, "vote_share": r.vote_share,
                         "pixels": int(r.n_px), "frac_agree": round(float(r.frac_agree), 3),
                         "clumping": None if pd.isna(r.clustering) else round(float(r.clustering), 3),
                         "file": it["file"], "inputs_file": it["inputs"]})
            print(f"wrote {it['file']}", flush=True)
        del spec, sp, pl
    dev_note = (f"Deviation = spectral angle to the field's median spectrum, 0-{dev_max:.0f} deg on every panel "
                "(brighter = more different). ")
    gallery([items[n] for n in sorted(items) if items[n]["kind"] == "patch"], out_dir / "case_gallery.png",
            "Patches inside correctly called fields: blocks of pixels that look unlike the rest of their field",
            "CNN per pixel: blue = the field's i15 crop, orange = the crop the patch looks like, grey = other crops. "
            + dev_note + "Flight-line pixel grid, north not up.")
    gallery([items[n] for n in sorted(items) if items[n]["kind"] == "clean"], out_dir / "success_gallery.png",
            "Fields the CNN gets right: the largest field of each crop where at least 97% of pixels agree with the map",
            "CNN per pixel: blue = the field's i15 crop (the few other pixels in orange or grey). "
            + dev_note + "Flight-line pixel grid, north not up.")
    keep = {it["inputs"] for it in items.values()}
    for old in out_dir.glob("inputs_*.png"):
        if old.name not in keep:
            old.unlink()   # inputs pages from an earlier run of this script
    pd.DataFrame(rows).sort_values("case").to_csv(out_dir / "cases.csv", index=False)
    print(f"figures in {out_dir}")


if __name__ == "__main__":
    main()
