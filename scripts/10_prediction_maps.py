"""Prediction maps: the 1D-CNN's crop calls painted back onto the flight lines.

python scripts/10_prediction_maps.py                       # the 4 lines with the most crop types
python scripts/10_prediction_maps.py --lines ang20180922t192226 ang20181005t222416
python scripts/10_prediction_maps.py --cv spatial          # maps from the unseen-10-km-area models

Every prediction is out-of-fold: each field is classified by the fold model that never saw it
in training (models/cnn_<cv>/fold_<k>.pt), so the maps show honest, held-out behaviour.

Top: the whole line in true color. Fields the CNN got right are outlined in white, fields it got
wrong are filled red (field vote of the pixels scored in 08_train_cnn.py).
Bottom: a full-resolution zoom where EVERY pixel inside the fields (10 m in from the edge, the same
area the training pixels come from) is classified: true color, i15 label, CNN prediction, and the
pixels where the two disagree.
Output: figures/predictions/pred_<cv>_<line>.png
"""
from __future__ import annotations

import torch  # before numpy/pandas (Windows DLL order, see 08_train_cnn.py)

import argparse
import importlib.util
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
from matplotlib.patches import Patch, Rectangle
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import Window

from aviris_io import footprint, load_cube, resample_matrix
from config import ROOT, band_columns, load_config, wavelength_grid, cnn_dir
from extract import _usable_native_bands
from i15 import CA_ALBERS, labeled_fields


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cnn = _load("cnn", "08_train_cnn.py")
scene = _load("scene", "05_scene_preview.py")

SERIES = scene.SERIES
OTHER = scene.OTHER
WRONG = "#d62728"      # reserved for errors only
RIGHT = "#d7dde2"      # agreement: quiet, so the errors stand out
TEXT, TEXT_2 = "#191919", "#666666"


def gray(img: np.ndarray) -> np.ndarray:
    """Dark grayscale version of an RGB image, used as context under colored pixels
    (dark, so light colors such as 'other crops' and 'agrees' stay distinct from it)."""
    g = img.mean(-1, keepdims=True)
    return np.repeat(0.12 + 0.33 * g, 3, axis=-1)


def hex_rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def predict_window(ds, cube, cfg, fields_buf, fold_of, models, ck, window, device):
    """Classify every in-field pixel of a window with that field's held-out fold model."""
    c0, r0, w, h = window
    win = Window(c0, r0, w, h)
    ids = rasterize(((g, i + 1) for i, g in enumerate(fields_buf.geometry) if g is not None and not g.is_empty),
                    out_shape=(h, w), transform=ds.window_transform(win), fill=0, dtype="int32")
    block = ds.read(window=win, out_dtype="float32")  # (bands, h, w)
    rows, cols = np.nonzero(ids)
    fidx = ids[rows, cols] - 1
    folds = fields_buf.field_uid.map(fold_of).to_numpy()[fidx]
    keep = ~pd.isna(folds)
    rows, cols, fidx, folds = rows[keep], cols[keep], fidx[keep], folds[keep].astype(int)

    spec = block[:, rows, cols].T
    usable = _usable_native_bands(cube, cfg)
    native = spec[:, usable]
    lo, hi = cfg["extraction"]["reflectance_range"]
    ok = np.isfinite(native).all(1) & (native >= lo).all(1) & (native <= hi).all(1)
    if cube.nodata is not None:
        ok &= ~(spec == cube.nodata).any(1)
    ok &= native.mean(1) >= cfg["extraction"]["min_mean_reflectance"]
    rows, cols, fidx, folds, spec = rows[ok], cols[ok], fidx[ok], folds[ok], spec[ok]

    grid = wavelength_grid(cfg)
    Wm = resample_matrix(cube.wavelengths, grid, usable)
    X = np.nan_to_num(spec, nan=0.0) @ np.nan_to_num(Wm, nan=0.0).T
    colnames = band_columns(grid)
    sel = [colnames.index(b) for b in ck["bands"]]
    X = X[:, sel].astype(np.float32)
    wl = np.array([int(b[3:]) for b in ck["bands"]], dtype=float)
    Xc, B, _ = cnn.to_channels(X, wl, ck["stats"])

    classes = np.array(ck["classes"])
    pred = np.full(len(X), -1)
    conf = np.zeros(len(X), dtype=np.float32)
    for k in np.unique(folds):
        m = folds == k
        p = cnn.predict(models[k], torch.from_numpy(Xc[m]).to(device), torch.from_numpy(B[m]).to(device))
        pred[m], conf[m] = p.argmax(1), p.max(1)
    truth_names = fields_buf.model_class.to_numpy()[fidx]
    return pd.DataFrame({"r": rows, "c": cols, "field_uid": fields_buf.field_uid.to_numpy()[fidx],
                         "truth": truth_names, "pred": classes[pred], "conf": conf})


def line_map(cfg, hdr, cv, fold_of, fieldpred, models, ck, device, size, out_dir) -> Path | None:
    cube = load_cube(hdr)
    fpl = fieldpred[fieldpred.line_id == cube.line_id].set_index("field_uid")
    if fpl.empty:
        print(f"{cube.line_id}: no scored fields, skipped")
        return None
    fields = labeled_fields(cfg, cube.year)
    with cube.open() as ds:
        H, W = ds.height, ds.width
        bands = scene.rgb_bands(cube.wavelengths)
        f = max(1, int(np.ceil(max(H, W) / scene.MAX_OVERVIEW_PX)))
        ov = ds.read(bands, out_shape=(3, H // f, W // f), resampling=Resampling.nearest).astype(float)
        nod = cube.nodata if cube.nodata is not None else -9999
        ov_valid = (ov > nod + 1).all(0) & np.isfinite(ov).all(0)

        fp_native = footprint(ds)
        fp_albers = gpd.GeoSeries([fp_native], crs=ds.crs).to_crs(CA_ALBERS).iloc[0]
        flds = fields.iloc[fields.sindex.query(fp_albers, predicate="intersects")].to_crs(ds.crs)
        flds = flds.reset_index(drop=True)
        flds["status"] = "unscored"
        scored = flds.field_uid.isin(fpl.index)
        flds.loc[scored, "status"] = np.where(
            fpl.loc[flds.field_uid[scored], "pred"].to_numpy() == fpl.loc[flds.field_uid[scored], "truth"].to_numpy(),
            "right", "wrong")
        clipped = flds.assign(geometry=flds.geometry.intersection(fp_native))
        clipped = clipped[~clipped.geometry.is_empty & clipped.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        inv = ~ds.transform

        # zoom: the window with the most scored crop types
        sc = flds[flds.status != "unscored"]
        cents = sc.geometry.centroid
        cc, rr = inv * (cents.x.to_numpy(), cents.y.to_numpy())
        fpx = pd.DataFrame({"r": rr, "c": cc, "model_class": sc.model_class.to_numpy()})
        fpx = fpx[(fpx.r >= 0) & (fpx.r < H) & (fpx.c >= 0) & (fpx.c < W)]
        size = min(size, H, W)
        r0, c0 = scene.best_inset(fpx, size, H, W)
        rgb_win = ds.read(bands, window=Window(c0, r0, size, size)).astype(float)
        win_valid = (rgb_win > nod + 1).all(0) & np.isfinite(rgb_win).all(0)

        buf = flds.assign(geometry=flds.geometry.buffer(-cfg["extraction"]["inner_buffer_m"]))
        px = predict_window(ds, cube, cfg, buf, fold_of, models, ck, (c0, r0, size, size), device)
        px_m = float(np.hypot(ds.transform.a, ds.transform.d))

    # ---- colors: the 7 crops with most pixels in the zoom get a color, the rest gray
    order = pd.concat([px.truth, px.pred]).value_counts().index.tolist()
    colors = {c: (SERIES[i] if i < len(SERIES) else OTHER) for i, c in enumerate(order)}

    limits = scene.stretch_limits(ov, ov_valid)
    ov_img = scene.stretch(ov, ov_valid, limits)
    zoom = scene.stretch(rgb_win, win_valid, limits)
    tall = H >= W
    if tall:
        ov_img = np.transpose(ov_img, (1, 0, 2))
    aspect = ov_img.shape[1] / ov_img.shape[0]
    fig_w = 13.0
    top_h = min(4.2, max(1.5, fig_w / aspect))
    fig = plt.figure(figsize=(fig_w, top_h + 4.6))
    gs = fig.add_gridspec(3, 4, height_ratios=[top_h, 3.25, 0.9], hspace=0.16, wspace=0.04)
    ax_ov = fig.add_subplot(gs[0, :])
    zax = [fig.add_subplot(gs[1, i]) for i in range(4)]
    ax_lg = fig.add_subplot(gs[2, :])

    def flip(polys):
        return [p[:, ::-1] if tall else p for p in polys]

    ax_ov.imshow(ov_img, interpolation="nearest")
    style = {"right": dict(facecolors="none", edgecolors="white", linewidths=0.8),
             "wrong": dict(facecolors=WRONG, edgecolors=WRONG, linewidths=0.8, alpha=0.6),
             "unscored": dict(facecolors="none", edgecolors="#9e9e9e", linewidths=0.5, linestyles=":")}
    for st, kw in style.items():
        sub = clipped[clipped.status == st]
        if len(sub):
            ax_ov.add_collection(PolyCollection(flip(scene.to_pixel_polys(sub.geometry, inv, scale=f)), **kw))
    rx, ry = (r0 / f, c0 / f) if tall else (c0 / f, r0 / f)
    ax_ov.add_patch(Rectangle((rx, ry), size / f, size / f, fill=False, ec="#ffd400", lw=2))
    ax_ov.set_axis_off()
    n_right = int((fpl.pred == fpl.truth).sum())
    cvname = "unseen fields" if cv == "field" else "unseen 10 km areas"
    ax_ov.set_title(f"{cube.line_id} · {cube.flight_date} · CNN ({cvname}): {n_right} of {len(fpl)} fields "
                    f"correct ({n_right / len(fpl):.0%}). White = right, red = wrong, yellow box = zoom",
                    loc="left", fontsize=11, color=TEXT)

    # ---- zoom panels
    def paint(name_col):
        img = gray(zoom)
        for c, col in colors.items():
            m = px[name_col] == c
            img[px.r[m], px.c[m]] = hex_rgb(col)
        return img

    agree = gray(zoom)
    right = (px.truth == px.pred).to_numpy()
    agree[px.r[right], px.c[right]] = hex_rgb(RIGHT)
    agree[px.r[~right], px.c[~right]] = hex_rgb(WRONG)
    km = size * px_m / 1000
    panels = [(zoom, f"True color ({size} x {size} px, {km:.1f} km)"), (paint("truth"), f"i15 {cube.year} label"),
              (paint("pred"), "CNN prediction, every pixel"),
              (agree, f"Disagreement: {(~right).mean():.0%} of pixels")]
    for ax, (img, title) in zip(zax, panels):
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#ffd400")
            s.set_linewidth(1.5)
        ax.set_title(title, loc="left", fontsize=9.5, color=TEXT)

    ax_lg.set_axis_off()
    crop_handles = [Patch(color=colors[c], label=scene.pretty(c)) for c in order if colors[c] != OTHER]
    if any(colors[c] == OTHER for c in order):
        crop_handles.append(Patch(color=OTHER, label=f"Other crops ({sum(colors[c] == OTHER for c in order)})"))
    l1 = ax_lg.legend(handles=crop_handles, loc="upper left", ncol=4, fontsize=9, title="Crop",
                      title_fontsize=9.5, alignment="left", frameon=False)
    ax_lg.add_artist(l1)
    ax_lg.legend(handles=[Patch(color=RIGHT, label="CNN agrees with i15"), Patch(color=WRONG, label="CNN disagrees"),
                          Line2D([0], [0], color="#9e9e9e", ls=":", label="i15 field not scored (crop not modeled)")],
                 loc="upper right", fontsize=9, title="Agreement", title_fontsize=9.5, alignment="left", frameon=False)
    fig.text(0.01, -0.01, "Pixel grid of the flight line (north is not up). Fields are scored with a 300-pixel sample "
             "in training; the zoom classifies every pixel 10 m inside each field with the fold model that never saw it.",
             fontsize=8, color=TEXT_2)
    out = out_dir / f"pred_{cv}_{cube.line_id}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    px.assign(line_id=cube.line_id).to_parquet(out.with_suffix(".parquet"), index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", choices=["field", "spatial"], default="field")
    ap.add_argument("--tag", default=None, help="model variant (default: cnn_tag in config.yaml; '' = standard)")
    ap.add_argument("--lines", nargs="*", help="line ids (default: the --top lines with the most crop types)")
    ap.add_argument("--top", type=int, default=4)
    ap.add_argument("--inset-size", type=int, default=400)
    args = ap.parse_args()
    cfg = load_config()
    mdir = cnn_dir(cfg, args.cv, args.tag)
    print(f"model: {mdir.name}", flush=True)
    folds_csv, fp_csv = mdir / "field_folds.csv", mdir / "field_predictions.csv"
    if not folds_csv.exists() or not list(mdir.glob("fold_*.pt")):
        sys.exit(f"{mdir} has no fold models; re-run: python scripts/08_train_cnn.py --cv {args.cv}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, ck = {}, None
    for p in sorted(mdir.glob("fold_*.pt")):
        m, ck_k = cnn.load_checkpoint(p, device)
        models[int(p.stem.split("_")[1])] = m
        ck = ck or ck_k
    fold_of = pd.read_csv(folds_csv).set_index("field_uid").test_fold.to_dict()
    fieldpred = pd.read_csv(fp_csv)

    lines = args.lines or (fieldpred.groupby("line_id").truth.nunique().sort_values(ascending=False)
                           .head(args.top).index.tolist())
    hdrs = {h.name.split("_")[0]: h for h in Path(cfg["paths"]["flights_dir"]).rglob("*_img.hdr")
            if "_corr_" in h.name or "_rfl_" in h.name}
    out_dir = Path(cfg["paths"]["figures_dir"]) / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for line in lines:
        if line not in hdrs:
            print(f"{line}: cube not found, skipped")
            continue
        out = line_map(cfg, hdrs[line], args.cv, fold_of, fieldpred, models, ck, device, args.inset_size, out_dir)
        if out:
            print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
