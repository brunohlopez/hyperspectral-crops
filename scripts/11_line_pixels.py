"""Every in-field pixel of a flight line: out-of-fold CNN prediction + per-pixel indicators.

python scripts/11_line_pixels.py                         # every line with processed pixels (minus exclude_lines)
python scripts/11_line_pixels.py --lines ang20180922t192226

For each pixel 10 m inside an i15 field whose crop is modeled, using the fold model that never saw
that field (models/cnn_<cv>/fold_<k>.pt):
  pred, conf, p_truth     CNN's crop, its probability, and the probability it gives the i15 crop
  ndvi                    (800-670)/(800+670)          green biomass
  ndre                    (790-720)/(790+720)          red-edge chlorophyll, less saturated than NDVI
  pri                     (530-570)/(530+570)          photochemical reflectance, responds to stress
  ndwi                    (860-1240)/(860+1240)        canopy water (Gao 1996)
  bright                  mean reflectance
  angle_crop              spectral angle (deg) to the median spectrum of the pixel's i15 crop
  angle_field             spectral angle (deg) to the median spectrum of its own field
  dist_edge               distance (m) to the field boundary (unbuffered i15 polygon)
Outputs in data/interim/line_pixels/:
  <line>_pixels.parquet   one row per pixel
  <line>_fields.parquet   one row per field: pixel agreement, field vote over ALL pixels, indicators,
                          clumping of disagreeing pixels (0 = scattered like noise, 1 = solid blocks)
  <line>_spectra.npz      a sample of up to ~800 spectra per field (trimmed bands), linked by row
  <line>_rasters.npz      the same results as images in the cube's pixel grid (for maps and the flyover)
and data/processed/crop_library.parquet: median / 25th / 75th percentile spectrum per crop.
"""
from __future__ import annotations

import torch  # before numpy/pandas (Windows DLL order)

import argparse
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import convolve, distance_transform_edt

from aviris_io import footprint, load_cube, resample_matrix
from config import ROOT, band_columns, excluded_lines, line_files, load_config, wavelength_grid, cnn_dir
from extract import _usable_native_bands
from i15 import CA_ALBERS, labeled_fields


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cnn = _load("cnn", "08_train_cnn.py")
exp = cnn.exp


def angle_deg(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Spectral angle between each row of X and the matching row of ref (degrees)."""
    num = (X * ref).sum(1)
    den = np.linalg.norm(X, axis=1) * np.linalg.norm(ref, axis=1)
    return np.degrees(np.arccos(np.clip(num / np.clip(den, 1e-9, None), -1, 1))).astype(np.float32)


def nd(a, b):
    return ((a - b) / np.clip(a + b, 1e-6, None)).astype(np.float32)


def crop_library(cfg, bands, out: Path) -> pd.DataFrame:
    """Rebuilt on every run, so it always matches the lines currently in use."""
    print("Building the crop spectral library (300 px per field) ...", flush=True)
    df = exp.load(Path(cfg["paths"]["processed_dir"]) / "pixels", 300, 42)
    g = df.groupby("model_class")[bands]
    lib = pd.concat({"median": g.median(), "q25": g.quantile(0.25), "q75": g.quantile(0.75)}, names=["stat"])
    lib = lib.reset_index().rename(columns={"model_class": "crop"})
    lib.to_parquet(out, index=False)
    return lib


def process_line(cfg, hdr, models, ck, fold_of, lib, device, out_dir) -> None:
    t0 = time.time()
    cube = load_cube(hdr)
    classes = list(ck["classes"])
    bands = list(ck["bands"])
    grid = wavelength_grid(cfg)
    gcols = band_columns(grid)
    sel = [gcols.index(b) for b in bands]
    wl = np.array([int(b[3:]) for b in bands], dtype=float)
    idx = {w: gcols.index(f"wl_{w:04d}") for w in (530, 570, 670, 720, 790, 800, 860, 1240)}
    usable = _usable_native_bands(cube, cfg)
    Wn = np.nan_to_num(resample_matrix(cube.wavelengths, grid, usable), nan=0.0).T
    lo, hi = cfg["extraction"]["reflectance_range"]
    min_mean = cfg["extraction"]["min_mean_reflectance"]
    lib_med = lib[lib.stat == "median"].set_index("crop")[bands]

    # field medians from the line's training table (up to 2,000 px per field)
    proc = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "pixels" / f"{cube.line_id}.parquet",
                           columns=["field_uid"] + bands)
    field_med = proc.groupby("field_uid")[bands].median()
    del proc

    fields = labeled_fields(cfg, cube.year)
    with cube.open() as ds:
        H, W = ds.height, ds.width
        px_m = float(np.hypot(ds.transform.a, ds.transform.d))
        fp = gpd.GeoSeries([footprint(ds)], crs=ds.crs).to_crs(CA_ALBERS).iloc[0]
        flds = fields.iloc[fields.sindex.query(fp, predicate="intersects")].to_crs(ds.crs).reset_index(drop=True)
        flds["fold"] = flds.field_uid.map(fold_of)
        flds = flds[flds.fold.notna() & flds.model_class.isin(classes)].reset_index(drop=True)
        print(f"{cube.line_id}: {H} x {W} px, {len(flds)} scored fields", flush=True)

        ids_full = rasterize(((g, i + 1) for i, g in enumerate(flds.geometry)), out_shape=(H, W),
                             transform=ds.transform, fill=0, dtype="int32")
        edge = ids_full == 0
        edge[1:] |= ids_full[1:] != ids_full[:-1]
        edge[:-1] |= ids_full[:-1] != ids_full[1:]
        edge[:, 1:] |= ids_full[:, 1:] != ids_full[:, :-1]
        edge[:, :-1] |= ids_full[:, :-1] != ids_full[:, 1:]
        dist = (distance_transform_edt(~edge) * px_m).astype(np.float32)
        del edge

        buf = flds.geometry.buffer(-cfg["extraction"]["inner_buffer_m"])
        ids = rasterize(((g, i + 1) for i, g in enumerate(buf) if g is not None and not g.is_empty),
                        out_shape=(H, W), transform=ds.transform, fill=0, dtype="int32")
        n_dom = np.bincount(ids.ravel(), minlength=len(flds) + 1)[1:]
        keep_p = np.minimum(1.0, 800.0 / np.maximum(n_dom, 1))
        fold_arr = flds.fold.to_numpy().astype(int)
        truth_arr = np.array([classes.index(c) for c in flds.model_class])
        fmed = field_med.reindex(flds.field_uid).to_numpy(np.float32)       # NaN where not in table
        cmed = lib_med.reindex(flds.model_class).to_numpy(np.float32)

        rng = np.random.default_rng(0)
        proba_sum = np.zeros((len(flds), len(classes)), dtype=np.float64)
        parts, spec_parts, spec_rows = [], [], []
        n_rows = 0
        step = cfg["extraction"]["read_block_rows"]
        for start in range(0, H, step):
            h = min(step, H - start)
            rr, cc = np.nonzero(ids[start:start + h])
            if rr.size == 0:
                continue
            c0, c1 = int(cc.min()), int(cc.max()) + 1
            block = ds.read(window=Window(c0, start, c1 - c0, h), out_dtype="float32")
            spec = block[:, rr, cc - c0].T
            del block
            native = spec[:, usable]
            ok = np.isfinite(native).all(1) & (native >= lo).all(1) & (native <= hi).all(1)
            if cube.nodata is not None:
                ok &= ~(spec == cube.nodata).any(1)
            ok &= native.mean(1) >= min_mean
            if not ok.any():
                continue
            rr, cc, spec = rr[ok], cc[ok], spec[ok]
            fidx = ids[start + rr, cc] - 1
            G = np.nan_to_num(spec, nan=0.0) @ Wn          # common 5 nm grid
            X = G[:, sel].astype(np.float32)
            Xc, B, _ = cnn.to_channels(X, wl, ck["stats"])
            P = np.zeros((len(X), len(classes)), dtype=np.float32)
            folds = fold_arr[fidx]
            for k in np.unique(folds):
                m = folds == k
                P[m] = cnn.predict(models[k], torch.from_numpy(Xc[m]).to(device), torch.from_numpy(B[m]).to(device))
            np.add.at(proba_sum, fidx, P)
            tr = truth_arr[fidx]
            fm = fmed[fidx]
            has_fm = np.isfinite(fm).all(1)
            a_field = np.full(len(X), np.nan, dtype=np.float32)
            if has_fm.any():
                a_field[has_fm] = angle_deg(X[has_fm], fm[has_fm])
            parts.append(pd.DataFrame({
                "r": (start + rr).astype(np.int16), "c": cc.astype(np.int16), "fidx": fidx.astype(np.int32),
                "truth": tr.astype(np.uint8), "pred": P.argmax(1).astype(np.uint8),
                "conf": P.max(1), "p_truth": P[np.arange(len(P)), tr],
                "ndvi": nd(G[:, idx[800]], G[:, idx[670]]), "ndre": nd(G[:, idx[790]], G[:, idx[720]]),
                "pri": nd(G[:, idx[530]], G[:, idx[570]]), "ndwi": nd(G[:, idx[860]], G[:, idx[1240]]),
                "bright": X.mean(1), "angle_crop": angle_deg(X, cmed[fidx]), "angle_field": a_field,
                "dist_edge": dist[start + rr, cc]}))
            take = rng.random(len(X)) < keep_p[fidx]
            spec_parts.append(X[take].astype(np.float16))
            spec_rows.append(np.flatnonzero(take) + n_rows)
            n_rows += len(X)
        del ids, dist

    px = pd.concat(parts, ignore_index=True)
    px["agree"] = px.pred == px.truth
    print(f"  {len(px):,} pixels classified, {px.agree.mean():.0%} agree with i15 "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # rasters for maps / flyover
    status = np.zeros((H, W), np.uint8)            # 0 outside, 1 agree, 2 disagree
    status[px.r, px.c] = np.where(px.agree, 1, 2)
    pred_r = np.full((H, W), 255, np.uint8)
    pred_r[px.r, px.c] = px.pred
    truth_r = np.full((H, W), 255, np.uint8)
    truth_r[px.r, px.c] = px.truth
    fidx_r = np.full((H, W), -1, np.int32)
    fidx_r[px.r, px.c] = px.fidx

    # clustering of disagreeing pixels: share of a disagreeing pixel's in-field neighbours that also
    # disagree, divided by the field's overall disagreement rate (1 = random scatter, >1 = patches)
    k3 = np.ones((3, 3), np.float32)
    k3[1, 1] = 0
    dis = (status == 2).astype(np.float32)
    dom = (status > 0).astype(np.float32)
    nb_dis = convolve(dis, k3, mode="constant")
    nb_dom = convolve(dom, k3, mode="constant")
    px["nb_dis"] = (nb_dis[px.r, px.c] / np.clip(nb_dom[px.r, px.c], 1, None)).astype(np.float32)
    del nb_dis, nb_dom, dis, dom

    g = px.groupby("fidx")
    fs = pd.DataFrame({
        "n_px": g.size(), "frac_agree": g.agree.mean(), "mean_conf": g.conf.mean(),
        "ndvi_med": g.ndvi.median(), "ndvi_iqr": g.ndvi.quantile(0.75) - g.ndvi.quantile(0.25),
        "ndre_med": g.ndre.median(), "pri_med": g.pri.median(), "ndwi_med": g.ndwi.median(),
        "angle_field_med": g.angle_field.median(), "angle_crop_med": g.angle_crop.median(),
    })
    dis_nb = px[~px.agree].groupby("fidx").nb_dis.mean()
    rate = 1 - fs.frac_agree
    fs["clustering"] = ((dis_nb.reindex(fs.index) - rate) / (1 - rate)).where(rate < 0.95).clip(-1, 1)
    fs = fs.join(flds[["field_uid", "model_class", "crop_name", "crop_group", "perennial", "fold"]], how="left")
    vote = proba_sum[fs.index.to_numpy()]
    fs["vote"] = [classes[i] for i in vote.argmax(1)]
    fs["vote_share"] = (vote.max(1) / vote.sum(1)).round(4)
    top_wrong = px[~px.agree].groupby("fidx").pred.agg(lambda s: classes[int(s.mode().iloc[0])])
    fs["main_confusion"] = top_wrong.reindex(fs.index)
    fs.insert(0, "line_id", cube.line_id)
    fs = fs.reset_index()

    out_dir.mkdir(parents=True, exist_ok=True)
    px.to_parquet(out_dir / f"{cube.line_id}_pixels.parquet", index=False)
    fs.to_parquet(out_dir / f"{cube.line_id}_fields.parquet", index=False)
    np.savez_compressed(out_dir / f"{cube.line_id}_spectra.npz", spectra=np.concatenate(spec_parts),
                        row=np.concatenate(spec_rows), bands=np.array(bands))
    np.savez_compressed(out_dir / f"{cube.line_id}_rasters.npz", status=status, pred=pred_r, truth=truth_r,
                        fidx=fidx_r, classes=np.array(classes), px_m=px_m)
    fs_ok = (fs.vote == fs.model_class).mean()
    print(f"  {len(fs)} fields: field vote over all pixels {fs_ok:.0%} correct; "
          f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", nargs="*", help="line ids (default: every line with processed pixels)")
    ap.add_argument("--cv", choices=["field", "spatial"], default="field")
    ap.add_argument("--tag", default=None, help="model variant (default: cnn_tag in config.yaml; '' = standard)")
    args = ap.parse_args()
    cfg = load_config()
    mdir = cnn_dir(cfg, args.cv, args.tag)
    print(f"model: {mdir.name}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, ck = {}, None
    for p in sorted(mdir.glob("fold_*.pt")):
        m, c = cnn.load_checkpoint(p, device)
        models[int(p.stem.split("_")[1])] = m
        ck = ck or c
    if not models:
        sys.exit(f"No fold models in {mdir}; run 08_train_cnn.py --cv {args.cv}")
    fold_of = pd.read_csv(mdir / "field_folds.csv").set_index("field_uid").test_fold.to_dict()
    lib = crop_library(cfg, list(ck["bands"]), Path(cfg["paths"]["processed_dir"]) / "crop_library.parquet")
    hdrs = {h.name.split("_")[0]: h for h in Path(cfg["paths"]["flights_dir"]).rglob("*_img.hdr")
            if "_corr_" in h.name or "_rfl_" in h.name}
    out_dir = Path(cfg["paths"]["interim_dir"]) / "line_pixels"
    ex = excluded_lines(cfg)
    all_lines = [f.stem for f in line_files(Path(cfg["paths"]["processed_dir"]) / "pixels", cfg)]
    lines = [l for l in (args.lines or all_lines) if l not in ex]
    for l in set(args.lines or []) & set(ex):
        print(f"{l}: listed under exclude_lines in config.yaml, skipped")
    print(f"{len(lines)} flight lines to classify", flush=True)
    for line in lines:
        if line not in hdrs:
            print(f"{line}: cube not found, skipped")
            continue
        process_line(cfg, hdrs[line], models, ck, fold_of, lib, device, out_dir)


if __name__ == "__main__":
    main()
