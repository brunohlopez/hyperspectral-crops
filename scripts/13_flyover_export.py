"""Export the showcase lines as web layers for the flyover app (flyover/index.html).

python scripts/13_flyover_export.py                  the showcase lines (after 11 and 12)
python scripts/13_flyover_export.py --lines all      every classified line (large: ~6 MB per line)

Each line is rotated 90 degrees so the strip runs left to right (rotated, not mirrored: the scene
keeps its handedness; north is still not up). Per line, in flyover/data/<line>/:
  rgb.jpg        true color, full 3 m resolution
  label.webp     i15 crop of every in-field pixel        (transparent outside the scored fields)
  pred.webp      CNN crop (out-of-fold)
  agree.webp     light = agrees with i15, red = disagrees
  deviation.webp spectral angle to the field's own median spectrum (within-field variability)
  ndvi.webp      NDVI
  fields.json    one record per field: outline, label, vote, agreement, indicators, spectra
  stops.json     tour stops picked from the data, in flight order
plus flyover/data/lines.json, crops.json (names, colors, groups) and library.json (typical spectra).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image
from shapely import affinity

from aviris_io import footprint, load_cube
from config import ROOT, excluded_lines, load_config
from i15 import CA_ALBERS, labeled_fields

# crop colors: memorable where possible (cherry, plum, citrus), grouped by family otherwise
CROP_COLORS = {
    "almonds": "#f47230", "walnuts": "#8c4a1c", "cherries": "#c2185b", "peaches_nectarines": "#ffab76",
    "plums_prunes_apricots": "#7b3fa0", "pistachios": "#b5c934", "pomegranates": "#e0475b",
    "other_deciduous": "#d9a38b", "citrus": "#f2c200", "avocados": "#4f7f2a", "grapes": "#6a4ce2",
    "alfalfa": "#00b894", "pasture_grass": "#7fd6b0", "wheat": "#e8d27c", "other_grain_hay": "#c9b458",
    "corn_sorghum_sudan": "#2f9e44", "cotton": "#f1f3f5", "tomatoes": "#e03131", "potatoes": "#a07850",
    "onions_garlic": "#c0a0e0", "carrots": "#ff922b", "cole_crops": "#74c0fc", "lettuce_leafy": "#a9e34b",
    "melons_squash_cucumbers": "#ffd8a8", "other_truck": "#4dabf7", "flowers_nursery": "#f783ac",
}
AGREE, DISAGREE = (215, 221, 226), (214, 39, 40)
# two flights of the same orchard site (Aug / Sep), a mixed valley line, and a citrus / avocado line
SHOWCASE = ["ang20180821t195454", "ang20180922t192226", "ang20180919t193649", "ang20181010t210049"]


def pretty(c) -> str:
    return str(c).replace("_", " ").capitalize()


def rot(a: np.ndarray) -> np.ndarray:
    """Rotate the cube grid 90 deg counter-clockwise: display x = row, display y = W - col."""
    return np.rot90(a, k=1)


def rgba_from_index(idx_r: np.ndarray, lut: np.ndarray) -> np.ndarray:
    out = np.zeros(idx_r.shape + (4,), np.uint8)
    m = idx_r != 255
    out[m, :3] = lut[idx_r[m]]
    out[m, 3] = 255
    return out


def rgba_from_values(r, c, v, H, W, cmap, vmin, vmax) -> np.ndarray:
    out = np.zeros((H, W, 4), np.uint8)
    cm = matplotlib.colormaps[cmap]
    vv = np.nan_to_num((np.asarray(v, float) - vmin) / (vmax - vmin), nan=0.0)
    out[r, c] = (cm(np.clip(vv, 0, 1)) * 255).astype(np.uint8)
    return out


def save_layer(a, path, lossless=True):
    """WebP keeps the alpha channel and is 5-10x smaller than PNG for these layers."""
    Image.fromarray(np.ascontiguousarray(rot(a))).save(path.with_suffix(".webp"), lossless=lossless,
                                                       quality=90 if not lossless else 80, method=6)


def q(a, nd=3):
    return [None if not np.isfinite(x) else round(float(x), nd) for x in a]


def pick_stops(f: pd.DataFrame, groups: dict, n_max=7) -> list[dict]:
    f = f[f.n_px >= 800].copy()
    f["ok"] = f.vote == f.model_class
    picks = []

    def add(row, kind, text):
        if row is not None and int(row.fidx) not in {p["fidx"] for p in picks}:
            picks.append({"fidx": int(row.fidx), "kind": kind, "text": text})

    for crop in ["cherries", "grapes", "walnuts", "almonds", "citrus", "pistachios", "plums_prunes_apricots"]:
        c = f[f.ok & (f.model_class == crop) & (f.frac_agree >= 0.9)].sort_values("n_px", ascending=False)
        if len(c):
            r = c.iloc[0]
            add(r, "clean", f"{pretty(crop)}: called right. {r.frac_agree:.0%} of its {int(r.n_px):,} pixels agree "
                            f"with i15, field vote {r.vote_share:.0%} {pretty(r.vote)}.")
        if len([p for p in picks if p["kind"] == "clean"]) >= 2:
            break
    same = f[~f.ok & (f.vote.map(groups) == f.model_class.map(groups))].sort_values("vote_share", ascending=False)
    if len(same):
        r = same.iloc[0]
        add(r, "look-alike", f"Look-alike: i15 says {pretty(r.model_class)}, the CNN votes {pretty(r.vote)} "
                             f"({r.vote_share:.0%} of the probability). Same crop family; their spectra overlap.")
    other = f[~f.ok & (f.vote.map(groups) != f.model_class.map(groups)) & (f.vote_share >= 0.55)]
    other = other.sort_values(["vote_share", "n_px"], ascending=False)
    if len(other):
        r = other.iloc[0]
        add(r, "label-check", f"Worth a look: i15 says {pretty(r.model_class)}, but {1 - r.frac_agree:.0%} of pixels "
                              f"look like {pretty(r.vote)}. A model mistake, a mapping error, or a crop change "
                              f"during 2018?")
    patch = f[f.ok & f.frac_agree.between(0.55, 0.92) & (f.clustering >= 0.3)]
    patch = patch.assign(s=patch.clustering * (1 - patch.frac_agree)).sort_values("s", ascending=False)
    for _, r in patch.head(2).iterrows():
        add(r, "patch", f"Patch: {pretty(r.model_class)} field called right, but {1 - r.frac_agree:.0%} of its pixels "
                        f"disagree, and they come in blocks (clumping {r.clustering:.2f}; 0 = noise, 1 = solid). "
                        f"Deviation and NDVI show the patch.")
    return picks[:n_max]


def export_line(cfg, line, d_in: Path, d_out: Path, lib, classes, groups, ranked) -> dict:
    hdr = next(h for h in Path(cfg["paths"]["flights_dir"]).rglob(f"{line}_*_img.hdr"))
    cube = load_cube(hdr)
    ras = np.load(d_in / f"{line}_rasters.npz")
    px = pd.read_parquet(d_in / f"{line}_pixels.parquet")
    fs = pd.read_parquet(d_in / f"{line}_fields.parquet")
    if ranked is not None:
        fs = fs.drop(columns=["clustering"]).merge(
            ranked[ranked.line_id == line][["fidx", "top_reason", "clustering"]], on="fidx", how="left")
    sp = np.load(d_in / f"{line}_spectra.npz")
    out = d_out / line
    out.mkdir(parents=True, exist_ok=True)
    H, W = ras["status"].shape

    # true color, same stretch as 05_scene_preview
    with cube.open() as ds:
        b = [int(np.argmin(np.abs(cube.wavelengths - t))) + 1 for t in (640, 550, 470)]
        rgb = ds.read(b).astype(np.float32)
        inv = ~ds.transform
        fp_native = footprint(ds)
        crs = ds.crs
    valid = (rgb > -9000).all(0) & np.isfinite(rgb).all(0)
    img = np.zeros((H, W, 3), np.uint8)
    for i in range(3):
        lo, hi = np.percentile(rgb[i][valid], [2, 98])
        img[..., i] = (np.clip((rgb[i] - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8 * 255).astype(np.uint8)
    img[~valid] = (17, 17, 17)
    Image.fromarray(np.ascontiguousarray(rot(img))).save(out / "rgb.jpg", quality=88, optimize=True)
    del rgb

    lut = np.array([matplotlib.colors.to_rgb(CROP_COLORS.get(c, "#bdbdbd")) for c in classes]) * 255
    lut = lut.astype(np.uint8)
    save_layer(rgba_from_index(ras["truth"], lut), out / "label")
    save_layer(rgba_from_index(ras["pred"], lut), out / "pred")
    ag = np.zeros((H, W, 4), np.uint8)
    st = ras["status"]
    ag[st == 1] = (*AGREE, 210)
    ag[st == 2] = (*DISAGREE, 255)
    save_layer(ag, out / "agree")
    dev_max = float(np.nanpercentile(px.angle_field, 98))
    r_, c_ = px.r.to_numpy(), px.c.to_numpy()
    save_layer(rgba_from_values(r_, c_, px.angle_field.to_numpy(), H, W, "magma", 0, dev_max), out / "deviation", False)
    save_layer(rgba_from_values(r_, c_, px.ndvi.to_numpy(), H, W, "YlGn", 0.1, 0.9), out / "ndvi", False)

    # field outlines in display coordinates
    fields = labeled_fields(cfg, cube.year)
    fp_al = gpd.GeoSeries([fp_native], crs=crs).to_crs(CA_ALBERS).iloc[0]
    geo = fields.iloc[fields.sindex.query(fp_al, predicate="intersects")].to_crs(crs).set_index("field_uid").geometry
    bands = [str(b) for b in sp["bands"]]
    keep = np.arange(0, len(bands), 2)                       # every 2nd band (10 nm) keeps the JSON small
    S = sp["spectra"].astype(np.float32)[:, keep]
    agree_row = px.agree.to_numpy()[sp["row"]]
    fidx_row = px.fidx.to_numpy()[sp["row"]]
    recs = []
    for _, r in fs.iterrows():
        g = geo.get(r.field_uid)
        if g is None:
            continue
        g = g.intersection(fp_native)
        if g.is_empty:
            continue
        gp = affinity.affine_transform(g, [inv.a, inv.b, inv.d, inv.e, inv.xoff, inv.yoff])  # (col,row)
        gp = affinity.affine_transform(gp, [0, 1, -1, 0, 0, W])                             # -> (row, W-col)
        gp = gp.simplify(0.75)
        parts = gp.geoms if gp.geom_type in ("MultiPolygon", "GeometryCollection") else [gp]
        rings = [np.round(np.asarray(pp.exterior.coords), 1).tolist() for pp in parts if pp.geom_type == "Polygon"]
        m = fidx_row == r.fidx
        a, dsp = S[m & agree_row], S[m & ~agree_row]
        rec = {k: (None if pd.isna(r[k]) else (round(float(r[k]), 4) if isinstance(r[k], (float, np.floating)) else
                                              (int(r[k]) if isinstance(r[k], (int, np.integer)) else str(r[k]))))
               for k in ["fidx", "field_uid", "model_class", "crop_name", "vote", "vote_share", "n_px", "frac_agree",
                         "mean_conf", "ndvi_med", "ndre_med", "ndwi_med", "pri_med", "angle_field_med", "clustering",
                         "main_confusion", "top_reason"] if k in r}
        rec["rings"] = rings
        if len(a) >= 5:
            rec["agree_spec"] = [q(np.nanpercentile(a, p, 0)) for p in (25, 50, 75)]
        if len(dsp) >= 5:
            rec["dis_spec"] = [q(np.nanpercentile(dsp, p, 0)) for p in (25, 50, 75)]
        recs.append(rec)
    (out / "fields.json").write_text(json.dumps(recs, separators=(",", ":")))

    stops = pick_stops(fs, groups)
    cent = {rc["fidx"]: np.mean(np.vstack([np.array(x) for x in rc["rings"]]), 0) for rc in recs if rc["rings"]}
    stops = [dict(s, x=round(float(cent[s["fidx"]][0]), 1), y=round(float(cent[s["fidx"]][1]), 1))
             for s in stops if s["fidx"] in cent]
    stops.sort(key=lambda s: s["x"])
    (out / "stops.json").write_text(json.dumps(stops, indent=1))
    ok = (fs.vote == fs.model_class)
    meta = {"line_id": line, "date": cube.flight_date, "width": int(H), "height": int(W),
            "px_m": float(ras["px_m"]), "n_fields": int(len(fs)), "fields_correct": round(float(ok.mean()), 4),
            "pixels_agree": round(float(px.agree.mean()), 4), "n_pixels": int(len(px)),
            "deviation_max_deg": round(dev_max, 2), "crops": sorted(set(fs.model_class))}
    print(f"{line}: {meta['n_fields']} fields, {meta['fields_correct']:.0%} correct, {len(stops)} stops", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", nargs="*", default=SHOWCASE, help="line ids, or 'all' (default: the showcase lines)")
    args = ap.parse_args()
    cfg = load_config()
    d_in = Path(cfg["paths"]["interim_dir"]) / "line_pixels"
    d_out = ROOT / "flyover" / "data"
    d_out.mkdir(parents=True, exist_ok=True)
    have = sorted(f.name.split("_")[0] for f in d_in.glob("*_rasters.npz"))
    ex = excluded_lines(cfg)
    want = have if args.lines == ["all"] else args.lines
    for l in want:
        if l in ex:
            print(f"{l}: listed under exclude_lines in config.yaml, skipped")
        elif l not in have:
            print(f"{l}: not classified yet (run 11_line_pixels.py), skipped")
    lines = [l for l in want if l in have and l not in ex]
    if not lines:
        sys.exit("No lines to export; run scripts/11_line_pixels.py first")
    classes = [str(c) for c in np.load(d_in / f"{lines[0]}_rasters.npz")["classes"]]
    codes = pd.read_csv(ROOT / "data" / "i15_crop_codes.csv").drop_duplicates("model_class").set_index("model_class")
    groups = codes.crop_group.to_dict()
    ranked_p = Path(cfg["paths"]["figures_dir"]) / "pixels" / "fields_ranked.csv"
    ranked = pd.read_csv(ranked_p) if ranked_p.exists() else None
    lib = pd.read_parquet(Path(cfg["paths"]["processed_dir"]) / "crop_library.parquet")
    bands = [c for c in lib.columns if c.startswith("wl_")]
    keep = bands[::2]
    library = {c: {s: q(lib[(lib.crop == c) & (lib.stat == s)][keep].to_numpy(float)[0]) for s in ("q25", "median", "q75")}
               for c in classes}
    (d_out / "library.json").write_text(json.dumps({"wavelengths": [int(b[3:]) for b in keep], "crops": library},
                                                   separators=(",", ":")))
    (d_out / "crops.json").write_text(json.dumps(
        {c: {"name": pretty(c), "color": CROP_COLORS.get(c, "#bdbdbd"), "group": pretty(groups.get(c, ""))}
         for c in classes}, indent=1))
    metas = [export_line(cfg, ln, d_in, d_out, lib, classes, groups, ranked) for ln in lines]
    model = cfg.get("cnn_tag") or "standard"                    # which CNN the pixel tables came from (see config.yaml)
    for m in metas:
        m["model"] = model
    metas.sort(key=lambda m: m["date"])
    (d_out / "lines.json").write_text(json.dumps(metas, indent=1))
    print(f"wrote {d_out}")


if __name__ == "__main__":
    main()
