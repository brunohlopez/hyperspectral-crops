"""Film layers: other flights over the same ground, put onto one picture for the flyover's films.

python scripts/17_film_layers.py pair --base ang20181005t223055 --other ang20220917t182556
python scripts/17_film_layers.py burn
python scripts/17_film_layers.py timelapse
python scripts/17_film_layers.py fire

The flyover pans across one picture per flight line. A film that compares dates needs every date on
the same picture, so these steps resample other flights onto it by nearest pixel (spectra are never
blended). Every flight here is orthorectified on UTM zone 10N, as AVIRIS-NG's reflectance files over
California are; a pair on different grids is refused.

pair       a later flight over a line already in the flyover (13 and 14 have run on it): its true color,
           NDVI and leaf water, that year's crop map, the robust CNN's crop and agreement for that year
           (cnn_final.pt, which never saw that year), and which fields changed crop. Written next to the
           line's own layers in flyover/data/<base>/ and listed in its view.json under extra_views, with
           stops at fields that changed crop (stop_sets) and that year's field results (score_sets).
           Running 14_flyover_views.py again rewrites view.json: run this again after it.
burn       the Santa Barbara front range flown on 29 Jun 2019 and 31 Jul 2020, before and after the Cave
           Fire (Nov 2019), over the west end of the Thomas Fire scar (Dec 2017): true color, shortwave IR,
           narrow-band burn ratio, leaf water and dry plant matter on both dates, the change in burn ratio,
           and the fire perimeters (data/interim/fire_perimeters.gpkg, from 16_burn_scar_search.py) as
           outlines and stops. A new flyover line for films only, burn_santa_barbara.
timelapse  the same patch of farmland near Los Alamos (Santa Barbara County) on every NASA SHIFT date in
           selected_lines_films.txt that covers it: true color, NDVI and leaf water per date on one grid,
           and the patch's mean NDVI and leaf water per date. A film-only line, timelapse_los_alamos.
fire       one flight over a fire as it burned: the Mosquito Fire on 9 Sep 2022, three days in. True color
           (mostly smoke), shortwave infrared at 2430, 1650 and 1250 nm (longer than smoke particles, so it
           passes through), the fire's own glow as an overlay (pixels whose apparent reflectance at 2430 nm
           tops 0.5 and climbs from 2060 nm), the fire perimeters, and a stop at each fire front with its
           spectrum. A film-only line, fire_mosquito.
Film-only lines are listed in flyover/data/film_lines.json, not lines.json: the app's flight list stays
as it is. Progress in logs/17_film_layers.log.
"""
from __future__ import annotations

import sys

if len(sys.argv) > 1 and sys.argv[1] == "pair" and "--no-cnn" not in sys.argv:
    import torch  # noqa: F401  (first: on this Windows setup torch has to load before numpy and pandas)

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from aviris_io import load_cube, parse_envi_header, resample_matrix  # noqa: E402
from config import ROOT, band_columns, cnn_dir, load_config, wavelength_grid  # noqa: E402

LOG: Path | None = None
VOID = np.array([5, 8, 11], np.float32)            # the app's background, for pixels outside the image
SAME, CHANGED = (215, 221, 226), (255, 200, 87)    # changed-crop layer
AGREE, DISAGREE = (215, 221, 226), (214, 39, 40)   # as 13_flyover_export.py
NBR_RAMP = [[-0.5, "#1c0b08"], [-0.2, "#5e1d10"], [0.0, "#a5532a"], [0.15, "#d9b37a"], [0.3, "#b9cf86"],
            [0.45, "#6fa64a"], [0.6, "#2f7a35"], [0.8, "#0f4a22"]]
DNBR_RAMP = [[-0.6, "#1a9850"], [-0.25, "#91cf60"], [-0.1, "#c7e3a8"], [0.0, "#e9ecef"], [0.1, "#fee08b"],
             [0.27, "#fdae61"], [0.44, "#f46d43"], [0.66, "#d73027"], [0.9, "#a50026"]]


def log(msg: str) -> None:
    print(msg, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fv = module("fv", "14_flyover_views.py")           # ramps, stretch and the line geometry, as the app's views


def nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((a - b) / (a + b)).astype(np.float32)


def hdr_index(cfg: dict) -> dict:
    return {p.name.split("_")[0]: p for p in Path(cfg["paths"]["flights_dir"]).rglob("ang*_img.hdr")
            if "_corr_" in p.name or "_rfl_" in p.name}


def short_date(iso: str) -> str:
    y, m, d = (int(v) for v in iso.split("-"))
    return f"{d} {['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][m - 1]} {y}"


# ----------------------------------------------------------------------------- reading flights
class Src:
    """A reflectance cube, memory-mapped as rows x bands x cols (ENVI BIL, float32), and its map grid."""

    def __init__(self, hdr: Path):
        import rasterio
        self.cube = load_cube(hdr)
        h = parse_envi_header(hdr)
        self.H, self.W, self.NB = int(h["lines"]), int(h["samples"]), int(h["bands"])
        if str(h.get("interleave", "")).lower() != "bil" or str(h.get("data type", "")).strip() != "4":
            raise ValueError(f"{hdr.name}: expected a float32 BIL cube")
        order = ">" if str(h.get("byte order", "0")).strip() == "1" else "<"
        self.mm = np.memmap(self.cube.img_path, dtype=order + "f4", mode="r",
                            offset=int(h.get("header offset", 0) or 0), shape=(self.H, self.NB, self.W))
        with rasterio.open(self.cube.img_path) as ds:
            self.T, self.crs = ds.transform, ds.crs
        self.id, self.wl = self.cube.line_id, self.cube.wavelengths
        self.px_m = float(np.hypot(self.T.a, self.T.d))
        self.date = self.cube.flight_date
        self.time = f"{self.id[12:14]}:{self.id[14:16]}:{self.id[16:18]}"


def source_pixels(Tt, crs, Ht: int, Wt: int, src: Src):
    """For every pixel of a target grid, the source pixel under its centre (row, col) and whether there is one."""
    if src.crs != crs:
        raise ValueError(f"{src.id} is on {src.crs}, the picture on {crs}: not supported")
    A = ~src.T * Tt
    rs, cs = np.empty((Ht, Wt), np.int32), np.empty((Ht, Wt), np.int32)
    col = np.arange(Wt, dtype=np.float64) + 0.5
    for r0 in range(0, Ht, 512):
        row = np.arange(r0, min(Ht, r0 + 512), dtype=np.float64) + 0.5
        C, R = np.meshgrid(col, row)
        rs[r0:r0 + len(row)] = np.floor(A.d * C + A.e * R + A.f)
        cs[r0:r0 + len(row)] = np.floor(A.a * C + A.b * R + A.c)
    ok = (rs >= 0) & (rs < src.H) & (cs >= 0) & (cs < src.W)
    return rs, cs, ok


def gather(src: Src, rs, cs, ok, fn, chunk: int = 128) -> None:
    """fn(target pixel indices (flat), their spectra (n, bands)) for every target pixel on the source,
    reading the source a block of rows at a time and only the blocks that are needed."""
    flat = np.flatnonzero(ok.ravel())
    r = rs.ravel()[flat]
    o = np.argsort(r, kind="stable")
    flat, r = flat[o], r[o]
    c = cs.ravel()[flat]
    edges = np.searchsorted(r, np.arange(0, src.H + chunk, chunk))
    t0, nxt = time.time(), 0.25
    for k, r0 in enumerate(range(0, src.H, chunk)):
        a, b = edges[k], edges[k + 1]
        if a == b:
            continue
        X = np.asarray(src.mm[r0:min(src.H, r0 + chunk)], dtype=np.float32)
        fn(flat[a:b], X[r[a:b] - r0, :, c[a:b]])
        if b / len(flat) >= nxt:
            log(f"    {src.id}: {b / len(flat):4.0%} read ({time.time() - t0:.0f} s)")
            nxt += 0.25


class Views:
    """The per-pixel values behind the views, from one flight's native bands."""

    def __init__(self, wl: np.ndarray):
        n = fv.near
        self.rgb = {"true": [n(wl, 640, 10), n(wl, 550, 10), n(wl, 470, 10)],
                    "cir": [n(wl, 860, 10), n(wl, 650, 10), n(wl, 550, 10)],
                    "swir": [n(wl, 2200, 10), n(wl, 865, 10), n(wl, 650, 10)]}
        self.b = {670: n(wl, 670, 5), 800: n(wl, 800, 5), 860: n(wl, 860, 10), 1240: n(wl, 1240, 10),
                  2030: n(wl, 2030, 10), 2100: n(wl, 2100, 10), 2200: n(wl, 2200, 10), 2210: n(wl, 2210, 10)}

    def values(self, S: np.ndarray, want: tuple) -> dict:
        m = {t: S[:, i].mean(1) for t, i in self.b.items()}
        out = {k: np.stack([S[:, i].mean(1) for i in idx], -1) for k, idx in self.rgb.items() if k in want}
        tr = np.stack([S[:, i].mean(1) for i in self.rgb["true"]], -1)
        out["valid"] = np.isfinite(tr).all(-1) & (tr > -1).all(-1) & (m[2210] > -1)
        out["ndvi"] = nd(m[800], m[670])
        out["water"] = nd(m[860], m[1240])
        out["nbr"] = nd(m[860], m[2200])
        out["cai"] = (100 * (0.5 * (m[2030] + m[2210]) - m[2100])).astype(np.float32)
        return out


class Acc:
    """Target-grid arrays for one flight's view values."""

    def __init__(self, Ht: int, Wt: int, want: tuple):
        self.want = want
        self.a = {k: np.full((Ht, Wt, 3), np.nan, np.float32) for k in want}
        for k in ("ndvi", "water", "nbr", "cai"):
            self.a[k] = np.full((Ht, Wt), np.nan, np.float32)
        self.a["valid"] = np.zeros((Ht, Wt), bool)

    def put(self, idx: np.ndarray, vals: dict) -> None:
        for k, v in vals.items():
            if k in self.a:
                arr = self.a[k]
                if arr.ndim == 3:
                    arr.reshape(-1, 3)[idx] = v
                else:
                    arr.reshape(-1)[idx] = v


def stretch_limits(arrs: list, valids: list, joint: bool, n: int = 400000, seed: int = 0):
    """2-98% limits over the valid pixels of one or more images (per channel, or one for all channels)."""
    rng = np.random.default_rng(seed)
    pools = []
    for a, v in zip(arrs, valids):
        x = a[v]
        if len(x) > n:
            x = x[rng.choice(len(x), n, replace=False)]
        pools.append(x)
    P = np.concatenate(pools)
    P = P[np.isfinite(P).all(1)]
    if joint:
        lo, hi = np.percentile(P, [2, 98])
        return np.full(3, lo), np.full(3, hi)
    return np.percentile(P, 2, axis=0), np.percentile(P, 98, axis=0)


def colour_rgb(a: np.ndarray, valid: np.ndarray, lo, hi, gamma: float) -> np.ndarray:
    img = np.clip((a - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** gamma * 255
    return np.where(valid[..., None] & np.isfinite(a).all(-1, keepdims=True), img, VOID)


def colour_index(v: np.ndarray, valid: np.ndarray, lo: float, hi: float, ramp: list) -> np.ndarray:
    img = fv.ramp_colors(np.clip(np.nan_to_num(v), lo, hi), ramp)
    return np.where((valid & np.isfinite(v))[..., None], img, VOID)


def save_picture(img: np.ndarray, path: Path) -> None:
    """A grid image (rows along track) saved as the flyover's picture: rotated so the rows run left to right."""
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(np.rot90(np.clip(img, 0, 255).astype(np.uint8), 1))).save(
        path, "WEBP", quality=85, method=4)


def save_layer(rgba: np.ndarray, path: Path) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(np.rot90(rgba, 1))).save(path, "WEBP", lossless=True, quality=80, method=6)


def geometry(T, crs, H: int, W: int) -> dict:
    """Track, corners, north and heading in the picture's frame (x = row, y = W - col), as 14_flyover_views.py."""
    from pyproj import Transformer
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def ll(c, r):
        lon, lat = tr.transform(*(T * (c, r)))
        return [round(lat, 6), round(lon, 6)]

    xs = list(range(0, H, 32)) + [H - 1]
    track = [[x, *ll(W / 2, x + 0.5)] for x in xs]
    corners = [ll(W, 0), ll(W, H), ll(0, H), ll(0, 0)]
    c0, r0 = W / 2, H / 2
    x0, y0 = T * (c0, r0)
    ci, ri = ~T * (x0, y0 + 100.0)
    north = float(np.degrees(np.arctan2(ri - r0, ci - c0)))
    return dict(track=track, corners=corners, north_deg=round(north, 2),
                heading_deg=round(fv.bearing(*track[0][1:], *track[-1][1:]), 1),
                px_m=round(float(np.hypot(T.a, T.d)), 3), crs=str(crs))


def rings_in_picture(geom, Tt, Wt: int, tol: float = 0.75) -> list:
    """Polygon rings in picture coordinates (x = row, y = W - col), as 13_flyover_export.py."""
    from shapely import affinity
    inv = ~Tt
    g = affinity.affine_transform(geom, [inv.a, inv.b, inv.d, inv.e, inv.xoff, inv.yoff])   # (col, row)
    g = affinity.affine_transform(g, [0, 1, -1, 0, 0, Wt]).simplify(tol)                      # (row, W - col)
    parts = g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]
    return [np.round(np.asarray(p.exterior.coords), 1).tolist() for p in parts if p.geom_type == "Polygon"]


def band_path(rows: np.ndarray, first: np.ndarray, last: np.ndarray, W: int, step: int = 64) -> list:
    """Where the data lies across the picture, every step pixels along it: [x, y0, y1] (the camera follows its
    middle, since two flights' swaths drift a few degrees apart)."""
    out = []
    for x in range(int(rows.min()), int(rows.max()) + 1, step):
        m = (rows >= x) & (rows < x + step)
        if m.sum() >= step // 4:
            out.append([x + step // 2, float(W - np.median(last[m]) - 1), float(W - np.median(first[m]))])
    if len(out) >= 5:                                                  # a running median over five steps
        a = np.array(out)
        for k in (1, 2):
            a[:, k] = [np.median(a[max(0, i - 2):i + 3, k]) for i in range(len(a))]
        out = a.tolist()
    return [[int(x), round(y0, 1), round(y1, 1)] for x, y0, y1 in out]


def spec_spec(spec: dict, ramp_from: str | None = None, **kw) -> dict:
    """A view's description for view.json's extra_views (the app's colour key)."""
    out = dict(spec)
    if ramp_from:
        base = next(v for v in fv.VIEWS if v["id"] == ramp_from)
        for k in ("lo", "hi", "unit", "ramp", "formula", "note", "hyper"):
            if k in base and k not in out:
                out[k] = base[k]
    out.update(kw)
    return out


D_IN = ROOT / "flyover" / "data"                  # the flyover's data in the repo: read from here, written to --out


def clean(o):
    """JSON the browser can parse: no NaN or infinity, plain numbers."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def dump(path: Path, o, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(o), allow_nan=False, **kw))


def write_film_line(d_out: Path, meta: dict) -> None:
    p = d_out / "film_lines.json"
    lines = json.loads(p.read_text()) if p.exists() else []
    lines = [m for m in lines if m["line_id"] != meta["line_id"]] + [meta]
    dump(p, lines, indent=1)


def lib_index(grid_cols: list) -> tuple[list, np.ndarray]:
    """The app's spectrum wavelengths (library.json) and their columns on the common 5 nm grid."""
    lib_wl = json.loads((D_IN / "library.json").read_text())["wavelengths"]
    return lib_wl, np.array([grid_cols.index(f"wl_{w:04d}") for w in lib_wl])


def median_spec(X: np.ndarray) -> list:
    if len(X) < 5:
        return None
    return [None if not np.isfinite(v) else round(float(v), 4) for v in np.nanmedian(X.astype(np.float32), 0)]


# ----------------------------------------------------------------------------- pair: the same fields, years apart
def cmd_pair(cfg: dict, base_id: str, other_id: str, d_out: Path, no_cnn: bool) -> None:
    import geopandas as gpd
    import pandas as pd
    from rasterio.features import rasterize
    from aviris_io import footprint
    from extract import _usable_native_bands
    from i15 import CA_ALBERS, labeled_fields
    t0 = time.time()
    hdrs = hdr_index(cfg)
    base, other = Src(hdrs[base_id]), Src(hdrs[other_id])
    d_line = d_out / base_id
    view = json.loads((D_IN / base_id / "view.json").read_text())
    lp = Path(cfg["paths"]["interim_dir"]) / "line_pixels"
    ras = np.load(lp / f"{base_id}_rasters.npz")
    classes = [str(c) for c in ras["classes"]]
    truth18, fidx18 = ras["truth"], ras["fidx"]
    Ht, Wt, Tt = base.H, base.W, base.T
    if truth18.shape != (Ht, Wt):
        sys.exit(f"{base_id}: rasters are {truth18.shape}, the cube {Ht} x {Wt}")
    yr, tag = other.cube.year, str(other.cube.year)
    log(f"pair: {base_id} ({base.date}, {base.px_m:.1f} m) <- {other_id} ({other.date}, {other.px_m:.1f} m)")
    rs, cs, ok = source_pixels(Tt, base.crs, Ht, Wt, other)
    log(f"  {ok.mean():.0%} of the {base_id} picture lies under {other_id}")

    # that year's crop map on the base grid: 10 m inside each field whose crop the model knows, as 11_line_pixels
    fields = labeled_fields(cfg, yr)
    with base.cube.open() as ds:
        fp = gpd.GeoSeries([footprint(ds)], crs=ds.crs).to_crs(CA_ALBERS).iloc[0]
    f22 = fields.iloc[fields.sindex.query(fp, predicate="intersects")]
    f22 = f22[f22.model_class.isin(classes)].to_crs(base.crs).reset_index(drop=True)
    buf = f22.geometry.buffer(-cfg["extraction"]["inner_buffer_m"])
    ids22 = rasterize(((g, i + 1) for i, g in enumerate(buf) if g is not None and not g.is_empty),
                      out_shape=(Ht, Wt), transform=Tt, fill=0, dtype="int32")
    truth22 = np.full((Ht, Wt), 255, np.uint8)
    cls_of = np.array([classes.index(c) for c in f22.model_class], np.uint8)
    m = ids22 > 0
    truth22[m] = cls_of[ids22[m] - 1]
    truth22[~ok] = 255
    log(f"  {yr} crop map: {len(f22)} fields of crops the model knows, {(truth22 != 255).sum():,} pixels inside")

    # the model, as 15_new_year_test.py: trained on every 2018 field, used as it is
    grid = wavelength_grid(cfg)
    gcols = band_columns(grid)
    usable = _usable_native_bands(other.cube, cfg)
    Wn = np.nan_to_num(resample_matrix(other.wl, grid, usable), nan=0.0).T
    lo_r, hi_r = cfg["extraction"]["reflectance_range"]
    min_mean = cfg["extraction"]["min_mean_reflectance"]
    lib_wl, lib_cols = lib_index(gcols)
    model = ck = torch = cnn = device = None
    if not no_cnn:
        import torch  # noqa: F811
        cnn = module("cnn", "08_train_cnn.py")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mpath = cnn_dir(cfg, "field") / "cnn_final.pt"
        model, ck = cnn.load_checkpoint(mpath, device)
        if [str(c) for c in ck["classes"]] != classes:
            sys.exit(f"{mpath} has other classes than {base_id}'s rasters")
        bands = list(ck["bands"])
        sel = [gcols.index(b) for b in bands]
        wlm = np.array([int(b[3:]) for b in bands], dtype=float)
        log(f"  model {mpath.parent.name}/{mpath.name} on {device}")

    V = Views(other.wl)
    acc = Acc(Ht, Wt, ("true", "cir"))
    pred22 = np.full((Ht, Wt), 255, np.uint8)
    proba22 = np.zeros((len(f22) + 1, len(classes)), np.float64)       # per field of that year
    n_f18 = int(fidx18.max()) + 1
    proba18 = np.zeros((max(n_f18, 1), len(classes)), np.float64)      # that year's pixels inside each 2018 field
    samples = []                                                       # (2018 field, spectrum on the app's bands)
    rng = np.random.default_rng(0)
    ids_flat, f18_flat = ids22.ravel(), fidx18.ravel()

    def chunk(idx, S):
        acc.put(idx, V.values(S, ("true", "cir")))
        if no_cnn:
            return
        inside = ids_flat[idx] > 0
        if not inside.any():
            return
        idx, S = idx[inside], S[inside]
        native = S[:, usable]
        good = np.isfinite(native).all(1) & (native >= lo_r).all(1) & (native <= hi_r).all(1)
        if other.cube.nodata is not None:
            good &= ~(S == other.cube.nodata).any(1)
        good &= native.mean(1) >= min_mean
        if not good.any():
            return
        idx, S = idx[good], S[good]
        G = np.nan_to_num(S, nan=0.0) @ Wn
        X = G[:, sel].astype(np.float32)
        Xc, B, _ = cnn.to_channels(X, wlm, ck["stats"])
        with torch.no_grad():
            P = cnn.predict(model, torch.from_numpy(Xc).to(device), torch.from_numpy(B).to(device))
        pred22.reshape(-1)[idx] = P.argmax(1).astype(np.uint8)
        np.add.at(proba22, ids_flat[idx], P)
        f18 = f18_flat[idx]
        in18 = f18 >= 0
        if in18.any():
            np.add.at(proba18, f18[in18], P[in18])
            take = in18 & (rng.random(len(idx)) < 0.35)
            if take.any():
                samples.append((f18[take].astype(np.int32), G[take][:, lib_cols].astype(np.float16)))

    log(f"  reading {other_id} ...")
    gather(other, rs, cs, ok, chunk)
    valid = acc.a["valid"]
    # where both flights have data: the camera's band for films (picture x = row, y = W - col)
    from PIL import Image
    pic = np.asarray(Image.open(D_IN / base_id / "views" / "true.webp").convert("RGB"))
    common = ~np.rot90((pic[..., 0] < 16) & (pic[..., 1] < 20) & (pic[..., 2] < 24), -1) & valid
    n_row = common.sum(1)
    band = None
    if n_row.any():
        good = np.flatnonzero(n_row >= 0.5 * np.percentile(n_row[n_row > 0], 90))
        first = common[good].argmax(1)
        last = Wt - 1 - common[good][:, ::-1].argmax(1)
        band = dict(x0=int(good.min()), x1=int(good.max()) + 1, y0=round(float(Wt - np.median(last) - 1), 1),
                    y1=round(float(Wt - np.median(first)), 1))
        band["path"] = band_path(good, first, last, Wt)
        log(f"  both flights: picture x {band['x0']}-{band['x1']}, y {band['y0']}-{band['y1']} of {Ht} x {Wt}")
    tl, th = stretch_limits([acc.a["true"]], [valid], joint=True)
    cl, ch_ = stretch_limits([acc.a["cir"]], [valid], joint=False)
    d_line.joinpath("views").mkdir(parents=True, exist_ok=True)
    save_picture(colour_rgb(acc.a["true"], valid, tl, th, 0.8), d_line / "views" / f"true_{tag}.webp")
    save_picture(colour_rgb(acc.a["cir"], valid, cl, ch_, 0.9), d_line / "views" / f"cir_{tag}.webp")
    sv = {v["id"]: v for v in fv.VIEWS}
    save_picture(colour_index(acc.a["ndvi"], valid, sv["ndvi"]["lo"], sv["ndvi"]["hi"], sv["ndvi"]["ramp"]),
                 d_line / "views" / f"ndvi_{tag}.webp")
    save_picture(colour_index(acc.a["water"], valid, sv["water"]["lo"], sv["water"]["hi"], sv["water"]["ramp"]),
                 d_line / "views" / f"water_{tag}.webp")

    import matplotlib.colors as mcolors
    crops_json = json.loads((D_IN / "crops.json").read_text())
    lut = np.array([np.array(mcolors.to_rgb(crops_json.get(c, {}).get("color", "#bdbdbd"))) * 255 for c in classes],
                   np.uint8)

    def crop_layer(r: np.ndarray) -> np.ndarray:
        out = np.zeros((Ht, Wt, 4), np.uint8)
        k = r != 255
        out[k, :3] = lut[r[k]]
        out[k, 3] = 255
        return out

    label_px = truth22 if no_cnn else np.where(pred22 != 255, truth22, 255).astype(np.uint8)   # as 13: the pixels scored
    save_layer(crop_layer(label_px), d_line / f"label_{tag}.webp")
    when = short_date(other.date)
    extra = [
        spec_spec({"id": f"true_{tag}", "kind": "rgb", "name": f"True color, {yr}", "file": f"views/true_{tag}.webp",
                   "ruler": "true"},
                  formula=f"R 640 · G 550 · B 470 nm, {when}", note="The same ground on the later flight."),
        spec_spec({"id": f"cir_{tag}", "kind": "rgb", "name": f"Color infrared, {yr}", "file": f"views/cir_{tag}.webp",
                   "ruler": "cir"},
                  formula=f"R 860 · G 650 · B 550 nm, {when}", note="Healthy plants show red."),
        spec_spec({"id": f"ndvi_{tag}", "kind": "index", "name": f"NDVI, {yr}", "file": f"views/ndvi_{tag}.webp",
                   "ruler": "ndvi"},
                  ramp_from="ndvi"),
        spec_spec({"id": f"water_{tag}", "kind": "index", "name": f"Leaf water, {yr}", "file": f"views/water_{tag}.webp",
                   "ruler": "water"},
                  ramp_from="water"),
        {"id": f"label_{tag}", "kind": "crop", "name": f"Crop map, {yr}", "file": f"label_{tag}.webp",
         "formula": f"California DWR i15 crop mapping (Land IQ), {yr}", "base": f"true_{tag}",
         "note": f"The state's {yr} map, on the later flight's picture.",
         "crops": sorted({classes[i] for i in np.unique(truth22[truth22 != 255])})},
    ]
    for e in extra:
        e.update(date=other.date, time_utc=other.time)

    # which fields changed crop: the 2018 map against that year's, pixel by pixel and field by field
    both = (truth18 != 255) & (truth22 != 255)
    chg = np.zeros((Ht, Wt, 4), np.uint8)
    chg[both & (truth18 == truth22)] = (*SAME, 200)
    chg[both & (truth18 != truth22)] = (*CHANGED, 255)
    save_layer(chg, d_line / f"change_{tag}.webp")
    fs = pd.read_parquet(lp / f"{base_id}_fields.parquet").set_index("fidx")
    f_both = fidx18[both]
    n18 = np.bincount(fidx18[fidx18 >= 0], minlength=n_f18)
    nb = np.bincount(f_both, minlength=n_f18)
    rows, t22_both = [], truth22[both]
    for f in np.flatnonzero(nb):
        t22 = np.bincount(t22_both[f_both == f], minlength=len(classes))
        if f not in fs.index:
            continue
        rows.append(dict(fidx=int(f), crop18=fs.loc[f, "model_class"], crop22=classes[int(t22.argmax())],
                         cover=nb[f] / max(n18[f], 1), n18=int(n18[f]), n_px=int(fs.loc[f, "n_px"])))
    ch = pd.DataFrame(rows, columns=["fidx", "crop18", "crop22", "cover", "n18", "n_px"])
    comp = ch[ch.cover >= 0.5] if len(ch) else ch
    n_comp = len(comp)
    n_changed = int((comp.crop18 != comp.crop22).sum()) if n_comp else 0
    log(f"  {n_changed} of {n_comp} fields mapped both years changed crop")
    extra.append({"id": f"change_{tag}", "kind": "agree", "name": "Changed crop", "file": f"change_{tag}.webp",
                  "formula": f"i15 crop map {base.cube.year} against {yr}, pixel by pixel", "base": f"true_{tag}",
                  "keys": [["#ffc857", f"Different crop in {yr}"], ["#d7dde2", "Same crop"]],
                  "summary": f"{n_changed} of {n_comp} fields mapped both years changed crop",
                  "note": "Gold where the crop map's crop differs between the two years.",
                  "date": other.date, "time_utc": other.time})

    stats = dict(fields_both=n_comp, fields_changed=n_changed)
    stop_sets, score_sets = {}, {}
    if not no_cnn:
        status22 = np.zeros((Ht, Wt), np.uint8)
        k = (pred22 != 255) & (truth22 != 255)
        status22[k & (pred22 == truth22)] = 1
        status22[k & (pred22 != truth22)] = 2
        save_layer(crop_layer(pred22), d_line / f"pred_{tag}.webp")
        ag = np.zeros((Ht, Wt, 4), np.uint8)
        ag[status22 == 1] = (*AGREE, 210)
        ag[status22 == 2] = (*DISAGREE, 255)
        save_layer(ag, d_line / f"agree_{tag}.webp")
        # that year's fields: the vote is the mean probability of their pixels, as everywhere else
        n22 = np.bincount(ids22[k].ravel(), minlength=len(f22) + 1)
        rr, cc = np.nonzero(k)
        cx = np.bincount(ids22[k], weights=rr, minlength=len(f22) + 1) / np.maximum(n22, 1)
        res = []
        for j in range(1, len(f22) + 1):
            if n22[j] < 20:
                continue
            vote = int(proba22[j].argmax())
            res.append(dict(x=round(float(cx[j]), 1), ok=bool(classes[vote] == f22.model_class.iloc[j - 1])))
        res.sort(key=lambda d: d["x"])
        right = sum(d["ok"] for d in res)
        px_agree = float((status22 == 1).sum() / max(k.sum(), 1))
        score_sets[tag] = res
        stats.update(fields_scored=len(res), fields_right=right, pixels_agree=round(px_agree, 4))
        log(f"  {yr}: {right} of {len(res)} fields voted right, {px_agree:.0%} of pixels agree")
        extra += [
            {"id": f"pred_{tag}", "kind": "crop", "name": f"Model crop, {yr}", "file": f"pred_{tag}.webp", "ruler": "pred",
             "formula": f"the 2018-trained robust 1D-CNN on the {yr} spectra", "base": f"true_{tag}",
             "note": f"What the model, which never saw {yr}, calls each pixel.",
             "crops": sorted(classes[i] for i, n in enumerate(np.bincount(pred22[k], minlength=len(classes)))
                             if n >= 0.025 * k.sum()), "date": other.date, "time_utc": other.time},
            {"id": f"agree_{tag}", "kind": "agree", "name": f"Agreement, {yr}", "file": f"agree_{tag}.webp", "ruler": "agree",
             "formula": f"model crop = {yr} crop map, pixel by pixel", "base": f"true_{tag}",
             "summary": f"{px_agree:.0%} of pixels agree, {right} of {len(res)} fields voted right",
             "note": "Light where the model agrees with that year's map, red where it does not.",
             "date": other.date, "time_utc": other.time},
        ]
        # stops: big fields that changed crop, with both years' spectra and what the model called them
        if samples:
            sf = np.concatenate([s[0] for s in samples])
            sx = np.concatenate([s[1] for s in samples])
        else:
            sf, sx = np.zeros(0, np.int32), np.zeros((0, len(lib_wl)), np.float16)
        sp = np.load(lp / f"{base_id}_spectra.npz")
        px_fidx = pd.read_parquet(lp / f"{base_id}_pixels.parquet", columns=["fidx"]).fidx.to_numpy()
        s18_f = px_fidx[sp["row"]]
        b18 = [str(b) for b in sp["bands"]]
        s18_cols = np.array([b18.index(f"wl_{w:04d}") for w in lib_wl])
        recs = json.loads((D_IN / base_id / "fields.json").read_text())
        cen = {r["fidx"]: np.mean(np.vstack([np.array(x) for x in r["rings"]]), 0) for r in recs if r.get("rings")}
        cand = ch[(ch.cover >= 0.6) & (ch.crop18 != ch.crop22) & (ch.n_px >= 800)].sort_values("n_px", ascending=False)
        stops = []
        for r in cand.itertuples():
            if r.fidx not in cen or proba18[r.fidx].sum() == 0:
                continue
            vote = int(proba18[r.fidx].argmax())
            in_f = k & (fidx18 == r.fidx)
            stops.append(dict(
                fidx=int(r.fidx), kind="change", view=f"change_{tag}", x=round(float(cen[r.fidx][0]), 1),
                y=round(float(cen[r.fidx][1]), 1),
                crop18=r.crop18, crop22=r.crop22, vote22=classes[vote],
                share22=round(float(proba18[r.fidx].max() / proba18[r.fidx].sum()), 4),
                agree22=round(float((pred22[in_f] == truth22[in_f]).mean()), 4) if in_f.any() else None,
                year18=base.cube.year, year22=yr, date18=base.date, date22=other.date,
                ndvi18=round(float(fs.loc[r.fidx, "ndvi_med"]), 3),
                ndvi22=round(float(np.nanmedian(acc.a["ndvi"][fidx18 == r.fidx])), 3),
                spec18=median_spec(sp["spectra"][s18_f == r.fidx][:, s18_cols]),
                spec22=median_spec(sx[sf == r.fidx])))
            if len(stops) >= 8:
                break
        stops.sort(key=lambda s: s["x"])
        stop_sets[f"change_{tag}"] = stops
        log(f"  {len(stops)} change stops: " + ", ".join(f"{s['crop18']} -> {s['crop22']}" for s in stops))

    view["extra_views"] = [e for e in view.get("extra_views", []) if not e["id"].endswith("_" + tag)] + extra
    view.setdefault("stop_sets", {}).update(stop_sets)
    view.setdefault("score_sets", {}).update(score_sets)
    view.setdefault("pairs", {})[tag] = dict(line=other_id, date=other.date, time_utc=other.time,
                                             px_m=round(other.px_m, 2), band=band, **stats)
    dump(d_line / "view.json", view, indent=1)
    log(f"  wrote {d_line} in {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------------------- burn: before and after a fire
def cmd_burn(cfg: dict, d_out: Path, base_id: str, other_id: str, lon: tuple, line_name: str) -> None:
    import geopandas as gpd
    import pandas as pd
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import rasterize
    from shapely.geometry import Polygon
    t0 = time.time()
    hdrs = hdr_index(cfg)
    after, before = Src(hdrs[base_id]), Src(hdrs[other_id])
    if before.date > after.date:
        after, before = before, after
    base = after
    log(f"burn: {before.id} ({before.date}) and {after.id} ({after.date}), on the {base.id} grid, lon {lon}")
    tr = Transformer.from_crs(base.crs, "EPSG:4326", always_xy=True)
    rows = np.arange(0, base.H, 8)
    lons = np.array([tr.transform(*(base.T * (base.W / 2, r + 0.5)))[0] for r in rows])
    inside = rows[(lons >= min(lon)) & (lons <= max(lon))]
    if not len(inside):
        sys.exit(f"{base.id} does not reach longitudes {lon}")
    r0, r1 = int(inside.min()), int(inside.max()) + 8
    Tt, Ht, Wt = base.T * Affine.translation(0, r0), r1 - r0, base.W
    log(f"  rows {r0}-{r1} of {base.H}: {Ht * base.px_m / 1000:.1f} km at {base.px_m:.1f} m")

    # fire perimeters that burned before the second flight, on the picture
    fires = gpd.read_file(Path(cfg["paths"]["interim_dir"]) / "fire_perimeters.gpkg")
    frame = Polygon([Tt * (0, 0), Tt * (Wt, 0), Tt * (Wt, Ht), Tt * (0, Ht)])
    fires = fires.to_crs(base.crs)
    fires = fires[fires.intersects(frame)].copy()
    for col in ("ALARM_DATE", "CONT_DATE"):
        d = pd.to_datetime(fires[col], errors="coerce")
        fires[col] = d.dt.tz_convert(None) if getattr(d.dt, "tz", None) is not None else d
    fires = fires[fires.ALARM_DATE < pd.Timestamp(after.date)].sort_values("ALARM_DATE").reset_index(drop=True)
    fires["in_frame"] = fires.geometry.intersection(frame)
    fires = fires[gpd.GeoSeries(fires["in_frame"], crs=base.crs).area > 1e6].reset_index(drop=True)                     # at least 1 km2 in the picture
    fire_id = rasterize(((g, i + 1) for i, g in enumerate(fires.geometry)), out_shape=(Ht, Wt), transform=Tt,
                        fill=0, dtype="int32") if len(fires) else np.zeros((Ht, Wt), np.int32)
    log("  fires in the picture: " + ", ".join(f"{r.FIRE_NAME} {r.YEAR_} ({r.in_frame.area / 1e6:.0f} km2)"
                                             for r in fires.itertuples()))

    grid = wavelength_grid(cfg)
    gcols = band_columns(grid)
    lib_wl, lib_cols = lib_index(gcols)
    from extract import _usable_native_bands
    accs, samples = {}, {}
    for src in (before, after):
        rs, cs, ok = source_pixels(Tt, base.crs, Ht, Wt, src)
        V = Views(src.wl)
        acc = Acc(Ht, Wt, ("true", "swir"))
        Wn = np.nan_to_num(resample_matrix(src.wl, grid, _usable_native_bands(src.cube, cfg)), nan=0.0).T
        fid_flat = fire_id.ravel()
        rng = np.random.default_rng(1)
        smp = []

        def chunk(idx, S, acc=acc, V=V, Wn=Wn, fid_flat=fid_flat, rng=rng, smp=smp):
            vals = V.values(S, ("true", "swir"))
            acc.put(idx, vals)
            f = fid_flat[idx]
            take = (f > 0) & vals["valid"] & (rng.random(len(idx)) < 0.25)
            if take.any():
                G = np.nan_to_num(S[take], nan=0.0) @ Wn
                smp.append((f[take], G[:, lib_cols].astype(np.float16)))

        log(f"  reading {src.id} ({ok.mean():.0%} of the picture) ...")
        gather(src, rs, cs, ok, chunk)
        accs[src.id] = acc
        samples[src.id] = smp
        del rs, cs, ok

    A, B = accs[before.id].a, accs[after.id].a
    tl, th = stretch_limits([A["true"], B["true"]], [A["valid"], B["valid"]], joint=True)
    sl, sh = stretch_limits([A["swir"], B["swir"]], [A["valid"], B["valid"]], joint=False)
    sv = {v["id"]: v for v in fv.VIEWS}
    views_dir = d_out / line_name / "views"
    extra = []
    for src, a in ((before, A), (after, B)):
        y, when = src.date[:4], short_date(src.date)
        save_picture(colour_rgb(a["true"], a["valid"], tl, th, 0.8), views_dir / f"true_{y}.webp")
        save_picture(colour_rgb(a["swir"], a["valid"], sl, sh, 0.9), views_dir / f"swir_{y}.webp")
        save_picture(colour_index(a["nbr"], a["valid"], -0.5, 0.8, NBR_RAMP), views_dir / f"nbr_{y}.webp")
        save_picture(colour_index(a["water"], a["valid"], sv["water"]["lo"], sv["water"]["hi"], sv["water"]["ramp"]),
                     views_dir / f"water_{y}.webp")
        save_picture(colour_index(a["cai"], a["valid"], -3, 5, sv["residue"]["ramp"]), views_dir / f"cai_{y}.webp")
        d = dict(date=src.date, time_utc=src.time)
        extra += [
            dict(id=f"true_{y}", kind="rgb", name=f"True color, {y}", file=f"views/true_{y}.webp", ruler="true",
                 formula=f"R 640 · G 550 · B 470 nm, {when}", note="As your eye would see it from the plane.", **d),
            dict(id=f"swir_{y}", kind="rgb", name=f"Shortwave IR, {y}", file=f"views/swir_{y}.webp", ruler="swir",
                 formula=f"R 2200 · G 865 · B 650 nm, {when}",
                 note="Living plants green, burned and bare ground red-brown.", **d),
            dict(id=f"nbr_{y}", kind="index", name=f"Burn ratio, {y}", file=f"views/nbr_{y}.webp", hyper=True, ruler="nbr",
                 formula="NBR = (R860 − R2200) / (R860 + R2200)", lo=-0.5, hi=0.8, unit="", ramp=NBR_RAMP,
                 note="Green, leafy plants reflect near infrared and absorb at 2,200 nm; char and ash do the "
                      "opposite, so the ratio drops where fire passed. Two 20 nm bands here.", **d),
            dict(id=f"water_{y}", kind="index", name=f"Leaf water, {y}", file=f"views/water_{y}.webp", ruler="water",
                 **{k: sv["water"][k] for k in ("formula", "lo", "hi", "unit", "ramp", "note", "hyper")}, **d),
            dict(id=f"cai_{y}", kind="index", name=f"Dry plant matter, {y}", file=f"views/cai_{y}.webp", hyper=True,
                 ruler="residue",
                 formula="CAI = 100 · (½(R2030 + R2210) − R2100)", lo=-3, hi=5, unit="", ramp=sv["residue"]["ramp"],
                 note="Cellulose in dry stems, litter and dead wood absorbs at 2,100 nm: the fuel. Fire burns it "
                      "away, so a fresh scar reads near zero.", **d),
        ]
    both = A["valid"] & B["valid"]
    dnbr = np.where(both, A["nbr"] - B["nbr"], np.nan).astype(np.float32)
    # the two flights are a year and a month apart: take out the change the season alone made, the median
    # change outside every fire scar (the dNBR offset of Key and Benson's FIREMON protocol)
    unburned = both & (fire_id == 0)
    offset = float(np.nanmedian(dnbr[unburned])) if unburned.sum() > 1000 else 0.0
    dnbr -= offset
    log(f"  dNBR offset (median change outside the scars): {offset:+.3f}")
    ov = np.zeros((Ht, Wt, 4), np.uint8)
    cols = fv.ramp_colors(np.clip(np.nan_to_num(dnbr), -0.6, 0.9), DNBR_RAMP).astype(np.uint8)
    mag = np.abs(np.nan_to_num(dnbr))
    show = both & (mag >= 0.1)
    ov[show, :3] = cols[show]
    ov[show, 3] = (60 + 175 * np.clip((mag[show] - 0.1) / 0.17, 0, 1)).astype(np.uint8)   # faint at 0.1, solid from 0.27
    save_layer(ov, d_out / line_name / "dnbr.webp")
    span = f"{short_date(before.date)} to {short_date(after.date)}"
    extra.append(dict(id="dnbr", kind="index", overlay=True, name="Burn ratio change", file="dnbr.webp",
                      base=f"true_{after.date[:4]}", formula=f"dNBR = NBR {before.date[:4]} − NBR {after.date[:4]}",
                      date=after.date, time_utc=after.time, ramp=DNBR_RAMP, lo=-0.6, hi=0.9, unit="", hyper=True,
                      span=span, offset=round(offset, 3), ruler="nbr",
                      note="Warm colours where the burn ratio fell (USGS severity: 0.1 low, 0.27 moderate, 0.66 "
                           "high), green where plants grew back, fading in from 0.1 to solid at 0.27. The season's own change "
                           f"between the flights, {offset:+.2f} outside the scars, is taken out; ground that changed "
                           "less than 0.1 is left clear."))

    # per fire: dates, burn-ratio change and the spectra before and after, for the stops
    recs, stops = [], []
    S0 = (np.concatenate([s[0] for s in samples[before.id]]), np.concatenate([s[1] for s in samples[before.id]])) \
        if samples[before.id] else None
    S1 = (np.concatenate([s[0] for s in samples[after.id]]), np.concatenate([s[1] for s in samples[after.id]])) \
        if samples[after.id] else None
    for i, r in enumerate(fires.itertuples(), start=1):
        inside_px = (fire_id == i) & both
        if inside_px.sum() < 200:
            continue
        dd = dnbr[inside_px]
        start = r.ALARM_DATE
        months = lambda d: round((pd.Timestamp(d) - start).days / 30.44, 1)  # noqa: E731
        between = pd.Timestamp(before.date) <= start
        rings = rings_in_picture(r.geometry.intersection(frame), Tt, Wt, tol=1.5)
        if not rings:
            continue
        name = str(r.FIRE_NAME).strip().title()
        rec = dict(fidx=i, field_uid=f"{name} {r.YEAR_}", kind="fire", name=f"{name} Fire", year=int(r.YEAR_),
                   started=start.strftime("%Y-%m-%d"), acres=round(float(r.GIS_ACRES)),
                   km2_in_view=round(float(inside_px.sum() * base.px_m ** 2 / 1e6), 1),
                   months_before=months(before.date), months_after=months(after.date), between=bool(between),
                   dnbr_med=round(float(np.median(dd)), 3), burned=round(float((dd >= 0.1).mean()), 3),
                   regrowth=round(float((dd <= -0.1).mean()), 3),
                   ndvi_before=round(float(np.nanmedian(A["ndvi"][inside_px])), 3),
                   ndvi_after=round(float(np.nanmedian(B["ndvi"][inside_px])), 3),
                   date_before=before.date, date_after=after.date, rings=rings,
                   spec_before=median_spec(S0[1][S0[0] == i]) if S0 else None,
                   spec_after=median_spec(S1[1][S1[0] == i]) if S1 else None)
        recs.append(rec)
        c = np.mean(np.vstack([np.array(x) for x in rings]), 0)
        rr, cc = np.nonzero(inside_px)
        stops.append(dict(fidx=i, kind="fire", view="dnbr", x=round(float(rr.mean()), 1), y=round(float(Wt - cc.mean()), 1)))
        log(f"  {rec['name']} {rec['year']}: {rec['km2_in_view']} km2 in view, {'between' if between else 'before'}"
            f" the flights, dNBR median {rec['dnbr_med']}, {rec['burned']:.0%} burned, {rec['regrowth']:.0%} regrowth")
        del c
    stops.sort(key=lambda s: s["x"])
    d_line = d_out / line_name
    dump(d_line / "fields.json", recs, separators=(",", ":"))
    dump(d_line / "stops.json", stops, indent=1)
    lat_lon = geometry(Tt, base.crs, Ht, Wt)
    view = dict(line=line_name, date=after.date, time_utc=after.time, rows=Ht, cols=Wt,
                picture=dict(w=Ht, h=Wt, rotation="rows run left to right, as in 13"),
                county="Santa Barbara", title="Santa Barbara County, California",
                views={"true": f"views/true_{after.date[:4]}.webp"}, extra_views=extra,
                flights=[dict(line=s.id, date=s.date, time_utc=s.time, px_m=round(s.px_m, 2)) for s in (before, after)],
                **lat_lon)
    dump(d_line / "view.json", view, indent=1)
    write_film_line(d_out, dict(line_id=line_name, date=after.date, width=int(Ht), height=int(Wt),
                                px_m=round(base.px_m, 2), n_fields=len(recs), fields_correct=None, pixels_agree=None,
                                n_pixels=int(both.sum()), crops=[], model="", count_label="Fire scars",
                                film_only=True, flights=[before.id, after.id]))
    log(f"  wrote {d_line} in {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------------------- timelapse: one patch, many dates
def cmd_timelapse(cfg: dict, d_out: Path, lines: list, center: tuple, size_km: tuple, px: float,
                  line_name: str) -> None:
    import geopandas as gpd
    from affine import Affine
    from pyproj import Transformer
    from rasterio.features import rasterize  # noqa: F401
    from shapely.geometry import Polygon
    t0 = time.time()
    hdrs = hdr_index(cfg)
    srcs = [Src(hdrs[l]) for l in lines if l in hdrs]
    missing = [l for l in lines if l not in hdrs]
    if missing:
        log(f"  not downloaded, skipped: {', '.join(missing)}")
    crs = srcs[0].crs
    x0, y0 = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(center[1], center[0])
    covering = []
    for s in srcs:
        c, r = ~s.T * (x0, y0)
        if 0 <= c < s.W and 0 <= r < s.H:
            covering.append(s)
        else:
            log(f"  {s.id} ({s.date}) does not cover the patch centre, skipped")
    srcs = sorted(covering, key=lambda s: s.date)
    # the grid: the first flight's axes (rows along track), px metres, centred on the patch
    T0 = srcs[0].T
    u = np.array([T0.a, T0.d]) / np.hypot(T0.a, T0.d)          # along a row (col increases)
    v = np.array([T0.b, T0.e]) / np.hypot(T0.b, T0.e)          # down the line (row increases)
    Ht, Wt = int(round(size_km[0] * 1000 / px)), int(round(size_km[1] * 1000 / px))
    o = np.array([x0, y0]) - u * Wt * px / 2 - v * Ht * px / 2
    Tt = Affine(u[0] * px, v[0] * px, o[0], u[1] * px, v[1] * px, o[1])
    log(f"timelapse: {len(srcs)} dates, {Ht} x {Wt} px at {px} m ({size_km[0]} x {size_km[1]} km)")

    accs = []
    for s in srcs:
        rs, cs, ok = source_pixels(Tt, crs, Ht, Wt, s)
        V, acc = Views(s.wl), Acc(Ht, Wt, ("true",))
        gather(s, rs, cs, ok, lambda idx, S, acc=acc, V=V: acc.put(idx, V.values(S, ("true",))))
        accs.append(acc)
        log(f"  {s.date}: {acc.a['valid'].mean():.0%} of the patch")
    common = np.logical_and.reduce([a.a["valid"] for a in accs])
    # trim to where every date has data: peel off the edge row or column with the most gaps until almost none are left
    ra, rb, ca, cb = 0, Ht, 0, Wt
    while (rb - ra) > Ht * 0.4 and (cb - ca) > Wt * 0.4:
        box = common[ra:rb, ca:cb]
        if box.mean() >= 0.998:
            break
        gaps = [1 - box[0].mean(), 1 - box[-1].mean(), 1 - box[:, 0].mean(), 1 - box[:, -1].mean()]
        k = int(np.argmax(gaps))
        ra, rb, ca, cb = ra + (k == 0), rb - (k == 1), ca + (k == 2), cb - (k == 3)
    if common[ra:rb, ca:cb].mean() < 0.98:
        sys.exit("No large part of the patch has data on every date: choose another centre or fewer dates")
    Tc, Hc, Wc = Tt * Affine.translation(ca, ra), rb - ra, cb - ca
    log(f"  common ground: {Hc} x {Wc} px ({Hc * px / 1000:.2f} x {Wc * px / 1000:.2f} km), "
        f"{common[ra:rb, ca:cb].mean():.1%} with data on every date")
    for a in accs:
        for k in list(a.a):
            a.a[k] = a.a[k][ra:rb, ca:cb]
    common = common[ra:rb, ca:cb]
    tl, th = stretch_limits([a.a["true"] for a in accs], [a.a["valid"] for a in accs], joint=True)
    sv = {v["id"]: v for v in fv.VIEWS}
    d_line = d_out / line_name
    extra, tl_dates, tl_ndvi, tl_water, tl_bright = [], [], [], [], []
    for s, a in zip(srcs, accs):
        dkey, val = s.date.replace("-", ""), a.a["valid"]
        save_picture(colour_rgb(a.a["true"], val, tl, th, 0.8), d_line / "views" / f"true_{dkey}.webp")
        save_picture(colour_index(a.a["ndvi"], val, sv["ndvi"]["lo"], sv["ndvi"]["hi"], sv["ndvi"]["ramp"]),
                     d_line / "views" / f"ndvi_{dkey}.webp")
        save_picture(colour_index(a.a["water"], val, sv["water"]["lo"], sv["water"]["hi"], sv["water"]["ramp"]),
                     d_line / "views" / f"water_{dkey}.webp")
        d = dict(date=s.date, time_utc=s.time)
        extra += [dict(id=f"true_{dkey}", kind="rgb", name="True color", file=f"views/true_{dkey}.webp", ruler="true",
                       formula="R 640 · G 550 · B 470 nm, one stretch for every date",
                       note="As your eye would see it; the same colour scale on every date.", **d),
                  dict(id=f"ndvi_{dkey}", kind="index", name="NDVI", file=f"views/ndvi_{dkey}.webp", ruler="ndvi",
                       **{k: sv["ndvi"][k] for k in ("formula", "lo", "hi", "unit", "ramp", "note")}, **d),
                  dict(id=f"water_{dkey}", kind="index", name="Leaf water", file=f"views/water_{dkey}.webp", ruler="water",
                       **{k: sv["water"][k] for k in ("formula", "lo", "hi", "unit", "ramp", "note", "hyper")}, **d)]
        m = common & np.isfinite(a.a["ndvi"]) & np.isfinite(a.a["water"])
        tl_dates.append(s.date)
        tl_ndvi.append(round(float(np.mean(a.a["ndvi"][m])), 4))
        tl_water.append(round(float(np.mean(a.a["water"][m])), 4))
        tl_bright.append(round(float(np.mean(a.a["true"][m].mean(-1) > 0.25)), 4))
        log(f"  {s.date} {s.time} UTC: mean NDVI {tl_ndvi[-1]:.3f}, leaf water {tl_water[-1]:.3f}, "
            f"very bright {tl_bright[-1]:.1%} ({s.id}, {s.px_m:.1f} m)")
    # field outlines from the crop map of the year, for context
    try:
        from i15 import CA_ALBERS, labeled_fields
        fr = Polygon([Tc * (0, 0), Tc * (Wc, 0), Tc * (Wc, Hc), Tc * (0, Hc)])
        f = labeled_fields(cfg, int(srcs[0].date[:4]))
        fa = gpd.GeoSeries([fr], crs=crs).to_crs(CA_ALBERS).iloc[0]
        f = f.iloc[f.sindex.query(fa, predicate="intersects")].to_crs(crs)
        recs = []
        for i, r in enumerate(f.itertuples()):
            g = r.geometry.intersection(fr)
            if g.is_empty or g.area < 2000:
                continue
            rings = rings_in_picture(g, Tc, Wc)
            if rings:
                recs.append(dict(fidx=i, field_uid=str(r.field_uid), model_class=str(r.model_class), rings=rings))
    except Exception as e:                                                       # outlines are only context
        log(f"  no field outlines ({type(e).__name__}: {e})")
        recs = []
    dump(d_line / "fields.json", recs, separators=(",", ":"))
    dump(d_line / "stops.json", [])
    view = dict(line=line_name, date=srcs[0].date, time_utc=srcs[0].time, rows=int(Hc), cols=int(Wc),
                picture=dict(w=int(Hc), h=int(Wc), rotation="rows run left to right, as in 13"),
                county="Santa Barbara", title="Santa Barbara County, California",
                views={"true": f"views/true_{srcs[0].date.replace('-', '')}.webp"}, extra_views=extra,
                timeline=dict(dates=tl_dates, ndvi=tl_ndvi, water=tl_water, very_bright=tl_bright,
                              lines=[s.id for s in srcs], px_m=[round(s.px_m, 2) for s in srcs]),
                **geometry(Tc, crs, int(Hc), int(Wc)))
    dump(d_line / "view.json", view, indent=1)
    write_film_line(d_out, dict(line_id=line_name, date=srcs[0].date, width=int(Hc), height=int(Wc), px_m=px,
                                n_fields=len(recs), fields_correct=None, pixels_agree=None, n_pixels=int(common.sum()),
                                crops=[], model="", count_label="Fields", film_only=True,
                                flights=[s.id for s in srcs]))
    log(f"  wrote {d_line} in {(time.time() - t0) / 60:.1f} min")


# ----------------------------------------------------------------------------- fire: one flight over a fire as it burned
FIRE_RAMP = [[0.5, "#b2180e"], [1.0, "#ec4a12"], [1.6, "#fb8a20"], [2.6, "#fec44f"], [4.5, "#ffeda0"], [8.0, "#fffef2"]]
HOT_2430, HOT_INDEX, MIN_FRONT_HA = 0.5, 0.2, 1.0   # a glowing pixel; a front has at least 1 ha of them


def cmd_fire(cfg: dict, d_out: Path, line_id: str, rows: tuple, fire_name: str, line_name: str, title: str,
             county: str) -> None:
    import geopandas as gpd
    import pandas as pd
    from affine import Affine
    from rasterio.features import shapes
    from scipy import ndimage as ndi
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union
    t0 = time.time()
    src = Src(hdr_index(cfg)[line_id])
    r0, r1 = max(0, int(rows[0])), min(src.H, int(rows[1]))
    Tt, Ht, Wt = src.T * Affine.translation(0, r0), r1 - r0, src.W
    local = pd.Timestamp(f"{src.date} {src.time}", tz="UTC").tz_convert("America/Los_Angeles")   # pandas carries the tz data
    log(f"fire: {src.id} ({src.date}, {local:%H:%M} {local.tzname()}), rows {r0}-{r1} of {src.H}: "
        f"{Ht * src.px_m / 1000:.1f} km at {src.px_m:.1f} m")

    # the fire perimeters in the picture (CAL FIRE FRAP: the final perimeter, so more than had burned by the flight)
    fires = gpd.read_file(Path(cfg["paths"]["interim_dir"]) / "fire_perimeters.gpkg").to_crs(src.crs)
    frame = Polygon([Tt * (0, 0), Tt * (Wt, 0), Tt * (Wt, Ht), Tt * (0, Ht)])
    fires = fires[fires.intersects(frame)].copy()
    for col in ("ALARM_DATE", "CONT_DATE"):
        d = pd.to_datetime(fires[col], errors="coerce")
        fires[col] = d.dt.tz_convert(None) if getattr(d.dt, "tz", None) is not None else d
    fires = fires[fires.ALARM_DATE <= pd.Timestamp(src.date)].copy()
    fires["in_frame"] = fires.geometry.intersection(frame)
    fires = fires[gpd.GeoSeries(fires["in_frame"], crs=src.crs).area > 1e6].sort_values("ALARM_DATE").reset_index(drop=True)
    log("  fire perimeters in the picture: " + ", ".join(f"{r.FIRE_NAME} {r.YEAR_} ({r.in_frame.area / 1e6:.0f} km2)"
                                                       for r in fires.itertuples()))
    now = fires[(fires.FIRE_NAME.astype(str).str.upper() == fire_name.upper())
                & (fires.YEAR_.astype(str).str[:4] == src.date[:4])]
    if not len(now):
        sys.exit(f"no {fire_name} {src.date[:4]} perimeter in the picture")
    burning = now.iloc[0]
    started = pd.Timestamp(burning.ALARM_DATE).normalize()

    # one pass over the line: the views' bands, and spectra of every glowing pixel and of 2% of the rest
    grid = wavelength_grid(cfg)
    lib_wl, lib_cols = lib_index(band_columns(grid))
    from extract import _usable_native_bands
    Wn = np.nan_to_num(resample_matrix(src.wl, grid, _usable_native_bands(src.cube, cfg)), nan=0.0).T
    want = dict(r=640, g=550, b=470, s1=2430, s2=1650, s3=1250, c=2060, nir=800, red=670)
    idx = {k: fv.near(src.wl, w, 10 if w > 1000 else 5) for k, w in want.items()}
    A = {k: np.full((Ht, Wt), np.nan, np.float32) for k in want}
    valid = np.zeros((Ht, Wt), bool)
    rng = np.random.default_rng(3)
    s_idx, s_G = [], []

    def chunk(fl, S):
        v = {k: S[:, i].mean(1) for k, i in idx.items()}
        ok = np.isfinite(v["r"]) & (v["r"] > -1) & np.isfinite(v["s1"]) & (v["s1"] > -1)
        for k in want:
            A[k].reshape(-1)[fl] = v[k]
        valid.reshape(-1)[fl] = ok
        glow = ok & (v["s1"] > HOT_2430) & (nd(v["s1"], v["c"]) > HOT_INDEX)
        keep = glow | (ok & (rng.random(len(fl)) < 0.02))
        if keep.any():
            s_idx.append(fl[keep])
            s_G.append((np.nan_to_num(S[keep], nan=0.0) @ Wn)[:, lib_cols].astype(np.float16))

    rs, cs, ok = source_pixels(Tt, src.crs, Ht, Wt, src)
    log(f"  reading {src.id} ...")
    gather(src, rs, cs, ok, chunk)
    del rs, cs, ok
    hot = valid & (A["s1"] > HOT_2430) & (nd(A["s1"], A["c"]) > HOT_INDEX)
    px_ha = src.px_m ** 2 / 1e4
    log(f"  glowing pixels: {int(hot.sum()):,} ({hot.sum() * px_ha:.1f} ha), apparent reflectance at 2430 nm up to "
        f"{np.nanmax(np.where(hot, A['s1'], np.nan)):.1f}")

    # pictures: true color (smoke), shortwave IR through the smoke, and the glow
    views_dir = d_out / line_name / "views"
    calm = valid & ~ndi.binary_dilation(hot, iterations=3)
    tru = np.dstack([A["r"], A["g"], A["b"]])
    lo, hi = stretch_limits([tru], [calm], joint=False)
    save_picture(colour_rgb(tru, valid, lo, hi, 0.8), views_dir / "true.webp")
    sw = np.dstack([A["s1"], A["s2"], A["s3"]])
    lo, hi = stretch_limits([sw], [calm], joint=False)
    save_picture(colour_rgb(sw, valid, lo, hi, 0.9), views_dir / "swir.webp")
    del tru, sw
    ov = np.zeros((Ht, Wt, 4), np.uint8)
    lab8, _ = ndi.label(hot, structure=np.ones((3, 3), bool))
    size = np.bincount(lab8.ravel())
    big = np.isin(lab8, np.flatnonzero(size >= 20)[1:] if size[0] >= 20 else np.flatnonzero(size >= 20))
    rim = ndi.binary_dilation(big, iterations=3) & ~hot & valid          # a soft rim round the fronts, not the lone embers
    ov[rim] = (255, 122, 26, 110)
    del lab8, big
    cols = fv.ramp_colors(np.clip(np.nan_to_num(A["s1"]), 0.5, 8.0), FIRE_RAMP).astype(np.uint8)
    ov[hot, :3] = cols[hot]
    ov[hot, 3] = 255
    save_layer(ov, d_out / line_name / "fire.webp")
    del ov, cols, rim
    peak = float(np.nanmax(np.where(hot, A["s1"], np.nan)))
    d = dict(date=src.date, time_utc=src.time)
    when = f"{short_date(src.date)}, {local:%H:%M} {local.tzname()}"
    extra = [
        dict(id="true_fire", kind="rgb", name="True color", file="views/true.webp", ruler="true",
             formula=f"R 640 · G 550 · B 470 nm, {when}",
             note="As your eye would see it from the plane: the smoke hides most of the ground.", **d),
        dict(id="swir_fire", kind="rgb", name="Shortwave IR", file="views/swir.webp", ruler="swirfire",
             formula=f"R 2430 · G 1650 · B 1250 nm, {when}",
             note="Smoke particles are smaller than these wavelengths, so the light passes through them: forest "
                  "shows blue-green, bare ground pale, and the fire's own glow yellow and white.", **d),
        dict(id="fire_front", kind="index", overlay=True, name="Active fire", file="fire.webp", base="true_fire",
             ruler="fire", hyper=True, ramp=FIRE_RAMP, lo=0.5, hi=8.0, unit="",
             formula="R2430 > 0.5 and (R2430 − R2060) / (R2430 + R2060) > 0.2",
             note="Flames give off shortwave infrared of their own, so these pixels are brighter at 2,430 nm than "
                  "sunlit ground gets: apparent reflectance above 0.5, and up to "
                  f"{peak:.0f}, more than sunlight alone can give. Their light also climbs from 2,060 to 2,430 nm, "
                  "as a fire's glow does and sunlit ground does not. Coloured by the reflectance at 2,430 nm, "
                  "over the true color.", **d),
    ]

    # records: the perimeters (outlines, no stops) and a stop at each fire front
    recs, stops = [], []
    for i, r in enumerate(fires.itertuples(), start=1):
        rings = rings_in_picture(r.in_frame, Tt, Wt, tol=1.5)
        if rings:
            recs.append(dict(fidx=i, field_uid=f"{str(r.FIRE_NAME).title()} {r.YEAR_}", kind="fire",
                             name=f"{str(r.FIRE_NAME).strip().title()} Fire", year=int(str(r.YEAR_)[:4]),
                             started=pd.Timestamp(r.ALARM_DATE).strftime("%Y-%m-%d"), acres=round(float(r.GIS_ACRES)),
                             km2_in_view=round(float(r.in_frame.area / 1e6), 1),
                             burning=bool(r.Index == burning.name), rings=rings))
    S_idx = np.concatenate(s_idx) if s_idx else np.zeros(0, np.int64)
    S_G = np.concatenate(s_G) if s_G else np.zeros((0, len(lib_cols)), np.float16)
    S_hot = hot.ravel()[S_idx]
    S_r, S_c = np.divmod(S_idx, Wt)
    ndvi = nd(A["nir"], A["red"])
    lab, n_lab = ndi.label(ndi.binary_dilation(hot, iterations=12))          # glowing pixels within ~100 m: one front
    area = ndi.sum(hot, lab, index=np.arange(1, n_lab + 1)) if n_lab else np.zeros(0)
    fronts = [k + 1 for k in np.argsort(area)[::-1] if area[k] * px_ha >= MIN_FRONT_HA]
    fidx = len(fires)
    for k in fronts:
        reg = lab == k
        hp = hot & reg
        hr, hc = np.nonzero(hp)
        geom = unary_union([shape(g) for g, v in shapes(reg.astype(np.uint8), mask=reg, transform=Tt) if v == 1])
        rings = rings_in_picture(geom, Tt, Wt, tol=2.0)
        if not rings:
            continue
        # the forest around it: within 300 m, not glowing, still green
        pad = int(round(300 / src.px_m))
        a0, a1 = max(0, hr.min() - pad), min(Ht, hr.max() + pad + 1)
        b0, b1 = max(0, hc.min() - pad), min(Wt, hc.max() + pad + 1)
        near = np.zeros((Ht, Wt), bool)
        near[a0:a1, b0:b1] = ndi.binary_dilation(reg[a0:a1, b0:b1], iterations=pad)
        in_front = reg[S_r, S_c] & S_hot
        around = near[S_r, S_c] & ~S_hot & (ndvi[S_r, S_c] > 0.3)
        if around.sum() < 20:
            around = near[S_r, S_c] & ~S_hot
        fidx += 1
        rec = dict(fidx=fidx, field_uid=f"{fire_name.title()} front {len(stops) + 1}", kind="front",
                   name=f"{fire_name.title()} Fire", year=int(src.date[:4]), started=started.strftime("%Y-%m-%d"),
                   days_in=int((pd.Timestamp(src.date) - started).days), acres=round(float(burning.GIS_ACRES)),
                   hot_ha=round(float(hp.sum() * px_ha), 1), peak_2430=round(float(A["s1"][hp].max()), 1),
                   extent_km=round(float(max(np.ptp(hr), np.ptp(hc)) + 1) * src.px_m / 1000, 1),
                   date=src.date, time_utc=src.time, time_local=f"{local:%H:%M}", tz=local.tzname(), rings=rings,
                   spec_fire=median_spec(S_G[in_front]), spec_forest=median_spec(S_G[around]))
        recs.append(rec)
        stops.append(dict(fidx=fidx, kind="front", view="fire_front", x=round(float(hr.mean()), 1),
                          y=round(float(Wt - hc.mean()), 1)))
        log(f"  front {len(stops)}: {rec['hot_ha']} ha glowing, {rec['extent_km']} km across, apparent reflectance "
            f"at 2430 nm up to {rec['peak_2430']}, picture x {stops[-1]['x']:.0f}")
    stops.sort(key=lambda s: s["x"])
    d_line = d_out / line_name
    dump(d_line / "fields.json", recs, separators=(",", ":"))
    dump(d_line / "stops.json", stops, indent=1)
    view = dict(line=line_name, date=src.date, time_utc=src.time, rows=Ht, cols=Wt,
                picture=dict(w=Ht, h=Wt, rotation="rows run left to right, as in 13"),
                county=county, title=title, views={"true": "views/true.webp"}, extra_views=extra,
                flights=[dict(line=src.id, date=src.date, time_utc=src.time, px_m=round(src.px_m, 2))],
                fire=dict(name=f"{fire_name.title()} Fire", started=started.strftime("%Y-%m-%d"),
                          acres=round(float(burning.GIS_ACRES)), glowing_ha=round(float(hot.sum() * px_ha), 1),
                          peak_2430=round(peak, 1), time_local=f"{local:%H:%M}", tz=local.tzname()),
                **geometry(Tt, src.crs, Ht, Wt))
    dump(d_line / "view.json", view, indent=1)
    write_film_line(d_out, dict(line_id=line_name, date=src.date, width=int(Ht), height=int(Wt),
                                px_m=round(src.px_m, 2), n_fields=len(stops), fields_correct=None, pixels_agree=None,
                                n_pixels=int(valid.sum()), crops=[], model="", count_label="Fire fronts",
                                film_only=True, flights=[src.id]))
    log(f"  wrote {d_line} in {(time.time() - t0) / 60:.1f} min")


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair", help="a later flight of the same fields, onto a flyover line")
    p.add_argument("--base", required=True)
    p.add_argument("--other", required=True)
    p.add_argument("--no-cnn", action="store_true", help="skip the model (views and crop maps only)")
    b = sub.add_parser("burn", help="two flights before and after a fire")
    b.add_argument("--after", default="ang20200731t201606")
    b.add_argument("--before", default="ang20190629t201851")
    b.add_argument("--lon", type=float, nargs=2, default=[-119.88, -119.40], help="longitudes the picture spans")
    b.add_argument("--name", default="burn_santa_barbara")
    t = sub.add_parser("timelapse", help="one patch on many dates")
    t.add_argument("--lines", nargs="*", help="line ids (default: the 2022 lines in selected_lines_films.txt)")
    t.add_argument("--center", type=float, nargs=2, default=[34.701, -120.146], help="lat lon")
    t.add_argument("--size-km", type=float, nargs=2, default=[4.6, 2.6], help="along and across the flights")
    t.add_argument("--px", type=float, default=5.0)
    t.add_argument("--name", default="timelapse_los_alamos")
    f = sub.add_parser("fire", help="one flight over a fire as it burned")
    f.add_argument("--line", default="ang20220909t220258")
    f.add_argument("--rows", type=int, nargs=2, default=[800, 7500], help="rows of the line the picture spans")
    f.add_argument("--fire", default="Mosquito", help="the burning fire's name in the CAL FIRE perimeters")
    f.add_argument("--title", default="Placer and El Dorado counties, California")
    f.add_argument("--county", default="Placer")
    f.add_argument("--name", default="fire_mosquito")
    for q in (p, b, t, f):
        q.add_argument("--out", default=str(ROOT / "flyover" / "data"), help="the flyover's data folder")
    args = ap.parse_args()
    cfg = load_config()
    d_out = Path(args.out)
    LOG = (ROOT / "logs" / "17_film_layers.log") if d_out == ROOT / "flyover" / "data" else d_out / "17_film_layers.log"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"\n{time.strftime('%Y-%m-%d %H:%M')} {' '.join(sys.argv[1:])}\n")
    if args.cmd == "pair":
        cmd_pair(cfg, args.base, args.other, d_out, args.no_cnn)
    elif args.cmd == "burn":
        cmd_burn(cfg, d_out, args.after, args.before, tuple(args.lon), args.name)
    elif args.cmd == "fire":
        cmd_fire(cfg, d_out, args.line, tuple(args.rows), args.fire, args.name, args.title, args.county)
    else:
        lines = args.lines
        if not lines:
            txt = (Path(cfg["paths"]["interim_dir"]) / "selected_lines_films.txt").read_text().splitlines()
            lines = [l.split("#")[0].strip() for l in txt if l.split("#")[0].strip()]
        cmd_timelapse(cfg, d_out, lines, tuple(args.center), tuple(args.size_km), args.px, args.name)
    log("done")


if __name__ == "__main__":
    main()
