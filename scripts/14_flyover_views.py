"""Precompute the flyover's views: small 8-bit pictures of each flight line that the app pans across.

python scripts/14_flyover_views.py                         every classified line not excluded (about a minute each)
python scripts/14_flyover_views.py --lines ang20180922t200321 --max-rows 1500     a quick test

The cubes are 4.6-7.4 GB each, far too much for a browser, so the app only ever loads these pictures.
One pass over each reflectance cube (memory-mapped, all bands, a block of rows at a time) computes
every view, so a new view means running this again. Per line, in flyover/data/<line>/:
  views/<id>.webp   one picture per view at the full 3 m, rotated like 13 (the strip runs left to
                    right; rotated, not mirrored, so north is not up)
  view.json         size, pixel size, the flight track in lat/lon, north and heading, county, value ranges
plus flyover/data/views.json: each view's name, formula, colour ramp and note (the app's colour key).

Band composites are stretched per flight (2-98%); indices use fixed ranges so colours compare between
flights. Views that only make sense on plants (red-edge position, PRI) or on bare ground (clay) show
the rest of the scene in grey. Names, notes and ramps follow Sentinel Flyover where it has the view.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

LOG: Path | None = None
VOID = np.array([5, 8, 11], np.float32)      # the app's background, for pixels outside the image

VIEWS = [
    dict(id="true", kind="rgb", name="True color", bands=[640, 550, 470], formula="R 640 · G 550 · B 470 nm",
         note="Red, green and blue as your eye would see them from the plane."),
    dict(id="cir", kind="rgb", name="Color infrared", bands=[860, 650, 550], formula="R 860 · G 650 · B 550 nm",
         note="Healthy plants reflect near infrared strongly, so vegetation shows red. Water goes almost black."),
    dict(id="swir", kind="rgb", name="Shortwave IR", bands=[2200, 865, 650], formula="R 2200 · G 865 · B 650 nm",
         note="Bare and harvested ground in pinks and tans, irrigated crops in green, water black."),
    dict(id="agri", kind="rgb", name="Agriculture", bands=[1610, 860, 470], formula="R 1610 · G 860 · B 470 nm",
         note="Growing crops in bright green, bare or harvested fields in magenta and brown."),
    dict(id="ndvi", kind="index", name="NDVI", formula="(R800 − R670) / (R800 + R670)", lo=-0.3, hi=0.9, unit="",
         note="Vegetation greenness. Dense healthy canopy sits above 0.6, bare ground near 0.1, water below 0.",
         ramp=[[-0.3, "#1b3a5c"], [0, "#c9b891"], [0.15, "#e8dba0"], [0.3, "#b7d168"], [0.5, "#5dab3a"],
               [0.7, "#237a2c"], [0.9, "#0b4a1e"]]),
    dict(id="ndre", kind="index", name="NDRE", formula="(R790 − R720) / (R790 + R720)", lo=-0.1, hi=0.6, unit="",
         note="Red-edge index. Tracks leaf chlorophyll and stays sensitive in dense canopy where NDVI saturates.",
         ramp=[[-0.1, "#5b3a1e"], [0.1, "#d8c38a"], [0.25, "#b9d36a"], [0.4, "#4f9e3a"], [0.6, "#0f5a2a"]]),
    dict(id="rep", kind="index", name="Red-edge position", hyper=True, mask="plants", lo=700, hi=735, unit=" nm",
         formula="wavelength of the steepest rise between 680 and 760 nm",
         note="Where the red edge sits. More chlorophyll pushes it to longer wavelengths; thinning or stressed "
              "canopy shifts it shorter. It is the peak in the CNN's derivative channel.",
         ramp=[[700, "#6b3a1e"], [708, "#d8a35a"], [714, "#efe7d2"], [720, "#9bcf8a"], [727, "#2e8b57"],
               [735, "#0b4a2e"]]),
    dict(id="water", kind="index", name="Leaf water", hyper=True, lo=-0.25, hi=0.2, unit="",
         formula="(R860 − R1240) / (R860 + R1240)",
         note="Water held in leaves, from a liquid-water absorption at 1,240 nm that Sentinel-2 has no band for. "
              "Irrigated canopy is high, drying or harvested fields low.",
         ramp=[[-0.25, "#8a3b12"], [-0.12, "#d99a4e"], [-0.04, "#f3e9c6"], [0.03, "#8fd0c4"], [0.1, "#2a8fa8"],
               [0.2, "#0b3d73"]]),
    dict(id="pri", kind="index", name="PRI", hyper=True, mask="plants", lo=-0.09, hi=0.02, unit="",
         formula="(R531 − R570) / (R531 + R570)",
         note="Photochemical reflectance index: a small dip near 531 nm as leaves shed light they cannot use. "
              "Lower means more light stress. Needs bands a few nm wide.",
         ramp=[[-0.09, "#6e0f5e"], [-0.07, "#d1495b"], [-0.055, "#f2a65a"], [-0.04, "#f6e8b1"], [-0.025, "#9bcf8a"],
               [-0.01, "#2e8b57"], [0.02, "#0b4a2e"]]),
    dict(id="residue", kind="index", name="Crop residue", hyper=True, mask="soil", lo=-3, hi=5, unit="",
         formula="CAI = 100 · (½(R2030 + R2210) − R2100)",
         note="Cellulose absorption index. Dry straw and stalks absorb at 2,100 nm, so stubble lights up orange while "
              "plain soil stays near 0 and clay-rich soil reads slightly negative. Sentinel-2's 175 nm wide band 12 "
              "averages it away. Shown on bare ground only.",
         ramp=[[-3, "#3d4f6b"], [-1, "#9aa8b8"], [0, "#efe7d2"], [1.2, "#e8c77a"], [2.5, "#c98a3a"], [5, "#6b3a14"]]),
    dict(id="clay", kind="index", name="Clay minerals", hyper=True, mask="soil", lo=0, hi=0.07, unit="",
         formula="depth of the 2,200 nm dip: 1 − R2205 / line from R2120 to R2250",
         note="Clays in bare soil absorb near 2,200 nm; a deeper dip means more clay. Only meaningful on bare "
              "ground, so plants stay grey.",
         ramp=[[0, "#14202b"], [0.018, "#3d3a6b"], [0.035, "#7a3f8f"], [0.052, "#c2539a"], [0.07, "#f5a3c0"]]),
    dict(id="pca", kind="rgb", name="Spectral shape", hyper=True,
         formula="first three principal components of each pixel's brightness-normalized spectrum as R, G, B",
         note="Pixels with the same colour have the same spectral shape, whatever their brightness. Fitted per "
              "flight, so colours don't carry over between flights."),
]
MASKED = {"plants": "plants only (NDVI ≥ 0.3)", "soil": "bare ground only (NDVI ≤ 0.35)"}


def log(msg: str) -> None:
    print(msg, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


# ----------------------------------------------------------------------------- bands and values
def near(wl: np.ndarray, t: float, half: float) -> np.ndarray:
    """Bands within half nm of t (at least the nearest one)."""
    idx = np.flatnonzero(np.abs(wl - t) <= half)
    return idx if idx.size else np.array([int(np.argmin(np.abs(wl - t)))])


class Bands:
    def __init__(self, wl: np.ndarray, good: np.ndarray):
        self.wl = wl
        self.rgb = {v["id"]: [near(wl, t, 10) for t in v["bands"]] for v in VIEWS if "bands" in v}
        self.b = {t: near(wl, t, 5) for t in (670, 720, 790, 800)}
        self.b.update({t: near(wl, t, 10) for t in (860, 1240, 2030, 2100, 2120, 2210, 2250)})
        self.b.update({531: near(wl, 531, 3), 570: near(wl, 570, 3), 2205: near(wl, 2205, 7)})
        self.edge = np.flatnonzero((wl >= 665) & (wl <= 775))
        drop = (((wl > 1340) & (wl < 1460)) | ((wl > 1790) & (wl < 1960)) | ((wl > 925) & (wl < 975))
                | ((wl > 1105) & (wl < 1160)) | (wl < 400) | (wl > 2450))
        self.pca = np.flatnonzero(good & ~drop)[::2]


def mean_bands(X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """X is a BIL block (rows, bands, cols); the mean of some bands, as (rows, cols)."""
    return X[:, idx, :].mean(axis=1)


def nd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / (a + b)


def red_edge_position(X: np.ndarray, wl: np.ndarray, edge: np.ndarray) -> np.ndarray:
    """Wavelength of the steepest rise between 680 and 760 nm (3-band smoothing, parabolic peak)."""
    E, lam = X[:, edge, :], wl[edge]
    E = (E[:, :-2] + E[:, 1:-1] + E[:, 2:]) / 3
    lam = (lam[:-2] + lam[1:-1] + lam[2:]) / 3
    d = np.diff(E, axis=1) / np.diff(lam)[None, :, None]
    lam_d = (lam[:-1] + lam[1:]) / 2
    keep = (lam_d >= 680) & (lam_d <= 760)
    d, lam_d = d[:, keep, :], lam_d[keep]
    i = np.clip(d.argmax(axis=1), 1, d.shape[1] - 2)
    y0, y1, y2 = (np.take_along_axis(d, k[:, None, :], axis=1)[:, 0, :] for k in (i - 1, i, i + 1))
    den = y0 - 2 * y1 + y2
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / den, 0.0)
    return np.interp(i + np.clip(off, -1, 1), np.arange(lam_d.size), lam_d).astype(np.float32)


def compute_block(X: np.ndarray, B: Bands, pca: tuple | None = None) -> dict:
    """Every view's values for one block of rows (BIL order: rows, bands, cols)."""
    R = {t: mean_bands(X, i) for t, i in B.b.items()}
    out = {vid: np.stack([mean_bands(X, i) for i in idxs], axis=-1) for vid, idxs in B.rgb.items()}
    out["valid"] = np.isfinite(out["true"]).all(-1) & (out["true"] > -1).all(-1) & (R[2210] > -1)
    out["bright"] = out["true"].mean(-1)
    out["ndvi"] = nd(R[800], R[670])
    out["ndre"] = nd(R[790], R[720])
    out["water"] = nd(R[860], R[1240])
    out["pri"] = nd(R[531], R[570])
    out["residue"] = 100 * (0.5 * (R[2030] + R[2210]) - R[2100])
    cont = R[2120] + (R[2250] - R[2120]) * (2205 - 2120) / (2250 - 2120)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["clay"] = 1 - R[2205] / cont
    out["rep"] = red_edge_position(X, B.wl, B.edge)
    if pca is not None:
        mu, comps = pca
        S = np.transpose(X[:, B.pca, :], (0, 2, 1))
        with np.errstate(divide="ignore", invalid="ignore"):
            S = S / S.mean(axis=-1, keepdims=True)
        out["pca"] = (S - mu) @ comps.T
    return {k: (v if v.dtype == bool else v.astype(np.float32)) for k, v in out.items()}


def fit_pca(mm: np.ndarray, B: Bands, rows: np.ndarray, rng: np.random.Generator, n: int = 30000):
    """Principal components of brightness-normalized spectra, from rows spread along the line."""
    S = np.asarray(mm[rows][:, B.pca, :], dtype=np.float32)
    S = np.transpose(S, (0, 2, 1)).reshape(-1, B.pca.size)
    m = S.mean(1)
    S = S[np.isfinite(S).all(1) & (S.min(1) > -0.5) & (m > 0.02)]
    if len(S) > n:
        S = S[rng.choice(len(S), n, replace=False)]
    S = S / S.mean(1, keepdims=True)
    mu = S.mean(0)
    _, sv, vt = np.linalg.svd(S - mu, full_matrices=False)
    comps = vt[:3] * np.sign(vt[np.arange(3), np.abs(vt[:3]).argmax(1)])[:, None]
    return mu.astype(np.float32), comps.astype(np.float32), (sv[:3] ** 2 / (sv ** 2).sum()).round(3).tolist()


# ----------------------------------------------------------------------------- colours
def hex_rgb(c: str) -> list[int]:
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def ramp_colors(v: np.ndarray, ramp: list) -> np.ndarray:
    xs = np.array([s[0] for s in ramp], float)
    cs = np.array([hex_rgb(s[1]) for s in ramp], float)
    return np.stack([np.interp(v, xs, cs[:, k]) for k in range(3)], -1).astype(np.float32)


def stretch(a: np.ndarray, valid: np.ndarray, gamma: float = 1.0, joint: bool = False) -> np.ndarray:
    """2-98% stretch, per channel, or one range for all channels (keeps true color's balance)."""
    out = np.zeros(a.shape, np.float32)
    if joint:
        v = a[valid]
        lo_j, hi_j = np.percentile(v[np.isfinite(v)], [2, 98])
    for k in range(a.shape[-1]):
        ch = a[..., k]
        lo, hi = (lo_j, hi_j) if joint else np.percentile(ch[valid & np.isfinite(ch)], [2, 98])
        out[..., k] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma
    return out


def view_mask(v: dict, acc: dict) -> np.ndarray | None:
    if v.get("mask") == "plants":
        return acc["ndvi"] >= 0.3
    if v.get("mask") == "soil":
        return (acc["ndvi"] <= 0.35) & (acc["bright"] > 0.03)
    return None


def render(acc: dict, out_dir: Path) -> dict:
    """Colour every view and save it; returns each index's 2/50/98th percentiles where it is shown."""
    from PIL import Image
    valid = acc["valid"]
    true = stretch(acc["true"], valid, 0.8, joint=True)
    grey = np.repeat((0.12 + 0.33 * (true @ np.array([0.299, 0.587, 0.114], np.float32)))[..., None] * 255, 3, -1)
    stats = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    for v in VIEWS:
        if v["kind"] == "rgb":
            img = (true if v["id"] == "true" else stretch(acc[v["id"]], valid, 1.0 if v["id"] == "pca" else 0.9)) * 255
        else:
            val = acc[v["id"]]
            show = valid & np.isfinite(val)
            m = view_mask(v, acc)
            if m is not None:
                show &= m
            img = np.where(show[..., None], ramp_colors(np.clip(np.nan_to_num(val), v["lo"], v["hi"]), v["ramp"]), grey)
            if show.any():
                stats[v["id"]] = np.percentile(val[show], [2, 50, 98]).round(4).tolist()
        img = np.where(valid[..., None], img, VOID)
        Image.fromarray(np.ascontiguousarray(np.rot90(np.clip(img, 0, 255).astype(np.uint8), 1))).save(
            out_dir / f"{v['id']}.webp", "WEBP", quality=85, method=4)
    return stats


# ----------------------------------------------------------------------------- where the line is
def bearing(lat1, lon1, lat2, lon2) -> float:
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    x = np.sin(dl) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return float((np.degrees(np.arctan2(x, y)) + 360) % 360)


def geometry(img_path: Path, H: int, W: int) -> dict:
    """Track, corners, north and heading, in the picture's frame (x = row, y = W - col)."""
    import rasterio
    from pyproj import Transformer
    with rasterio.open(img_path) as ds:
        T, crs = ds.transform, ds.crs
    tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    def ll(c, r):
        lon, lat = tr.transform(*(T * (c, r)))
        return [round(lat, 6), round(lon, 6)]

    xs = list(range(0, H, 32)) + [H - 1]
    track = [[x, *ll(W / 2, x + 0.5)] for x in xs]
    corners = [ll(W, 0), ll(W, H), ll(0, H), ll(0, 0)]          # picture (0,0), (w,0), (w,h), (0,h)
    c0, r0 = W / 2, H / 2
    x0, y0 = T * (c0, r0)
    ci, ri = ~T * (x0, y0 + 100.0)
    north = float(np.degrees(np.arctan2(ri - r0, ci - c0)))       # clockwise from picture-up
    return dict(track=track, corners=corners, north_deg=round(north, 2),
                heading_deg=round(bearing(*track[0][1:], *track[-1][1:]), 1),
                px_m=round(float(np.hypot(T.a, T.d)), 3), crs=str(crs))


def county_of(line: str, cfg: dict) -> str:
    import pandas as pd
    interim = Path(cfg["paths"]["interim_dir"])
    try:
        f = pd.read_parquet(interim / "line_pixels" / f"{line}_fields.parquet", columns=["field_uid"])
        lab = pd.read_parquet(interim / f"i15_{line[3:7]}_labeled.parquet", columns=["field_uid", "county"])
        c = lab[lab.field_uid.isin(f.field_uid)].county.dropna().astype(str).mode()
        return c.iloc[0].strip().title() if len(c) else ""
    except Exception as e:                                         # the views don't need it
        log(f"  county not found ({type(e).__name__}: {e})")
        return ""


# ----------------------------------------------------------------------------- one line
def export_line(line: str, hdr: Path, cfg: dict, d_out: Path, max_rows: int, block: int, rng) -> dict:
    from aviris_io import load_cube, parse_envi_header
    t0 = time.time()
    cube, h = load_cube(hdr), parse_envi_header(hdr)
    H, W, NB = int(h["lines"]), int(h["samples"]), int(h["bands"])
    if str(h.get("interleave", "")).lower() != "bil" or str(h.get("data type", "")).strip() != "4":
        raise ValueError(f"{line}: expected a float32 BIL cube, got {h.get('interleave')} / type {h.get('data type')}")
    order = ">" if str(h.get("byte order", "0")).strip() == "1" else "<"
    mm = np.memmap(cube.img_path, dtype=order + "f4", mode="r", offset=int(h.get("header offset", 0) or 0),
                   shape=(H, NB, W))
    Hn = min(H, max_rows) if max_rows else H
    B = Bands(cube.wavelengths, cube.good_bands)
    mu, comps, var = fit_pca(mm, B, np.unique(np.linspace(0, Hn - 1, min(240, Hn)).astype(int)), rng)
    log(f"{line}: {Hn} of {H} rows x {W} cols; PCA on {B.pca.size} bands, variance {var}")
    acc: dict = {}
    nxt = 0.1
    for r0 in range(0, Hn, block):
        r1 = min(Hn, r0 + block)
        o = compute_block(np.asarray(mm[r0:r1], dtype=np.float32), B, (mu, comps))
        if not acc:
            acc = {k: np.empty((Hn,) + v.shape[1:], v.dtype) for k, v in o.items()}
        for k, v in o.items():
            acc[k][r0:r1] = v
        if r1 / Hn >= nxt:
            log(f"  {r1 / Hn:4.0%} read  ({time.time() - t0:.0f} s)")
            nxt += 0.1
    del mm
    out = d_out / line
    stats = render(acc, out / "views")
    meta = dict(line=line, date=f"{line[3:7]}-{line[7:9]}-{line[9:11]}",
                time_utc=f"{line[12:14]}:{line[14:16]}:{line[16:18]}", rows=Hn, cols=W, rows_in_cube=H,
                picture=dict(w=Hn, h=W, rotation="rows run left to right, as in 13"),
                county=county_of(line, cfg), pca_variance=var, stats=stats,
                views={v["id"]: f"views/{v['id']}.webp" for v in VIEWS})
    meta["title"] = f"{meta['county']} County, California" if meta["county"] else "California"
    meta.update(geometry(cube.img_path, Hn, W))
    (out / "view.json").write_text(json.dumps(meta, indent=1))
    log(f"  {meta['title']}, heading {meta['heading_deg']} deg, {time.time() - t0:.0f} s")
    for k, s in stats.items():
        log(f"    {k:8s} 2/50/98%: {s}")
    return meta


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lines", nargs="*", default=["all"], help="line ids, or 'all' (every classified line)")
    ap.add_argument("--max-rows", type=int, default=0, help="only the first N rows of each line (for a quick test)")
    ap.add_argument("--block", type=int, default=128, help="rows read at a time")
    args = ap.parse_args()
    from config import ROOT, excluded_lines, load_config
    cfg = load_config()
    (ROOT / "logs").mkdir(exist_ok=True)
    LOG = ROOT / "logs" / "14_flyover_views.log"
    LOG.write_text("")
    d_out = ROOT / "flyover" / "data"
    d_out.mkdir(parents=True, exist_ok=True)
    keep = ("id", "kind", "name", "formula", "note", "lo", "hi", "unit", "ramp", "hyper", "mask")
    specs = [{k: v[k] for k in keep if k in v} for v in VIEWS]
    for s in specs:
        if "mask" in s:
            s["mask"] = MASKED[s["mask"]]
    (d_out / "views.json").write_text(json.dumps(specs, indent=1, ensure_ascii=False), encoding="utf-8")

    hdrs = {p.name.split("_")[0]: p for p in Path(cfg["paths"]["flights_dir"]).rglob("ang*_img.hdr")}
    done = sorted(p.name.split("_")[0] for p in (Path(cfg["paths"]["interim_dir"]) / "line_pixels").glob("*_rasters.npz"))
    ex = excluded_lines(cfg)
    want = done if args.lines == ["all"] else args.lines
    lines = []
    for ln in want:
        if ln in ex:
            log(f"{ln}: listed under exclude_lines in config.yaml, skipped")
        elif ln not in hdrs:
            log(f"{ln}: no cube in {cfg['paths']['flights_dir']}, skipped")
        else:
            lines.append(ln)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ln in lines:
        export_line(ln, hdrs[ln], cfg, d_out, args.max_rows, args.block, rng)
    log(f"wrote {len(lines)} lines to {d_out} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
