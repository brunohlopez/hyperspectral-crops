"""Methane check: a matched filter for methane on AVIRIS-NG reflectance, flight line by flight line.

AVIRIS-NG is the instrument behind much of the airborne mapping of methane plumes from dairies, landfills and
oil and gas sites. This asks the lines already downloaded the same question, with no new imagery.

* Target: methane's unit absorption spectrum, how log radiance falls per ppm·m of extra methane. It comes from
  mag1c's MODTRAN lookup table (Foote et al. 2020, BSD-3; data/methane/), convolved with each line's band
  centres and widths, 2,122-2,488 nm.
* Filter: a cluster-tuned matched filter (Funk et al. 2001; Thompson et al. 2015 for AVIRIS-NG methane).
  Each line's pixels are sorted into 8 surface classes by the shape of their spectrum in the window (k-means
  on principal components), and each class gets its own background mean and covariance, shrunk toward its
  diagonal. Bare soil, crop residue and green crops each have features near 2,300 nm, and a background of
  their own keeps those from reading as methane. The result is corrected for each pixel's brightness, as
  mag1c's first pass. Out comes the methane enhancement in ppm·m, approximately: reflectance stands in for
  radiance, and the table is for one viewing geometry.
* Masked: water and other dark ground (under 0.05 at 2,200 nm), with 2 pixels around it, whose mixed edges
  fool the filter, and anything glowing.
* Destriped: each column's median taken off in blocks of 128 rows. The cube's grid is rotated to the flight,
  so a column stays near one detector position, but only roughly: it wanders as the plane rolls.
* Candidates: after smoothing (Gaussian, 6 m), pixels above 500 ppm·m and above 4 times the smoothed noise of
  their own surface class (dark orchards are noisier than bare soil), joined where they touch, at least
  400 m2. Thin shapes (roads, canals, field edges) and shapes hugging water are dropped. So are other
  materials: a plume only adds methane's signature to the ground beneath it, while a solar panel or a plastic
  sheet differs from the ground in many other ways too, which the filter's residual measures. Each cluster's
  area, peak, integrated enhancement (and the methane mass it implies, roughly) and position go to
  data/interim/methane_candidates.csv, ranked by integrated enhancement. Expect false alarms still: some
  liners, roofs and asphalt look too much like methane for any of this. A real plume is a feathered shape
  that starts at a point and spreads downwind, over any surface beneath it; anything left still needs a look.

python scripts/18_methane.py                               # every downloaded line
python scripts/18_methane.py --lines ang20180922t200321
python scripts/18_methane.py --out <folder>                # write somewhere other than the repository

Outputs: figures/methane/<line>.png (the whole line: smoothed enhancement over the 2,200 nm band, picture
orientation as the flyover's), figures/methane/crops/<line>_<n>.png (true color beside the enhancement for
each line's five largest candidates), data/interim/methane/<line>.npz (the enhancement, float16, for films),
data/interim/methane_candidates.csv and logs/18_methane.log.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from aviris_io import load_cube, parse_envi_header  # noqa: E402
from config import ROOT, load_config  # noqa: E402

LOG: Path | None = None
WINDOW = (2122.0, 2488.0)       # nm: methane's 2.3 um bands, as mag1c
N_CLASS = 8                     # surface classes, each with its own background
N_PC = 6                        # principal components the classes are found in
SAMPLE = 60000                  # pixels the classes are found from
SHRINK = 1e-3                   # covariance pulled this far toward its diagonal
STRIPE_ROWS = 128               # rows per destriping block
DARK = 0.05                     # reflectance at 2,200 nm below which ground is masked (water, deep shadow)
EDGE_PX = 2                     # mixed pixels this close to dark ground are masked too
SMOOTH_M = 6.0                  # Gaussian smoothing before candidates are looked for (sigma, m)
PX_PPM_M = 500.0                # a candidate pixel, smoothed, at least
Z_HOT = 4.0                     # ... and this many times the smoothed noise of its surface class
RESID_MAX = 2.0                 # median residual above which a cluster is another material, not gas
MIN_AREA_M2 = 400.0             # smallest candidate
CHUNK = 256                     # rows per read
KG_PER_PPM_M_M2 = 6.5e-7        # 1 ppm·m over 1 m2 of CH4 at about 1 atm and 290 K: 1e-6 x 40.9 mol/m3 x 0.016 kg/mol
RAMP = [(500, (255, 196, 61, 0)), (1000, (255, 150, 40, 150)), (2000, (240, 70, 40, 225)),
        (4000, (200, 30, 110, 245)), (8000, (255, 235, 250, 255))]


def log(msg: str) -> None:
    print(msg, flush=True)
    if LOG is not None:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def unit_absorption(wl: np.ndarray, fwhm: np.ndarray) -> np.ndarray:
    """d ln(radiance) / d(ppm·m) at each band, from mag1c's lookup table (as its generate_template_from_bands)."""
    lut = np.load(ROOT / "data" / "methane" / "ch4_lut_mag1c.npz")
    wave, rad, ppm = lut["wavelength_nm"], lut["radiance"].astype(np.float64), lut["ppm_m"].astype(np.float64)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    resp = np.exp(-(wave[:, None] - wl[None, :]) ** 2 / (2.0 * sigma[None, :] ** 2))
    tot = resp.sum(0)
    resp = np.divide(resp, tot, out=np.zeros_like(resp), where=tot > 0)
    lg = np.log(np.clip(rad.T @ resp, 1e-12, None))                      # concentrations x bands
    slope = np.linalg.lstsq(np.stack([np.ones_like(ppm), ppm], 1), lg, rcond=None)[0][1]
    return slope


class Line:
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
        text = hdr.read_text(errors="ignore")
        m = re.search(r"fwhm\s*=\s*\{([^}]*)\}", text, re.I | re.S)
        self.wl = np.asarray(self.cube.wavelengths, dtype=np.float64)
        self.fwhm = (np.array([float(v) for v in m.group(1).split(",")]) if m
                     else np.gradient(self.wl))                           # no widths given: the band spacing
        with rasterio.open(self.cube.img_path) as ds:
            self.T, self.crs = ds.transform, ds.crs
        self.id, self.date = self.cube.line_id, self.cube.flight_date
        self.px_m = float(np.hypot(self.T.a, self.T.d))

    def window(self, r0: int, r1: int, b0: int, b1: int) -> np.ndarray:
        return np.asarray(self.mm[r0:r1, b0:b1, :], dtype=np.float64)    # rows x bands x cols


def good(X: np.ndarray) -> np.ndarray:
    """rows x cols: every window band on the scale of reflectance, not dark (water, shadow) and not glowing (fire)."""
    with np.errstate(invalid="ignore"):
        return (np.isfinite(X).all(1) & (X.min(1) > -0.05) & (X.max(1) < 1.2) & (X.mean(1) > 0.02))


class Classes:
    """Surface classes by the shape of the spectrum in the window: k-means on principal components."""
    def __init__(self, x: np.ndarray):
        from scipy.cluster.vq import kmeans2
        u = x / np.linalg.norm(x, axis=1, keepdims=True)
        self.m0 = u.mean(0)
        self.V = np.linalg.svd(u - self.m0, full_matrices=False)[2][:N_PC].T
        z = (u - self.m0) @ self.V
        try:
            self.cent = kmeans2(z, N_CLASS, minit="++", seed=0)[0]
        except TypeError:                                                # older scipy: no seed argument
            np.random.seed(0)
            self.cent = kmeans2(z, N_CLASS, minit="++")[0]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        z = (x / np.linalg.norm(x, axis=1, keepdims=True) - self.m0) @ self.V
        return ((z[:, None, :] - self.cent[None]) ** 2).sum(-1).argmin(1)


def matched_filter(ln: Line) -> dict[str, np.ndarray]:
    """Per pixel (rows x cols): enhancement "ppm_m", brightness factor "alb", surface class "cls" (-1 masked),
    "resid" (how unlike its class the pixel is once methane is allowed for: about 1 for ordinary ground with or
    without a plume, far above 1 for another material), the 2,200 nm band "b2200" and the "dark" mask."""
    from scipy import ndimage as ndi
    bands = np.flatnonzero((ln.wl >= WINDOW[0]) & (ln.wl <= WINDOW[1]))
    b0, b1 = int(bands[0]), int(bands[-1]) + 1
    k = unit_absorption(ln.wl[b0:b1], ln.fwhm[b0:b1])
    nb = b1 - b0
    i2200 = int(np.argmin(np.abs(ln.wl[b0:b1] - 2200)))
    b2200 = np.asarray(ln.mm[:, b0 + i2200, :], np.float32)
    with np.errstate(invalid="ignore"):
        dark = ~np.isfinite(b2200) | (b2200 < DARK)
    usable = ~ndi.binary_dilation(dark, iterations=EDGE_PX)
    rng = np.random.default_rng(0)
    xs = []                                                              # pass 0: the surface classes
    for r in range(0, ln.H, max(1, ln.H // 400)):
        X = ln.window(r, r + 1, b0, b1)
        xs.append(X[0].T[(good(X) & usable[r:r + 1])[0]])
    xs = np.concatenate(xs)
    if len(xs) < 20 * nb:
        raise ValueError("too few clean pixels")
    if len(xs) > SAMPLE:
        xs = xs[rng.choice(len(xs), SAMPLE, replace=False)]
    cls = Classes(xs)
    n, s1, s2 = np.zeros(N_CLASS), np.zeros((N_CLASS, nb)), np.zeros((N_CLASS, nb, nb))
    for r0 in range(0, ln.H, CHUNK):                                      # pass 1: background statistics
        X = ln.window(r0, r0 + CHUNK, b0, b1)
        x = X.transpose(0, 2, 1)[good(X) & usable[r0:r0 + CHUNK]]
        lab = cls(x)
        for c in range(N_CLASS):
            xc = x[lab == c]
            n[c] += len(xc)
            s1[c] += xc.sum(0)
            s2[c] += xc.T @ xc
    small = n < 10 * nb                                                  # too few pixels: the whole line's background
    n_all, s1_all, s2_all = n.sum(), s1.sum(0), s2.sum(0)
    mu, filt, norm = np.zeros((N_CLASS, nb)), np.zeros((N_CLASS, nb)), np.ones(N_CLASS)
    Cinv = np.zeros((N_CLASS, nb, nb))
    for c in range(N_CLASS):
        nn, a1, a2 = (n_all, s1_all, s2_all) if small[c] else (n[c], s1[c], s2[c])
        mu[c] = a1 / nn
        C = a2 / nn - np.outer(mu[c], mu[c])
        C = (1 - SHRINK) * C + SHRINK * np.diag(np.diag(C))
        t = k * mu[c]
        Cinv[c] = np.linalg.inv(C)
        Ci_t = Cinv[c] @ t
        filt[c], norm[c] = Ci_t, float(t @ Ci_t)
    mf = np.full((ln.H, ln.W), np.nan, np.float32)
    alb = np.full((ln.H, ln.W), np.nan, np.float32)
    res = np.full((ln.H, ln.W), np.nan, np.float32)
    cmap = np.full((ln.H, ln.W), -1, np.int8)
    for r0 in range(0, ln.H, CHUNK):                                      # pass 2: the filter
        X = ln.window(r0, r0 + CHUNK, b0, b1)
        r1 = min(ln.H, r0 + CHUNK)
        ok = good(X) & usable[r0:r1]
        x = X.transpose(0, 2, 1)[ok]
        lab = cls(x)
        a, R, q = np.empty(len(x)), np.empty(len(x)), np.empty(len(x))
        for c in range(N_CLASS):
            i = lab == c
            d = x[i] - mu[c]
            R[i] = x[i] @ mu[c] / (mu[c] @ mu[c])
            dw = d @ filt[c]
            a[i] = dw / (R[i] * norm[c])
            md = ((d @ Cinv[c]) * d).sum(1)                              # whitened distance from the class
            q[i] = (md - dw ** 2 / norm[c]) / (nb - 1)                    # ... less what methane explains
        mf[r0:r1][ok], alb[r0:r1][ok], res[r0:r1][ok], cmap[r0:r1][ok] = a, R, q, lab
    import warnings
    with warnings.catch_warnings():                                       # destripe: each column's median off, in
        warnings.simplefilter("ignore", RuntimeWarning)                   # short blocks, as the detector's columns
        for r0 in range(0, ln.H, STRIPE_ROWS):                            # wander a little across the grid
            blk = mf[r0:r0 + STRIPE_ROWS]
            col = np.nanmedian(blk, axis=0)
            col[~np.isfinite(col) | (np.isfinite(blk).sum(0) < 20)] = 0.0
            blk -= col[None].astype(np.float32)
    return dict(ppm_m=mf, alb=alb, cls=cmap, resid=res, b2200=b2200, dark=dark)


def ramp(a: np.ndarray) -> np.ndarray:
    v = np.array([r[0] for r in RAMP], np.float64)
    c = np.array([r[1] for r in RAMP], np.float64)
    x = np.nan_to_num(a, nan=0.0)
    out = np.stack([np.interp(x, v, c[:, i]) for i in range(4)], -1)
    out[x < v[0]] = 0
    return out.astype(np.uint8)


def overlay(gray: np.ndarray, a: np.ndarray) -> np.ndarray:
    """The enhancement over a grey picture; both rows x cols, out rows x cols x 3."""
    base = np.dstack([gray] * 3).astype(np.float64) * 0.75
    rgba = ramp(a).astype(np.float64)
    w = rgba[..., 3:4] / 255.0
    return (base * (1 - w) + rgba[..., :3] * w).clip(0, 255).astype(np.uint8)


def grey(b: np.ndarray) -> np.ndarray:
    v = b[np.isfinite(b)]
    lo, hi = (np.percentile(v, [1, 99]) if len(v) else (0.0, 1.0))
    return (np.clip((np.nan_to_num(b, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def smooth(a: np.ndarray, px_m: float) -> np.ndarray:
    """Gaussian smoothing that ignores masked pixels (and leaves them masked)."""
    from scipy import ndimage as ndi
    ok = np.isfinite(a)
    sd = SMOOTH_M / px_m
    num = ndi.gaussian_filter(np.where(ok, a, 0.0).astype(np.float32), sd)
    den = ndi.gaussian_filter(ok.astype(np.float32), sd)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def mad(v: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else float("nan")


def candidates(ln: Line, m: dict[str, np.ndarray]) -> tuple[list[dict], dict]:
    """Clusters of enhanced pixels, largest integrated enhancement first, and how many each test dropped."""
    from pyproj import Transformer
    from scipy import ndimage as ndi
    mf, alb, dark, cmap = m["ppm_m"], m["alb"], m["dark"], m["cls"]
    valid = np.isfinite(mf)
    sm = smooth(mf, ln.px_m)
    sig = np.full(N_CLASS + 1, np.inf)                                    # noise of each class, smoothed
    for c in range(N_CLASS):
        sel = valid & (cmap == c)
        if sel.sum() > 1000:
            sig[c] = mad(sm[sel])
    hot = valid & (sm > PX_PPM_M) & (sm > Z_HOT * sig[np.where(cmap >= 0, cmap, N_CLASS)])
    lab, n_lab = ndi.label(hot, structure=np.ones((3, 3)))
    dropped = dict(small=0, thin=0, water=0, material=0)
    if not n_lab:
        return [], dropped
    a_px = ln.px_m ** 2
    idx = np.arange(1, n_lab + 1)
    npx = ndi.sum(hot, lab, idx)
    keep = idx[npx * a_px >= MIN_AREA_M2]
    dropped["small"] = int(n_lab - len(keep))
    near_dark = ndi.binary_dilation(dark, iterations=EDGE_PX + 4)
    tr = Transformer.from_crs(ln.crs, "EPSG:4326", always_xy=True)
    objs = ndi.find_objects(lab)
    out = []
    for i in keep:
        sl = objs[i - 1]
        rr, cc = np.nonzero(lab[sl] == i)
        rr, cc = rr + sl[0].start, cc + sl[1].start
        ev = np.linalg.eigvalsh(np.cov(np.stack([rr, cc]).astype(np.float64)))
        if np.sqrt(max(ev[0], 0.0)) < 1.5 and np.sqrt(ev[1]) > 10:       # a line: road, canal, field edge
            dropped["thin"] += 1
            continue
        if near_dark[rr, cc].mean() > 0.5:                               # hugging water
            dropped["water"] += 1
            continue
        resid = float(np.nanmedian(m["resid"][rr, cc]))
        if resid > RESID_MAX:                                            # another material, not gas
            dropped["material"] += 1
            continue
        vals = sm[rr, cc]
        raw = np.nan_to_num(mf[rr, cc], nan=0.0)
        p = int(np.argmax(vals))
        lon, lat = tr.transform(*(ln.T * (cc[p] + 0.5, rr[p] + 0.5)))
        ime = float(np.sum(raw) * a_px)
        out.append(dict(line=ln.id, date=ln.date, row=int(rr[p]), col=int(cc[p]), lat=round(lat, 5),
                        lon=round(lon, 5), pixels=int(len(rr)), area_m2=round(len(rr) * a_px),
                        peak_ppm_m=round(float(vals[p])), mean_ppm_m=round(float(raw.mean())),
                        ime_ppm_m_m2=round(ime), mass_kg_rough=round(ime * KG_PER_PPM_M_M2, 1),
                        brightness=round(float(np.nanmean(alb[rr, cc])), 2), resid=round(resid, 2),
                        z_peak=round(float(vals[p] / sig[max(int(cmap[rr[p], cc[p]]), 0)]), 1),
                        px_m=round(ln.px_m, 2)))
    out.sort(key=lambda d: -d["ime_ppm_m_m2"])
    return out, dropped


def true_color(ln: Line, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    idx = [int(np.argmin(np.abs(ln.wl - w))) for w in (640, 550, 470)]
    X = np.stack([np.asarray(ln.mm[r0:r1, i, c0:c1], np.float64) for i in idx], -1)
    v = X[np.isfinite(X).all(-1) & (X > 0).all(-1)]
    lo, hi = (np.percentile(v, 2, axis=0), np.percentile(v, 98, axis=0)) if len(v) else (0.0, 0.3)
    return (np.clip((np.nan_to_num(X) - lo) / np.maximum(hi - lo, 1e-6), 0, 1) ** 0.8 * 255).astype(np.uint8)


def save_crops(ln: Line, mf: np.ndarray, b2200: np.ndarray, found: list[dict], d_crop: Path, top: int = 5) -> None:
    from PIL import Image, ImageDraw
    half = int(round(400 / ln.px_m))                                     # 800 m across
    for k, c in enumerate(found[:top], start=1):
        r0, r1 = max(0, c["row"] - half), min(ln.H, c["row"] + half)
        c0, c1 = max(0, c["col"] - half), min(ln.W, c["col"] + half)
        tc = np.rot90(true_color(ln, r0, r1, c0, c1), 1)                  # picture orientation, as the flyover
        ov = np.rot90(overlay(grey(b2200[r0:r1, c0:c1]), mf[r0:r1, c0:c1]), 1)
        h, w = tc.shape[:2]
        s = max(1, int(round(420 / max(h, w))))
        im = Image.new("RGB", (2 * w * s + 12, h * s + 34), (5, 8, 23))
        im.paste(Image.fromarray(tc).resize((w * s, h * s), Image.NEAREST), (0, 34))
        im.paste(Image.fromarray(ov).resize((w * s, h * s), Image.NEAREST), (w * s + 12, 34))
        ImageDraw.Draw(im).text((4, 8), f"{ln.id} #{k}: peak {c['peak_ppm_m']:,} ppm·m, {c['area_m2']:,} m2, "
                                         f"{c['lat']:.4f} N {abs(c['lon']):.4f} W", fill=(240, 244, 255))
        d_crop.mkdir(parents=True, exist_ok=True)
        im.save(d_crop / f"{ln.id}_{k}.png")


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lines", nargs="*", help="line ids (default: every downloaded line)")
    ap.add_argument("--out", help="write here instead of the repository's figures/ and data/interim/")
    args = ap.parse_args()
    cfg = load_config()
    out = Path(args.out) if args.out else None
    d_fig = (out or ROOT / "figures") / "methane"
    d_int = (out or Path(cfg["paths"]["interim_dir"])) / "methane"
    d_fig.mkdir(parents=True, exist_ok=True)
    d_int.mkdir(parents=True, exist_ok=True)
    LOG = (out or ROOT / "logs") / "18_methane.log"
    LOG.parent.mkdir(parents=True, exist_ok=True)
    hdrs = {p.name.split("_")[0]: p for p in Path(cfg["paths"]["flights_dir"]).rglob("ang*_img.hdr")
            if "_corr_" in p.name or "_rfl_" in p.name}
    ids = args.lines or sorted(hdrs)
    log(f"\n{time.strftime('%Y-%m-%d %H:%M')} methane check on {len(ids)} line(s)")
    rows = []
    csv_path = (out or Path(cfg["paths"]["interim_dir"])) / "methane_candidates.csv"
    for lid in ids:
        if lid not in hdrs:
            log(f"  {lid}: not downloaded, skipped")
            continue
        t0 = time.time()
        try:
            ln = Line(hdrs[lid])
            m = matched_filter(ln)
            mf, b2200 = m["ppm_m"], m["b2200"]
        except Exception as e:                                            # one bad file should not stop the rest
            log(f"  {lid}: skipped ({type(e).__name__}: {e})")
            continue
        noise = mad(mf[np.isfinite(mf)])
        rq = m["resid"][np.isfinite(m["resid"])]
        found, dropped = candidates(ln, m)
        np.savez_compressed(d_int / f"{lid}.npz", ppm_m=mf.astype(np.float16), resid=m["resid"].astype(np.float16),
                            px_m=ln.px_m)
        from PIL import Image
        step = 4
        sm = smooth(mf, ln.px_m)
        pic = np.rot90(overlay(grey(b2200[::step, ::step]), sm[::step, ::step]), 1)
        Image.fromarray(np.ascontiguousarray(pic)).save(d_fig / f"{lid}.png")
        save_crops(ln, sm, b2200, found, d_fig / "crops")
        for c in found:
            c["noise_ppm_m"] = round(noise)
        rows += found
        top = found[0] if found else None
        log(f"  {lid} ({ln.date}, {ln.H} x {ln.W} at {ln.px_m:.1f} m): noise {noise:,.0f} ppm·m, "
            f"residual median {np.median(rq):.2f}, 99th pct {np.percentile(rq, 99):.1f}; "
            f"{len(found)} candidate(s), dropped {dropped['small']} small, {dropped['thin']} thin, "
            f"{dropped['water']} at water, {dropped['material']} other material" + (f"; largest peak {top['peak_ppm_m']:,} ppm·m over {top['area_m2']:,} m2 "
                                            f"at {top['lat']:.4f} N {abs(top['lon']):.4f} W" if top else "")
            + f" ({time.time() - t0:.0f} s)")
        rows.sort(key=lambda d: -d["ime_ppm_m_m2"])
        with open(csv_path, "w", newline="", encoding="utf-8") as f:     # rewritten after every line
            if rows:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    log(f"done: {len(rows)} candidate(s) in {csv_path}")


if __name__ == "__main__":
    main()
