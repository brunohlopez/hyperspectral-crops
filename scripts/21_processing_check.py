"""Do flights from different NASA processing versions give the same crop the same spectrum?

python scripts/21_processing_check.py                      reads data/interim/pixels, caches a sample per line
python scripts/21_processing_check.py --cache some/folder  keep the samples elsewhere; a rerun picks up from them

The 2018 lines are AVIRIS-NG "corr" files (v2t1), the 2022 lines "rfl" files (v2aa1a). For six perennial
crops, up to 40 green pixels (NDVI above 0.3) per field are scaled by their brightness, as the CNN does, and
reduced to a field median. Then, for every line and crop with at least 8 fields, the line's mean is compared
with the same crop on all the other 2018 lines, in standard deviations between fields, and averaged over crops.
This is done for the two things the CNN reads: the spectrum's shape, and its slope from band to band.

The 2018 lines are the control: they differ in place and date but share one processing version.

Outputs: figures/qa/processing_check.csv (one row per line), figures/qa/processing_check_slope.csv (one row per
band step: both 2022 lines and the lowest and highest 2018 offsets).
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

CROPS = ["almonds", "avocados", "citrus", "grapes", "pistachios", "walnuts"]
EXCLUDED = {"ang20181010t191456"}      # outlines do not line up with the image (config.yaml)
PX, MIN_FIELDS, MIN_NDVI = 40, 8, 0.3


def sample(path: Path) -> pd.DataFrame:
    """Up to PX green pixels per field of the six crops, read one row group at a time."""
    p = pq.ParquetFile(path)
    wl = [c for c in p.schema_arrow.names if c.startswith("wl_")]
    m = p.read(columns=["field_uid", "model_class", "ndvi"]).to_pandas()
    m = m[m.model_class.isin(CROPS) & (m.ndvi > MIN_NDVI)]
    keep = np.sort(m.sample(frac=1, random_state=0).groupby("field_uid").head(PX).index.to_numpy())
    parts, start = [], 0
    for g in range(p.num_row_groups):
        n = p.metadata.row_group(g).num_rows
        k = keep[(keep >= start) & (keep < start + n)] - start
        if len(k):
            parts.append(p.read_row_group(g, columns=wl).take(k).to_pandas().astype("float32"))
        start += n
    d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=wl, dtype="float32")
    return d.assign(field_uid=m.loc[keep].field_uid.to_numpy(), crop=m.loc[keep].model_class.to_numpy(),
                    line=path.stem[:18])


def offsets(F: np.ndarray, M: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each line's offset from the same crops on the other 2018 lines, in between-field standard deviations."""
    out = {}
    for line in M.line.unique():
        z = []
        for crop in CROPS:
            a = ((M.line == line) & (M.crop == crop)).to_numpy()
            b = (M.line.str.startswith("ang2018") & (M.line != line) & (M.crop == crop)).to_numpy()
            if a.sum() >= MIN_FIELDS and b.sum() >= MIN_FIELDS:
                z.append((F[a].mean(0) - F[b].mean(0)) / F[b].std(0))
        if z:
            out[line] = np.mean(z, 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pixels", default=str(HERE.parent / "data/interim/pixels"))
    ap.add_argument("--cache", default=str(HERE.parent / "data/interim/processing_check"))
    ap.add_argument("--out", default=str(HERE.parent / "figures/qa"))
    args = ap.parse_args()
    cache, out = Path(args.cache), Path(args.out)
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    parts = []
    for f in sorted(Path(args.pixels).glob("ang20[12][82]*.parquet")):
        if f.stem[:18] in EXCLUDED:
            continue
        c = cache / f"{f.stem[:18]}.pkl"
        if not c.exists():
            sample(f).to_pickle(c)
            print("sampled", f.stem[:18], flush=True)
        parts.append(pd.read_pickle(c))
    D = pd.concat([p for p in parts if len(p)], ignore_index=True)
    cols = [c for c in D if c.startswith("wl_")]
    wl = np.array([int(c[3:]) for c in cols], dtype=float)
    X = D[cols].to_numpy("float32")
    N = X / np.clip(X.mean(1, keepdims=True), 1e-4, None)
    step = np.diff(wl)
    ok = step <= 1.5 * np.median(step)          # no slope across the removed water-vapour gaps
    slope, mid = (np.diff(N, axis=1) / step)[:, ok], ((wl[:-1] + wl[1:]) / 2)[ok]

    obs = (D.line + "_" + D.field_uid.astype(str)).to_numpy()
    M = D.groupby(obs)[["line", "crop"]].first()
    field = lambda A: pd.DataFrame(A).groupby(obs).median().reindex(M.index).to_numpy()
    Z = {"shape": (offsets(field(N), M), wl), "slope": (offsets(field(slope), M), mid)}

    rows = []
    for kind, (z, w) in Z.items():
        for line, v in z.items():
            a = np.abs(v)
            rows.append(dict(input=kind, line=line, fields=int((M.line == line).sum()), median_sd=round(float(np.median(a)), 2),
                             bands_over_3sd=int((a > 3).sum()), max_sd=round(float(a.max()), 1), at_nm=w[a.argmax()]))
    R = pd.DataFrame(rows)
    R.to_csv(out / "processing_check.csv", index=False)
    print(R.to_string(index=False))

    z = Z["slope"][0]
    old, new = [k for k in z if k.startswith("ang2018")], [k for k in z if k.startswith("ang2022")]
    r = lambda a, b: float(np.corrcoef(z[a], z[b])[0, 1])
    print(f"slope offsets: 2022 lines correlate at {r(*new):.2f}; median over pairs of 2018 lines "
          f"{np.median([r(a, b) for a, b in combinations(old, 2)]):.2f}")
    both = (np.abs(z[new[0]]) > 3) & (np.abs(z[new[1]]) > 3)
    print(f"{both.sum()} band steps over 3 sd on both 2022 lines, "
          f"{(both & (np.sign(z[new[0]]) == np.sign(z[new[1]]))).sum()} in the same direction")
    pd.DataFrame({"nm": mid, **{k: z[k].round(1) for k in new},
                  "lowest_2018": np.min([z[k] for k in old], 0).round(1),
                  "highest_2018": np.max([z[k] for k in old], 0).round(1)}).to_csv(out / "processing_check_slope.csv", index=False)


if __name__ == "__main__":
    main()
