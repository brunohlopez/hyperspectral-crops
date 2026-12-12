"""Experiment grid: what each data/evaluation change does to accuracy (random forest).

python scripts/07_experiments.py                    # all experiments
python scripts/07_experiments.py --px-per-field 80 --trees 100

Experiments (each adds one change to the one before it):
  E0  raw 352 bands, RANDOM PIXEL split        (leaky: shows how optimistic a random split is)
  E1  raw 352 bands, spatial 10 km blocks      (the strict test used so far)
  E2  raw 352 bands, field-grouped CV          (tweak 1: fair test, every date of a field together, crops balanced)
  E3  + trimmed bands 420-2400 nm, no 940/1130 (tweak 2)
  E4  + brightness-normalized spectra + first derivative + 1 brightness feature (tweak 3)
  E5  + field-level features (median & spread of every feature per field) (tweak 4)
  E6  + only label what's visible: annual fields with NDVI < 0.3 -> 'harvested_bare' (tweak 5)
E3-E6 are also scored with the strict spatial blocks, so both numbers can be reported.

Outputs in models/experiments/: results.csv, per_class_f1.csv, experiments.png
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedGroupKFold

from config import ROOT, line_files, load_config

META = ["field_obs", "field_uid", "line_id", "model_class", "crop_group", "perennial", "fold", "ndvi",
        "row", "col"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230"]


# ----------------------------------------------------------------------------- data
def load(proc_dir: Path, px_per_field: int, seed: int) -> pd.DataFrame:
    """Up to px_per_field pixels per field observation, from every line not listed under exclude_lines."""
    cfg = load_config()
    parts = []
    for f in line_files(proc_dir, cfg):
        d = pd.read_parquet(f)
        d = d.sample(frac=1.0, random_state=seed)
        d = d[d.groupby("field_obs").cumcount() < px_per_field]
        parts.append(d[META + [c for c in d.columns if c.startswith("wl_")]])
        print(f"  loaded {f.stem}: {len(d):,} px", flush=True)
    df = pd.concat(parts, ignore_index=True)
    # leaving lines out can push a crop under the minimum number of fields: apply the rule again
    min_f = cfg["dataset"]["min_fields_per_class"]
    n_f = df.groupby("model_class").field_uid.nunique()
    small = n_f[n_f < min_f]
    if len(small):
        print(f"  dropping crops with fewer than {min_f} fields after exclusions: "
              + ", ".join(f"{c} ({n})" for c, n in small.items()), flush=True)
        df = df[~df.model_class.isin(small.index)].reset_index(drop=True)
    return df


def bands_of(df, trim: bool) -> list[str]:
    cols = [c for c in df.columns if c.startswith("wl_")]
    if not trim:
        return cols
    keep = []
    for c in cols:
        w = int(c[3:])
        if w < 420 or w > 2400 or 925 <= w <= 975 or 1105 <= w <= 1160:
            continue
        keep.append(c)
    return keep


def shape_features(X: np.ndarray, wl: np.ndarray) -> np.ndarray:
    """Brightness-normalized spectrum + its first derivative (within contiguous segments) + brightness."""
    bright = X.mean(1, keepdims=True)
    Xn = X / np.clip(bright, 1e-4, None)
    step = np.diff(wl)
    contiguous = step <= 1.5 * np.median(step)  # no slope across removed band gaps
    deriv = (np.diff(Xn, axis=1) / step)[:, contiguous]
    return np.hstack([Xn, deriv, np.log(np.clip(bright, 1e-4, None))]).astype(np.float32)


def field_table(F: np.ndarray, df: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """Per field observation: median, 25th and 75th percentile of each feature."""
    g = pd.DataFrame(F).groupby(df.field_obs.to_numpy())
    med, q25, q75 = g.median(), g.quantile(0.25), g.quantile(0.75)
    Xf = np.hstack([med.to_numpy(), (q75 - q25).to_numpy()]).astype(np.float32)
    meta = (df.groupby("field_obs")
              .agg(field_uid=("field_uid", "first"), model_class=("model_class", "first"),
                   crop_group=("crop_group", "first"), perennial=("perennial", "first"),
                   fold=("fold", "first"), ndvi=("ndvi", "median"))
              .reindex(med.index))
    return Xf, meta


# ----------------------------------------------------------------------------- CV
def splits(scheme: str, y, groups, folds, n=5, seed=42):
    if scheme == "random":
        yield from KFold(n, shuffle=True, random_state=seed).split(y)
    elif scheme == "spatial":
        for k in np.unique(folds):
            yield np.flatnonzero(folds != k), np.flatnonzero(folds == k)
    elif scheme == "field":
        yield from StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups)


def class_balanced_weights(y, field_ids) -> np.ndarray:
    w = 1.0 / pd.Series(field_ids).map(pd.Series(field_ids).value_counts()).to_numpy()
    tot = pd.Series(w).groupby(y).transform("sum").to_numpy()
    w = w / tot
    return w / w.mean()


def run_cv(X, y, field_obs, field_uid, folds, scheme, trees, seed, group_of):
    classes = np.array(sorted(np.unique(y)))
    proba = np.zeros((len(y), len(classes)), dtype=np.float32)
    w = class_balanced_weights(y, field_obs)
    for tr, te in splits(scheme, y, field_uid, folds):
        rf = RandomForestClassifier(n_estimators=trees, max_features="sqrt", min_samples_leaf=2,
                                    n_jobs=-1, random_state=seed).fit(X[tr], y[tr], sample_weight=w[tr])
        proba[np.ix_(te, np.searchsorted(classes, rf.classes_))] = rf.predict_proba(X[te])
    # field-level vote (mean probability); for field-level features this is one row per field already
    P = pd.DataFrame(proba, columns=classes)
    P["field_obs"] = field_obs
    mean = P.groupby("field_obs").mean()
    truth = pd.Series(y, index=field_obs).groupby(level=0).first().reindex(mean.index)
    fpred = mean.idxmax(axis=1)
    pix_pred = classes[proba.argmax(1)]
    return {
        "pixel_acc": accuracy_score(y, pix_pred) if len(y) != len(truth) else np.nan,
        "field_acc": accuracy_score(truth, fpred),
        "field_macro_f1": f1_score(truth, fpred, average="macro"),
        "group_acc": float(np.mean(truth.map(group_of).to_numpy() == fpred.map(group_of).to_numpy())),
        "per_class_f1": pd.Series(f1_score(truth, fpred, labels=classes, average=None, zero_division=0),
                                  index=classes),
    }


# ----------------------------------------------------------------------------- chart
def plot(results: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, metric, title in [(axes[0], "field_acc", "Fields classified correctly"),
                              (axes[1], "field_macro_f1", "Macro F1 (every crop counts equally)")]:
        exps = list(dict.fromkeys(results.experiment))
        x = np.arange(len(exps))
        for i, (scheme, label) in enumerate([("field", "Unseen fields"), ("spatial", "Unseen 10 km areas")]):
            vals = [results[(results.experiment == e) & (results.cv == scheme)][metric].max() for e in exps]
            ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=SERIES[i], label=label,
                   edgecolor="white", linewidth=1)
        rnd = results[results.cv == "random"]
        if len(rnd):
            xi = exps.index(rnd.experiment.iloc[0])
            ax.bar(xi, rnd[metric].iloc[0], width=0.36, color="#bdbdbd", label="Random pixel split (leaky)",
                   edgecolor="white", linewidth=1)
        ax.set_xticks(x, [e.split(" ", 1)[0] for e in exps])
        ax.set_ylim(0, 1)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.text(0.01, 0.01, "  ".join(dict.fromkeys(results.experiment)), fontsize=7, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px-per-field", type=int, default=80)
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ndvi-visible", type=float, default=0.3)
    ap.add_argument("--only", nargs="*", help="run only these experiment ids, e.g. E2 E4")
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. px300")
    args = ap.parse_args()
    cfg = load_config()
    out = ROOT / "models" / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sfx = f"_{args.tag}" if args.tag else ""

    print("Loading ...", flush=True)
    df = load(Path(cfg["paths"]["processed_dir"]) / "pixels", args.px_per_field, args.seed)
    group_of = df.drop_duplicates("model_class").set_index("model_class").crop_group.to_dict()
    group_of["harvested_bare"] = "harvested_bare"
    y = df.model_class.to_numpy()
    fo, fu, folds = df.field_obs.to_numpy(), df.field_uid.to_numpy(), df.fold.to_numpy()
    if len(np.unique(folds)) < 2:
        print("Only one spatial block in this data: spatial CV will be skipped.")

    raw = bands_of(df, trim=False)
    trim = bands_of(df, trim=True)
    X_raw = df[raw].to_numpy(np.float32)
    X_trim = df[trim].to_numpy(np.float32)
    X_shape = shape_features(X_trim, np.array([int(c[3:]) for c in trim], dtype=float))
    print(f"{len(df):,} pixels, {df.field_obs.nunique():,} field obs, {df.model_class.nunique()} crops; "
          f"raw {X_raw.shape[1]} / trimmed {X_trim.shape[1]} / shape {X_shape.shape[1]} features", flush=True)

    Xf, fmeta = field_table(X_shape, df)
    yf = fmeta.model_class.to_numpy()
    visible = fmeta.perennial.astype(bool).to_numpy() | (fmeta.ndvi.to_numpy() >= args.ndvi_visible)
    yf_vis = np.where(visible, yf, "harvested_bare")
    print(f"tweak 5: {int((~visible).sum())} of {len(visible)} annual field obs relabeled harvested_bare", flush=True)

    plan = [
        ("E0 raw, random split", X_raw, y, fo, fu, folds, ["random"]),
        ("E1 raw, spatial blocks", X_raw, y, fo, fu, folds, ["spatial"]),
        ("E2 raw, field CV", X_raw, y, fo, fu, folds, ["field"]),
        ("E3 +trim bands", X_trim, y, fo, fu, folds, ["field", "spatial"]),
        ("E4 +shape features", X_shape, y, fo, fu, folds, ["field", "spatial"]),
        ("E5 +field-level", Xf, yf, fmeta.index.to_numpy(), fmeta.field_uid.to_numpy(), fmeta.fold.to_numpy(),
         ["field", "spatial"]),
        ("E6 +visible labels", Xf, yf_vis, fmeta.index.to_numpy(), fmeta.field_uid.to_numpy(),
         fmeta.fold.to_numpy(), ["field", "spatial"]),
    ]
    rows, per_class = [], {}
    for name, X, yy, fobs, fuid, fld, schemes in plan:
        if args.only and name.split()[0] not in args.only:
            continue
        for scheme in schemes:
            if scheme == "spatial" and len(np.unique(fld)) < 2:
                continue
            r = run_cv(X, yy, fobs, fuid, fld, scheme, args.trees, args.seed, group_of)
            per_class[f"{name.split()[0]}_{scheme}"] = r.pop("per_class_f1")
            rows.append({"experiment": name, "cv": scheme, **{k: round(float(v), 4) for k, v in r.items()}})
            print(f"{name:28s} {scheme:8s} field acc {r['field_acc']:.3f}  macro F1 {r['field_macro_f1']:.3f}  "
                  f"group acc {r['group_acc']:.3f}   ({(time.time() - t0) / 60:.1f} min)", flush=True)
            pd.DataFrame(rows).to_csv(out / f"results{sfx}.csv", index=False)  # save as we go

    results = pd.DataFrame(rows)
    pd.DataFrame(per_class).round(3).to_csv(out / f"per_class_f1{sfx}.csv")
    if not args.only:
        plot(results, out / f"experiments{sfx}.png")
    with pd.option_context("display.width", 160):
        print(results.to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
