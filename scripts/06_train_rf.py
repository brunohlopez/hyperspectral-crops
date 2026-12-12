"""Train and evaluate a random forest crop classifier on the pixel table.

python scripts/06_train_rf.py                         # 352-band grid (water-vapor bands removed)
python scripts/06_train_rf.py --drop-residual-wv      # also drop the small leftover dips at ~940 and ~1130 nm
python scripts/06_train_rf.py --px-per-field 500 --trees 300

Evaluation is spatial: each fold holds out whole 10 km blocks, so a test field (or its
neighbor, or the same field on another date) is never seen in training. Scores are given
per pixel and per field (all of a field's test pixels vote by averaging their probabilities).

Outputs in models/rf_<tag>/:
  metrics.json, per_class.csv          accuracy, macro F1, per-crop precision/recall/F1
  test_predictions.parquet             out-of-fold predictions for every test pixel
  confusion_fields.png                 field-level confusion matrix (rows sum to 1)
  importance_by_wavelength.png         which wavelengths the forest relies on
  rf_all_data.joblib                   final model trained on every fold
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from config import ROOT, line_files, load_config

TEXT, TEXT_2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"
BLUES = LinearSegmentedColormap.from_list(
    "blue_seq", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def load_training_table(proc_dir: Path, px_per_field: int, seed: int) -> pd.DataFrame:
    """Up to N random pixels per field observation, read one line file at a time."""
    parts = []
    for f in line_files(proc_dir, load_config()):
        d = pd.read_parquet(f)
        d = d.sample(frac=1.0, random_state=seed)
        d = d[d.groupby("field_obs").cumcount() < px_per_field]
        parts.append(d)
        print(f"  {f.stem}: {len(d):,} pixels", flush=True)
    if not parts:
        sys.exit(f"No dataset in {proc_dir}; run 03_build_dataset.py first")
    return pd.concat(parts, ignore_index=True)


def training_weights(df: pd.DataFrame) -> np.ndarray:
    """Each field observation sums to 1, then each crop class sums to the same total."""
    w = 1.0 / df.groupby("field_obs").field_obs.transform("size").to_numpy()
    class_total = pd.Series(w).groupby(df.model_class.to_numpy()).transform("sum").to_numpy()
    w = w / class_total
    return w / w.mean()


def field_votes(test: pd.DataFrame, proba: np.ndarray, classes: np.ndarray) -> pd.DataFrame:
    p = pd.DataFrame(proba, columns=classes)
    p["field_obs"] = test.field_obs.to_numpy()
    mean = p.groupby("field_obs").mean()
    truth = test.groupby("field_obs").model_class.first()
    return pd.DataFrame({"true": truth, "pred": mean.idxmax(axis=1).reindex(truth.index)})


def plot_confusion(true, pred, classes, out: Path, title: str) -> None:
    cm = pd.crosstab(pd.Categorical(true, classes), pd.Categorical(pred, classes), dropna=False)
    cm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    n = len(classes)
    fig, ax = plt.subplots(figsize=(3.0 + 0.36 * n, 2.4 + 0.36 * n))
    im = ax.imshow(cm.to_numpy(), cmap=BLUES, vmin=0, vmax=1)
    labels = [c.replace("_", " ") for c in classes]
    ax.set_xticks(range(n), labels, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), labels, fontsize=8)
    for i in range(n):
        v = cm.iat[i, i]
        ax.text(i, i, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center", fontsize=6.5,
                color="#ffffff" if v > 0.55 else TEXT)
    ax.set_xlabel("Predicted crop", color=TEXT_2)
    ax.set_ylabel("True crop (i15)", color=TEXT_2)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.set_label("Share of the true crop's fields")
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_importance(wl: np.ndarray, imp: np.ndarray, bad_ranges, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    step = np.median(np.diff(wl))
    cut = np.flatnonzero(np.diff(wl) > 1.5 * step) + 1
    x, y = np.insert(wl, cut, np.nan), np.insert(imp, cut, np.nan)
    for lo, hi in bad_ranges:
        ax.axvspan(lo, hi, color="#f3f3f3", lw=0, zorder=0)
    ax.fill_between(x, 0, y, color=BLUE, alpha=0.18, lw=0)
    ax.plot(x, y, color=BLUE, lw=2)
    for xpos, name, ha in [(550, "green", "center"), (670, "red ", "right"), (720, " red edge", "left"),
                           (970, "water", "center"), (1200, "leaf water", "center"),
                           (1650, "SWIR 1", "center"), (2200, "SWIR 2", "center")]:
        if wl.min() <= xpos <= wl.max():
            ax.axvline(xpos, color=GRID, lw=0.8, zorder=0)
            ax.text(xpos, np.nanmax(imp) * 1.06, name, ha=ha, fontsize=7.5, color=TEXT_2)
    ax.set_xlim(wl.min(), wl.max())
    ax.set_ylim(0, np.nanmax(imp) * 1.15)
    ax.set_xlabel("Wavelength (nm)", color=TEXT_2)
    ax.set_ylabel("Feature importance", color=TEXT_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.6)
    ax.set_title("Which wavelengths the random forest relies on (gray = removed water-vapor bands)",
                 loc="left", fontsize=11, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--px-per-field", type=int, default=300)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--min-leaf", type=int, default=2)
    ap.add_argument("--drop-residual-wv", action="store_true",
                    help="also drop 925-975 nm and 1105-1160 nm (leftover water-vapor dips)")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = load_config()
    t0 = time.time()

    print("Loading training table ...", flush=True)
    df = load_training_table(Path(cfg["paths"]["processed_dir"]) / "pixels", args.px_per_field, args.seed)
    bands = [c for c in df.columns if c.startswith("wl_")]
    if args.drop_residual_wv:
        bands = [c for c in bands if not (925 <= int(c[3:]) <= 975 or 1105 <= int(c[3:]) <= 1160)]
    wl = np.array([int(c[3:]) for c in bands], dtype=float)
    X = df[bands].to_numpy(np.float32)
    y = df.model_class.to_numpy()
    w = training_weights(df)
    classes = np.array(sorted(df.model_class.unique()))
    tag = f"{len(bands)}bands" + ("_noresidualwv" if args.drop_residual_wv else "")
    out = ROOT / "models" / f"rf_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(df):,} pixels, {df.field_obs.nunique():,} field observations, {len(classes)} crops, "
          f"{len(bands)} bands -> {out}", flush=True)

    rf_kwargs = dict(n_estimators=args.trees, max_features="sqrt", min_samples_leaf=args.min_leaf,
                     n_jobs=args.jobs, random_state=args.seed)
    if df.fold.nunique() < 2:  # tiny datasets (one 10 km block): fall back to folds by field
        import zlib
        print("Only one spatial block: using folds by field instead (less strict).", flush=True)
        df["fold"] = df.field_uid.map(lambda u: zlib.crc32(u.encode()) % 5).astype("int8")
    proba = np.zeros((len(df), len(classes)), dtype=np.float32)
    for k in sorted(df.fold.unique()):
        tr, te = df.fold.to_numpy() != k, df.fold.to_numpy() == k
        rf = RandomForestClassifier(**rf_kwargs).fit(X[tr], y[tr], sample_weight=w[tr])
        # map this fold's classes onto the full class list (a fold can miss a rare crop)
        idx = np.searchsorted(classes, rf.classes_)
        proba[np.ix_(te, idx)] = rf.predict_proba(X[te])
        acc = accuracy_score(y[te], classes[proba[te].argmax(1)])
        print(f"fold {k}: train {tr.sum():,} / test {te.sum():,} pixels, pixel accuracy {acc:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del rf

    pred = classes[proba.argmax(1)]
    fields = field_votes(df, proba, classes)
    metrics = {
        "bands": len(bands), "pixels": int(len(df)), "field_observations": int(len(fields)),
        "crops": int(len(classes)), "trees": args.trees, "px_per_field": args.px_per_field,
        "pixel_accuracy": round(float(accuracy_score(y, pred)), 4),
        "pixel_macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "field_accuracy": round(float(accuracy_score(fields.true, fields.pred)), 4),
        "field_macro_f1": round(float(f1_score(fields.true, fields.pred, average="macro")), 4),
    }
    p, r, f1, n = precision_recall_fscore_support(fields.true, fields.pred, labels=classes, zero_division=0)
    per_class = pd.DataFrame({"crop": classes, "field_precision": p, "field_recall": r, "field_f1": f1,
                              "n_field_obs": n}).round(3).sort_values("field_f1", ascending=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    per_class.to_csv(out / "per_class.csv", index=False)
    keep = ["line_id", "field_uid", "field_obs", "model_class", "fold", "row", "col", "x_albers", "y_albers"]
    preds = df[keep].copy()
    preds["pred"] = pred
    preds["confidence"] = proba.max(1)
    preds.to_parquet(out / "test_predictions.parquet", index=False)
    plot_confusion(fields.true, fields.pred, list(classes), out / "confusion_fields.png",
                   f"Field-level confusion, spatial 5-fold CV ({metrics['field_accuracy']:.0%} of fields correct)")

    print("Training final model on all data ...", flush=True)
    rf = RandomForestClassifier(**rf_kwargs).fit(X, y, sample_weight=w)
    joblib.dump({"model": rf, "bands": bands}, out / "rf_all_data.joblib", compress=3)
    plot_importance(wl, rf.feature_importances_, cfg["spectral_grid"]["bad_ranges_nm"],
                    out / "importance_by_wavelength.png")

    print(json.dumps(metrics, indent=2))
    with pd.option_context("display.width", 160):
        print(per_class.to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
