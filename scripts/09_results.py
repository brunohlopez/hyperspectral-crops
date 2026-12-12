"""Results package: one comparison chart, per-crop scores and confusion matrices.

python scripts/09_results.py

Reads what 07_experiments.py and 08_train_cnn.py wrote and makes, in figures/results/:
  model_comparison.png    every model on the two honest tests (unseen fields, unseen 10 km areas)
  per_crop_f1.png         F1 per crop, random forest vs 1D-CNN, on unseen fields
  confusion_cnn_field.png    which crop the CNN calls each crop (unseen fields)
  confusion_cnn_spatial.png  the same for unseen 10 km areas
  results_summary.csv     the numbers behind the comparison chart
All scores are per field observation (one field on one flight): the field's pixels vote with
their mean probability. No numbers are typed in here; everything is read from the model folders.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import line_files, ROOT, cnn_dir, excluded_lines, load_config

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#bdbdbd"
TEXT, TEXT_2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#444444", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def pretty(c: str) -> str:
    return c.replace("_", " ").capitalize()


def read_json(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------- numbers
CNN_STD = "1D-CNN, shape features, 300 px/field"
CNN_ROBUST = "1D-CNN, robust: no absorption bands, augmented"


def collect(models: Path) -> pd.DataFrame:
    rows = []
    grid = models / "experiments" / "results.csv"
    if grid.exists():
        g = pd.read_csv(grid)
        for exp, cv, name in [("E2", "field", "Random forest, raw bands"),
                              ("E1", "spatial", "Random forest, raw bands"),
                              ("E4", "field", "Random forest, shape features, 80 px/field"),
                              ("E4", "spatial", "Random forest, shape features, 80 px/field")]:
            r = g[g.experiment.str.startswith(exp + " ") & (g.cv == cv)]
            if len(r):
                rows.append({"model": name, "cv": cv, **r.iloc[0][["field_acc", "field_macro_f1", "group_acc"]]})
    fair = models / "experiments" / "results_px300.csv"
    if fair.exists():
        for _, r in pd.read_csv(fair).iterrows():
            rows.append({"model": "Random forest, shape features, 300 px/field", "cv": r.cv,
                         "field_acc": r.field_acc, "field_macro_f1": r.field_macro_f1, "group_acc": r.group_acc})
    for suffix, name in (("", CNN_STD), ("_robust", CNN_ROBUST)):
        for cv in ("field", "spatial"):
            m = read_json(models / f"cnn_{cv}{suffix}" / "metrics.json")
            if m:
                rows.append({"model": name, "cv": cv, "field_acc": m["field_accuracy"],
                             "field_macro_f1": m["field_macro_f1"], "group_acc": m["group_accuracy"]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- charts
def comparison(res: pd.DataFrame, out: Path, note: str = "") -> None:
    order = [m for m in ["Random forest, raw bands", "Random forest, shape features, 80 px/field",
                         "Random forest, shape features, 300 px/field", CNN_STD, CNN_ROBUST]
             if m in set(res.model)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.62 * len(order) + 1.5), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, cv, title in [(axes[0], "field", "Unseen fields (field-grouped 5-fold CV)"),
                          (axes[1], "spatial", "Unseen 10 km areas (spatial-block CV)")]:
        sub = res[res.cv == cv].set_index("model").reindex(order)
        for j, (metric, color, label) in enumerate([("field_acc", BLUE, "Fields correct"),
                                                    ("field_macro_f1", ORANGE, "Macro F1 (each crop equal)")]):
            yy = y + (0.19 if j == 0 else -0.19)
            ax.barh(yy, sub[metric], height=0.36, color=color, label=label)
            for v, yi in zip(sub[metric], yy):
                if pd.notna(v):
                    ax.text(v + 0.012, yi, f"{v:.0%}" if j == 0 else f"{v:.2f}", va="center",
                            fontsize=8.5, color=TEXT)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_title(title, color=TEXT)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, order)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.6, 0.0), ncol=2)
    # headline only if the data say so
    cnn = res[res.model == CNN_STD].set_index("cv")
    rf = res[res.model.str.startswith("Random forest")].groupby("cv")[["field_acc", "field_macro_f1"]].max()
    wins = all(cnn.at[cv, m] > rf.at[cv, m] for cv in cnn.index if cv in rf.index
               for m in ("field_acc", "field_macro_f1"))
    head = ("The 1D-CNN beats every random forest on both tests" if wins
            else "Random forest vs 1D-CNN on the two honest tests")
    fig.suptitle(head, x=0.01, ha="left", fontsize=12, color=TEXT, y=1.02)
    if note:
        fig.text(0.01, -0.12, note, fontsize=8.5, color=TEXT_2)
    fig.savefig(out)
    plt.close(fig)


def per_crop(models: Path, out: Path, cnn_field: Path | None = None) -> pd.DataFrame | None:
    cnn = (cnn_field or models / "cnn_field") / "per_class.csv"
    if not cnn.exists():
        return None
    c = pd.read_csv(cnn).set_index("crop")
    rf_path = models / "experiments" / "per_class_f1_px300.csv"
    rf_label = "Random forest (300 px/field)"
    if not rf_path.exists():
        rf_path, rf_label = models / "experiments" / "per_class_f1.csv", "Random forest (80 px/field)"
    rf = pd.read_csv(rf_path, index_col=0)["E4_field"] if rf_path.exists() else None
    c = c.sort_values("field_f1")
    fig, ax = plt.subplots(figsize=(6.6, 0.27 * len(c) + 1.2))
    y = np.arange(len(c))
    if rf is not None:
        r = rf.reindex(c.index)
        ax.hlines(y, np.minimum(r, c.field_f1), np.maximum(r, c.field_f1), color=GREY, lw=1.2, zorder=1)
        ax.scatter(r, y, s=34, facecolor="white", edgecolor=ORANGE, lw=1.5, label=rf_label, zorder=2)
    ax.scatter(c.field_f1, y, s=38, color=BLUE, zorder=3,
               label="1D-CNN (robust)" if "robust" in str(cnn) else "1D-CNN")
    ax.set_yticks(y, [f"{pretty(k)}  (n={int(n)})" for k, n in zip(c.index, c.n_field_obs)])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("F1 score on unseen fields (1 = perfect)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper left")
    ax.set_title("Per-crop score, unseen fields. n = field observations", color=TEXT)
    fig.savefig(out)
    plt.close(fig)
    t = c[["field_f1", "n_field_obs"]].rename(columns={"field_f1": "cnn_f1"})
    if rf is not None:
        t["rf_f1"] = rf.reindex(c.index)
    return t


def crop_order(cfg: dict, classes) -> list[str]:
    """Crops ordered by crop group, then name, so related crops sit next to each other."""
    groups = {}
    for f in line_files(Path(cfg["paths"]["processed_dir"]) / "pixels", cfg, quiet=True):
        d = pd.read_parquet(f, columns=["model_class", "crop_group"]).drop_duplicates()
        groups.update(dict(zip(d.model_class, d.crop_group)))
    return sorted(classes, key=lambda c: (groups.get(c, "zzz"), c)), groups


def confusion(fp: pd.DataFrame, order, groups, title: str, out: Path) -> None:
    cm = pd.crosstab(fp.truth, fp.pred).reindex(index=order, columns=order, fill_value=0)
    n = cm.sum(axis=1)
    rec = cm.div(n.replace(0, np.nan), axis=0).fillna(0) * 100
    k = len(order)
    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    im = ax.imshow(rec.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    for i in range(k):
        for j in range(k):
            v = rec.iat[i, j]
            if i == j or v >= 10:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v >= 55 else TEXT)
    labels = [f"{pretty(c)} ({int(m)})" for c, m in zip(order, n)]
    ax.set_yticks(range(k), labels)
    ax.set_xticks(range(k), [pretty(c) for c in order], rotation=60, ha="right", rotation_mode="anchor")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # thin lines between crop groups
    g = [groups.get(c, "") for c in order]
    for i in range(1, k):
        if g[i] != g[i - 1]:
            ax.axhline(i - 0.5, color="white", lw=2)
            ax.axvline(i - 0.5, color="white", lw=2)
    ax.set_xlabel("Predicted crop")
    ax.set_ylabel("i15 crop (field observations)")
    acc = (fp.truth == fp.pred).mean()
    ax.set_title(f"{title}: {acc:.0%} of {len(fp):,} field observations correct", color=TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("% of the row's fields (diagonal and cells ≥ 10% printed)")
    cb.outline.set_visible(False)
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    models = ROOT / "models"
    out = Path(cfg["paths"]["figures_dir"]) / "results"
    out.mkdir(parents=True, exist_ok=True)

    res = collect(models)
    if res.empty:
        sys.exit("No results found; run 07_experiments.py and 08_train_cnn.py first")
    res.round(4).to_csv(out / "results_summary.csv", index=False)
    print(res.round(3).to_string(index=False))
    ex = excluded_lines(cfg)
    note = ("Left out: flight line " + "; ".join(f"{k} ({v})" for k, v in ex.items())) if ex else ""
    comparison(res, out / "model_comparison.png", note)
    t = per_crop(models, out / "per_crop_f1.png", cnn_dir(cfg, "field"))
    if t is not None:
        t.round(3).sort_values("cnn_f1", ascending=False).to_csv(out / "per_crop_f1.csv")

    for cv, title in [("field", "1D-CNN on unseen fields"), ("spatial", "1D-CNN on unseen 10 km areas")]:
        fpath = cnn_dir(cfg, cv) / "field_predictions.csv"
        if not fpath.exists():
            print(f"skip confusion {cv}: {fpath} missing (re-run 08_train_cnn.py)")
            continue
        fp = pd.read_csv(fpath)
        order, groups = crop_order(cfg, sorted(set(fp.truth) | set(fp.pred)))
        confusion(fp, order, groups, title, out / f"confusion_cnn_{cv}.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
