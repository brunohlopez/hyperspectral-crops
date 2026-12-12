"""Test the trained 2018 CNN on a new year: flights it never saw, scored against that year's crop map.

python scripts/15_new_year_test.py          every holdout-year line with extracted pixels (02_extract_pixels.py)

The model is models/cnn_field/cnn_final.pt (trained on every 2018 field), used as it is: no retraining
and no tuning. A field's vote is the mean class probability of up to 300 of its pixels, the same rule
as the 2018 cross-validation. Fields of crops the model never learned (idle, olives, strawberries, ...)
can't be right or wrong; they are listed with what the model called them.

Slices: "seen place" fields cover at least half their area with 2018 fields the model trained on (the
same trees or ground years later); "new place" fields are the stricter test. "Bare" fields have a
median NDVI below 0.25, as in 12_pixel_disagreement.py. Macro F1 averages over the crops in the slice.

Outputs in figures/new_year/:
  summary.csv         accuracy, macro F1, crop-group and pixel accuracy for every slice (all, each line
                      with its pixel size, seen vs new place, green vs bare) next to the 2018 cross-validation
  per_crop.csv        field precision / recall / F1 per crop, with the 2018 cross-validation F1
  fields.csv          one row per field
  unknown_crops.csv   crops the model has no class for, and what it called them
  per_crop_f1.png     F1 per crop, new year vs 2018 cross-validation
  confusion.png       field confusion matrix (rows: crop map, columns: CNN vote)
"""
from __future__ import annotations

import torch  # noqa: F401  (first: on this Windows setup torch has to load before pandas)

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from config import ROOT, cnn_dir, line_files, load_config

BARE = 0.25
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
OLD, NEW = "#9aa5b0", "#f47230"


def module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, HERE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def pixel_size(cfg: dict, line: str) -> float:
    from aviris_io import parse_envi_header
    hdr = next(Path(cfg["paths"]["flights_dir"]).rglob(f"{line}_*_img.hdr"))
    return float(parse_envi_header(hdr)["map info"][5])


def seen_places(cfg: dict, fields: pd.DataFrame) -> pd.Series:
    """True where a test field covers at least half its area with 2018 fields the model trained on."""
    import geopandas as gpd
    from i15 import CA_ALBERS, labeled_fields
    train = set(pd.read_csv(ROOT / "models" / "cnn_field" / "field_folds.csv").field_uid)   # same fields for every variant
    f18 = labeled_fields(cfg, 2018)
    f18 = f18[f18.field_uid.isin(train)].to_crs(CA_ALBERS)[["geometry"]]
    seen = {}
    for year, uids in fields.groupby("year").field_uid:
        fy = labeled_fields(cfg, int(year))
        fy = fy[fy.field_uid.isin(set(uids))].to_crs(CA_ALBERS)[["field_uid", "geometry"]]
        near = f18[f18.intersects(fy.union_all().buffer(50))] if hasattr(fy, "union_all") else f18
        inter = gpd.overlay(fy, near, how="intersection", keep_geom_type=True)
        share = inter.assign(a=inter.area).groupby("field_uid").a.sum() / fy.set_index("field_uid").area
        seen.update((share.reindex(fy.field_uid).fillna(0) >= 0.5).to_dict())
    return fields.field_uid.map(seen).fillna(False).astype(bool)


def smooth_segments(X: np.ndarray, wl: np.ndarray, k: int) -> np.ndarray:
    """k-band running mean within each contiguous run of bands (the gaps at removed water bands stay gaps)."""
    if k <= 1:
        return X
    step = np.diff(wl)
    cuts = np.flatnonzero(step > 1.5 * np.median(step)) + 1
    out = np.empty_like(X)
    left, right = k // 2, k - 1 - k // 2
    for seg in np.split(np.arange(X.shape[1]), cuts):
        Ap = np.pad(X[:, seg], ((0, 0), (left, right)), mode="edge")
        c = np.cumsum(np.pad(Ap, ((0, 0), (1, 0))), axis=1)
        out[:, seg] = (c[:, k:] - c[:, :-k]) / k
    return out


def score(f: pd.DataFrame, group: dict) -> dict:
    from sklearn.metrics import f1_score
    k = f[f.known]
    if k.empty:
        return dict(fields=0)
    return dict(fields=len(k), field_accuracy=round((k.vote == k.model_class).mean(), 4),
                macro_f1=round(f1_score(k.model_class, k.vote, labels=sorted(k.model_class.unique()),
                                        average="macro", zero_division=0), 4),
                group_accuracy=round((k.vote.map(group) == k.crop_group).mean(), 4),
                pixel_accuracy=round((k.px_agree * k.n_px).sum() / k.n_px.sum(), 4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--px-per-field", type=int, default=300)
    ap.add_argument("--min-px", type=int, default=20, help="skip fields with fewer usable pixels")
    ap.add_argument("--model", default=None, help="checkpoint (default: cnn_final.pt of the main CNN, cnn_tag in config.yaml)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smooth", type=int, default=1,
                    help="k-band running mean on the new year's spectra before the CNN (1 = none); 2022 pixels "
                         "are ~2-3x noisier band to band than the 2018 training data")
    ap.add_argument("--tag", default=None, help="write to figures/new_year/<tag>/ (default: the model's variant, "
                                                "e.g. robust, or standard)")
    ap.add_argument("--mask-bands", default="",
                    help="nm ranges such as 1570-1585,1965-1975: both CNN channels are set to the training mean "
                         "there, so the model ignores bands where the new year's processing differs")
    args = ap.parse_args()
    cfg = load_config()
    args.model = args.model or str(cnn_dir(cfg, "field") / "cnn_final.pt")
    if args.tag is None:
        name = Path(args.model).resolve().parent.name
        args.tag = name.split("_", 2)[2] if name.count("_") >= 2 else "standard"
    out = Path(cfg["paths"]["figures_dir"]) / "new_year" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    files = line_files(Path(cfg["paths"]["interim_dir"]) / "pixels", cfg, holdout=True)
    if not files:
        sys.exit("No extracted pixels from holdout_years yet: run 02_extract_pixels.py --year 2022 first")
    cnn = module("cnn", "08_train_cnn.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = cnn.load_checkpoint(args.model, device)
    classes, bands = np.array(ck["classes"]), list(ck["bands"])
    wl = np.array([int(c[3:]) for c in bands], dtype=float)
    blank = np.zeros(len(wl), bool)
    for r in filter(None, args.mask_bands.split(",")):
        a, b = (float(x) for x in r.split("-"))
        blank |= (wl >= a) & (wl <= b)
    blank_d = blank | np.r_[blank[1:], False]          # derivative steps that enter a blanked band too
    codes = pd.read_csv(ROOT / "data" / "i15_crop_codes.csv").drop_duplicates("model_class").set_index("model_class")
    group = codes.crop_group.to_dict()
    print(f"model {Path(args.model).name}: {len(classes)} crops, {len(bands)} bands, on {device}"
          + (f"; new-year spectra smoothed over {args.smooth} bands" if args.smooth > 1 else "")
          + (f"; {blank.sum()} bands blanked ({args.mask_bands})" if blank.any() else ""), flush=True)

    parts = []
    for f in files:
        line = f.stem
        d = pd.read_parquet(f)
        d = d.sample(frac=1.0, random_state=args.seed)
        d = d[d.groupby("field_uid").cumcount() < args.px_per_field]
        missing = [b for b in bands if b not in d.columns]
        if missing:
            sys.exit(f"{line}: pixel table lacks {len(missing)} of the model's bands, e.g. {missing[:3]}")
        X = d[bands].to_numpy(np.float32)
        ok = np.isfinite(X).all(1)
        d, X = d[ok], smooth_segments(X[ok], wl, args.smooth)
        Xc, lb, _ = cnn.to_channels(X, wl, ck["stats"])
        Xc[:, 0, blank] = 0.0                            # standardized inputs: 0 is the training mean
        Xc[:, 1, blank_d] = 0.0
        with torch.no_grad():
            P = np.concatenate([cnn.predict(model, torch.from_numpy(Xc[i:i + 65536]).to(device),
                                            torch.from_numpy(lb[i:i + 65536]).to(device))
                                for i in range(0, len(Xc), 65536)])
        d = d.assign(pred=classes[P.argmax(1)])
        d["agree"] = d.pred == d.model_class
        Pm = pd.DataFrame(P, index=d.field_uid.to_numpy()).groupby(level=0).mean()
        g = d.groupby("field_uid")
        fl = g.agg(model_class=("model_class", "first"), crop_group=("crop_group", "first"),
                   n_px=("model_class", "size"), ndvi=("ndvi", "median"), px_agree=("agree", "mean"))
        fl["vote"] = classes[Pm.loc[fl.index].to_numpy().argmax(1)]
        fl["vote_share"] = Pm.loc[fl.index].to_numpy().max(1).round(3)
        fl["line_id"], fl["year"], fl["px_m"] = line, int(line[3:7]), pixel_size(cfg, line)
        parts.append(fl.reset_index())
        print(f"{line}: {len(d):,} px, {len(fl):,} fields, {fl.px_m.iloc[0]} m pixels", flush=True)
    fields = pd.concat(parts, ignore_index=True)
    fields = fields[fields.n_px >= args.min_px].reset_index(drop=True)
    fields["known"] = fields.model_class.isin(classes)
    fields["right"] = fields.known & (fields.vote == fields.model_class)
    fields["bare"] = fields.ndvi < BARE
    fields["seen_place"] = seen_places(cfg, fields)
    fields.to_csv(out / "fields.csv", index=False)

    # -- summary: the 2018 cross-validation first, then every slice of the new year
    rows = []
    mdir = Path(args.model).resolve().parent
    for cv, label in ((mdir.name, "2018 cross-validation: unseen fields"),
                      (mdir.name.replace("cnn_field", "cnn_spatial"), "2018 cross-validation: unseen 10 km areas")):
        if not (ROOT / "models" / cv / "metrics.json").exists():
            continue
        m = json.loads((ROOT / "models" / cv / "metrics.json").read_text())
        rows.append(dict(slice=label, fields=m.get("field_observations"), field_accuracy=m.get("field_accuracy"),
                         macro_f1=m.get("field_macro_f1"), group_accuracy=m.get("group_accuracy"),
                         pixel_accuracy=m.get("pixel_accuracy")))
    yrs = "/".join(str(y) for y in sorted(fields.year.unique()))
    slices = [(f"{yrs}: all fields", fields)]
    slices += [(f"{yrs}: line {ln} ({px:g} m pixels)", s) for (ln, px), s in fields.groupby(["line_id", "px_m"])]
    slices += [(f"{yrs}: places trained on in 2018", fields[fields.seen_place]),
               (f"{yrs}: new places", fields[~fields.seen_place]),
               (f"{yrs}: green fields (NDVI >= {BARE})", fields[~fields.bare]),
               (f"{yrs}: bare fields (NDVI < {BARE})", fields[fields.bare])]
    rows += [dict(slice=name, **score(s, group)) for name, s in slices]
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    # -- per crop
    from sklearn.metrics import precision_recall_fscore_support
    k = fields[fields.known]
    crops = sorted(k.model_class.unique())
    pr, rc, f1, n = precision_recall_fscore_support(k.model_class, k.vote, labels=crops, zero_division=0)
    old = pd.read_csv(mdir / "per_class.csv").set_index("crop")
    per = pd.DataFrame({"crop": crops, "n_fields": n, "precision": pr.round(3), "recall": rc.round(3),
                        "f1": f1.round(3)})
    per["f1_2018_cv"] = per.crop.map(old.field_f1)
    per["n_2018"] = per.crop.map(old.n_field_obs)
    per.sort_values("n_fields", ascending=False).to_csv(out / "per_crop.csv", index=False)

    unk = fields[~fields.known]
    if len(unk):
        top = unk.groupby("model_class").vote.apply(
            lambda v: ", ".join(f"{c} {s:.0%}" for c, s in v.value_counts(normalize=True).head(3).items()))
        pd.DataFrame({"n_fields": unk.model_class.value_counts(), "called": top}).rename_axis("crop") \
            .sort_values("n_fields", ascending=False).to_csv(out / "unknown_crops.csv")

    # -- figures
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT_2,
                         "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})
    allrow = summary[summary.slice.str.endswith(": all fields")].iloc[0]
    pp = per[per.n_fields >= 3].sort_values("f1")
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(pp) + 1.6))
    y = np.arange(len(pp))
    ax.barh(y + 0.2, pp.f1_2018_cv, 0.38, color=OLD, label="2018 cross-validation")
    ax.barh(y - 0.2, pp.f1, 0.38, color=NEW, label=f"{yrs} flights the model never saw")
    ax.set_yticks(y, [f"{c.replace('_', ' ').capitalize()}  (n={n})" for c, n in zip(pp.crop, pp.n_fields)])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Field F1")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"On {yrs} flights the 2018 CNN calls {allrow.field_accuracy:.0%} of fields right "
                 f"(2018 cross-validation: {summary.iloc[0].field_accuracy:.0%})", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "per_crop_f1.png", dpi=160)
    plt.close(fig)

    truth = [c for c in crops if (k.model_class == c).sum() >= 3]
    votes = sorted(set(k[k.model_class.isin(truth)].vote))
    cm = pd.crosstab(k.model_class, k.vote).reindex(index=truth, columns=votes, fill_value=0)
    cmn = cm.div(cm.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(0.42 * len(votes) + 3, 0.38 * len(truth) + 2))
    ax.imshow(cmn.to_numpy(), cmap="Oranges", vmin=0, vmax=1, aspect="auto")
    for i in range(len(truth)):
        for j in range(len(votes)):
            if cmn.iat[i, j] >= 0.1:
                ax.text(j, i, f"{cmn.iat[i, j]:.0%}".replace("%", ""), ha="center", va="center", fontsize=7,
                        color="white" if cmn.iat[i, j] > 0.6 else TEXT)
    ax.set_xticks(range(len(votes)), [v.replace("_", " ") for v in votes], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(truth)), [f"{t.replace('_', ' ')} ({cm.loc[t].sum()})" for t in truth], fontsize=8)
    ax.set_xlabel("CNN vote")
    ax.set_ylabel("Crop map (fields)")
    ax.set_title(f"{yrs}: where each crop's fields went (% of the row)", loc="left", color=TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=160)
    plt.close(fig)

    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(summary.to_string(index=False))
        print(per.sort_values("n_fields", ascending=False).head(25).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
