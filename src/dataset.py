"""Combine per-line pixel tables into the training dataset (no model training here).

Works one flight line at a time, so the dataset can be much larger than memory.

Output: data/processed/pixels/<line_id>.parquet (read the folder with pd.read_parquet), with
  field_obs     field_uid + line_id: one field seen on one flight (a field flown 3 times = 3 obs)
  n_px_field    pixels kept for that field observation
  weight        1 / n_px_field: every field observation sums to 1, so big fields don't dominate
  fold          0..n_folds-1 by spatial block, for spatial cross-validation
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from config import band_columns, wavelength_grid

META = ["model_class", "field_uid", "line_id", "year", "crop_group"]


def class_stats(files: list[Path]) -> pd.DataFrame:
    meta = pd.concat([pd.read_parquet(f, columns=META) for f in files], ignore_index=True)
    stats = (meta.groupby("model_class")
                 .agg(n_pixels=("field_uid", "size"), n_fields=("field_uid", "nunique"),
                      n_lines=("line_id", "nunique"), n_years=("year", "nunique"),
                      crop_group=("crop_group", "first"))
                 .sort_values("n_pixels", ascending=False))
    obs = meta.groupby(["model_class", "field_uid", "line_id"]).size()
    stats["median_px_per_field"] = obs.groupby("model_class").median().reindex(stats.index).astype(int)
    return stats


def build_dataset(cfg: dict, pixel_dir: Path, out_dir: Path) -> pd.DataFrame:
    from config import line_files
    files = line_files(pixel_dir, cfg)          # leaves out exclude_lines and holdout_years
    if not files:
        raise FileNotFoundError(f"No per-line pixel tables in {pixel_dir}; run 02_extract_pixels.py first")
    d = cfg["dataset"]

    stats = class_stats(files)
    stats["kept"] = (stats.n_fields >= d["min_fields_per_class"]) & (stats.n_pixels >= d["min_pixels_per_class"])
    keep = set(stats.index[stats.kept])

    # wavelength columns that are NaN anywhere (a sensor that doesn't cover the whole grid) are dropped everywhere
    bands = band_columns(wavelength_grid(cfg))
    bad_cols: set[str] = set()
    for f in files:
        b = pd.read_parquet(f, columns=[c for c in bands if c not in bad_cols])
        bad_cols |= set(b.columns[b.isna().any()])
        del b

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        old.unlink()
    cap = d.get("max_pixels_per_class")
    rng = np.random.default_rng(0)
    final_counts: dict[str, int] = {}
    for f in files:
        df = pd.read_parquet(f)
        df = df[df.model_class.isin(keep)].drop(columns=list(bad_cols))
        if df.empty:
            continue
        if cap:  # optional per-class cap, spread over lines in proportion to their share
            share = df.model_class.map(df.model_class.value_counts()) / df.model_class.map(stats.n_pixels)
            p = np.minimum(1.0, (cap * share / df.model_class.map(df.model_class.value_counts())).to_numpy())
            df = df[rng.random(len(df)) < p]
        df.insert(df.columns.get_loc("field_uid") + 1, "field_obs", df.field_uid + "@" + df.line_id)
        n = df.groupby("field_obs").field_obs.transform("size")
        df.insert(df.columns.get_loc("field_obs") + 1, "n_px_field", n.astype("int32"))
        df.insert(df.columns.get_loc("n_px_field") + 1, "weight", (1.0 / n).astype("float32"))
        # every pixel of a 10 km block lands in the same fold, so the model is never tested
        # on a field (or a neighbor, or the same field on another date) that it trained on
        df.insert(df.columns.get_loc("spatial_block") + 1, "fold",
                  df.spatial_block.map(lambda b: zlib.crc32(b.encode()) % d["n_folds"]).astype("int8"))
        df.to_parquet(out_dir / f.name, index=False, row_group_size=100_000)
        for k, v in df.model_class.value_counts().items():
            final_counts[k] = final_counts.get(k, 0) + int(v)
        del df

    stats["n_pixels_final"] = pd.Series(final_counts).reindex(stats.index).fillna(0).astype(int)
    stats["dropped_bands"] = len(bad_cols)
    return stats.reset_index()
