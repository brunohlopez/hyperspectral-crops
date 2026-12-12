"""Merge per-line pixel tables, apply minimum-sample rules, add spatial folds.

Output (stops right before model training):
  data/processed/pixels/<line>.parquet  one row per pixel; metadata, weight, fold + wl_0400 ... wl_2450
                                        (load the folder: pd.read_parquet("data/processed/pixels"))
  data/processed/class_summary.csv      pixels / fields / lines per crop, kept or dropped
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from config import load_config
from dataset import build_dataset


def main() -> None:
    cfg = load_config()
    out = Path(cfg["paths"]["processed_dir"])
    old = out / "pixels.parquet"  # single-file output from earlier versions
    if old.exists():
        old.unlink()
    stats = build_dataset(cfg, Path(cfg["paths"]["interim_dir"]) / "pixels", out / "pixels")
    stats.to_csv(out / "class_summary.csv", index=False)
    kept = stats[stats.kept]
    with pd.option_context("display.width", 200):
        print(stats.to_string(index=False))
    print(f"\n{kept.n_pixels_final.sum():,} pixels, {len(kept)} crop classes, "
          f"{kept.n_fields.sum():,} fields -> {out / 'pixels'}")


if __name__ == "__main__":
    main()
