"""Load config.yaml and resolve paths relative to the repo root."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or os.environ.get("HSC_CONFIG") or ROOT / "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    base = path.resolve().parent
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else base / p
    return cfg


def wavelength_grid(cfg: dict) -> np.ndarray:
    """The common wavelength grid (nm) with water-vapor bands removed."""
    g = cfg["spectral_grid"]
    wl = np.arange(g["start_nm"], g["stop_nm"] + g["step_nm"] / 2, g["step_nm"], dtype=float)
    keep = np.ones_like(wl, dtype=bool)
    for lo, hi in g["bad_ranges_nm"]:
        keep &= ~((wl >= lo) & (wl <= hi))
    return wl[keep]


def band_columns(wl: np.ndarray) -> list[str]:
    return [f"wl_{int(round(w)):04d}" for w in wl]


def excluded_lines(cfg: dict) -> dict[str, str]:
    """Flight lines left out of training, evaluation and maps (exclude_lines in config.yaml), with reasons."""
    return {str(k): str(v) for k, v in (cfg.get("exclude_lines") or {}).items()}


def line_of(path: str | Path) -> str:
    """Flight line id from a per-line file name: ang..._pixels.parquet or ang....parquet."""
    return Path(path).name.split("_")[0].split(".")[0]


def cnn_dir(cfg: dict, cv: str = "field", tag: str | None = None) -> Path:
    """Folder of a trained CNN: models/cnn_<cv>, or models/cnn_<cv>_<tag> (default tag: cnn_tag in config.yaml)."""
    tag = cfg.get("cnn_tag", "") if tag is None else tag
    return ROOT / "models" / (f"cnn_{cv}_{tag}" if tag else f"cnn_{cv}")


def holdout_years(cfg: dict) -> set[int]:
    """Years whose flights only test the trained model (holdout_years in config.yaml): never trained on."""
    return {int(y) for y in (cfg.get("holdout_years") or [])}


def line_year(line: str) -> int:
    return int(line[3:7])


def line_files(folder: str | Path, cfg: dict, pattern: str = "*.parquet", quiet: bool = False,
               holdout: bool = False) -> list[Path]:
    """Per-line files in a folder, without the lines listed under exclude_lines (and say which were left out).
    Lines from holdout_years are left out too, unless holdout=True (then only those are returned)."""
    ex = excluded_lines(cfg)
    hy = holdout_years(cfg)
    files = sorted(Path(folder).glob(pattern))
    skipped = sorted({line_of(f) for f in files} & set(ex))
    if skipped and not quiet:
        print("Leaving out flight line(s) listed under exclude_lines in config.yaml: "
              + "; ".join(f"{s} ({ex[s]})" for s in skipped), flush=True)
    files = [f for f in files if line_of(f) not in ex]
    if holdout:
        return [f for f in files if line_year(line_of(f)) in hy]
    held = sorted({line_of(f) for f in files if line_year(line_of(f)) in hy})
    if held and not quiet:
        print(f"Leaving out {len(held)} line(s) from holdout_years {sorted(hy)} (test data only)", flush=True)
    return [f for f in files if line_year(line_of(f)) not in hy]
