"""Cut labeled i15 fields out of every downloaded cube -> one Parquet per flight line.

python scripts/02_extract_pixels.py                 # all downloaded lines, all years
python scripts/02_extract_pixels.py --year 2018     # one year
python scripts/02_extract_pixels.py --overwrite     # redo lines already extracted
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aviris_io import load_cube
from config import load_config
from extract import extract_line
from i15 import labeled_fields


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config()

    flights = Path(cfg["paths"]["flights_dir"])
    out_dir = Path(cfg["paths"]["interim_dir"]) / "pixels"
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = sorted(h for h in flights.rglob("*_img.hdr") if "_corr_" in h.name or "_rfl_" in h.name)
    if args.year:
        headers = [h for h in headers if f"ang{args.year}" in h.name]
    if not headers:
        sys.exit(f"No reflectance headers (*_corr_*_img.hdr) under {flights}")

    fields_by_year = {}
    for hdr in headers:
        try:
            cube = load_cube(hdr)
        except FileNotFoundError:                 # header here, image still downloading
            logging.info("%s: image not downloaded yet, skipped", hdr.name.split("_")[0])
            continue
        out = out_dir / f"{cube.line_id}.parquet"
        if out.exists() and not args.overwrite:
            logging.info("%s: already extracted", cube.line_id)
            continue
        if cube.year not in fields_by_year:
            logging.info("Loading i15 %d crop map ...", cube.year)
            fields_by_year[cube.year] = labeled_fields(cfg, cube.year)
        t0 = time.time()
        df = extract_line(cube, fields_by_year[cube.year], cfg)
        if df.empty:
            continue
        df.to_parquet(out, index=False)
        logging.info("%s: wrote %s in %.0fs", cube.line_id, out.name, time.time() - t0)


if __name__ == "__main__":
    main()
