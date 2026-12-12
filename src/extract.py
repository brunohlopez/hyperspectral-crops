"""Cookie-cut labeled i15 fields out of one AVIRIS-NG reflectance cube.

For each flight line:
1. keep the i15 fields that fall inside the line's footprint,
2. shrink them inward (drops field edges, roads and mixed pixels),
3. rasterize their ids onto the cube's own (rotated) pixel grid,
4. sample up to N pixels per field,
5. read only the rows that hold sampled pixels, in small windows,
6. drop nodata / out-of-range / dark pixels,
7. resample each spectrum onto the common wavelength grid,
8. write one Parquet table per line: one row per pixel, one column per wavelength.
"""
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.windows import Window

from aviris_io import Cube, footprint, resample_matrix
from config import band_columns, wavelength_grid
from i15 import CA_ALBERS

log = logging.getLogger(__name__)


def _usable_native_bands(cube: Cube, cfg: dict) -> np.ndarray:
    usable = cube.good_bands.copy()
    for lo, hi in cfg["spectral_grid"]["bad_ranges_nm"]:
        usable &= ~((cube.wavelengths >= lo) & (cube.wavelengths <= hi))
    return usable


def extract_line(cube: Cube, fields: gpd.GeoDataFrame, cfg: dict) -> pd.DataFrame:
    ex = cfg["extraction"]
    rng = np.random.default_rng(ex["random_seed"])
    grid = wavelength_grid(cfg)
    usable = _usable_native_bands(cube, cfg)
    W = resample_matrix(cube.wavelengths, grid, usable)

    with cube.open() as ds:
        fp = gpd.GeoSeries([footprint(ds)], crs=ds.crs)
        fp_albers = fp.to_crs(CA_ALBERS).iloc[0]

        # 1. fields inside the footprint
        cand = fields.iloc[fields.sindex.query(fp_albers, predicate="intersects")]
        if cand.empty:
            log.info("%s: no labeled fields in footprint", cube.line_id)
            return pd.DataFrame()

        # 2. inward buffer, in the cube CRS (UTM meters)
        cand = cand.to_crs(ds.crs)
        cand = cand.assign(geometry=cand.geometry.buffer(-ex["inner_buffer_m"]))
        cand = cand[~cand.geometry.is_empty & cand.geometry.notna()].reset_index(drop=True)
        if cand.empty:
            return pd.DataFrame()

        # 3. rasterize field index (1-based; 0 = no field) onto the cube grid
        ids = rasterize(((g, i + 1) for i, g in enumerate(cand.geometry)),
                        out_shape=(ds.height, ds.width), transform=ds.transform,
                        fill=0, dtype="int32", all_touched=False)
        rows, cols = np.nonzero(ids)
        if rows.size == 0:
            return pd.DataFrame()
        px = pd.DataFrame({"row": rows, "col": cols, "fidx": ids[rows, cols] - 1})
        del ids

        # 4. per-field sample (skip fields that are too small to trust); cap None = every pixel
        counts = px.fidx.value_counts()
        px = px[px.fidx.isin(counts[counts >= ex["min_pixels_per_field"]].index)]
        cap = ex.get("max_pixels_per_field")
        if cap:
            px = px.iloc[rng.permutation(len(px))]  # shuffle, then keep the first N of each field
            px = px[px.groupby("fidx").cumcount() < cap]
        px = px.sort_values(["row", "col"]).reset_index(drop=True)
        if px.empty:
            return pd.DataFrame()

        # per-field metadata, looked up by field index
        cent = cand.geometry.centroid.to_crs(CA_ALBERS)
        block_m = cfg["dataset"]["spatial_block_km"] * 1000
        fmeta = pd.DataFrame({
            "year": cand["year"].to_numpy(),
            "field_uid": cand["field_uid"].to_numpy(),
            "county": cand["county"].to_numpy(),
            "dwr_code": cand["dwr_code"].to_numpy(),
            "model_class": cand["model_class"].to_numpy(),
            "crop_name": cand["crop_name"].to_numpy(),
            "crop_group": cand["crop_group"].to_numpy(),
            "perennial": cand["perennial"].to_numpy(),
            "spatial_block": [f"{int(x // block_m)}_{int(y // block_m)}" for x, y in zip(cent.x, cent.y)],
        })

        # 5-7. read only the rows holding sampled pixels, block by block; QA and resample each
        # block right away so memory stays small even when keeping thousands of pixels per field
        lo, hi = ex["reflectance_range"]
        Wn = np.nan_to_num(W, nan=0.0).T
        uncovered = np.isnan(W).any(1)
        cols = band_columns(grid)
        parts = []
        step = ex["read_block_rows"]
        rows_all = px.row.to_numpy()
        for start in range(int(rows_all.min()), int(rows_all.max()) + 1, step):
            sel = (rows_all >= start) & (rows_all < start + step)
            if not sel.any():
                continue
            sub = px[sel]
            c0, c1 = int(sub.col.min()), int(sub.col.max()) + 1
            nrows = min(step, ds.height - start)
            block = ds.read(window=Window(c0, start, c1 - c0, nrows), out_dtype="float32")
            spec = block[:, sub.row.to_numpy() - start, sub.col.to_numpy() - c0].T
            del block
            native = spec[:, usable]
            ok = np.isfinite(native).all(1) & (native >= lo).all(1) & (native <= hi).all(1)
            if cube.nodata is not None:
                ok &= ~(spec == cube.nodata).any(1)
            ok &= native.mean(1) >= ex["min_mean_reflectance"]
            if not ok.any():
                continue
            sub = sub[ok]
            out_spec = (np.nan_to_num(spec[ok], nan=0.0) @ Wn).astype(np.float32)
            out_spec[:, uncovered] = np.nan
            xs, ys = ds.transform * (sub.col.to_numpy() + 0.5, sub.row.to_numpy() + 0.5)
            pts = gpd.GeoSeries(gpd.points_from_xy(xs, ys), crs=ds.crs).to_crs(CA_ALBERS)
            meta = fmeta.iloc[sub.fidx.to_numpy()].reset_index(drop=True)
            meta.insert(0, "flight_date", cube.flight_date)
            meta.insert(0, "line_id", cube.line_id)
            meta["x_albers"] = pts.x.to_numpy().round(1)
            meta["y_albers"] = pts.y.to_numpy().round(1)
            meta["row"] = sub.row.to_numpy()
            meta["col"] = sub.col.to_numpy()
            parts.append(pd.concat([meta, pd.DataFrame(out_spec, columns=cols)], axis=1))

    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    del parts

    # drop fields that lost too many pixels to QA
    n = df.groupby("field_uid").field_uid.transform("size")
    df = df[n >= ex["min_pixels_per_field"]].reset_index(drop=True)
    if df.empty:
        return df
    red, nir = df["wl_0670"], df["wl_0800"]
    df.insert(df.columns.get_loc("row"), "ndvi", ((nir - red) / (nir + red)).astype(np.float32))
    log.info("%s: %d pixels from %d fields, %d crop classes",
             cube.line_id, len(df), df.field_uid.nunique(), df.model_class.nunique())
    return df
