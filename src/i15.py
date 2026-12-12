"""Load an i15 statewide crop map, label every field, and cache it."""
from __future__ import annotations

import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

from crop_codes import label_fields

CA_ALBERS = "EPSG:3310"  # California Albers, meters; used for areas, buffers and spatial blocks


def find_i15_source(i15_dir: Path, year: int) -> Path:
    """Locate a year's crop map: a .gdb folder, a .shp, or the downloaded .zip."""
    ydir = Path(i15_dir) / str(year)
    for attempt in range(2):
        for pattern in ("**/*.gdb", "**/*.shp"):
            hits = sorted(ydir.glob(pattern))
            if hits:
                return hits[0]
        zips = sorted(ydir.glob("*.zip"))
        if attempt == 0 and zips:
            # Unzip once next to the download; layouts differ by year (nested folders, .gdb vs .shp).
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(ydir / zips[0].stem)
    raise FileNotFoundError(
        f"No i15 crop map for {year} in {ydir}. Download the {year} shapefile or geodatabase zip "
        "from https://data.ca.gov/dataset/statewide-crop-mapping and put it there.")


def read_i15(src: Path) -> gpd.GeoDataFrame:
    if src.suffix.lower() == ".gdb":
        import pyogrio
        layers = [name for name, gtype in pyogrio.list_layers(src) if gtype and "Polygon" in str(gtype)]
        return gpd.read_file(src, layer=layers[0] if layers else None)
    return gpd.read_file(src)


def map_years(cfg: dict, year: int) -> list[int]:
    """Crop-map years needed to label flights from ``year``."""
    return list((cfg.get("label_years") or {}).get(year, [year]))


def _bridged_fields(cfg: dict, year: int, before: int, after: int) -> gpd.GeoDataFrame:
    """Perennial fields that are the same crop in the maps before and after ``year``.

    Geometry and ids come from the later map; a field counts when its interior point
    falls inside an earlier field of the same model_class.
    """
    a = labeled_fields(cfg, before)
    b = labeled_fields(cfg, after)
    b = b[b["perennial"].fillna(False).astype(bool)].copy()
    a = a[a["perennial"].fillna(False).astype(bool)]
    pts = gpd.GeoDataFrame({"idx": b.index, "model_class": b.model_class.to_numpy()},
                           geometry=b.geometry.representative_point().to_numpy(), crs=b.crs)
    j = gpd.sjoin(pts, a[["model_class", "geometry"]], predicate="within", how="inner")
    agree = j[j.model_class_left == j.model_class_right].idx.unique()
    out = b.loc[agree].copy()
    out["field_uid"] = f"{year}_" + out["field_uid"].str.split("_", n=1).str[1]
    out["year"] = year
    return out


def labeled_fields(cfg: dict, year: int, refresh: bool = False) -> gpd.GeoDataFrame:
    """i15 fields for ``year`` with crop labels, in California Albers.

    Cached as GeoParquet in the interim folder (reading the statewide map
    takes a minute or two; the cache loads in seconds).
    """
    cache = Path(cfg["paths"]["interim_dir"]) / f"i15_{year}_labeled.parquet"
    if cache.exists() and not refresh:
        return gpd.read_parquet(cache)

    years = map_years(cfg, year)
    if years != [year]:
        out = _bridged_fields(cfg, year, *years)
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache)
        return out

    raw = read_i15(find_i15_source(cfg["paths"]["i15_dir"], year))
    gdf = label_fields(raw, drop_specond=set(cfg["labels"]["drop_specond"]))
    gdf = gdf.to_crs(CA_ALBERS)

    lab = cfg["labels"]
    keep = ~gdf["model_class"].isin(lab["drop_classes"])
    if lab.get("annuals_single_crop_only"):
        mu = next((c for c in gdf.columns if c.upper() == "MULTIUSE"), None)
        if mu is not None:
            single = gdf[mu].astype(str).str.strip().str.upper().isin(["S", "SINGLE"])
            keep &= gdf["perennial"].fillna(False).astype(bool) | single

    id_col = next((c for c in gdf.columns if c.upper() in ("OBJECTID", "UNIQUEID", "UNIQUE_ID")), None)
    gdf["field_uid"] = (f"{year}_" + (gdf[id_col].astype(str) if id_col else pd.Series(gdf.index.astype(str), index=gdf.index)))
    county_col = next((c for c in gdf.columns if c.upper() == "COUNTY"), None)
    gdf["county"] = gdf[county_col].astype(str) if county_col else ""

    cols = ["field_uid", "county", "dwr_code", "specond", "crop_name", "crop_group",
            "perennial", "model_class", "geometry"]
    out = gdf.loc[keep, cols].copy()
    out = out[out.geometry.notna() & ~out.geometry.is_empty]
    out["year"] = year
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out
