"""Find AVIRIS-NG flight lines over California burn scars, for a burn-index film.

Takes every AVIRIS-NG L2 reflectance line over California from NASA CMR (footprints only, no login, a few seconds a
year) and CAL FIRE's fire perimeters (FRAP, all agencies) from its public ArcGIS service, and pairs them: each line that
crosses a fire's perimeter, whether it flew before, during or after the fire, how many months after the fire started,
and how much of the scar it covers. Downloads no imagery.

  python scripts/16_burn_scar_search.py                          (fires since 2013 of 1,000 acres or more)
  python scripts/16_burn_scar_search.py --min-acres 300 --max-months 36

Writes, in data/interim:
  burn_scar_lines.csv      one row per fire and line that crosses it
  burn_scar_best.csv       one row per fire: the line that covers most of the scar after it burned, and the best line
                           from before the fire, for a before/after
  fire_perimeters.gpkg     the perimeters it used (simplified to about 50 m)
  aviris_lines_all.gpkg    every AVIRIS-NG reflectance line over California, all years
The best scars are also printed and written to logs/16_burn_scar_search.log.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
import shapely

from config import ROOT, load_config

FIRES = ("https://services1.arcgis.com/jUJYIo9tSA7EHvfZ/arcgis/rest/services/"
         "California_Historic_Fire_Perimeters/FeatureServer/0/query")
ALBERS = "EPSG:3310"                     # California Albers, metres
LOG = ROOT / "logs" / "16_burn_scar_search.log"


def say(*parts) -> None:
    msg = " ".join(str(p) for p in parts)
    print(msg, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def all_lines(cfg: dict, years: list[int]) -> gpd.GeoDataFrame:
    """Every reflectance line over California in these years, from CMR (reuses 01_download.py's search)."""
    spec = importlib.util.spec_from_file_location("download01", Path(__file__).with_name("01_download.py"))
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    out = []
    for y in years:
        try:
            g = dl.cmr_lines(cfg, y)
        except requests.RequestException as e:
            say(f"  {y}: CMR request failed ({e}), skipped")
            continue
        except (AttributeError, KeyError):  # CMR found nothing that year: the table comes back without columns
            g = None
        if g is None or not len(g):
            say(f"  {y}: no lines")
            continue
        say(f"  {y}: {len(g)} lines, {g.gb.sum():,.0f} GB")
        out.append(g.drop(columns="urls"))
    if not out:
        sys.exit("CMR returned no lines for any year: check the network and the cmr settings in config.yaml")
    lines = pd.concat(out, ignore_index=True).drop_duplicates("line_id")
    lines["date"] = pd.to_datetime(lines.line_id.str[3:11], format="%Y%m%d")
    lines = gpd.GeoDataFrame(lines, geometry="geometry", crs="EPSG:4326").reset_index(drop=True)
    lines["geometry"] = lines.geometry.make_valid()
    return lines


def fire_perimeters(first_year: int, min_acres: float) -> gpd.GeoDataFrame:
    """CAL FIRE perimeters since first_year of at least min_acres, simplified to about 50 m."""
    params = {"where": f"YEAR_ >= {first_year} AND GIS_ACRES >= {min_acres}",
              "outFields": "OBJECTID,YEAR_,FIRE_NAME,INC_NUM,AGENCY,UNIT_ID,ALARM_DATE,CONT_DATE,GIS_ACRES",
              "orderByFields": "OBJECTID", "outSR": 4326, "f": "geojson",
              "maxAllowableOffset": 0.0005, "geometryPrecision": 5, "resultRecordCount": 250}
    feats, seen, offset = [], set(), 0
    with requests.Session() as s:
        while True:
            for attempt in range(4):
                try:
                    r = s.get(FIRES, params={**params, "resultOffset": offset}, timeout=120)
                    r.raise_for_status()
                    page = r.json()
                    break
                except (requests.RequestException, ValueError) as e:
                    if attempt == 3:
                        sys.exit(f"CAL FIRE perimeter service failed: {e}")
                    time.sleep(5 * (attempt + 1))
            if "error" in page:
                sys.exit(f"CAL FIRE perimeter service said: {page['error']}")
            batch = [f for f in page.get("features", []) if f.get("properties", {}).get("OBJECTID") not in seen]
            seen.update(f["properties"].get("OBJECTID") for f in batch)
            feats += batch
            more = (page.get("properties") or {}).get("exceededTransferLimit") or page.get("exceededTransferLimit")
            if not batch or not (more or len(batch) == params["resultRecordCount"]):
                break
            offset += len(page.get("features", []))
    fires = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
    fires = fires[fires.geometry.notna() & ~fires.geometry.is_empty].copy()
    fires["geometry"] = fires.geometry.make_valid()
    for c in ("ALARM_DATE", "CONT_DATE"):
        fires[c] = pd.to_datetime(pd.to_numeric(fires[c], errors="coerce"), unit="ms", errors="coerce").dt.normalize()
    fires["FIRE_NAME"] = fires.FIRE_NAME.fillna("").str.strip().str.title().replace("", "Unnamed")
    fires["YEAR_"] = pd.to_numeric(fires.YEAR_, errors="coerce").astype("Int64")
    return fires.reset_index(drop=True)


def pair(lines: gpd.GeoDataFrame, fires: gpd.GeoDataFrame, min_frac: float, min_km2: float) -> pd.DataFrame:
    """Each line that crosses a fire, with when it flew relative to the fire and how much of the scar it covers."""
    L, F = lines.to_crs(ALBERS), fires.to_crs(ALBERS)
    F["scar_km2"] = F.area / 1e6
    j = gpd.sjoin(L[["line_id", "date", "gb", "geometry"]], F, predicate="intersects", how="inner")
    if j.empty:
        return pd.DataFrame()
    inter = shapely.intersection(L.geometry.loc[j.index].to_numpy(), F.geometry.loc[j.index_right].to_numpy())
    j["km2"] = shapely.area(inter) / 1e6
    j["frac"] = j.km2 / j.scar_km2
    start = j.ALARM_DATE.fillna(pd.to_datetime(j.YEAR_.astype(str) + "-07-01", errors="coerce"))
    end = j.CONT_DATE.where(j.CONT_DATE >= start, start + pd.Timedelta(days=30))  # no containment date: a month
    j["phase"] = np.select([j.date < start, j.date <= end], ["before", "during"], "after")
    j["months"] = ((j.date - start).dt.days / 30.44).round(1)   # months after the fire started (negative: before)
    j["start_estimated"] = j.ALARM_DATE.isna()
    j = j[(j.frac >= min_frac) | (j.km2 >= min_km2)]
    cols = ["OBJECTID", "FIRE_NAME", "YEAR_", "GIS_ACRES", "ALARM_DATE", "CONT_DATE", "start_estimated", "scar_km2",
            "line_id", "date", "phase", "months", "km2", "frac", "gb"]
    return (pd.DataFrame(j[cols]).rename(columns={"OBJECTID": "fire_id", "FIRE_NAME": "fire", "YEAR_": "fire_year",
                                                  "GIS_ACRES": "acres", "ALARM_DATE": "started", "CONT_DATE": "contained"})
            .sort_values(["fire_year", "fire", "date"]).reset_index(drop=True))


def best_per_fire(p: pd.DataFrame, max_months: float) -> pd.DataFrame:
    """For each scar: the line that covers most of it after it burned (within max_months), and the best line before."""
    after = p[(p.phase != "before") & (p.months <= max_months)]
    if after.empty:
        return pd.DataFrame()
    best = after.sort_values(["frac", "months"], ascending=[False, True]).groupby("fire_id").head(1).set_index("fire_id")
    counts = after.groupby("fire_id").agg(lines_after=("line_id", "nunique"), dates_after=("date", "nunique"))
    pre = (p[p.phase == "before"].sort_values(["frac", "date"], ascending=[False, False]).groupby("fire_id").head(1)
           .set_index("fire_id")[["line_id", "date", "frac"]].add_prefix("before_"))
    out = best.join(counts).join(pre)
    # fresher scars rank higher: char and ash fade over the first year as plants come back
    out["score"] = out.frac * np.select([out.months <= 12, out.months <= 24], [1.0, 0.75], 0.5)
    return out.sort_values("score", ascending=False).reset_index()


def report(best: pd.DataFrame, n: int) -> None:
    if best.empty:
        say("No line crosses a scar after it burned.")
        return
    say(f"\nBest {min(n, len(best))} of {len(best)} scars with a line flown after the fire "
        "(% = share of the scar inside the line's footprint)")
    for r in best.head(n).itertuples():
        when = r.date.strftime("%Y-%m-%d")
        started = "start unknown" if pd.isna(r.started) else f"started {r.started:%Y-%m-%d}"
        pre = ("no line before" if pd.isna(r.before_line_id)
               else f"before: {r.before_line_id} ({r.before_date:%Y-%m-%d}, {r.before_frac:.0%})")
        say(f"  {r.fire} {r.fire_year}, {r.acres:,.0f} acres, {started}\n"
            f"      after: {r.line_id} ({when}, {r.phase}, {r.months:.1f} months in, {r.frac:.0%} of the scar, "
            f"{r.km2:,.1f} km2, {r.gb:.1f} GB); {r.lines_after} line(s) on {r.dates_after} date(s)\n"
            f"      {pre}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs=2, default=[2014, dt.date.today().year],
                    help="first and last year of AVIRIS-NG lines to search (default 2014 to this year)")
    ap.add_argument("--first-fire-year", type=int, default=2013)
    ap.add_argument("--min-acres", type=float, default=1000)
    ap.add_argument("--max-months", type=float, default=36, help="latest a line may fly after the fire started")
    ap.add_argument("--min-frac", type=float, default=0.05, help="keep pairs covering at least this share of the scar")
    ap.add_argument("--min-km2", type=float, default=2.0, help="... or at least this many km2 of it")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    cfg = load_config()
    interim = Path(cfg["paths"]["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text("", encoding="utf-8")

    say(f"AVIRIS-NG reflectance lines over California, {args.years[0]}-{args.years[1]} (NASA CMR):")
    lines = all_lines(cfg, list(range(args.years[0], args.years[1] + 1)))
    lines.to_file(interim / "aviris_lines_all.gpkg", driver="GPKG")
    say(f"  {len(lines)} lines in all -> {interim / 'aviris_lines_all.gpkg'}")

    say(f"\nCAL FIRE perimeters since {args.first_fire_year}, {args.min_acres:,.0f} acres or more:")
    fires = fire_perimeters(args.first_fire_year, args.min_acres)
    fires.to_file(interim / "fire_perimeters.gpkg", driver="GPKG")
    say(f"  {len(fires)} fires -> {interim / 'fire_perimeters.gpkg'}")

    p = pair(lines, fires, args.min_frac, args.min_km2)
    p.to_csv(interim / "burn_scar_lines.csv", index=False, float_format="%.4g")
    if p.empty:
        say("\nNo AVIRIS-NG line crosses any of these perimeters.")
        return
    say(f"\n{len(p)} fire-line pairs over {p.fire_id.nunique()} fires: "
        + ", ".join(f"{k} {v}" for k, v in p.phase.value_counts().items()) + f" -> {interim / 'burn_scar_lines.csv'}")
    best = best_per_fire(p, args.max_months)
    best.to_csv(interim / "burn_scar_best.csv", index=False, float_format="%.4g")
    report(best, args.top)
    during = p[p.phase == "during"]
    if len(during):
        say("\nLines flown while a fire was still burning: "
            + ", ".join(f"{r.line_id} ({r.fire} {r.fire_year})" for r in during.itertuples()))
    say(f"\nAll scars ranked: {interim / 'burn_scar_best.csv'}")


if __name__ == "__main__":
    main()
