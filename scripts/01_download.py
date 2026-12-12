"""Find and download AVIRIS-NG reflectance cubes and i15 crop maps.

Examples
--------
# the first test line (Ripon / Escalon, 2018-10-05) + the 2018 crop map
python scripts/01_download.py --year 2018 --lines ang20181005t222416 --i15

# list every 2018 line over California with its footprint (writes a GeoPackage)
python scripts/01_download.py --year 2018 --list

# rank 2018 lines by how many labeled crop fields they cross, download the top 10
python scripts/01_download.py --year 2018 --rank --top 10

# rank only June-July 2017 lines (labels for 2017 come from the 2016 + 2018 maps)
python scripts/01_download.py --year 2017 --months 6 7 --rank --i15

# download the lines listed in a text file (one id per line, '#' comments allowed)
python scripts/01_download.py --year 2018 --lines-file data/interim/selected_lines_2018.txt

NASA downloads need a free Earthdata login (https://urs.earthdata.nasa.gov).
earthaccess reads it from ~/.netrc (Windows: %USERPROFILE%\\_netrc) or asks once
and can save it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import Polygon

from aviris_io import LINE_ID_RE
from config import load_config

CMR = "https://cmr.earthdata.nasa.gov/search/granules.umm_json"
REFL_SUFFIXES = ("_img.bin", "_img.hdr", "_img")


def cmr_lines(cfg: dict, year: int) -> gpd.GeoDataFrame:
    """One row per flight line: id, date, footprint, reflectance file URLs and size."""
    params = {
        "short_name": cfg["cmr"]["short_name"],
        "bounding_box": ",".join(map(str, cfg["cmr"]["bbox"])),
        "temporal": f"{year}-01-01T00:00:00Z,{year}-12-31T23:59:59Z",
        "page_size": 2000,
    }
    items, headers = [], {}
    while True:
        r = requests.get(CMR, params=params, headers=headers, timeout=60)
        r.raise_for_status()
        batch = r.json().get("items", [])
        items += batch
        token = r.headers.get("CMR-Search-After")
        if not batch or not token:
            break
        headers["CMR-Search-After"] = token

    rows = {}
    for it in items:
        u = it["umm"]
        m = LINE_ID_RE.search(u.get("GranuleUR", ""))
        if not m:
            continue
        line = m.group(1)
        rec = rows.setdefault(line, {"line_id": line, "urls": [], "bytes": 0, "geometry": None,
                                     "start": u.get("TemporalExtent", {}).get("RangeDateTime", {}).get("BeginningDateTime")})
        for link in u.get("RelatedUrls", []):
            url = link.get("URL", "")
            if link.get("Type") == "GET DATA" and "/protected/" in url and ("_corr_" in url or "_rfl_" in url) \
                    and url.endswith(REFL_SUFFIXES):
                rec["urls"].append(url)
        for f in u.get("DataGranule", {}).get("ArchiveAndDistributionInformation", []):
            if "_corr_" in u.get("GranuleUR", "") or "_rfl_" in u.get("GranuleUR", ""):
                rec["bytes"] += int(f.get("SizeInBytes", 0) or 0)
        if rec["geometry"] is None:
            try:
                poly = u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"]["GPolygons"][0]
                pts = poly["Boundary"]["Points"]
                rec["geometry"] = Polygon([(p["Longitude"], p["Latitude"]) for p in pts])
            except (KeyError, IndexError):
                pass
    df = pd.DataFrame(rows.values())
    df = df[(df.urls.map(len) > 0) & df.geometry.notna()]
    df["urls"] = df.urls.map(lambda u: sorted(set(u)))
    df["gb"] = (df.pop("bytes") / 1e9).round(2)
    return gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326").sort_values("line_id").reset_index(drop=True)


def rank_lines(cfg: dict, year: int, lines: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    from i15 import CA_ALBERS, labeled_fields
    fields = labeled_fields(cfg, year)
    lines_a = lines.to_crs(CA_ALBERS)
    j = gpd.sjoin(fields[["field_uid", "model_class", "geometry"]], lines_a[["line_id", "geometry"]],
                  predicate="within")
    per = j.groupby(["line_id", "model_class"]).field_uid.nunique().rename("n").reset_index()
    agg = per.groupby("line_id").agg(
        n_fields=("n", "sum"),
        n_classes=("model_class", "nunique"),
        n_classes_3plus=("n", lambda n: int((n >= 3).sum())),  # crops with enough fields to be useful
        classes=("model_class", lambda c: ", ".join(c)),
    )
    # 'classes' lists the crops ordered by field count
    agg["classes"] = per.sort_values("n", ascending=False).groupby("line_id").apply(
        lambda g: ", ".join(f"{m} {n}" for m, n in zip(g.model_class, g.n)), include_groups=False)
    out = lines.merge(agg, on="line_id", how="left").fillna(
        {"n_fields": 0, "n_classes": 0, "n_classes_3plus": 0, "classes": ""})
    out = out[out.n_fields >= cfg["flight_selection"]["min_labeled_fields"]]
    return out.sort_values(["n_classes_3plus", "n_fields"], ascending=False).reset_index(drop=True)


def download_lines(cfg: dict, year: int, lines: gpd.GeoDataFrame) -> None:
    import earthaccess
    # Tries env vars, then ~/_netrc, then asks for username/password (and saves them).
    auth = earthaccess.login(persist=True)
    if not getattr(auth, "authenticated", False):
        sys.exit("Earthdata login failed - check your username/password at https://urs.earthdata.nasa.gov")
    dest = Path(cfg["paths"]["flights_dir"]) / str(year)
    dest.mkdir(parents=True, exist_ok=True)
    urls = [u for us in lines.urls for u in us]
    todo = [u for u in urls if not (dest / u.rsplit("/", 1)[-1]).exists()]
    print(f"Downloading {len(todo)} files ({lines.gb.sum():.1f} GB total for {len(lines)} lines) -> {dest}")
    if todo:
        earthaccess.download(todo, local_path=str(dest))


def download_i15(cfg: dict, year: int) -> None:
    from i15 import map_years
    for y in map_years(cfg, year):
        _download_i15_year(cfg, y)


def _download_i15_year(cfg: dict, year: int) -> None:
    url = (cfg.get("i15_urls") or {}).get(year)
    dest = Path(cfg["paths"]["i15_dir"]) / str(year)
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        print(f"i15 {year}: already present in {dest}")
        return
    manual = (f"Download the {year} 'Statewide Crop Mapping GIS Shapefiles' zip by hand from "
              f"https://data.ca.gov/dataset/statewide-crop-mapping and save it in {dest}")
    if not url:
        print(f"i15 {year}: no URL in config.yaml (i15_urls). {manual}")
        return
    out = dest / url.rsplit("/", 1)[-1]
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0"}) as r:
        ctype = r.headers.get("Content-Type", "")
        if r.status_code != 200 or "html" in ctype:
            print(f"i15 {year}: the site refused a scripted download (HTTP {r.status_code}). {manual}")
            return
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    print(f"i15 {year}: saved {out} ({out.stat().st_size / 1e6:.0f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--lines", nargs="*", help="specific line ids (angYYYYMMDDtHHMMSS) to download")
    ap.add_argument("--list", action="store_true", help="list lines + footprints, download nothing")
    ap.add_argument("--rank", action="store_true", help="rank lines by labeled crop fields (needs the i15 map)")
    ap.add_argument("--top", type=int, help="download the top N ranked lines")
    ap.add_argument("--i15", action="store_true", help="also download the i15 crop map(s) needed for --year")
    ap.add_argument("--months", type=int, nargs="*", help="keep only lines flown in these months (e.g. 6 7)")
    ap.add_argument("--lines-file", help="text file of line ids to download (one per line)")
    args = ap.parse_args()
    cfg = load_config()

    if args.i15:
        download_i15(cfg, args.year)

    lines = cmr_lines(cfg, args.year)
    lines["date"] = lines.line_id.str[3:11].map(lambda d: f"{d[:4]}-{d[4:6]}-{d[6:]}")
    if args.months:
        lines = lines[lines.line_id.str[7:9].astype(int).isin(args.months)].reset_index(drop=True)
    if args.lines_file:
        wanted = [l.split("#")[0].strip() for l in Path(args.lines_file).read_text().splitlines()]
        args.lines = (args.lines or []) + [w for w in wanted if w]
    interim = Path(cfg["paths"]["interim_dir"])
    interim.mkdir(parents=True, exist_ok=True)
    lines.drop(columns="urls").to_file(interim / f"aviris_lines_{args.year}.gpkg", driver="GPKG")
    print(f"{len(lines)} reflectance lines over California in {args.year} "
          f"({lines.gb.sum():.0f} GB). Footprints: {interim / f'aviris_lines_{args.year}.gpkg'}")

    if args.rank:
        lines = rank_lines(cfg, args.year, lines)
        tag = f"_m{'-'.join(map(str, args.months))}" if args.months else ""
        lines.drop(columns=["urls", "geometry"]).to_csv(interim / f"aviris_lines_{args.year}{tag}_ranked.csv", index=False)
        with pd.option_context("display.max_colwidth", 90, "display.width", 250):
            print(lines[["line_id", "date", "gb", "n_fields", "n_classes_3plus", "classes"]].head(30).to_string(index=False))
    if args.list:
        print(lines[["line_id", "start", "gb"]].to_string(index=False))
        return

    if args.lines:
        sel = lines[lines.line_id.isin(args.lines)]
        missing = set(args.lines) - set(sel.line_id)
        if missing:
            sys.exit(f"Not found in CMR for {args.year}: {sorted(missing)}")
    elif args.top:
        if not args.rank:
            sys.exit("--top needs --rank")
        sel = lines.head(args.top)
    else:
        return
    download_lines(cfg, args.year, sel)


if __name__ == "__main__":
    main()
