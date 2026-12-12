"""Map DWR / Land IQ i15 statewide crop-mapping attributes to analysis labels.

The i15 layers use three different attribute layouts:

* 2014        - ``Crop2014`` (Land IQ crop name) and ``DWR_Standard_Legend``
                (shapefile: ``DWR_Standa``), which holds the DWR code plus the
                crop name.
* 2016, 2018  - ``CLASS1..3``, ``SUBCLASS1..3``, ``CROPTYP1..3/4`` and
                ``SPECOND1..3``; no single "main crop" field.
* 2019 and on - same as above plus ``MAIN_CROP``, the main-season crop code.

``label_fields`` reduces any of them to one DWR code per field and joins the
lookup in ``data/i15_crop_codes.csv``.

Usage::

    import geopandas as gpd
    from crop_codes import label_fields

    fields = gpd.read_file("i15_crop_mapping_2018.gdb")
    fields = label_fields(fields)
    cherries = fields[fields.model_class == "cherries"]
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

LOOKUP_CSV = Path(__file__).resolve().parents[1] / "data" / "i15_crop_codes.csv"

# Special-condition codes (SPECOND fields), from the DWR Modified Standard Land
# Use Legend (2022, remote-sensing version), section VII.1.
SPECIAL_CONDITIONS = {
    "A": "Abandoned orchards and vineyards",
    "B": "Burned over areas",
    "C": "Green chopped",
    "D": "High density orchards",
    "E": "Ecosystem restoration",
    "F": "Fallow lands",
    "G": "Cover crop",
    "H": "Harvested crop",
    "K": "Freeways",
    "P": "Fallowing program land",
    "R": "Recreational",
    "S": "Seed crop",
    "T": "Tilled lands",
    "U": "Interpreted land use",
    "W": "Land use data acquired from third party",
    "X": "Partially irrigated crops",
    "Y": "Young crops",
    "Z": "Reclamation",
}

# Special conditions that make a field's spectrum unrepresentative of the crop.
DEFAULT_DROP_SPECOND = {"A", "B", "F", "T", "Y"}

_EMPTY = {"", "*", "**", "***", "****", "NONE", "NAN", "NULL"}


def load_lookup(path: str | Path = LOOKUP_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in ("perennial", "rs_grouped", "in_rs_domain_2021"):
        df[col] = df[col].str.lower().eq("true")
    return df


def _clean(value) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = str(value).strip().upper().replace(" ", "")
    return None if s in _EMPTY else s


def normalize_code(code) -> str | None:
    """Normalize a raw code: drop a leading 'n' (non-irrigated) and any
    special-condition suffix, e.g. 'D3-Y' -> 'D3', 'nG2' -> 'G2'."""
    if code is None or (isinstance(code, float) and pd.isna(code)):
        return None
    s = str(code).strip().replace(" ", "")
    if s.upper() in _EMPTY:
        return None
    # The non-irrigated prefix is a lowercase 'n' ('nG2'); native classes
    # are uppercase ('NR4'), so only strip a lowercase one.
    if len(s) > 1 and s[0] == "n" and s[1].isalpha():
        s = s[1:]
    s = s.upper().split("-")[0]
    m = re.match(r"^(YP|[A-Z]{1,2})(\d{0,2})", s)
    return f"{m.group(1)}{m.group(2)}" if m else s


def _code_from_class_subclass(cls, sub) -> str | None:
    c = _clean(cls)
    if c is None:
        return None
    s = _clean(sub) or ""
    return normalize_code(f"{c}{s}")


def detect_schema(columns) -> str:
    cols = {c.upper() for c in columns}
    if "MAIN_CROP" in cols:
        return "main_crop"
    if any(c.startswith("CROPTYP") for c in cols) or "CLASS2" in cols:
        return "croptyp"
    if "CROP2014" in cols or "DWR_STANDARD_LEGEND" in cols or "DWR_STANDA" in cols:
        return "landiq_2014"
    raise ValueError(f"Unrecognized i15 schema: {sorted(cols)}")


def _col(df: pd.DataFrame, name: str) -> str | None:
    for c in df.columns:
        if c.upper() == name.upper():
            return c
    return None


def primary_code(df: pd.DataFrame, lookup: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a frame with ``dwr_code`` (one code per field) and
    ``specond`` (the special condition that goes with that code, if any)."""
    lookup = load_lookup() if lookup is None else lookup
    schema = detect_schema(df.columns)
    out = pd.DataFrame(index=df.index)

    if schema == "landiq_2014":
        legend_col = _col(df, "DWR_Standard_Legend") or _col(df, "DWR_Standa")
        name_col = _col(df, "Crop2014")
        from_legend = (df[legend_col].map(lambda v: normalize_code(str(v).split()[0]) if _clean(v) else None)
                       if legend_col else pd.Series(None, index=df.index))
        name_map = {n.upper(): c for n, c in zip(lookup.landiq_2014_name, lookup.code) if n}
        from_name = (df[name_col].map(lambda v: name_map.get(str(v).strip().upper()))
                     if name_col else pd.Series(None, index=df.index))
        out["dwr_code"] = from_legend.where(from_legend.isin(set(lookup.code)), from_name)
        out["specond"] = None
        out["code_source"] = schema
        return out

    # Index order to try when there is no MAIN_CROP: 2 is the main (summer)
    # season in the 2016/2018 layers, perennials included. Verify on the
    # real data (see README) before trusting it for annual crops.
    order = [2, 1, 3, 4]
    main_col = _col(df, "MAIN_CROP") if schema == "main_crop" else None

    codes, conds = [], []
    for _, row in df.iterrows():
        code, cond = None, None
        if main_col is not None:
            main = _clean(row[main_col])
            # MAIN_CROP is usually a code; in some layers it names the
            # CROPTYPn column instead.
            if main and main.startswith("CROPTYP"):
                idx = int(main[-1])
                order_row = [idx] + [i for i in order if i != idx]
            else:
                code = normalize_code(main)
                order_row = order
                for i in order:  # find the matching SPECOND
                    c = _col(df, f"CROPTYP{i}")
                    if c and normalize_code(row[c]) == code:
                        s = _col(df, f"SPECOND{i}")
                        cond = _clean(row[s]) if s else None
                        break
        else:
            order_row = order
        if code is None:
            for i in order_row:
                c = _col(df, f"CROPTYP{i}")
                cand = normalize_code(row[c]) if c else None
                if cand is None:
                    cand = _code_from_class_subclass(
                        row[_col(df, f"CLASS{i}")] if _col(df, f"CLASS{i}") else None,
                        row[_col(df, f"SUBCLASS{i}")] if _col(df, f"SUBCLASS{i}") else None)
                if cand:
                    code = cand
                    s = _col(df, f"SPECOND{i}")
                    cond = _clean(row[s]) if s else None
                    break
        codes.append(code)
        conds.append(cond)

    out["dwr_code"] = codes
    out["specond"] = conds
    out["code_source"] = schema
    return out


def _resolve(code: str | None, known: set[str]) -> str | None:
    """Map a code to a lookup row, falling back to its class for subclasses
    the CSV does not list one by one (urban, native, semi-ag)."""
    if code is None:
        return None
    if code in known:
        return code
    if code.startswith(("NC", "NV", "NR", "NW", "NB", "NS")):
        return "NR"  # all native classes share one non-crop row
    if code.startswith("S"):
        return "S"
    if code.startswith("U"):
        return "U"
    m = re.match(r"^([A-Z]+)", code)
    return m.group(1) if m and m.group(1) in known else None


def label_fields(df: pd.DataFrame, drop_specond: set[str] | None = DEFAULT_DROP_SPECOND,
                 lookup: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ``dwr_code``, ``specond``, crop names, groups and ``model_class``.

    Fields with a special condition in ``drop_specond`` (young, abandoned,
    burned, fallow, tilled by default) get ``model_class = 'exclude'``.
    Pass ``drop_specond=None`` to keep them.
    """
    lookup = load_lookup() if lookup is None else lookup
    codes = primary_code(df, lookup)
    known = set(lookup.code)
    codes["lookup_code"] = codes.dwr_code.map(lambda c: _resolve(c, known))
    merged = codes.merge(lookup.rename(columns={"code": "lookup_code"}),
                         on="lookup_code", how="left").set_index(codes.index)
    merged["model_class"] = merged["model_class"].fillna("unknown_code")
    if drop_specond:
        merged.loc[merged.specond.isin(drop_specond), "model_class"] = "exclude"
    keep = ["dwr_code", "specond", "code_source", "class_name", "crop_name",
            "crop_group", "perennial", "model_class"]
    return df.join(merged[keep])


if __name__ == "__main__":
    lk = load_lookup()
    print(f"{len(lk)} codes -> {lk.model_class.nunique()} model classes")
    print(lk.groupby("model_class").code.apply(", ".join).to_string())
