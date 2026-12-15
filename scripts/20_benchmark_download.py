"""Download a scene of JPL's AVIRIS-NG methane benchmark: its reflectance and JPL's own methane map.

https://avirisng.jpl.nasa.gov/benchmark_methane_carbon_dioxide.html lists ten scenes with known plumes, each
with radiance, reflectance and a methane (or CO2) retrieval made with mag1c (Foote et al. 2020). The
reflectance goes into data/raw/aviris/<year>/, where scripts/18_methane.py finds it like any other line;
JPL's methane map goes into data/raw/benchmark/<scene>/, to check the filter against.

python scripts/20_benchmark_download.py                                  # dairy lagoons near Corcoran, CA
python scripts/20_benchmark_download.py --scene ang20170906t210217       # Elk Hills oil and gas field

Downloads resume if stopped. Progress also in logs/20_benchmark_download.log.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from config import ROOT, load_config  # noqa: E402

BASE = "https://popo.jpl.nasa.gov/avng/AVNG_Benchmark_Methane_Carbon_Dioxide_Data/"
SCENES = {                                   # California methane scenes: reflectance version, what the plume is
    "ang20170616t212046": ("v2p7", "covered dairy waste lagoons near Corcoran"),
    "ang20170618t193955": ("v2p7", "a wastewater plant and the Newby Island Landfill, San Jose"),
    "ang20170906t210217": ("v2p10", "natural gas infrastructure, Elk Hills oil and gas field"),
    "ang20180927t195028": ("v2t1", "the Newby Island Landfill and a wastewater plant, San Jose"),
}
CHUNK = 8 << 20
LOG = ROOT / "logs" / "20_benchmark_download.log"


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def fetch(url: str, dest: Path) -> Path:
    """Download url to dest, resuming a partial download; skip if already complete."""
    if dest.exists():
        log(f"  have {dest.name}")
        return dest
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=120) as r:
        if have and r.status != 206:                       # the server ignored the range: start over
            have = 0
        total = have + int(r.headers.get("Content-Length", 0) or 0)
        log(f"  {dest.name}: {total / 1e9:.2f} GB" + (f", resuming at {have / 1e9:.2f}" if have else ""))
        t0, next_pct = time.time(), 5
        with open(part, "ab" if have else "wb") as f:
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                f.write(b)
                have += len(b)
                if total and have * 100 / total >= next_pct:
                    log(f"    {next_pct}% ({have / 1e9:.2f} GB, {have / 1e6 / max(time.time() - t0, 1):.0f} MB/s)")
                    next_pct += 5
    part.rename(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scene", default="ang20170616t212046", choices=sorted(SCENES))
    args = ap.parse_args()
    cfg = load_config()
    ver, what = SCENES[args.scene]
    year = args.scene[3:7]
    d_rfl = Path(cfg["paths"]["flights_dir"]) / year
    d_ch4 = ROOT / "data" / "raw" / "benchmark" / args.scene
    d_rfl.mkdir(parents=True, exist_ok=True)
    d_ch4.mkdir(parents=True, exist_ok=True)
    log(f"\n{time.strftime('%Y-%m-%d %H:%M')} benchmark scene {args.scene}: {what}")
    for name, where in ((f"{args.scene}_ch4.zip", d_ch4), (f"{args.scene}_rfl_{ver}.zip", d_rfl)):
        z = fetch(BASE + name, where / name)
        with zipfile.ZipFile(z) as zf:
            names = zf.namelist()
            if all((where / n).exists() for n in names if not n.endswith("/")):
                log(f"  {name}: already unpacked")
                continue
            log(f"  unpacking {name} ({len(names)} files)")
            zf.extractall(where)
    log("done: reflectance in " + str(d_rfl) + ", JPL's methane map in " + str(d_ch4))


if __name__ == "__main__":
    main()
