"""Download AVIRIS-NG flight lines over many parallel connections, resuming where a download stopped.

python scripts/01b_download_parallel.py --year 2022 --lines-file data/interim/selected_lines_2022.txt
python scripts/01b_download_parallel.py --year 2022 --lines ang20220917t170714 --connections 12

One Earthdata connection runs at only ~1-2 MB/s, so a 133 GB line over a single connection takes days
(01_download.py fetches one file per connection). Here each file is fetched in 64 MB pieces over many
connections at once (HTTP range requests) and the pieces are written in order to <name>.part: the file
grows from the front, an interrupted download picks up after the last whole piece, and the .part file
is renamed once complete. Complete files are skipped. Uses the Earthdata login 01_download.py saved.
"""
from __future__ import annotations

import argparse
import collections
import importlib.util
import itertools
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import ROOT, load_config

PIECE = 64 * 1024 * 1024
_local = threading.local()
LOG = ROOT / "logs" / "01b_download_parallel.log"


def log(msg: str) -> None:
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def session():
    """One Earthdata-authenticated requests session per thread."""
    s = getattr(_local, "s", None)
    if s is None:
        import earthaccess
        s = _local.s = earthaccess.get_requests_https_session()
    return s


def fetch(url: str, a: int, b: int, tries: int = 8) -> bytes:
    """Bytes a..b of url (inclusive), retried with back-off."""
    for k in range(tries):
        try:
            r = session().get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(30, 300), allow_redirects=True)
            if r.status_code != 206:
                raise IOError(f"HTTP {r.status_code}, expected 206 (partial content)")
            if len(r.content) != b - a + 1:
                raise IOError(f"got {len(r.content)} of {b - a + 1} bytes")
            return r.content
        except Exception as e:
            _local.s = None                                     # fresh session (and login redirect) next try
            wait = min(120, 5 * 2 ** k)
            log(f"  piece at {a / 1e9:.2f} GB: {type(e).__name__}: {str(e)[:120]}; retry in {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"gave up on bytes {a}-{b} of {url}")


def total_size(url: str) -> int:
    r = session().get(url, headers={"Range": "bytes=0-0"}, timeout=(30, 120), allow_redirects=True)
    if r.status_code != 206 or "/" not in r.headers.get("Content-Range", ""):
        sys.exit(f"The server did not accept a range request (HTTP {r.status_code}) for {url}; use 01_download.py")
    return int(r.headers["Content-Range"].rsplit("/", 1)[1])


def download(url: str, dest: Path, conn: int) -> None:
    name = url.rsplit("/", 1)[-1]
    final, part = dest / name, dest / (name + ".part")
    total = total_size(url)
    if final.exists() and final.stat().st_size == total:
        log(f"{name}: already complete ({total / 1e9:.1f} GB)")
        return
    have = part.stat().st_size if part.exists() else 0
    have -= have % PIECE                                        # keep whole pieces only
    pieces = [(a, min(a + PIECE, total) - 1) for a in range(have, total, PIECE)]
    log(f"{name}: {total / 1e9:.1f} GB" + (f", resuming at {have / 1e9:.1f} GB" if have else "")
        + f", {len(pieces)} pieces over {conn} connections")
    t0 = last = time.time()
    done = have
    with open(part, "r+b" if part.exists() else "wb") as f, ThreadPoolExecutor(conn) as ex:
        f.truncate(have)
        f.seek(have)
        it = iter(pieces)
        q = collections.deque(ex.submit(fetch, url, a, b) for a, b in itertools.islice(it, conn * 2))
        while q:
            data = q.popleft().result()
            f.write(data)
            done += len(data)
            nxt = next(it, None)
            if nxt:
                q.append(ex.submit(fetch, url, *nxt))
            if time.time() - last > 60 or done == total:
                rate = (done - have) / max(time.time() - t0, 1e-6)
                eta = (total - done) / max(rate, 1) / 3600
                log(f"  {name}: {done / 1e9:.1f} of {total / 1e9:.1f} GB ({done / total:.0%}), "
                    f"{rate / 1e6:.1f} MB/s, about {eta:.1f} h left")
                last = time.time()
    part.replace(final)
    log(f"{name}: done in {(time.time() - t0) / 3600:.1f} h")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--lines", nargs="*", default=[])
    ap.add_argument("--lines-file")
    ap.add_argument("--connections", type=int, default=12)
    args = ap.parse_args()
    (ROOT / "logs").mkdir(exist_ok=True)
    cfg = load_config()
    wanted = list(args.lines)
    if args.lines_file:
        wanted += [l.split("#")[0].strip() for l in Path(args.lines_file).read_text().splitlines()]
    wanted = [w for w in wanted if w]
    if not wanted:
        sys.exit("Name the lines with --lines or --lines-file")
    import earthaccess
    if not getattr(earthaccess.login(persist=True), "authenticated", False):
        sys.exit("Earthdata login failed - check your username/password at https://urs.earthdata.nasa.gov")
    spec = importlib.util.spec_from_file_location("dl", Path(__file__).with_name("01_download.py"))
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    lines = dl.cmr_lines(cfg, args.year)
    sel = lines[lines.line_id.isin(wanted)]
    missing = sorted(set(wanted) - set(sel.line_id))
    if missing:
        sys.exit(f"Not found in CMR for {args.year}: {missing}")
    dest = Path(cfg["paths"]["flights_dir"]) / str(args.year)
    dest.mkdir(parents=True, exist_ok=True)
    urls = sorted((u for us in sel.urls for u in us), key=lambda u: not u.endswith(".hdr"))   # headers first
    log(f"{len(sel)} lines, {sel.gb.sum():.1f} GB, {len(urls)} files -> {dest}")
    for u in urls:
        download(u, dest, args.connections)
    log("all files downloaded")


if __name__ == "__main__":
    main()
