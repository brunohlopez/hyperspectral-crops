"""Film the AVIRIS flyover: open flyover/index.html?film in headless Chromium, step its clock one frame at a time,
and pipe each frame (JPEG, quality 92) into ffmpeg. The page draws the same flight as on screen, with a footer and
a closing card.

  python scripts/film_flyover.py --plan flyover/films/tulare.json --out figures/flyover/tulare_portrait.mp4
  python scripts/film_flyover.py --plan flyover/films/tulare.json --stills 3,24,40     (a few frames to check first)

Needs: pip install playwright && python -m playwright install chromium, and ffmpeg on the PATH.
The plan is a JSON file with the film's settings: line, W, H, fps, seconds, speed (m/s), zoom, start (0-1 along the
line), cues [[seconds, view], ...], stops [stop numbers] or "none", hold (s), endCard (s).
"""
import argparse
import asyncio
import base64
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIZES = {"portrait": (1080, 1350), "square": (1080, 1080), "landscape": (1920, 1080)}


def serve(folder: Path) -> int:
    """A quiet static server for the flyover folder on a free port."""
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd.server_address[1]


async def film(args) -> None:
    from playwright.async_api import async_playwright
    plan = json.loads(Path(args.plan).read_text())
    if args.size:
        plan["W"], plan["H"] = SIZES[args.size]
    plan.setdefault("W", 1080)
    plan.setdefault("H", 1350)
    port = serve(Path(args.site).resolve())
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": plan["W"], "height": plan["H"]})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(f"http://127.0.0.1:{port}/index.html?film")
        info = await page.evaluate("o => FLY.filmSetup(o)", plan)
        print(f"{info['line']}: {info['frames']} frames at {info['fps']} fps, {info['W']}x{info['H']}, "
              f"flying {'up' if info['orient'] == 'v' else 'right'}", flush=True)
        if args.stills:
            out = Path(args.out).with_suffix("")
            out.parent.mkdir(parents=True, exist_ok=True)
            for t in sorted(float(s) for s in args.stills.split(",")):
                i = min(info["frames"] - 1, round(t * info["fps"]))
                data = await page.evaluate("i => FLY.filmFrame(i)", i)
                f = Path(f"{out}_still_{t:05.1f}s.jpg")
                f.write_bytes(base64.b64decode(data.split(",", 1)[1]))
                print("wrote", f, flush=True)
        else:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".part.mp4")
            ff = subprocess.Popen([args.ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg",
                                   "-framerate", str(info["fps"]), "-i", "-", "-c:v", "libx264", "-crf", str(args.crf),
                                   "-preset", args.preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                                  stdin=subprocess.PIPE)
            for i in range(info["frames"]):
                data = await page.evaluate("i => FLY.filmFrame(i)", i)
                ff.stdin.write(base64.b64decode(data.split(",", 1)[1]))
                if i % (info["fps"] * 5) == 0:
                    print(f"  {i / info['fps']:5.1f} s", flush=True)
            ff.stdin.close()
            if ff.wait() != 0:
                sys.exit("ffmpeg failed")
            os.replace(tmp, out)
            print("wrote", out, flush=True)
        await browser.close()
        if errors:
            print("page errors:", *errors, sep="\n  ")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, help="film settings (JSON)")
    ap.add_argument("--out", default=str(ROOT / "figures" / "flyover" / "flyover.mp4"))
    ap.add_argument("--size", choices=list(SIZES), help="override the plan's frame size")
    ap.add_argument("--stills", help="comma-separated times in seconds: write these frames as JPEGs instead of a video")
    ap.add_argument("--site", default=str(ROOT / "flyover"), help="the flyover folder to serve")
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--preset", default="veryfast")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "ffmpeg")
    asyncio.run(film(ap.parse_args()))


if __name__ == "__main__":
    main()
