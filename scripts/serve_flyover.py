"""Serve flyover/ on http://127.0.0.1:8765 and open it in the default browser.

Browsers won't load the flyover's data straight from disk, so the page needs a small local web server.

  python scripts/serve_flyover.py [--port 8765] [--no-open]

Stop it with Ctrl+C (in VS Code: Terminal > Terminate Task).
"""
import argparse
import functools
import http.server
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json",
         ".webp": "image/webp", ".jpg": "image/jpeg", ".png": "image/png", ".woff2": "font/woff2", ".mp4": "video/mp4"}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **TYPES}

    def log_request(self, code="-", size="-"):          # quiet, except for files that could not be served
        if str(code)[:1] in "45":
            super().log_request(code, size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-open", action="store_true", help="don't open a browser")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}/"
    try:
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=str(ROOT / "flyover")))
    except OSError:
        print(f"Port {a.port} is busy, so the flyover is probably already being served. Opening {url}")
        if not a.no_open:
            webbrowser.open(url)
        return
    print(f"The flyover is at {url}  (the first version is at {url}v1.html). Stop with Ctrl+C.", flush=True)
    if not a.no_open:
        threading.Timer(0.6, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
