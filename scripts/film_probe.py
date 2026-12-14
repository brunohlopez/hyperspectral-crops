"""Step a film plan's clock without making video, and print when the flight stops, the view changes and the field card
shows. Use it to time a plan's cues and captions before rendering:
  python scripts/film_probe.py flyover/films/merced_right_wrong.json          (a row whenever something changes, checked every 0.5 s)
  python scripts/film_probe.py flyover/films/merced_right_wrong.json 0.25
Each row: seconds, flight phase, view, field card (stop kind: crop on the map, or -), camera x in pixels.
"""
import asyncio, functools, http.server, json, sys, threading
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
plan_path = sys.argv[1]
every = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
plan = json.loads(Path(plan_path).read_text())


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(ROOT / "flyover")))
threading.Thread(target=srv.serve_forever, daemon=True).start()


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": plan.get("W", 1080), "height": plan.get("H", 1350)})
        await pg.goto(f"http://127.0.0.1:{srv.server_address[1]}/index.html?film")
        info = await pg.evaluate("p => FLY.filmSetup(p)", plan)
        rows = await pg.evaluate("""([n, fps, step]) => { const out = []; let last = '';
          for (let i = 0; i < n; i += step) { FLY.filmFrame(i);
            const F = FLY.flight, S = FLY.state, card = F.card && F.lock > 0 ? F.card.st.kind + ': ' + F.card.f.model_class : '-';
            const key = [F.phase, S.view, card].join(' ');
            if (key !== last) { out.push([+(i / fps).toFixed(1), F.phase, S.view, card, Math.round(S.cam.x)]); last = key; } }
          return out; }""", [info["frames"], info["fps"], max(1, round(every * info["fps"]))])
        print(json.dumps(info))
        for r in rows:
            print(r)
        await b.close()


asyncio.run(main())
