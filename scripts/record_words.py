"""Guided recording of whole words written at natural speed (Tap Strap 2, raw sensors).
The word is shown big at http://127.0.0.1:8766 and spoken. One short buzz = go. Write the whole word at your
normal pace; when your hand has been still for a moment, two short buzzes end it and the next word comes.

  python record_words.py --name w01 [--words 60] [--quiet]
Output: $TAP_DATA/<name> (default ./sessions/<name>-words/stream.jsonl + meta.json
"""
import argparse, asyncio, json, os, random, subprocess, time, collections
from pathlib import Path
import numpy as np
from aiohttp import web
from wordfreq import top_n_list
from tapsdk import connect, InputModeRaw, InputModeController
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity
ap = argparse.ArgumentParser(); ap.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S")); ap.add_argument("--words", type=int, default=60); ap.add_argument("--quiet", action="store_true"); a = ap.parse_args()
OUT = Path(os.environ.get("TAP_DATA", "sessions")) / f"{a.name}-words"; OUT.mkdir(parents=True, exist_ok=True)
def pick(n):                                  # common words, chosen so rare letters still turn up often
    pool = [w for w in top_n_list("en", 2500) if w.isascii() and w.isalpha() and 2 <= len(w) <= 7]; cnt = collections.Counter(); out = []
    for _ in range(n):
        c = random.sample(pool, 40); w = max(c, key=lambda w: sum(1.0 / (cnt[ch] + 1) for ch in set(w)) / len(w) ** 0.5); out.append(w); cnt.update(w); pool.remove(w)
    random.shuffle(out); return out
PAGE = """<!DOCTYPE html><html><head><meta charset=utf-8><title>Write this word</title><style>body{margin:0;height:100vh;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#161614;color:#ecebe6;font-family:-apple-system,system-ui,sans-serif}
#w{font-size:22vw;font-weight:700;letter-spacing:.02em;line-height:1}#s{font-size:22px;color:#9a978f;margin-top:24px}#w.go{color:#5fc291}</style></head><body><div id=w>...</div><div id=s>waiting</div>
<script>const es=new EventSource('/events');es.onmessage=e=>{const m=JSON.parse(e.data);document.getElementById('w').textContent=m.word;document.getElementById('w').className=m.phase==='go'?'go':'';document.getElementById('s').textContent=m.status}</script></body></html>"""
clients = set(); last = {"word": "...", "phase": "", "status": "connecting to the strap"}
def show(**kw):
    last.update(kw)
    for q in list(clients): q.put_nowait("data: " + json.dumps(last) + "\n\n")
async def page(req): return web.Response(text=PAGE, content_type="text/html")
async def events(req):
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}); await r.prepare(req); q = asyncio.Queue(); clients.add(q); await r.write(("data: " + json.dumps(last) + "\n\n").encode())
    try:
        while True: await r.write((await q.get()).encode())
    except (ConnectionResetError, asyncio.CancelledError): pass
    finally: clients.discard(q)
    return r
async def main():
    app = web.Application(); app.add_routes([web.get("/", page), web.get("/events", events)]); runner = web.AppRunner(app); await runner.setup(); await web.TCPSite(runner, "127.0.0.1", 8766).start()
    words = pick(a.words); recent = collections.deque(maxlen=200); n = {"imu": 0, "accl": 0}; f = open(OUT / "stream.jsonl", "w")
    def w(o): f.write(json.dumps(o, separators=(",", ":")) + "\n")
    def on_raw(i, packets):
        h = time.time()
        for p in packets:
            n[p["type"]] += 1; w({"k": p["type"], "ts": p["ts"], "h": round(h, 4), "v": [round(x, 1) for x in p["payload"]]})
            if p["type"] == "imu": recent.append((h, float(np.linalg.norm(p["payload"][:3])) / 1000.0))
    def act(span=0.25):
        now = time.time(); v = [x[1] for x in recent if now - x[0] < span]; return float(np.mean(v)) if v else 0.0
    try: sdk_obj = await asyncio.wait_for(connect(), 25)
    except Exception as e:
        print("could not reach the strap:", type(e).__name__, flush=True)
        if not a.quiet: subprocess.run(["say", "I can't find the strap."])
        raise SystemExit(2)
    async with sdk_obj as sdk:
        sdk.register_raw_data_events(on_raw); await asyncio.wait_for(sdk.start(), 15); info = await asyncio.wait_for(sdk.get_device_info(), 15)
        await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4, imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
        json.dump({"kind": "words", "style": "surface", "writing_style": "whole hand", "hand": "right", "case": "lower", "pace": "natural", "device": info.name, "firmware": info.fw_version,
                   "battery_start": info.battery_level, "words": words, "started": time.time(), "sensitivity": {"finger_accl": "G4", "imu_gyro": "DPS500", "imu_accl": "G4"}, "units": {"accl": "mg", "gyro": "mdps"}}, open(OUT / "meta.json", "w"))
        print(f"{len(words)} words -> {OUT}", flush=True); show(word="ready?", status="starting in a moment")
        if not a.quiet: subprocess.run(["say", "Starting. Write each word at your normal speed after the buzz."])
        await asyncio.sleep(1.5); done = skipped = 0
        for idx, word in enumerate(words):
            if (OUT / "STOP").exists(): break
            show(word=word, phase="", status=f"word {idx + 1} of {len(words)}: get ready")
            if not a.quiet: subprocess.run(["say", "-r", "185", word])
            t = time.time()
            while act(0.4) > 10 and time.time() - t < 4: await asyncio.sleep(0.05)            # wait for a still hand
            await sdk.send_vibration_sequence([70]); await asyncio.sleep(0.25); st = time.time(); show(phase="go", status=f"word {idx + 1} of {len(words)}: write it now")
            moved = None; last_active = st
            while time.time() - st < 14:
                await asyncio.sleep(0.04); v = act()
                if v > 18 and moved is None: moved = time.time()
                if v > 10: last_active = time.time()
                if moved is None and time.time() - st > 6: break
                if moved is not None and time.time() - last_active > 1.0 and time.time() - moved > 0.25 * len(word) + 0.3: break
            en = time.time(); ok = moved is not None
            w({"k": "mark", "i": idx, "label": word, "start": round(st, 4), "moved": round(moved, 4) if moved else None, "last_active": round(last_active, 4), "end": round(en, 4), "ok": ok})
            done += ok; skipped += not ok
            await sdk.send_vibration_sequence([40, 60, 40]); show(phase="", status="rest"); await asyncio.sleep(0.8)
        await sdk.set_input_mode(InputModeController()); show(word="done", status=f"{done} words recorded, {skipped} skipped")
        if not a.quiet: subprocess.run(["say", "Done. Thank you."])
    f.close(); print("done", done, "skipped", skipped, n, flush=True); await asyncio.sleep(2)
    os._exit(0)          # the open word page would otherwise keep this program (and its port) alive
asyncio.run(main())
