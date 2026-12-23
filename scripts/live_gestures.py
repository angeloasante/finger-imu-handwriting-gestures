"""Live fist-gesture test for the Tap Strap 2.  Opens at http://127.0.0.1:8767
Loose fist, thumb on the side of the index finger. Swipe forward/back to move the highlight, tap to tick an item.
A gesture is read when the thumb moves sharply and then settles; a short buzz confirms each one."""
import asyncio, json, os, sys, time, collections
import numpy as np, torch
from aiohttp import web
from tapsdk import connect, InputModeRaw
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity
from train_letters import Net, prep
HERE = os.path.dirname(os.path.abspath(__file__)); HZ, T = 100, 160
from ckpt import load_ck
ck = load_ck(sys.argv[1]); net = Net(); net.load_state_dict(ck["state"]); net.eval(); NAMES = ck["names"]
imu = collections.deque(maxlen=3000); acc = collections.deque(maxlen=3000); clients = set()
state = {"strap": "connecting", "battery": None, "on": True, "counts": {n: 0 for n in NAMES}, "log": [], "model": f"{ck['samples']} samples"}
def push(kind, **kw):
    msg = "data: " + json.dumps({"kind": kind, **kw}) + "\n\n"
    for q in list(clients): q.put_nowait(msg)
def snap(): return {k: state[k] for k in ("strap", "battery", "on", "counts", "log", "model")}
def speed(span=0.1):
    now = time.time(); v = [np.linalg.norm(x[1][:3]) / 1000.0 for x in list(imu)[-60:] if now - x[0] < span]; return float(np.mean(v)) if v else 0.0
def classify(a):
    ih = np.array([x[0] for x in imu]); ah = np.array([x[0] for x in acc])
    if (ih >= a).sum() < 20 or (ah >= a).sum() < 20: return None
    iv = np.array([x[1] for x in imu], np.float32); av = np.array([x[1] for x in acc], np.float32); g = a + np.arange(T) / HZ     # past the newest reading the last value is held: a settled hand
    S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1).astype(np.float32)
    S[:, :3] /= 100000.0; S[:, 3:] /= 1000.0
    with torch.no_grad(): p = torch.softmax(net(prep(torch.tensor(S[None])))[0, :len(NAMES)], 0).numpy()
    return p
async def strap_loop():
    while True:
        try:
            state["strap"] = "connecting"; push("state", **snap()); sdk_obj = await asyncio.wait_for(connect(), 25)
            async with sdk_obj as sdk:
                def on_raw(i, packets):
                    h = time.time()
                    for p in packets: (imu if p["type"] == "imu" else acc).append((h, p["payload"]))
                sdk.register_raw_data_events(on_raw); await asyncio.wait_for(sdk.start(), 15); state["battery"] = (await asyncio.wait_for(sdk.get_device_info(), 15)).battery_level
                await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4, imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
                state["strap"] = "connected"; push("state", **snap()); tick = 0
                while True:
                    await asyncio.sleep(0.02); tick += 1
                    if imu and time.time() - imu[-1][0] > 4: raise ConnectionError("strap stopped sending")
                    v = speed()
                    if tick % 12 == 0: push("move", v=round(v, 1))
                    if not state["on"] or v < 60: continue
                    onset = time.time() - 0.1; quiet = None                       # sharp thumb movement: a gesture may have started
                    while time.time() - onset < 0.8:
                        await asyncio.sleep(0.02); s = speed()
                        if s < 20: quiet = quiet or time.time()
                        else: quiet = None
                        if quiet and time.time() - quiet > 0.12: break
                    p = classify(onset - 0.1); took = time.time() - onset
                    if p is None: continue
                    k = int(p.argmax()); name = NAMES[k]; conf = float(p[k]); ok = name != "rest" and conf >= 0.6
                    entry = {"name": name if ok else ("ignored" if name == "rest" else "unsure: " + name), "conf": round(conf, 2), "ms": int(took * 1000), "ok": ok}
                    state["log"] = ([entry] + state["log"])[:12]
                    if ok:
                        state["counts"][name] += 1; push("gesture", name=name, conf=round(conf, 2))      # no buzz: it was too much, and a buzz on the thumb can look like movement
                    push("state", **snap()); t0 = time.time()
                    while speed(0.15) > 20 and time.time() - t0 < 0.6: await asyncio.sleep(0.02)   # let the thumb settle
        except Exception as e:
            state["strap"] = f"not connected ({type(e).__name__})"; push("state", **snap()); await asyncio.sleep(3)
async def index(req): return web.FileResponse(os.path.join(HERE, "live_gestures.html"))
async def events(req):
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}); await r.prepare(req); q = asyncio.Queue(); clients.add(q); await r.write(("data: " + json.dumps({"kind": "state", **snap()}) + "\n\n").encode())
    try:
        while True: await r.write((await q.get()).encode())
    except (ConnectionResetError, asyncio.CancelledError): pass
    finally: clients.discard(q)
    return r
async def cmd(req):
    c = (await req.json()).get("cmd")
    if c == "toggle": state["on"] = not state["on"]
    elif c == "reset": state["counts"] = {n: 0 for n in NAMES}; state["log"] = []
    push("state", **snap()); return web.json_response({"ok": True})
async def main():
    app = web.Application(); app.add_routes([web.get("/", index), web.get("/events", events), web.post("/cmd", cmd)]); runner = web.AppRunner(app); await runner.setup(); await web.TCPSite(runner, "127.0.0.1", 8767).start()
    print("page ready at http://127.0.0.1:8767", flush=True); await strap_loop()
asyncio.run(main())
