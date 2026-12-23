"""Live handwriting page for the Tap Strap 2.  Opens at http://127.0.0.1:8765
No prompts: start moving and the next 2.6 s is read as one letter (a short buzz confirms it).
Rest for 2 seconds to end the word (two short buzzes)."""
import asyncio, json, os, sys, time, collections
import numpy as np, torch
from aiohttp import web
from tapsdk import connect, InputModeRaw, InputModeController
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity
from train_letters import Net, prep
from word_guesser import Words
HERE = os.path.dirname(os.path.abspath(__file__)); HZ, T, WINDOW = 100, 260, 2.6
from ckpt import load_ck
ck = load_ck(sys.argv[1]); net = Net(); net.load_state_dict(ck["state"]); net.eval(); words = Words(weight=0.8)
imu = collections.deque(maxlen=4000); acc = collections.deque(maxlen=4000)        # (host time, values): about 20 s
state = {"strap": "connecting", "battery": None, "writing": False, "text": [], "current": [], "model": f"{ck['letters']} letters, {len(ck['sessions'])} sessions"}
clients = set(); want = {"writing": False}
def push(kind, **kw):
    msg = "data: " + json.dumps({"kind": kind, **kw}) + "\n\n"
    for q in list(clients): q.put_nowait(msg)
def snapshot():
    cur = state["current"]; guesses = [w for w, _ in words.guess(np.array([c["probs"] for c in cur]))] if cur else []
    return dict(strap=state["strap"], battery=state["battery"], writing=state["writing"], text=state["text"], model=state["model"],
                current=[{"top": c["top"]} for c in cur], raw="".join(c["top"][0][0] for c in cur), guesses=guesses)
def window(a):
    ih = np.array([x[0] for x in imu]); ah = np.array([x[0] for x in acc])
    if ((ih >= a) & (ih <= a + WINDOW)).sum() < 300 or ((ah >= a) & (ah <= a + WINDOW)).sum() < 300: return None, (0.0, 0)
    iv = np.array([x[1] for x in imu], np.float32); av = np.array([x[1] for x in acc], np.float32); g = a + np.arange(T) / HZ
    S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1).astype(np.float32)
    size = np.linalg.norm(S[:, :3], axis=1) / 1000.0                                # thumb turning speed, deg/s, 100 per second
    turn = (float(size.mean()), int((size.reshape(5, 52).mean(1) > 10).sum()))      # (average, how many half-seconds had real movement)
    S[:, :3] /= 100000.0; S[:, 3:] /= 1000.0; return S, turn
def end_word():
    cur = state["current"]
    if not cur: return
    g = words.guess(np.array([c["probs"] for c in cur])); raw = "".join(c["top"][0][0] for c in cur)
    state["text"].append({"word": g[0][0] if g else raw, "raw": raw, "others": [w for w, _ in g[1:]]}); state["current"] = []
async def strap_loop():
    while True:
        try:
            state["strap"] = "connecting"; push("state", **snapshot())
            sdk_obj = await asyncio.wait_for(connect(), 25)
            async with sdk_obj as sdk:
                def on_raw(i, packets):
                    h = time.time()
                    for p in packets: (imu if p["type"] == "imu" else acc).append((h, p["payload"]))
                sdk.register_raw_data_events(on_raw); await sdk.start()
                state["battery"] = (await sdk.get_device_info()).battery_level
                await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4, imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
                state["strap"] = "connected"; want["writing"] = True; state["writing"] = True; push("state", **snapshot())
                last_end = time.time(); spoke = False
                def activity(span=0.2):                       # average thumb turning speed over the last moments, deg/s
                    now = time.time(); v = [np.linalg.norm(x[1][:3]) / 1000.0 for x in list(imu)[-80:] if now - x[0] < span]
                    return float(np.mean(v)) if v else 0.0
                while True:
                    await asyncio.sleep(0.05)
                    if imu and time.time() - imu[-1][0] > 4: raise ConnectionError("strap stopped sending")
                    if state["writing"] != want["writing"]:
                        state["writing"] = want["writing"]
                        if not state["writing"]: end_word()
                        push("state", **snapshot())
                    if not state["writing"]: continue
                    act = activity()
                    if act < 20:                              # hand is quiet: after a long enough pause, the word is finished
                        if state["current"] and time.time() - last_end > 2.0:
                            end_word(); push("slot", phase="word"); push("state", **snapshot()); await sdk.send_vibration_sequence([40, 60, 40])
                        continue
                    a = time.time() - 0.2                      # movement began: this is the start of a letter
                    push("slot", phase="write", seconds=WINDOW); await asyncio.sleep(WINDOW - 0.15)
                    S, (avg, active) = window(a); p = None
                    if S is None: raise ConnectionError("no data from the strap")
                    if avg >= 12 and active >= 2:
                        with torch.no_grad(): p = torch.softmax(net(prep(torch.tensor(S[None]))), 1)[0].numpy()
                    if p is None or (active == 2 and p.max() < 0.35): note = "ignored"
                    elif p.max() < 0.15: note = "unclear"
                    else:
                        note = ""; o = np.argsort(-p)[:3]; state["current"].append({"probs": p.tolist(), "top": [[chr(97 + i), round(float(p[i]), 2)] for i in o]})
                        await sdk.send_vibration_sequence([50])
                    push("note", note=note, avg=round(avg, 1), active=active); push("state", **snapshot())
                    t0 = time.time()                           # wait for the hand to settle before listening for the next letter
                    while activity(0.3) > 10 and time.time() - t0 < 3: await asyncio.sleep(0.05)
                    last_end = time.time(); push("slot", phase="ready")
        except Exception as e:
            state["strap"] = f"not connected ({type(e).__name__})"; state["writing"] = False; want["writing"] = False; push("state", **snapshot()); await asyncio.sleep(3)
async def meter_loop():                      # live "how much is the hand moving" reading for the page, 4 times a second
    while True:
        await asyncio.sleep(0.25)
        if not clients or not imu: continue
        now = time.time(); v = [np.linalg.norm(x[1][:3]) / 1000.0 for x in list(imu)[-120:] if now - x[0] < 0.5]
        if v: push("move", v=round(float(np.mean(v)), 1))
async def index(req): return web.FileResponse(os.path.join(HERE, "live_letters.html"))
async def events(req):
    r = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}); await r.prepare(req)
    q = asyncio.Queue(); clients.add(q); await r.write(("data: " + json.dumps({"kind": "state", **snapshot()}) + "\n\n").encode())
    try:
        while True: await r.write((await q.get()).encode())
    except (ConnectionResetError, asyncio.CancelledError): pass
    finally: clients.discard(q)
    return r
async def cmd(req):
    c = (await req.json()).get("cmd")
    if c == "start": want["writing"] = True
    elif c == "stop": want["writing"] = False
    elif c == "clear": state["text"] = []; state["current"] = []
    elif c == "undo":
        if state["current"]: state["current"].pop()
        elif state["text"]: state["text"].pop()
    elif c == "pick":
        j = (await req.json()); w = state["text"][j["i"]]; alt = j["word"]; w["others"] = [x for x in [w["word"]] + w["others"] if x != alt]; w["word"] = alt
    push("state", **snapshot()); return web.json_response({"ok": True})
async def main():
    app = web.Application(); app.add_routes([web.get("/", index), web.get("/events", events), web.post("/cmd", cmd)])
    runner = web.AppRunner(app); await runner.setup(); await web.TCPSite(runner, "127.0.0.1", 8765).start(); print("page ready at http://127.0.0.1:8765", flush=True)
    asyncio.create_task(meter_loop()); await strap_loop()
asyncio.run(main())
