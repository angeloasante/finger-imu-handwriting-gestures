"""Guided recording of handwriting motion from the Tap Strap 2 (raw sensors).

Each prompt: the Mac says the letter, the strap gives one short buzz, you write the letter once,
two short buzzes end it. The whole sensor stream is saved with markers, so samples can be re-cut later.

  python record_letters.py --style air|surface [--reps 5] [--letters abc...] [--window 2.6] [--quiet] [--name s1]

Output: $TAP_DATA/<name> (default ./sessions/<name>/stream.jsonl + meta.json
  imu  : thumb gyro x,y,z (mdps) then accelerometer x,y,z (mg)
  accl : accelerometer x,y,z (mg) for thumb, index, middle, ring, little finger
"""
import argparse, asyncio, json, os, random, string, subprocess, time
from pathlib import Path
from tapsdk import connect, InputModeRaw, InputModeController
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity

ap = argparse.ArgumentParser()
ap.add_argument("--style", required=True, choices=["air", "surface"])
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--letters", default=string.ascii_lowercase)
ap.add_argument("--window", type=float, default=2.6)
ap.add_argument("--quiet", action="store_true")
ap.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"))
a = ap.parse_args()

OUT = Path(os.environ.get("TAP_DATA", "sessions")) / f"{a.name}-{a.style}"
OUT.mkdir(parents=True, exist_ok=True)
SAY = {c: c for c in string.ascii_lowercase}; SAY.update({"a": "ay", "z": "zed"})

async def main():
    prompts = [c for c in a.letters for _ in range(a.reps)]
    random.shuffle(prompts)
    n = {"imu": 0, "accl": 0, "mouse": 0}
    f = open(OUT / "stream.jsonl", "w")
    def w(o): f.write(json.dumps(o, separators=(",", ":")) + "\n")
    def on_raw(i, packets):
        h = time.time()
        for p in packets:
            n[p["type"]] += 1; w({"k": p["type"], "ts": p["ts"], "h": round(h, 4), "v": [round(x, 1) for x in p["payload"]]})
    def on_mouse(i, vx, vy, prox):
        n["mouse"] += 1; w({"k": "mouse", "h": round(time.time(), 4), "v": [vx, vy, int(bool(prox))]})
    try:
        sdk_obj = await asyncio.wait_for(connect(), 25)
    except Exception as e:
        print("could not reach the strap:", type(e).__name__, flush=True)
        if not a.quiet: subprocess.run(["say", "I can't find the strap. Check it is on and not connected to your phone."])
        raise SystemExit(2)
    async with sdk_obj as sdk:
        sdk.register_raw_data_events(on_raw); sdk.register_mouse_events(on_mouse)
        await sdk.start()
        info = await sdk.get_device_info()
        await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4,
                                              imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
        json.dump({"style": a.style, "writing_finger": "index", "hand": "right", "case": "lower", "device": info.name, "firmware": info.fw_version, "battery_start": info.battery_level,
                   "window_s": a.window, "prompts": prompts, "started": time.time(),
                   "sensitivity": {"finger_accl": "G4", "imu_gyro": "DPS500", "imu_accl": "G4"}, "units": {"accl": "mg", "gyro": "mdps"}},
                  open(OUT / "meta.json", "w"))
        print(f"{len(prompts)} prompts, about {len(prompts) * (a.window + 1.9) / 60:.0f} min -> {OUT}", flush=True)
        if not a.quiet: subprocess.run(["say", "Starting. Write each letter once after the buzz."])
        await asyncio.sleep(1.0)
        for idx, c in enumerate(prompts):
            if (OUT / "STOP").exists(): print("stopped at", idx, flush=True); break
            if not a.quiet: subprocess.run(["say", "-r", "190", SAY[c]])
            else: await asyncio.sleep(0.4)
            await sdk.send_vibration_sequence([70]); await asyncio.sleep(0.30)   # let the buzz die down before the window
            w({"k": "mark", "h": round(time.time(), 4), "i": idx, "label": c, "phase": "start"})
            await asyncio.sleep(a.window)
            w({"k": "mark", "h": round(time.time(), 4), "i": idx, "label": c, "phase": "end"})
            await sdk.send_vibration_sequence([40, 60, 40]); await asyncio.sleep(0.7)
            if idx % 26 == 25: print(f"{idx + 1}/{len(prompts)} imu {n['imu']} accl {n['accl']} mouse {n['mouse']}", flush=True)
        await sdk.set_input_mode(InputModeController())
        if not a.quiet: subprocess.run(["say", "Done. Thank you."])
    f.close()
    print("done", n, flush=True)

asyncio.run(main())
