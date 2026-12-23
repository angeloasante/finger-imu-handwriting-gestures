"""Guided recording of fist gestures from the Tap Strap 2 (raw sensors).
Hand in a loose fist, thumb resting on the side of the index finger. The Mac says the gesture, one short buzz = do it once,
two short buzzes = back to rest.

  python record_gestures.py --name g01 [--reps 20] [--window 1.6] [--quiet]
Gestures: forward (thumb slides towards the fingertip), back (thumb slides towards the knuckle), tap (thumb taps the index once),
double (thumb taps twice), rest (do nothing).
Output: $TAP_DATA/<name> (default ./sessions/<name>-gestures/stream.jsonl + meta.json
"""
import argparse, asyncio, json, os, random, subprocess, time
from pathlib import Path
from tapsdk import connect, InputModeRaw, InputModeController
from tapsdk.enumerations import FingerAcclSensitivity, ImuGyroSensitivity, ImuAcclSensitivity
GEST = {"forward": "forward", "back": "back", "tap": "tap", "double": "double tap", "rest": "rest"}
ap = argparse.ArgumentParser(); ap.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S")); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--window", type=float, default=1.6); ap.add_argument("--quiet", action="store_true"); ap.add_argument("--only", default=""); a = ap.parse_args()
if a.only: GEST = {k: v for k, v in GEST.items() if k in a.only.split(",")}
OUT = Path(os.environ.get("TAP_DATA", "sessions")) / f"{a.name}-gestures"; OUT.mkdir(parents=True, exist_ok=True)
async def main():
    prompts = [g for g in GEST for _ in range(a.reps)]; random.shuffle(prompts); n = {"imu": 0, "accl": 0}; f = open(OUT / "stream.jsonl", "w")
    def w(o): f.write(json.dumps(o, separators=(",", ":")) + "\n")
    def on_raw(i, packets):
        h = time.time()
        for p in packets: n[p["type"]] += 1; w({"k": p["type"], "ts": p["ts"], "h": round(h, 4), "v": [round(x, 1) for x in p["payload"]]})
    try: sdk_obj = await asyncio.wait_for(connect(), 25)
    except Exception as e:
        print("could not reach the strap:", type(e).__name__, flush=True)
        if not a.quiet: subprocess.run(["say", "I can't find the strap."])
        raise SystemExit(2)
    async with sdk_obj as sdk:
        sdk.register_raw_data_events(on_raw); await asyncio.wait_for(sdk.start(), 15); info = await asyncio.wait_for(sdk.get_device_info(), 15)
        await sdk.set_input_mode(InputModeRaw(scaled=True, finger_accl_sens=FingerAcclSensitivity.G4, imu_gyro_sens=ImuGyroSensitivity.DPS500, imu_accl_sens=ImuAcclSensitivity.G4))
        json.dump({"kind": "gestures", "posture": "loose fist, thumb on the side of the index finger", "hand": "right", "gestures": list(GEST), "device": info.name, "firmware": info.fw_version, "battery_start": info.battery_level,
                   "window_s": a.window, "prompts": prompts, "started": time.time(), "sensitivity": {"finger_accl": "G4", "imu_gyro": "DPS500", "imu_accl": "G4"}, "units": {"accl": "mg", "gyro": "mdps"}}, open(OUT / "meta.json", "w"))
        print(f"{len(prompts)} prompts, about {len(prompts) * (a.window + 2.0) / 60:.0f} min -> {OUT}", flush=True)
        if not a.quiet: subprocess.run(["say", "Starting. Make a loose fist. Do each gesture once after the buzz."])
        await asyncio.sleep(1.0)
        for idx, g in enumerate(prompts):
            if (OUT / "STOP").exists(): break
            if not a.quiet: subprocess.run(["say", "-r", "190", GEST[g]])
            else: await asyncio.sleep(0.4)
            await sdk.send_vibration_sequence([70]); await asyncio.sleep(0.30); w({"k": "mark", "h": round(time.time(), 4), "i": idx, "label": g, "phase": "start"})
            await asyncio.sleep(a.window); w({"k": "mark", "h": round(time.time(), 4), "i": idx, "label": g, "phase": "end"})
            await sdk.send_vibration_sequence([40, 60, 40]); await asyncio.sleep(0.6)
        await sdk.set_input_mode(InputModeController())
        if not a.quiet: subprocess.run(["say", "Done. Thank you."])
    f.close(); print("done", n, flush=True); os._exit(0)
asyncio.run(main())
