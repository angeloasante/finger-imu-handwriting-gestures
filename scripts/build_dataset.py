"""Build the publishable dataset from raw recording sessions.

  python build_dataset.py <raw_sessions_dir> <out_dir>

Writes  <out>/data/sessions/<name>/stream.jsonl.gz + meta.json   (raw streams, times made relative, device id removed)
        <out>/data/letters.parquet, words.parquet, gestures.parquet (one row per sample, signals resampled to 200 Hz)
        <out>/data/channels.json
"""
import gzip, json, sys
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2]); HZ = 200
SESS = {"letters": ["s01-surface", "s02-surface", "s03-surface", "s04-surface", "s05-surface"], "words": ["w01-words", "w02-words"], "gestures": ["g01-gestures", "g02-gestures"]}
CH = ["thumb_imu_gyro_x", "thumb_imu_gyro_y", "thumb_imu_gyro_z", "thumb_imu_accel_x", "thumb_imu_accel_y", "thumb_imu_accel_z"] + [f"{f}_accel_{a}" for f in ("thumb", "index", "middle", "ring", "little") for a in "xyz"]
KEEP = ("kind", "style", "writing_style", "writing_finger", "hand", "case", "pace", "posture", "gestures", "firmware", "battery_start", "window_s", "prompts", "words", "sensitivity", "units")
def clean(name):
    src = RAW / name; dst = OUT / "data" / "sessions" / name; dst.mkdir(parents=True, exist_ok=True); recs = [json.loads(l) for l in open(src / "stream.jsonl")]
    t0 = min(r["h"] for r in recs if "h" in r); imu, acc, marks = [], [], []
    with gzip.open(dst / "stream.jsonl.gz", "wt") as f:
        for r in recs:
            for k in ("h", "start", "moved", "last_active", "end"):
                if r.get(k) is not None: r[k] = round(r[k] - t0, 4)
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
            if r["k"] == "imu": imu.append((r["h"], r["v"]))
            elif r["k"] == "accl": acc.append((r["h"], r["v"]))
            elif r["k"] == "mark": marks.append(r)
    m = json.load(open(src / "meta.json")); m = {k: m[k] for k in KEEP if k in m}; m["device_model"] = "Tap Strap 2"; m.setdefault("kind", "letters"); json.dump(m, open(dst / "meta.json", "w"), indent=1)
    return m, np.array([x[0] for x in imu]), np.array([x[1] for x in imu], np.float32), np.array([x[0] for x in acc]), np.array([x[1] for x in acc], np.float32), marks
def cut(ih, iv, ah, av, a, b):
    if ((ih >= a) & (ih <= b)).sum() < 0.6 * (b - a) * 200 or ((ah >= a) & (ah <= b)).sum() < 0.6 * (b - a) * 200: return None      # strap dropped out
    g = np.arange(a, b, 1 / HZ); S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1)
    S[:, :3] /= 1000.0; S[:, 3:] /= 1000.0; return np.round(S, 4).astype(np.float32)                                            # gyro in deg/s, acceleration in g
def write(task, rows):
    t = pa.table({"id": [r["id"] for r in rows], "session": [r["session"] for r in rows], "label": [r["label"] for r in rows], "writing_style": [r.get("style", "") for r in rows],
                  "duration_s": pa.array([r["dur"] for r in rows], pa.float32()), "n_steps": pa.array([len(r["S"]) for r in rows], pa.int32()),
                  "signal": pa.array([r["S"].tolist() for r in rows], pa.list_(pa.list_(pa.float32())))})
    pq.write_table(t, OUT / "data" / f"{task}.parquet", compression="zstd"); print(task, len(rows), "samples", flush=True)
for task, names in SESS.items():
    rows = []
    for name in names:
        m, ih, iv, ah, av, marks = clean(name); s = name.split("-")[0]
        if task == "words":
            for k in marks:
                if not k.get("ok"): continue
                S = cut(ih, iv, ah, av, k["moved"] - 0.35, k["last_active"] + 0.3)
                if S is not None: rows.append({"id": f"{s}_{k['i']:03d}", "session": s, "label": k["label"], "style": m.get("writing_style", ""), "dur": len(S) / HZ, "S": S})
        else:
            st = {k["i"]: k for k in marks if k["phase"] == "start"}; W = m["window_s"]
            for i in sorted(st):
                S = cut(ih, iv, ah, av, st[i]["h"], st[i]["h"] + W)
                if S is not None: rows.append({"id": f"{s}_{i:03d}", "session": s, "label": st[i]["label"], "style": m.get("writing_style", ""), "dur": W, "S": S})
    write(task, rows)
json.dump({"hz": HZ, "channels": CH, "units": {"gyro": "deg/s", "accel": "g"}, "note": "Columns 0-5 come from the 6-axis motion sensor on the thumb (thumb_imu_*). Columns 6-20 are the five finger accelerometers; thumb_accel_* is the thumb's own finger accelerometer, a separate part."}, open(OUT / "data" / "channels.json", "w"), indent=1)
