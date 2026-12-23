"""Turn recording sessions into arrays: one letter = 2.6 s at 100 Hz, 21 channels.
Channels: thumb gyro x,y,z (deg/s /100), thumb accel x,y,z (g), then accel x,y,z (g) for thumb, index, middle, ring, little."""
import gzip, json, numpy as np
from pathlib import Path
def open_stream(d):
    """A session's sensor stream: stream.jsonl as recorded, or stream.jsonl.gz as published."""
    p = Path(d) / "stream.jsonl"; return open(p) if p.exists() else gzip.open(Path(d) / "stream.jsonl.gz", "rt")
HZ, T = 100, 260
def load_session(d):
    imu, acc, marks = [], [], []
    for l in open_stream(d):
        o = json.loads(l)
        if o["k"] == "imu": imu.append((o["h"], o["v"]))
        elif o["k"] == "accl": acc.append((o["h"], o["v"]))
        elif o["k"] == "mark": marks.append(o)
    ih = np.array([x[0] for x in imu]); iv = np.array([x[1] for x in imu], np.float32); ah = np.array([x[0] for x in acc]); av = np.array([x[1] for x in acc], np.float32)
    st = {m["i"]: m for m in marks if m["phase"] == "start"}; en = {m["i"]: m for m in marks if m["phase"] == "end"}
    X, y = [], []
    for i in sorted(st):
        if i not in en: continue
        a = st[i]["h"]; b = a + T / HZ
        if ((ih >= a) & (ih <= b)).sum() < 300 or ((ah >= a) & (ah <= b)).sum() < 300: continue
        g = a + np.arange(T) / HZ
        S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1).astype(np.float32)
        S[:, :3] /= 100000.0; S[:, 3:] /= 1000.0
        X.append(S); y.append(ord(st[i]["label"]) - 97)
    return np.array(X), np.array(y)
