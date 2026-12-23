"""Fist gestures: cut the sessions into samples and test a small model (5 rounds, each holding out a fifth; or by session)."""
import sys, json, numpy as np, torch
from pathlib import Path
from dataset import open_stream
from train_letters import fit
HZ = 100; NAMES = ["forward", "back", "tap", "double", "rest"]
def load(d, T=160):
    imu, acc, marks = [], [], []
    for l in open_stream(d):
        o = json.loads(l)
        if o["k"] == "imu": imu.append((o["h"], o["v"]))
        elif o["k"] == "accl": acc.append((o["h"], o["v"]))
        elif o["k"] == "mark": marks.append(o)
    ih = np.array([x[0] for x in imu]); iv = np.array([x[1] for x in imu], np.float32); ah = np.array([x[0] for x in acc]); av = np.array([x[1] for x in acc], np.float32)
    st = {m["i"]: m for m in marks if m["phase"] == "start"}; en = {m["i"]: m for m in marks if m["phase"] == "end"}; X = []; y = []
    for i in sorted(st):
        if i not in en: continue
        a = st[i]["h"]
        if ((ih >= a) & (ih <= a + T / HZ)).sum() < 200: continue
        g = a + np.arange(T) / HZ; S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1).astype(np.float32)
        S[:, :3] /= 100000.0; S[:, 3:] /= 1000.0; X.append(S); y.append(NAMES.index(st[i]["label"]))
    return np.array(X), np.array(y)
if __name__ == "__main__":
    S = [load(d) for d in sys.argv[1:]]; X = np.concatenate([s[0] for s in S]); y = np.concatenate([s[1] for s in S]); print("samples", len(y), "per gesture", np.bincount(y, minlength=5), flush=True)
    turn = np.linalg.norm(X[:, :, :3] * 100, axis=2).mean(1); print("thumb turning, mean deg/s per gesture:", {NAMES[c]: round(float(turn[y == c].mean()), 1) for c in range(5)}, flush=True)
    rng = np.random.default_rng(0); idx = rng.permutation(len(y)); folds = [idx[i::5] for i in range(5)]
    for label, cols in (("all sensors", None), ("thumb sensor only", list(range(6)))):
        P = np.zeros(len(y), int)
        for f in folds:
            tr = np.setdiff1d(idx, f); _, _, p, _ = fit(X[tr], y[tr], X[f], y[f], epochs=100, cols=cols); P[f] = p
        print(f"{label}: right {100 * (P == y).mean():.0f}%", "| per gesture:", " ".join(f"{NAMES[c]} {100 * (P[y == c] == c).mean():.0f}%" for c in range(5)), flush=True)
        if cols is None:
            C = np.zeros((5, 5), int)
            for a, b in zip(y, P): C[a, b] += 1
            print("   mix-ups (row = what you did, column = what it read):"); [print("   ", NAMES[r].ljust(8), C[r]) for r in range(5)]
