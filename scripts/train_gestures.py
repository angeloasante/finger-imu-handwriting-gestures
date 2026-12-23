"""Four fist gestures (forward, back, tap, rest): one session reads the other, then both mixed."""
import sys, numpy as np
from gestures_data import load
from train_letters import fit
N = ["forward", "back", "tap", "rest"]; remap = {0: 0, 1: 1, 2: 2, 4: 3}
def get(d):
    X, y = load(d); k = y != 3; return X[k], np.array([remap[int(v)] for v in y[k]])
S = [get(d) for d in sys.argv[1:]]; names = [d.rstrip('/').split('/')[-1] for d in sys.argv[1:]]
for n, (X, y) in zip(names, S):
    turn = np.linalg.norm(X[:, :, :3] * 100, axis=2).mean(1); print(n, "samples", len(y), "| thumb turning deg/s:", {N[c]: round(float(turn[y == c].mean()), 1) for c in range(4)}, flush=True)
def show(label, y, P):
    print(f"{label}: right {100 * (P == y).mean():.0f}% |", " ".join(f"{N[c]} {100 * (P[y == c] == c).mean():.0f}%" for c in range(4)), flush=True)
    C = np.zeros((4, 4), int)
    for a, b in zip(y, P): C[a, b] += 1
    for r in range(4): print("     ", N[r].ljust(8), C[r])
for cols, tag in ((None, "all sensors"), (list(range(6)), "thumb only")):
    for tr, te in ((0, 1), (1, 0)):
        _, _, p, _ = fit(S[tr][0], S[tr][1], S[te][0], S[te][1], epochs=100, cols=cols); show(f"{tag}: trained on {names[tr]}, read {names[te]}", S[te][1], p)
X = np.concatenate([s[0] for s in S]); y = np.concatenate([s[1] for s in S]); rng = np.random.default_rng(0); idx = rng.permutation(len(y)); P = np.zeros(len(y), int)
for f in [idx[i::5] for i in range(5)]:
    tr = np.setdiff1d(idx, f); _, _, p, _ = fit(X[tr], y[tr], X[f], y[f], epochs=100); P[f] = p
show("all sensors: both sessions mixed", y, P)
