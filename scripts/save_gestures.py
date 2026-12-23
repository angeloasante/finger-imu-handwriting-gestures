import sys, time, numpy as np, torch
from gestures_data import load
from train_letters import fit
remap = {0: 0, 1: 1, 2: 2, 4: 3}; Xs = []; ys = []
for d in sys.argv[2:]:
    X, y = load(d); k = y != 3; Xs.append(X[k]); ys.append(np.array([remap[int(v)] for v in y[k]]))
X = np.concatenate(Xs); y = np.concatenate(ys); _, _, _, net = fit(X, y, X[:32], y[:32], epochs=100)
from ckpt import save_ck
save_ck(sys.argv[1], net.cpu().state_dict(), names=["forward", "back", "tap", "rest"], samples=int(len(y)), window_s=1.6, trained=time.strftime("%Y-%m-%d")); print("saved", sys.argv[1], len(y))
