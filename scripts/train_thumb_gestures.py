"""Train and test the 4-class gesture models (forward, back, tap, rest): thumb sensor only (6 channels) and all 21 channels.
  python train_thumb_gestures.py <out_dir> <gesture session dirs...>"""
import json, sys, time, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from safetensors.torch import save_file
from gestures_data import load
from train_letters import Net, augment, prep, dev
NAMES = ["forward", "back", "tap", "rest"]; remap = {0: 0, 1: 1, 2: 2, 4: 3}
def get(d):
    X, y = load(d); k = y != 3; return X[k], np.array([remap[int(v)] for v in y[k]])
def fit(Xtr, ytr, cols, epochs=100):
    Xtr = prep(torch.tensor(Xtr)); ytr = torch.tensor(ytr); net = Net(len(cols), n=4).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * ((len(Xtr) + 31) // 32))
    for _ in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr))
        for k in range(0, len(perm), 32):
            i = perm[k:k + 32]; loss = F.cross_entropy(net(augment(Xtr[i])[:, :, cols].to(dev)), ytr[i].to(dev), label_smoothing=0.1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()
def acc(net, X, y, cols):
    with torch.no_grad(): p = net(prep(torch.tensor(X))[:, :, cols].to(dev)).argmax(1).cpu().numpy()
    return p
out = Path(sys.argv[1]); S = [get(d) for d in sys.argv[2:]]; names = [Path(d).name.split("-")[0] for d in sys.argv[2:]]; res = {}
X = np.concatenate([s[0] for s in S]); y = np.concatenate([s[1] for s in S])
for tag, cols in (("thumb6", list(range(6))), ("all21", list(range(21)))):
    torch.manual_seed(0); np.random.seed(0); r = {}
    for a, b in ((0, 1), (1, 0)):
        p = acc(fit(S[a][0], S[a][1], cols), S[b][0], S[b][1], cols); r[f"trained_{names[a]}_read_{names[b]}"] = round(100 * float((p == S[b][1]).mean()))
    idx = np.random.default_rng(0).permutation(len(y)); P = np.zeros(len(y), int)
    for f in [idx[i::5] for i in range(5)]:
        tr = np.setdiff1d(idx, f); P[f] = acc(fit(X[tr], y[tr], cols), X[f], y[f], cols)
    r["mixed_5_rounds"] = round(100 * float((P == y).mean())); r["per_gesture"] = {NAMES[c]: round(100 * float((P[y == c] == c).mean())) for c in range(4)}
    C = np.zeros((4, 4), int)
    for i, j in zip(y, P): C[i, j] += 1
    r["confusion_rows_done_cols_read"] = C.tolist(); res[tag] = r; print(tag, r, flush=True)
    net = fit(X, y, cols).cpu(); save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(out / f"gestures_{tag}.safetensors"))
    json.dump({"classes": NAMES, "channels": len(cols), "sample_rate_hz": 100, "window_steps": 160, "window_seconds": 1.6, "trained_on_samples": int(len(y)), "trained": time.strftime("%Y-%m-%d"),
               "input": "thumb gyro x,y,z in deg/s divided by 100, then thumb accelerometer x,y,z in g with each channel's mean over the window removed" + ("" if tag == "thumb6" else ", then the five finger accelerometers (thumb, index, middle, ring, little; x,y,z each) in g with the mean removed")}, open(out / f"gestures_{tag}.json", "w"), indent=1)
json.dump(res, open(out / "results.json", "w"), indent=1)
