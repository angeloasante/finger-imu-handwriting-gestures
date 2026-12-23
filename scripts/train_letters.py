"""First handwriting model: small conv + GRU network. Tests by holding out one whole session at a time."""
import sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from dataset import load_session
torch.manual_seed(0); np.random.seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
class Net(nn.Module):
    def __init__(s, cin=21, n=26, w=96):
        super().__init__()
        def blk(i, o, k, st): return nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.15))
        s.conv = nn.Sequential(blk(cin, w, 7, 2), blk(w, w, 5, 1), blk(w, w * 2, 5, 2), blk(w * 2, w * 2, 3, 1))
        s.gru = nn.GRU(w * 2, w, batch_first=True, bidirectional=True); s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(w * 4, n))
    def forward(s, x):
        h, _ = s.gru(s.conv(x.transpose(1, 2)).transpose(1, 2)); return s.head(torch.cat([h.mean(1), h.max(1).values], 1))
def rot(batch, deg=12):
    a = np.radians(np.random.uniform(-deg, deg, (batch, 3))); R = []
    for ax, ay, az in a:
        cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
        R.append(np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]))
    return torch.tensor(np.array(R), dtype=torch.float32)
def augment(x):
    B, T, C = x.shape; out = torch.empty_like(x)
    for i in range(B):
        sc = np.random.uniform(0.85, 1.18); sh = np.random.uniform(-0.12, 0.12) * T
        src = (torch.arange(T) - T / 2) * sc + T / 2 + sh; src = src.clamp(0, T - 1); lo = src.floor().long(); hi = (lo + 1).clamp(max=T - 1); w = (src - lo).unsqueeze(1)
        out[i] = x[i, lo] * (1 - w) + x[i, hi] * w
    R = rot(B * 7).view(B, 7, 3, 3); out = torch.einsum("btgc,bgdc->btgd", out.view(B, T, 7, 3), R).reshape(B, T, C)
    return out * torch.empty(B, 1, 1).uniform_(0.85, 1.15) + 0.01 * torch.randn_like(out)
def prep(x): return x - x.mean(1, keepdim=True) * torch.tensor([0] * 3 + [1] * 18, dtype=torch.float32)   # remove gravity offset from accel
def fit(Xtr, ytr, Xte, yte, epochs=140, cols=None, log=False):
    Xtr, Xte = prep(torch.tensor(Xtr)), prep(torch.tensor(Xte)); ytr_t, yte_t = torch.tensor(ytr), torch.tensor(yte)
    cols = cols or list(range(21)); net = Net(len(cols)).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * ((len(Xtr) + 31) // 32))
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr))
        for k in range(0, len(perm), 32):
            idx = perm[k:k + 32]; xb = augment(Xtr[idx])[:, :, cols].to(dev); loss = F.cross_entropy(net(xb), ytr_t[idx].to(dev), label_smoothing=0.1); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    with torch.no_grad(): lg = net(Xte[:, :, cols].to(dev)).cpu()
    top1 = (lg.argmax(1) == yte_t).float().mean().item(); top3 = (lg.topk(3, 1).indices == yte_t[:, None]).any(1).float().mean().item()
    return top1, top3, lg.argmax(1).numpy(), net
if __name__ == "__main__":
    S = [load_session(d) for d in sys.argv[1:]]; names = [d.rstrip('/').split('/')[-1] for d in sys.argv[1:]]
    print("letters per session", [len(y) for _, y in S], "device", dev, flush=True)
    import os
    for label, cols in ((("all sensors", None),) if os.environ.get("ONLY_ALL") else (("all sensors", None), ("thumb sensor only", list(range(6))))):
        res = []; allp = []; ally = []
        for h in range(len(S)):
            Xtr = np.concatenate([S[i][0] for i in range(len(S)) if i != h]); ytr = np.concatenate([S[i][1] for i in range(len(S)) if i != h]); t = time.time()
            a1, a3, p, _ = fit(Xtr, ytr, S[h][0], S[h][1], cols=cols); res.append((a1, a3)); allp += list(p); ally += list(S[h][1])
            print(f"  {label}: held out {names[h]}: right {100 * a1:.0f}%, top 3 {100 * a3:.0f}% ({time.time() - t:.0f}s)", flush=True)
        print(f"{label}: average right {100 * np.mean([r[0] for r in res]):.0f}%, top 3 {100 * np.mean([r[1] for r in res]):.0f}%", flush=True)
        if cols is None:
            allp, ally = np.array(allp), np.array(ally); print("  per letter %:", " ".join(f"{chr(97 + c)}{int(100 * (allp[ally == c] == c).mean())}" for c in range(26)), flush=True)
