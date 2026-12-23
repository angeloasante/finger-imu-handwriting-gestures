"""Word model: reads a whole word's movement and outputs letters, without being told where each letter is (CTC).
Tested by holding out real words. Optional warm-up on made-up words built by speeding up and joining recorded letters."""
import sys, json, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from dataset import open_stream
from dataset import load_session
torch.manual_seed(0); np.random.seed(0); rng = np.random.default_rng(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"; HZ = 100
def load_words(d):
    imu, acc, marks = [], [], []
    for l in open_stream(d):
        o = json.loads(l)
        if o["k"] == "imu": imu.append((o["h"], o["v"]))
        elif o["k"] == "accl": acc.append((o["h"], o["v"]))
        elif o["k"] == "mark": marks.append(o)
    ih = np.array([x[0] for x in imu]); iv = np.array([x[1] for x in imu], np.float32); ah = np.array([x[0] for x in acc]); av = np.array([x[1] for x in acc], np.float32); out = []
    for m in marks:
        if not m.get("ok"): continue
        a, b = m["moved"] - 0.35, m["last_active"] + 0.3
        if ((ih >= a) & (ih <= b)).sum() < 100: continue
        g = np.arange(a, b, 1 / HZ); S = np.concatenate([np.stack([np.interp(g, ih, iv[:, c]) for c in range(6)], 1), np.stack([np.interp(g, ah, av[:, c]) for c in range(15)], 1)], 1).astype(np.float32)
        S[:, :3] /= 100000.0; S[:, 3:] /= 1000.0; out.append((S, m["label"]))
    return out
def norm(S): S = S.copy(); S[:, 3:] -= S[:, 3:].mean(0, keepdims=True); return S
def stretch(S, k):                            # k > 1 = written faster
    n = max(8, int(len(S) / k)); r = np.stack([np.interp(np.linspace(0, len(S) - 1, n), np.arange(len(S)), S[:, c]) for c in range(S.shape[1])], 1).astype(np.float32); r[:, :3] *= k; return r
def aug(S):
    S = stretch(S, rng.uniform(0.85, 1.2)); S = S * rng.uniform(0.85, 1.15); return (S + 0.01 * rng.standard_normal(S.shape)).astype(np.float32)
class Synth:                                  # made-up words from single-letter recordings
    def __init__(s, letter_dirs, vocab):
        s.pool = {c: [] for c in range(26)}; s.vocab = vocab
        for d in letter_dirs:
            X, y = load_session(d)
            for x, c in zip(X, y):
                g = np.linalg.norm(x[:, :3] * 100, axis=1); on = np.where(np.convolve(g, np.ones(15) / 15, "same") > 10)[0]
                if len(on) > 60: s.pool[int(c)].append(norm(x[max(on[0] - 5, 0):on[-1] + 5]))
    def word(s, w=None):
        w = w or s.vocab[rng.integers(len(s.vocab))]; parts = []
        for ch in w:
            x = s.pool[ord(ch) - 97]; x = x[rng.integers(len(x))]; parts.append(stretch(x, len(x) / (HZ * rng.uniform(0.8, 1.7))))
        out = parts[0]
        for p in parts[1:]:
            n = 6; ramp = np.linspace(0, 1, n)[:, None]; out = np.concatenate([out[:-n], out[-n:] * (1 - ramp) + p[:n] * ramp, p[n:]])
        return out.astype(np.float32), w
class WordNet(nn.Module):
    def __init__(s, w=96):
        super().__init__()
        def blk(i, o, k, st): return nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(0.15))
        s.conv = nn.Sequential(blk(21, w, 7, 2), blk(w, w, 5, 1), blk(w, w * 2, 5, 2), blk(w * 2, w * 2, 3, 1)); s.gru = nn.GRU(w * 2, 128, 2, batch_first=True, bidirectional=True, dropout=0.2); s.head = nn.Linear(256, 27)
    def forward(s, x): h, _ = s.gru(s.conv(x.transpose(1, 2)).transpose(1, 2)); return F.log_softmax(s.head(h), 2)
def batchify(items):
    L = [len(x) for x, _ in items]; X = torch.zeros(len(items), max(L), 21)
    for i, (x, _) in enumerate(items): X[i, :len(x)] = torch.tensor(x)
    tg = [torch.tensor([ord(c) - 96 for c in w]) for _, w in items]; return X, torch.tensor([(l + 3) // 4 for l in L]), torch.cat(tg), torch.tensor([len(t) for t in tg])
def step(net, opt, items):
    X, il, tg, tl = batchify(items); lp = net(X.to(dev)).cpu().transpose(0, 1); il = il.clamp(max=lp.shape[0]); loss = F.ctc_loss(lp, tg, il, tl, zero_infinity=True); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5); opt.step(); return loss.item()
def greedy(lp):
    o = lp.argmax(1).tolist(); out = []; prev = 0
    for k in o:
        if k != prev and k != 0: out.append(chr(96 + k))
        prev = k
    return "".join(out)
def edit(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]
class Lexicon:
    def __init__(s, n=30000, weight=0.8):
        from wordfreq import top_n_list, word_frequency
        s.words = [w for w in top_n_list("en", n) if w.isascii() and w.isalpha() and (len(w) > 1 or w in "ai")]; s.lf = torch.tensor([np.log(word_frequency(w, "en") + 1e-9) for w in s.words]); s.len = np.array([len(w) for w in s.words]); s.weight = weight
    def best(s, lp, k=3):                     # lp: T x 27 log-probabilities for one word
        g = greedy(lp); L = max(len(g), 1); idx = np.where(np.abs(s.len - L) <= 2)[0]
        if len(idx) == 0: return [g]
        tg = [torch.tensor([ord(c) - 96 for c in s.words[i]]) for i in idx]; sc = []
        for a in range(0, len(idx), 3000):
            t = tg[a:a + 3000]; n = len(t); nll = F.ctc_loss(lp[:, None, :].expand(-1, n, -1), torch.cat(t), torch.full((n,), lp.shape[0]), torch.tensor([len(x) for x in t]), reduction="none", zero_infinity=True); sc.append(-nll)
        sc = torch.cat(sc) + s.weight * s.lf[idx]; o = torch.argsort(sc, descending=True)[:k]; return [s.words[idx[i]] for i in o]
def evaluate(net, items, lex):
    net.eval(); ce = n = w1 = w3 = 0; ex = []
    with torch.no_grad():
        for x, w in items:
            lp = net(torch.tensor(norm(x))[None].to(dev)).cpu()[0]; g = greedy(lp); ce += edit(g, w); n += len(w); b = lex.best(lp); w1 += b[0] == w; w3 += w in b; ex.append((w, g, b[0]))
    return ce / n, w1 / len(items), w3 / len(items), ex
def train(real, synth, warm, steps, bs=16):
    net = WordNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 1.5e-3, weight_decay=0.01)
    for i in range(warm): net.train(); step(net, opt, [synth.word() for _ in range(bs)])
    for g in opt.param_groups: g["lr"] = 8e-4
    for i in range(steps):
        net.train(); b = [real[j] for j in rng.integers(len(real), size=bs if synth is None else bs // 2)]; b = [(aug(norm(x)), w) for x, w in b]
        if synth is not None: b += [synth.word() for _ in range(bs // 2)]
        step(net, opt, b)
    return net
if __name__ == "__main__":
    B = sys.argv[1]; wsess = sys.argv[2].split(","); real = [it for s in wsess for it in load_words(f"{B}/{s}-words")]; lex = Lexicon()
    from wordfreq import top_n_list
    vocab = [w for w in top_n_list("en", 3000) if w.isascii() and w.isalpha() and 2 <= len(w) <= 7]; synth = Synth([f"{B}/s0{i}-surface" for i in range(1, 6)], vocab)
    print("real words", len(real), "| letters for made-up words", sum(len(v) for v in synth.pool.values()), "| device", dev, flush=True)
    per = [load_words(f"{B}/{s}-words") for s in wsess]
    if os.environ.get("BY_SESSION") and len(per) > 1:      # the honest test: read one whole session using the others
        r = []; exs = []; t = time.time()
        for h in range(len(per)):
            tr = [it for i, p in enumerate(per) if i != h for it in p]; net = train(tr, synth, 900, 500); c, a1, a3, ex = evaluate(net, per[h], lex); r.append((c, a1, a3)); exs += ex
            print(f"  held out {wsess[h]} (trained on {len(tr)} real words): letter errors {100 * c:.0f}% | word right {100 * a1:.0f}% | top 3 {100 * a3:.0f}% ({time.time() - t:.0f}s)", flush=True)
        m = np.mean(r, 0); print(f"average: letter errors {100 * m[0]:.0f}% | word right {100 * m[1]:.0f}% | word in top 3 {100 * m[2]:.0f}%", flush=True)
        print("   wrote -> letters read -> word picked:", "; ".join(f"{w}->{g or '-'}->{b}" for w, g, b in exs[:14]), flush=True); sys.exit(0)
    order = rng.permutation(len(real)); K = 3; folds = [order[i::K] for i in range(K)]
    variants = (("real words only", False, 0, 500), ("made-up words only", True, 900, 0), ("made-up warm-up, then real + made-up", True, 900, 500))
    for label, use, warm, steps in (variants[2:] if os.environ.get("ONLY_COMBINED") else variants):
        r = []; t = time.time(); exs = []
        for f in folds:
            te = [real[i] for i in f]; tr = [real[i] for i in order if i not in set(f)]
            net = train(tr, synth if use else None, warm, steps) if steps else train(tr, synth, warm, 0); c, a1, a3, ex = evaluate(net, te, lex); r.append((c, a1, a3)); exs += ex
        m = np.mean(r, 0); print(f"{label}: letter errors {100 * m[0]:.0f}% | word right {100 * m[1]:.0f}% | word in top 3 {100 * m[2]:.0f}% ({time.time() - t:.0f}s)", flush=True)
        print("   wrote -> letters read -> word picked:", "; ".join(f"{w}->{g or '-'}->{b}" for w, g, b in exs[:8]), flush=True)
