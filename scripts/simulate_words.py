"""Expected word accuracy: letters from a session the model never saw are strung into real words, then decoded."""
import sys, numpy as np, torch
from dataset import load_session
from train_letters import Net, prep
from word_guesser import Words
from ckpt import load_ck
ck = load_ck(sys.argv[1]); net = Net(); net.load_state_dict(ck["state"]); net.eval()
X, y = load_session(sys.argv[2])
with torch.no_grad(): P = torch.softmax(net(prep(torch.tensor(X))), 1).numpy()
print(f"letters in unseen session: right {100 * (P.argmax(1) == y).mean():.0f}%")
rng = np.random.default_rng(0); pool = {c: np.where(y == c)[0] for c in range(26)}
from wordfreq import top_n_list
vocab = [w for w in top_n_list("en", 3000) if w.isascii() and w.isalpha() and 2 <= len(w) <= 8]
for weight in (0.3, 0.6, 1.0):
    W = Words(weight=weight); r = {L: [0, 0, 0, 0] for L in range(2, 9)}
    for w in rng.choice(vocab, 1500):
        probs = np.stack([P[rng.choice(pool[ord(c) - 97])] for c in w]); g = [x[0] for x in W.guess(probs)]; raw = "".join(chr(97 + i) for i in probs.argmax(1)); t = r[len(w)]
        t[0] += 1; t[1] += raw == w; t[2] += bool(g) and g[0] == w; t[3] += w in g
    tot = np.sum([v for v in r.values()], 0)
    print(f"word weight {weight}: letters alone spell the word {100 * tot[1] / tot[0]:.0f}% | with word guesser: right {100 * tot[2] / tot[0]:.0f}%, in top 3 {100 * tot[3] / tot[0]:.0f}%  | by length " + " ".join(f"{L}:{100 * v[2] / max(v[0], 1):.0f}" for L, v in r.items()))
