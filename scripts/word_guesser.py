"""Word guesser: turns per-letter probabilities into the most likely English words."""
import numpy as np
from wordfreq import top_n_list, word_frequency
class Words:
    def __init__(s, n=50000, weight=0.5):
        s.weight = weight; s.by_len = {}
        for w in top_n_list("en", n):
            if w.isascii() and w.isalpha() and (len(w) > 1 or w in ("a", "i")):
                s.by_len.setdefault(len(w), []).append(w)
        s.idx = {L: np.array([[ord(c) - 97 for c in w] for w in ws]) for L, ws in s.by_len.items()}
        s.lf = {L: np.log(np.array([word_frequency(w, "en") for w in ws]) + 1e-9) for L, ws in s.by_len.items()}
    def guess(s, probs, k=3):
        """probs: L x 26 array. Returns [(word, score)] best first."""
        L = len(probs)
        if L not in s.idx: return []
        lp = np.log(np.asarray(probs) + 1e-6); sc = lp[np.arange(L)[None, :], s.idx[L]].sum(1) + s.weight * s.lf[L]
        o = np.argsort(-sc)[:k]; return [(s.by_len[L][i], float(sc[i])) for i in o]
