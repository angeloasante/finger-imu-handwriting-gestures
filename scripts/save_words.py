"""Train the word model on every real word (plus made-up words) and save it. Usage: words_save.py <base> w01,w02 out.pt"""
import sys, time, torch
from train_words import load_words, Synth, train
from wordfreq import top_n_list
B, sess, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3]
real = [it for s in sess for it in load_words(f"{B}/{s}-words")]
vocab = [w for w in top_n_list("en", 3000) if w.isascii() and w.isalpha() and 2 <= len(w) <= 7]; synth = Synth([f"{B}/s0{i}-surface" for i in range(1, 6)], vocab)
net = train(real, synth, 900, 500); from ckpt import save_ck
save_ck(out, net.cpu().state_dict(), words=len(real), sessions=sess, trained=time.strftime("%Y-%m-%d")); print("saved", out, len(real), flush=True)
