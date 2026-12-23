"""Train on the given sessions and save the model. Usage: make_model.py out.pt session_dir..."""
import sys, json, time, numpy as np, torch
from dataset import load_session
from train_letters import fit
out = sys.argv[1]; S = [load_session(d) for d in sys.argv[2:]]; X = np.concatenate([s[0] for s in S]); y = np.concatenate([s[1] for s in S])
a1, a3, _, net = fit(X, y, X[:64], y[:64]); from ckpt import save_ck
save_ck(out, net.cpu().state_dict(), sessions=[d.rstrip('/').split('/')[-1] for d in sys.argv[2:]], letters=int(len(y)), trained=time.strftime("%Y-%m-%d"))
print("saved", out, "letters", len(y))
