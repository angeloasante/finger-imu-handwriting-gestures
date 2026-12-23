"""Draw the figures in the README from data/ and results/summary.json.   python scripts/make_charts.py <dataset_dir>"""
import json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
D = Path(sys.argv[1]); R = json.load(open(D / "results" / "summary.json")); C = D / "charts"; C.mkdir(exist_ok=True)
INK, MUTE, GRID = "#191919", "#666666", "#e6e6e6"; S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "figure.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white"})
def base(ax, ymax=100):
    ax.set_ylim(0, ymax); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_ylabel("% right")
def pair(ax, groups, a, b, la, lb):
    x = np.arange(len(groups)); w = 0.34
    for off, v, c, lab in ((-w / 2 - 0.01, a, S1, la), (w / 2 + 0.01, b, S2, lb)):
        bars = ax.bar(x + off, v, w, color=c, label=lab)
        for r, val in zip(bars, v): ax.text(r.get_x() + r.get_width() / 2, val + 1.5, f"{val}%", ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.legend(frameon=False, loc="upper left", ncol=2)
# 1. letters: more training sessions
L = R["letters"]; fig, ax = plt.subplots(figsize=(7.2, 3.9)); base(ax)
pair(ax, ["1 session\n(about 5 per letter)", "2 sessions\n(about 10 per letter)", "3 sessions\n(about 15 per letter)"], [L["trained_on_1_session"]["top1"], L["trained_on_2_sessions"]["top1"], L["trained_on_3_sessions"]["top1"]], [L["trained_on_1_session"]["top3"], L["trained_on_2_sessions"]["top3"], L["trained_on_3_sessions"]["top3"]], "right letter", "right letter in the top 3")
ax.set_title("Single letters, read from a session the model never saw", loc="left", fontsize=12.5, pad=12); ax.set_xlabel("sessions trained on"); ax.axhline(4, color=MUTE, lw=1, ls=(0, (4, 3))); ax.text(2.5, 6.5, "chance 4%", ha="left", fontsize=9.5, color=MUTE); ax.set_xlim(-0.55, 3.05); fig.savefig(C / "letters_by_sessions.png"); plt.close(fig)
# 2. per-letter accuracy
pl = L["per_letter_top1_3_sessions"]; ks = sorted(pl, key=lambda k: -pl[k]); fig, ax = plt.subplots(figsize=(9, 3.6)); base(ax); bars = ax.bar(ks, [pl[k] for k in ks], 0.7, color=S1)
for r, k in zip(bars, ks):
    if k in (ks[0], ks[-1]): ax.text(r.get_x() + r.get_width() / 2, pl[k] + 1.5, f"{pl[k]}%", ha="center", fontsize=9.5)
ax.set_title("Which letters are read best (trained on 3 sessions, tested on the 4th)", loc="left", fontsize=12.5, pad=12); fig.savefig(C / "letters_per_letter.png"); plt.close(fig)
# 3. words: what the training data has to be
W = R["words"]; a = W["w01_3_fold_40_train_words"]; fig, ax = plt.subplots(figsize=(8.4, 3.9)); base(ax, 60)
g = ["real words only\n(40)", "made-up words\nonly", "made-up warm-up,\nthen both (40 real)", "both, two sittings\nmixed (80 real)"]
pair(ax, g, [a["real_only"]["word_top1"], a["made_up_only"]["word_top1"], a["made_up_warm_up_then_both"]["word_top1"], W["both_sessions_mixed_3_fold_80_train_words"]["word_top1"]], [a["real_only"]["word_top3"], a["made_up_only"]["word_top3"], a["made_up_warm_up_then_both"]["word_top3"], W["both_sessions_mixed_3_fold_80_train_words"]["word_top3"]], "right word", "right word in the top 3")
ax.set_title("Whole words at natural speed, read from held-out words", loc="left", fontsize=12.5, pad=12); fig.savefig(C / "words_training.png"); plt.close(fig)
# 4. gestures: confusion matrix (one hue, light to dark)
G = R["gestures"]["both_sessions_mixed_5_fold"]["confusion_rows_did_cols_read"]; M = np.array(G["counts"]); names = G["order"]; cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
fig, ax = plt.subplots(figsize=(4.9, 4.3)); ax.imshow(M, cmap=cmap, vmin=0, vmax=M.max())
for i in range(4):
    for j in range(4): ax.text(j, i, M[i, j], ha="center", va="center", color="white" if M[i, j] > 25 else INK, fontsize=12)
ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_yticks(range(4)); ax.set_yticklabels(names); ax.set_xlabel("what the model read"); ax.set_ylabel("what was done"); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(.5, 3), minor=True); ax.set_yticks(np.arange(.5, 3), minor=True); ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
ax.set_title("Fist gestures, both sessions mixed: 89% right", loc="left", fontsize=12.5, pad=12); fig.savefig(C / "gestures_confusion.png"); plt.close(fig)
# 5. what the thumb sensor sees for each gesture (real samples from the dataset)
T = pq.read_table(D / "data" / "gestures.parquet").to_pylist(); fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
for ax, name in zip(axes, names):
    row = [r for r in T if r["label"] == name and r["session"] == "g02"][3]; S = np.array(row["signal"]); t = np.arange(len(S)) / 200
    for c, col, lab in ((0, S1, "x"), (1, S2, "y"), (2, S3, "z")): ax.plot(t, S[:, c], color=col, lw=1.6, label=f"turning, {lab} axis")
    ax.set_title(name, loc="left", fontsize=12); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.tick_params(length=0); ax.set_xlabel("seconds")
axes[0].set_ylabel("thumb turning, deg/s"); fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.12)); fig.suptitle("One recording of each gesture, as the thumb's motion sensor sees it", x=0.01, ha="left", fontsize=12.5, y=1.04); fig.savefig(C / "gesture_signals.png"); plt.close(fig)
# 6. one word, all 21 channels in three bands
T = pq.read_table(D / "data" / "words.parquet").to_pylist(); row = next(r for r in T if r["label"] == "quickly"); S = np.array(row["signal"]); t = np.arange(len(S)) / 200
fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
for c, col, lab in ((0, S1, "x"), (1, S2, "y"), (2, S3, "z")): axes[0].plot(t, S[:, c], color=col, lw=1.4, label=f"thumb turning, {lab}")
for c, col, lab in ((9, S1, "x"), (10, S2, "y"), (11, S3, "z")): axes[1].plot(t, S[:, c], color=col, lw=1.4, label=f"index finger acceleration, {lab}")
axes[0].set_ylabel("deg/s"); axes[1].set_ylabel("g"); axes[1].set_xlabel("seconds")
for ax in axes: ax.yaxis.grid(True, color=GRID, lw=0.8); ax.tick_params(length=0); ax.legend(frameon=False, fontsize=9, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.subplots_adjust(hspace=0.42); fig.suptitle('The word "quickly" written at natural speed: two of the seven sensors', x=0.01, ha="left", fontsize=12.5, y=1.02); fig.savefig(C / "word_signal.png"); plt.close(fig)
print("charts:", sorted(p.name for p in C.glob("*.png")))
