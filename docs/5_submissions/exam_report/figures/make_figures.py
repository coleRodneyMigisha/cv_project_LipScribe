"""Figures of the exam report and slides. From the repository root:
  python docs/5_submissions/exam_report/figures/make_figures.py       (PNG, Trebuchet MS, for the slides)
  python docs/5_submissions/exam_report/figures/make_figures.py pdf   (PDF, Trebuchet MS, for the report)
  python docs/5_submissions/exam_report/figures/make_figures.py lm    (PDF, Latin Modern)
Numbers come from analysis/ and reports/; the file is named beside each figure."""
import csv, json, subprocess, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

R = Path(__file__).resolve().parents[4]; F = Path(__file__).parent
B, P, Y, G, INK = "#1F5FBF", "#D6004F", "#B88400", "#9AA1AB", "#1E2530"
plt.rcParams.update({"font.family": "Trebuchet MS", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8A909A", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.grid": True, "grid.color": "#E6E8EC", "axes.axisbelow": True, "legend.frameon": False})
LM = "lm" in sys.argv[1:]; K = 1.15 if LM else 1  # Latin Modern runs smaller
if LM:
    from matplotlib import font_manager
    for n in ("regular", "bold", "italic"):
        font_manager.fontManager.addfont(subprocess.check_output(["kpsewhich", "lmroman10-%s.otf" % n], text=True, stderr=subprocess.DEVNULL).strip())
    plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 12})
S = json.load(open(R / "analysis/05_integrity_failures/summary.json"))


def save(f, n):
    if LM or "pdf" in sys.argv[1:]:
        f.savefig(F / (n + ".pdf"), bbox_inches="tight")
    else:
        f.savefig(F / (n + ".png"), dpi=220, bbox_inches="tight")
    plt.close(f)


def title(a, t):
    a.set_title(t, loc="left", fontsize=10.5 * K)


# 1. WER against SNR: analysis/01_grid/tables/test_wer_greedy.md, reports/flix_v5/final_decoder.md
f, ax = plt.subplots(1, 3, figsize=(9.4, 3.2))
D = [("GRID, greedy", ["clean", "10", "5", "0", "-5"], [1.96, 3.02, 3.79, 5.44, 9.45], [1.02, 1.53, 1.87, 2.79, 5.34]),
     ("TED, beam + LM", ["clean", "0", "-5", "-10"], [15.7, 21.5, 29.6, 42.3], [16.9, 20.5, 24.7, 28.5]),
     ("Films, beam + LM", ["clean", "0", "-5", "-10"], [27.7, 39.8, 53.1, 64.5], [27.3, 34.8, 41.8, 49.2])]
for a, (t, x, u, v) in zip(ax, D):
    a.plot(x, u, "--o", color=B, lw=2, ms=6, label="audio only"); a.plot(x, v, "-o", color=P, lw=2, ms=6, label="audio + lips")
    title(a, t); a.set_ylim(0, max(u) * 1.15); a.set_xlabel("SNR (dB)"); a.set_xlim(-.25, len(x) - .6)
    a.annotate("%g" % u[-1], (len(x) - 1, u[-1]), xytext=(0, 7), textcoords="offset points", ha="center")
    a.annotate("%g" % v[-1], (len(x) - 1, v[-1]), xytext=(0, -17), textcoords="offset points", ha="center")
ax[0].set_ylabel("Test WER (%)"); ax[0].legend(loc="upper left"); f.tight_layout(); save(f, "wer_vs_snr")

# 2. The road beyond GRID: reports/flix_v2/flix_sweep_report.md, reports/flix_v4/decision_log.md
road = [("v0: P4, GRID only", 109.2, G), ("v0: fine-tuned, GRID mixed in", 102.0, G), ("v1: retrained, 193 clips", 103.1, G),
        ("v2: retrained, 1,156 clips", 103.2, G), ("v4: lips, old crops", 73.9, Y), ("v4: lips, Auto-AVSR crops", 60.6, Y),
        ("v4: WavLM, first run", 36.9, B), ("v4: WavLM, regularised", 32.1, B), ("v4: fusion 1, cross-attention", 34.9, P),
        ("v4: fusion 2, lip-anchored", 34.5, P), ("v4: fusion 3, gated", 30.9, P), ("v4: audio-only twin", 30.1, B),
        ("v4: warm start (ws_v4)", 29.7, P)][::-1]
f, ax = plt.subplots(1, 2, figsize=(9.4, 4.0), gridspec_kw={"width_ratios": [1.15, 1]}); a = ax[0]
a.barh([r[0] for r in road], [r[1] for r in road], color=[r[2] for r in road], height=.68); a.grid(axis="y", visible=False)
for i, r in enumerate(road):
    a.text(r[1] + 1, i, "%.1f" % r[1], va="center", fontsize=9.5 * K)
a.set_xlim(0, 124); a.tick_params(axis="y", labelsize=9.5 * K, length=0); a.set_xlabel("WER (%), clean")
title(a, "(a) Film test: 43 clips, 3 unseen films")
a.legend([Patch(color=c) for c in (G, Y, B, P)], ["GRID architecture", "lips only", "audio only", "audio + lips"], loc="lower right", fontsize=9 * K)
a = ax[1]; x = ["clean", "0", "-5", "-10"]
for lab, y, c, ls, off in [("audio-only twin", [17.4, 23.4, 31.5, 43.8], B, "--", 0), ("fusion 2", [26.9, 29.9, 33.2, 36.2], Y, "-", .8),
                           ("fusion 3", [18.5, 22.8, 27.4, 32.9], G, "-", .2), ("ws_v4", [17.2, 21.9, 26.4, 31.4], P, "-", -1.0)]:
    a.plot(range(4), y, ls, marker="o", color=c, lw=2); a.text(3.12, y[-1] + off, lab, va="center", fontsize=9.5 * K)
a.set_xlim(-.2, 4.3); a.set_xticks(range(4), x); a.set_ylim(0, 48); a.set_xlabel("SNR (dB)"); a.set_ylabel("WER (%), greedy")
title(a, "(b) Fusion designs, TED test: 1,122 clips"); f.tight_layout(); save(f, "road_beyond_grid")

# 3. Lips gain and wrong audio: reports/flix_v5/final_decoder.md
f, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [1, 1.2]}); a = ax[0]
g = [("TED clean", 1.3, .6, 1.8), ("TED 0 dB", -1.0, -2.4, .3), ("TED -5 dB", -4.9, -7.0, -2.9), ("TED -10 dB", -13.8, -17.0, -10.5),
     ("Film clean", -.4, -5.5, 5.3), ("Film 0 dB", -5.1, -10.7, .9), ("Film -5 dB", -11.3, -17.9, -5.2), ("Film -10 dB", -15.2, -24.8, -5.6)][::-1]
for i, (l, m, lo, hi) in enumerate(g):
    c = P if hi < 0 else (B if lo > 0 else "#6B7280")
    a.plot([lo, hi], [i, i], color=c, lw=2.2); a.plot(m, i, "o", color=c, ms=8); a.text(8.0, i, "%+.1f" % m, va="center", fontsize=9.5 * K)
a.axvline(0, color=INK, lw=1); a.set_yticks(range(8), [q[0] for q in g]); a.set_xlim(-26, 13); a.grid(axis="y", visible=False)
a.set_xlabel("WER change from adding lips (points)"); title(a, "(a) Lips gain, 95 % interval")
a = ax[1]; w = .26
for k, (l, y, col) in enumerate([("twin_v5 (audio only)", [15.7, 100, 78.9, 116.6], B), ("ws_v5 (deployed)", [16.9, 44.7, 57.7, 103.3], P), ("ws_v6 (not deployed)", [32.8, 42.2, 39.0, 42.3], Y)]):
    b = a.bar(np.arange(4) + (k - 1) * w, y, w * .92, color=col, label=l)
    for r, q in zip(b, y):
        a.text(r.get_x() + r.get_width() / 2, q + 1.5, "%.0f" % q, ha="center", fontsize=8.5 * K)
a.axhline(42.3, color=INK, lw=1, ls=":"); a.text(-.42, 45, "lips only: 42.3", fontsize=8.5 * K)
a.set_xticks(range(4), ["clean", "silent", "talk-over", "replace"]); a.set_ylim(0, 170); a.set_yticks([0, 25, 50, 75, 100, 125]); a.set_ylabel("TED WER (%)")
a.grid(axis="x", visible=False); a.legend(fontsize=9 * K, loc="upper left", ncol=2); title(a, "(b) Sound that does not match the face")
f.tight_layout(); save(f, "gain_and_wrong_audio")

# 4. GRID errors per slot (summary.json) and the gate (reports/gate_analysis/per_utterance_gate.csv)
f, ax = plt.subplots(1, 2, figsize=(9.4, 3.1)); a = ax[0]; sl = list(S["grid_failures"]["P4|-5"]["slot_err_pct"])
for k, (l, key, col) in enumerate([("B1, audio only", "B1|-5", B), ("P4, audio + lips", "P4|-5", P)]):
    y = [S["grid_failures"][key]["slot_err_pct"][s] for s in sl]; b = a.bar(np.arange(6) + (k - .5) * .38, y, .35, color=col, label=l)
    for r, q in zip(b, y):
        a.text(r.get_x() + r.get_width() / 2, q + .4, "%.1f" % q, ha="center", fontsize=8.5 * K)
a.set_xticks(range(6), sl, fontsize=9.5); a.set_ylabel("Word error (%)"); a.grid(axis="x", visible=False); a.legend(); title(a, "(a) GRID errors by slot, -5 dB")
a = ax[1]; d = {}
for r in csv.DictReader(open(R / "reports/gate_analysis/per_utterance_gate.csv")):
    d.setdefault(r["snr"], []).append(float(r["mean_gate"]))
o = ["clean", "10", "5", "0", "-5"]
a.boxplot([d[k] for k in o], tick_labels=o, showmeans=True, showfliers=False, patch_artist=True, widths=.5,
          boxprops={"facecolor": "#D7E3F5", "edgecolor": B}, medianprops={"color": INK},
          meanprops={"markerfacecolor": P, "markeredgecolor": P, "marker": "^"}, whiskerprops={"color": B}, capprops={"color": B})
a.set_ylabel("Mean gate (1 = audio)"); a.set_xlabel("SNR (dB)"); title(a, "(b) P4 gate, one value per test clip (triangle: mean)")
f.tight_layout(); save(f, "slots_and_gate")

# 5. Learning curve (runs/p_init_b1_b2_v2_20261105-170138/history.csv) and ablations (analysis/01_grid/bootstrap.txt)
f, ax = plt.subplots(1, 2, figsize=(9.4, 3.0)); a = ax[0]
h = list(csv.DictReader(open(R / "runs/p_init_b1_b2_v2_20261105-170138/history.csv"))); e = [int(r["epoch"]) + 1 for r in h]
a.plot(e, [100 * float(r["wer_-5"]) for r in h], "--o", color=B, lw=2, label="validation, -5 dB")
a.plot(e, [100 * float(r["val_wer"]) for r in h], "-o", color=P, lw=2, label="validation, mean of five SNRs")
a.plot(e, [100 * float(r["wer_clean"]) for r in h], "-.o", color=Y, lw=2, label="validation, clean")
a.set_ylim(0, 33); a.set_xlabel("Epoch"); a.set_ylabel("WER (%)"); a.legend(fontsize=9 * K, loc="upper right", ncol=1); title(a, "(a) P4 learning curve")
a = ax[1]; L = {}
for line in open(R / "analysis/01_grid/bootstrap.txt", encoding="utf-8"):
    t = line.split()
    if t and t[0] in ("X1-P4", "X2-P4", "X3-P4"):
        lo, hi = line.split("CI=[")[1].split("]")[0].split(","); L.setdefault(t[0], []).append((float(line.split("diff=")[1].split()[0]), float(lo), float(hi)))
for k, (n, l, c) in enumerate([("X1-P4", "X1: no modality dropout", B), ("X2-P4", "X2: concatenation", Y), ("X3-P4", "X3: 2-D front end", P)]):
    y, lo, hi = map(np.array, zip(*L[n])); a.errorbar(np.arange(5) + (k - 1) * .06, y, [y - lo, hi - y], color=c, marker="o", lw=2, capsize=3, label=l)
a.set_xticks(range(5), o); a.set_ylim(0, 3.4); a.set_xlabel("SNR (dB)"); a.set_ylabel("WER increase (points)"); a.legend(fontsize=9 * K, loc="upper left"); title(a, "(b) Removing one component")
f.tight_layout(); save(f, "curve_and_ablations")
