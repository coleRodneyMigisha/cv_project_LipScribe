"""Leakage audit and failure analysis for the exam report (stdlib + numpy only).

  python analysis/scripts/integrity_and_failures.py   -> analysis/05_integrity_failures/summary.json

Everything is read from files already in the repository; no model is run and nothing is tuned.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/05_integrity_failures"
SLOTS = ["command", "colour", "preposition", "letter", "digit", "adverb"]
out: dict = {}


def align_words(ref, hyp):
    """Levenshtein alignment as a list of (reference word or None, hypothesis word or None)."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j-1] + (ref[i-1] != hyp[j-1]), d[i-1][j] + 1, d[i][j-1] + 1)
    i, j, ops = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (ref[i-1] != hyp[j-1]):
            ops.append((ref[i-1], hyp[j-1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i-1][j] + 1:
            ops.append((ref[i-1], None)); i -= 1
        else:
            ops.append((None, hyp[j-1])); j -= 1
    return ops[::-1]


def edits(r):
    return sum(a != b for a, b in align_words(r["ref"].split(), r["hyp"].split()))


# ---------------------------------------------------------------- 1. GRID partitions and leakage
splits = {r["speaker"]: r for r in csv.DictReader(open(ROOT / "data/splits.csv"))}
by = defaultdict(list)
for s, r in splits.items():
    by[r["partition"]].append(s)
out["grid_partitions"] = {
    p: {"speakers": sorted(v, key=lambda x: int(x[1:])),
        "utterances": sum(int(splits[s]["usable_utterances"] or 0) for s in v),
        "M": sum(splits[s]["gender"] == "M" for s in v), "F": sum(splits[s]["gender"] == "F" for s in v)}
    for p, v in by.items()}
out["speaker_overlap"] = {a + "&" + b: len(set(by[a]) & set(by[b]))
                          for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
out["splits_sha256"] = hashlib.sha256((ROOT / "data/splits.csv").read_bytes().replace(b"\r\n", b"\n")).hexdigest()

tr, slot = defaultdict(list), defaultdict(lambda: [Counter() for _ in range(6)])
for r in csv.DictReader(open(ROOT / "reports/integrity_report.csv", encoding="utf-8")):
    p = splits.get(r["speaker"], {}).get("partition")
    if r["overall_pass"] != "True" or p not in ("train", "val", "test"):
        continue
    tr[p].append(r["transcript"])
    for i, x in enumerate(r["transcript"].split()[:6]):
        slot[p][i][x] += 1
tt = set(tr["train"])
out["sentence_overlap"] = {p: {"clips": len(v), "unique_sentences": len(set(v)),
                               "clips_whose_sentence_is_in_train": sum(t in tt for t in v)} for p, v in tr.items()}
for p in ("train", "test"):
    out["slot_balance_" + p] = {SLOTS[i]: {"classes": len(slot[p][i]),
                                           "max_over_min": round(max(slot[p][i].values()) / min(slot[p][i].values()), 2)}
                                for i in range(6)}
fx = list(csv.DictReader(open(ROOT / "reports/face_mesh_report.csv")))
exc = [r for r in fx if r["excluded"] == "True"]
out["face_mesh"] = {"clips": len(fx), "excluded": len(exc),
                    "by_partition": dict(Counter(splits.get(r["speaker"], {}).get("partition") for r in exc)),
                    "by_speaker": Counter(r["speaker"] for r in exc).most_common(8)}


# ---------------------------------------------------------------- 2. GRID failures
def load(run):
    return {(r["utt_id"], r["snr"]): r for r in csv.DictReader(open(ROOT / "reports" / run / "hypotheses.csv", encoding="utf-8"))}


P4, B1 = load("p_init_b1_b2_v2_20261105-170138"), load("b1_audio_only_20261103-193743")
GR = load("p_init_b1_b2_v2_20261105-170138_grammar")
fail = {}
for name, M in [("B1", B1), ("P4", P4)]:
    for snr in ("clean", "-5"):
        err, tot, conf, perf, n = [0] * 6, [0] * 6, Counter(), 0, 0
        for (u, s), r in M.items():
            if s != snr:
                continue
            n += 1
            perf += r["ref"] == r["hyp"]
            k = 0
            for a, b in align_words(r["ref"].split(), r["hyp"].split()):
                if a is None:
                    continue
                tot[k] += 1
                if a != b:
                    err[k] += 1
                    if k == 3:
                        conf[(a, b)] += 1
                k += 1
        fail[name + "|" + snr] = {"n": n, "perfect_pct": round(100 * perf / n, 2),
                                  "slot_err_pct": {SLOTS[i]: round(100 * err[i] / tot[i], 2) for i in range(6)},
                                  "letter_share_of_errors_pct": round(100 * err[3] / sum(err), 1),
                                  "top_letter": ["%s>%s: %d" % (a, b, c) for (a, b), c in conf.most_common(8)]}
out["grid_failures"] = fail
wl = {}
for snr in ("clean", "-5"):
    w = l = t = 0
    for k, r in P4.items():
        if k[1] != snr or k not in B1:
            continue
        a, b = edits(r), edits(B1[k])
        w += a < b; l += a > b; t += a == b
    wl[snr] = {"P4_better": w, "P4_worse": l, "tie": t}
out["p4_vs_b1_clipwise"] = wl
fixed = broke = 0
for k, r in P4.items():
    a, b = r["hyp"] == r["ref"], GR[k]["hyp"] == r["ref"]
    fixed += (not a and b); broke += (a and not b)
out["grammar_sentences_fixed_broken"] = [fixed, broke]
ga = {(r["utt_id"], r["snr"]): float(r["mean_gate"]) for r in csv.DictReader(open(ROOT / "reports/gate_analysis/per_utterance_gate.csv"))}
bad = [ga[k] for k in P4 if k[1] == "-5" and k in ga and P4[k]["ref"] != P4[k]["hyp"]]
ok = [ga[k] for k in P4 if k[1] == "-5" and k in ga and P4[k]["ref"] == P4[k]["hyp"]]
out["gate_at_-5dB"] = {"wrong_mean": round(float(np.mean(bad)), 3), "right_mean": round(float(np.mean(ok)), 3), "n_wrong": len(bad)}

# ---------------------------------------------------------------- 3. Real-speech failures
rows = list(csv.DictReader(gzip.open(ROOT / "analysis/data/flix_v6_hyps.csv.gz", "rt", encoding="utf-8")))
H = {(r["model"], r["test_set"], r["condition"], r["utt_id"]): r for r in rows}


def talk(u):
    return re.sub(r"_t\d.*$", "", u)


real = {}
for mdl in ("twin_v5", "ws_v5"):
    for ts in ("ted", "film"):
        for c in ("clean", "-10", "replace"):
            S = D = I = N = perf = n = 0
            sub, dl = Counter(), Counter()
            for (m, t, cc, u), r in H.items():
                if (m, t, cc) != (mdl, ts, c):
                    continue
                n += 1
                perf += r["ref"] == r["hyp"]
                for a, b in align_words(r["ref"].split(), r["hyp"].split()):
                    N += a is not None
                    if a is None:
                        I += 1
                    elif b is None:
                        D += 1; dl[a] += 1
                    elif a != b:
                        S += 1; sub[(a, b)] += 1
            real["|".join((mdl, ts, c))] = {
                "n": n, "words": N, "WER": round(100 * (S + D + I) / N, 2), "S": round(100 * S / N, 2),
                "D": round(100 * D / N, 2), "I": round(100 * I / N, 2), "perfect_pct": round(100 * perf / n, 1),
                "top_sub": ["%s>%s: %d" % (a, b, k) for (a, b), k in sub.most_common(8)],
                "top_del": ["%s: %d" % x for x in dl.most_common(5)]}
out["real_failures"] = real
res = defaultdict(lambda: [0, 0, 0, 0])
for (m, t, c, u), r in H.items():
    if t != "ted" or c not in ("clean", "-10") or m not in ("twin_v5", "ws_v5"):
        continue
    q, e, N = res[(c, talk(u))], edits(r), len(r["ref"].split())
    if m == "twin_v5":
        q[0] += e; q[1] += N
    else:
        q[2] += e; q[3] += N
for c in ("clean", "-10"):
    v = [x[2] / x[3] - x[0] / x[1] for k, x in res.items() if k[0] == c]
    out["ted_talkwise_" + c] = {"talks": len(v), "lips_help": sum(z < 0 for z in v), "lips_hurt": sum(z > 0 for z in v), "tie": sum(z == 0 for z in v)}
ln = defaultdict(lambda: [0, 0])
for (m, t, c, u), r in H.items():
    if (m, t, c) == ("ws_v5", "ted", "clean"):
        n = len(r["ref"].split())
        b = "1-5" if n <= 5 else "6-10" if n <= 10 else "11+"
        ln[b][0] += edits(r); ln[b][1] += n
out["ws_v5_ted_clean_by_length"] = {b: {"WER": round(100 * e / n, 1), "words": n} for b, (e, n) in sorted(ln.items())}
tp = json.load(open(ROOT / "reports/flix_v2/data_stats.json"))["titles_by_partition"]
out["film_title_overlap_v2"] = {a + "&" + b: len(set(tp[a]) & set(tp[b])) for a, b in [("train", "val"), ("train", "test"), ("val", "test")]}
tedt = [u for (m, t, c, u) in H if (m, t, c) == ("ws_v5", "ted", "clean")]
out["ted_test"] = {"clips": len(tedt), "unique_ids": len(set(tedt)), "talks": len({talk(u) for u in tedt}),
                   "clips_sharing_a_reference": len(tedt) - len({H[("ws_v5", "ted", "clean", u)]["ref"] for u in tedt})}
ex = []
for (m, t, c, u), r in H.items():
    if (m, t, c) == ("ws_v5", "ted", "-10") and 5 <= len(r["ref"].split()) <= 9:
        tw = H[("twin_v5", t, c, u)]
        ex.append((edits(tw) - edits(r), u, r["ref"], tw["hyp"], r["hyp"]))
ex.sort()
out["examples_lips_rescue"], out["examples_lips_hurt"] = ex[-6:], ex[:6]
out["examples_replace"] = [(u, r["ref"], r["hyp"]) for (m, t, c, u), r in H.items()
                           if (m, t, c) == ("ws_v5", "ted", "replace") and 5 <= len(r["ref"].split()) <= 8][:5]
OUT.mkdir(exist_ok=True)
(OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=None))
