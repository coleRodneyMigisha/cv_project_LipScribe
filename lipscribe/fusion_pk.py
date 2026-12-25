"""Combining recognisers: word vote, re-ranking, paired bootstrap and the choice made on validation."""
from __future__ import annotations

import itertools
import random
from collections import Counter

from lipscribe.training_pk import score_words, word_errors

NO_GAIN = 0.1          # WER points: a more complex choice must beat a simpler one by more than this


def _add(net: list[list[str]], hyp: list[str], n: int) -> list[list[str]]:
    """Align one more sentence to the n already in the word network."""
    m, k = len(net), len(hyp)
    d = [[0] * (k + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        d[i][0] = d[i - 1][0] + ("" not in net[i - 1])
    for j in range(1, k + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, k + 1):
            d[i][j] = min(d[i - 1][j - 1] + (hyp[j - 1] not in net[i - 1]),
                          d[i - 1][j] + ("" not in net[i - 1]), d[i][j - 1] + 1)
    i, j, out = m, k, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (hyp[j - 1] not in net[i - 1]):
            out.append(net[i - 1] + [hyp[j - 1]])
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + ("" not in net[i - 1]):
            out.append(net[i - 1] + [""])
            i -= 1
        else:
            out.append([""] * n + [hyp[j - 1]])
            j -= 1
    return out[::-1]


def vote(hyps: list[list[str]]) -> list[str]:
    """Majority vote word by word (ROVER). Ties go to the earliest system in the list."""
    net = [[w] for w in hyps[0]]
    for n, h in enumerate(hyps[1:], 1):
        net = _add(net, h, n)
    out = []
    for slot in net:
        c = Counter(slot)
        top = max(c.values())
        w = next(x for x in slot if c[x] == top)
        if w:
            out.append(w)
    return out


def rerank(cands: list[dict], kind: str, alpha: float, beta: float) -> str:
    """cands: {"text", "audio", <kind>: lip score}. Best audio + alpha * lips + beta * words."""
    if not cands:
        return ""
    return max(cands, key=lambda c: c["audio"] + alpha * c.get(kind, 0.0) + beta * len(c["text"].split()))["text"]


def errors(refs: dict[str, str], hyps: dict[str, str]) -> dict[str, tuple[int, int]]:
    out = {}
    for i, ref in refs.items():
        r = score_words(ref)
        out[i] = (word_errors(r, score_words(hyps.get(i, ""))), len(r))
    return out


def wer(e: dict[str, tuple[int, int]]) -> float:
    return 100.0 * sum(a for a, _ in e.values()) / max(1, sum(n for _, n in e.values()))


def bootstrap(new: dict, old: dict, group: dict[str, str], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """WER(new) - WER(old) in points and its 95 % interval, resampling whole groups (speakers)."""
    by: dict[str, list[int]] = {}
    for i in old:
        g = by.setdefault(group.get(i, i), [0, 0])
        g[0] += new[i][0] - old[i][0]
        g[1] += old[i][1]
    gs = list(by.values())
    if not gs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    draws = []
    for _ in range(n):
        s = rng.choices(gs, k=len(gs))
        draws.append(100.0 * sum(x[0] for x in s) / max(1, sum(x[1] for x in s)))
    draws.sort()
    point = 100.0 * sum(x[0] for x in gs) / max(1, sum(x[1] for x in gs))
    return point, draws[int(0.025 * n)], draws[int(0.975 * n) - 1]


def subsets(systems: list[str]) -> list[list[str]]:
    """Odd-sized groups of three or more, best system first (it wins the ties)."""
    return [list(c) for k in (3, 5) for c in itertools.combinations(systems, k)]


def choose(scores: list[tuple[float, int, str]]) -> str:
    """(validation WER, complexity, name) -> the simplest one within NO_GAIN of the best."""
    best = min(s[0] for s in scores)
    return min((s for s in scores if s[0] <= best + NO_GAIN), key=lambda s: (s[1], s[0], s[2]))[2]
