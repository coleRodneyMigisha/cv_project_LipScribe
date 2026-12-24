"""Compare lip readers, combine recognisers, run the one test and write the report.

  python scripts/pk_lips.py compare    # lips only, validation: Auto-AVSR against USR 2.0 Large and Huge
  python scripts/pk_lips.py combine    # validation: single models, lip re-ranking and word votes
  python scripts/pk_lips.py test       # once: the locked choice and every single model on the test sets
  python scripts/pk_lips.py report     # runs_pk/REPORT.md from whatever has finished

Every choice uses AMI dev and film_val only. Each batch of transcripts is cached in
runs_pk/lips/hyps, so an interrupted run loses at most the batch it was on. No TED clip is used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from lipscribe.fusion_pk import bootstrap, choose, errors, rerank, subsets, vote, wer
from lipscribe.training_pk import crops_file, score_words, scored_rows
from scripts import pk_train as T

ROOT, DATA, RUNS, DEV = T.ROOT, T.DATA, T.RUNS, T.DEV
OUT = RUNS / "lips"
SETS = {"val": ["ami_dev", "film_val"], "test": ["ami_test", "film_test"]}
CONDS = {"val": {"clean": None, "0dB": 0.0, "-5dB": -5.0},
         "test": {"clean": None, "0dB": 0.0, "-5dB": -5.0, "-10dB": -10.0}}
SIZES = os.environ.get("PK_USR_SIZES", "huge,large").split(",")
BEAM = 20
NBEST, WIDTH = 20, 64
ALPHAS, BETAS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5), (0.0, 0.5, 1.0)
KINDS = {"avsr": "Auto-AVSR", "usr_ctc": "USR 2.0 (CTC)", "usr_mix": "USR 2.0 (decoder and CTC)"}
NAMES = {"base": "Parakeet as downloaded", "audio": "Parakeet, adapted", "av": "Parakeet with lip adapter (Auto-AVSR)",
         "av_usr": "Parakeet with lip adapter (USR 2.0)", "usr_av": "USR 2.0, sound and lips"}
COST = {"base": 0, "audio": 0, "av": 1, "av_usr": 1, "usr_av": 2}


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def stamp(stage: str) -> str:
    """Which weights a cached transcript came from: a retrained model must not reuse old ones."""
    if stage == "base":
        return "-"
    files = [RUNS / "audio/best.pt"] + ([RUNS / stage / "best.pt"] if stage != "audio" else [])
    return ",".join(str(f.stat().st_mtime_ns) if f.exists() else "-" for f in files)


def cached(name: str, tag: str, make):
    path = OUT / "hyps" / f"{name}.json"
    old = read(path)
    if old and old["tag"] == tag:
        return old["data"]
    t = time.time()
    data = make()
    write(path, {"tag": tag, "data": data})
    T.say(f"{name}: {len(data)} clips in {time.time() - t:.0f} s")
    return data


def rows_of(split: str) -> dict[str, list[dict]]:
    out = {name: scored_rows(DATA, name) for name in SETS[split]}
    out = {k: v for k, v in out.items() if v}
    assert out, f"no {split} clips in {DATA}"
    return out


def crops(row: dict):
    path = crops_file(DATA, row["id"])
    return np.load(path)["crops"] if row["lips"] and path.exists() else None


# ------------------------------------------------------------------ the systems

class AutoAVSR:
    """The present lip model, from its stored encoder output."""

    def __init__(self):
        from lipscribe.models.pretrained import LinearCTC
        from lipscribe.data import subword
        sd = torch.load(ROOT / "pretrained/vsr_trlrs2lrs3vox2avsp_base.pth", map_location="cpu", weights_only=True,
                        mmap=True)
        self.head = LinearCTC(768, 0.0, vocab_size=subword.VOCAB_SIZE).eval()
        self.head.proj.load_state_dict({"weight": sd["ctc.ctc_lo.weight"], "bias": sd["ctc.ctc_lo.bias"]})
        self.subword = subword

    @torch.no_grad()
    def log_probs(self, row: dict) -> torch.Tensor:
        feats = torch.from_numpy(np.load(row["lips"])["feats"].astype(np.float32))
        return self.head(feats[None])[:, 0].float()

    def read(self, row: dict) -> str:
        ids = self.log_probs(row).argmax(-1).tolist()
        return self.subword.decode([a for k, a in enumerate(ids) if a and (k == 0 or a != ids[k - 1])])

    def score(self, row: dict, texts: list[str]) -> list[float]:
        from lipscribe.app.parakeet import ParakeetEngine
        lp = self.log_probs(row)
        return [ParakeetEngine.lip_score(lp, t) for t in texts]


def load_usr(size: str):
    from lipscribe.models.usr2 import USR2
    return USR2(ROOT / "pretrained" / f"usr2_{size}.pth", size, DEV, beam=BEAM)


def free() -> None:
    import gc
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def usr_av(model, rows: list[dict], snr, split: str) -> dict[str, str]:
    ds = T.Clips(rows, None, train=False, lips=False, snr=snr, noise_split=split)
    out = {}
    for i, r in enumerate(rows):
        wave, c = ds.wave(i), crops(r)
        how = "a" if c is None else "av"
        out[r["id"]] = model.transcribe(model.features(c, wave), how)
        T.beat()
    return out


def candidates(stage: str, split: str, sets: dict) -> None:
    """The best audio model's 20 likeliest sentences for each clip and condition."""
    from pyctcdecode import build_ctcdecoder
    model = decoder = None
    for (name, rows), (cond, snr) in itertools.product(sets.items(), CONDS[split].items()):
        def make():
            nonlocal model, decoder
            if model is None:
                model = T.Model.trained(stage)
                decoder = build_ctcdecoder(model.labels)
            out: dict[str, list] = {}

            def use(uid, lp):
                seen: dict[str, float] = {}
                for beam in decoder.decode_beams(np.ascontiguousarray(lp, np.float32), beam_width=WIDTH):
                    seen.setdefault(" ".join(beam[0].replace("▁", " ").split()), float(beam[-2]))
                    if len(seen) >= NBEST:
                        break
                out[uid] = [{"text": t, "audio": s} for t, s in seen.items()]
                T.beat()
            model.transcribe(rows, snr, split, use)
            return out
        cached(f"{split}.nbest.{name}.{cond}", stamp(stage), make)


def lip_scores(split: str, sets: dict, stage: str, size: str | None) -> dict:
    """The candidates with every lip model's score of each one."""
    out = {}
    avsr = usr = None
    for (name, rows), cond in itertools.product(sets.items(), CONDS[split]):
        base = read(OUT / "hyps" / f"{split}.nbest.{name}.{cond}.json")["data"]

        def make():
            nonlocal avsr, usr
            avsr = avsr or AutoAVSR()
            if size and usr is None:
                usr = load_usr(size)
            res = {}
            for r in rows:
                cs = [dict(c) for c in base[r["id"]]]
                texts = [c["text"] for c in cs]
                if r["lips"] and cs:
                    for c, v in zip(cs, avsr.score(r, texts)):
                        c["avsr"] = v
                x = crops(r) if usr is not None and cs else None
                if x is not None:
                    for c, (ctc, att) in zip(cs, usr.score(usr.features(x), texts)):
                        c["usr_ctc"], c["usr_mix"] = ctc, 0.9 * att + 0.1 * ctc
                res[r["id"]] = cs
                T.beat()
            return res
        out[name, cond] = cached(f"{split}.scored.{name}.{cond}", f"{stamp(stage)}|{size}", make)
    return out


def gather(split: str, stages: list[str], size: str | None) -> tuple[dict, dict, dict]:
    """-> clip rows, transcripts[system][set, condition], scored candidates[set, condition]."""
    sets, hyps = rows_of(split), {}
    todo = list(itertools.product(sets.items(), CONDS[split].items()))
    for stage in stages:
        if stage == "usr_av":
            continue
        model = None
        for (name, rows), (cond, snr) in todo:
            def make():
                nonlocal model
                model = model or T.Model.trained(stage)
                return model.transcribe(rows, snr, split)
            hyps.setdefault(stage, {})[name, cond] = cached(f"{split}.{stage}.{name}.{cond}", stamp(stage), make)
        del model
        free()
    if "usr_av" in stages:
        model = None
        for (name, rows), (cond, snr) in todo:
            def make():
                nonlocal model
                model = model or load_usr(size)
                return usr_av(model, rows, snr, split)
            hyps.setdefault("usr_av", {})[name, cond] = cached(f"{split}.usr_av.{name}.{cond}", str(size), make)
        del model
        free()
    ears = "audio" if (RUNS / "audio/best.pt").exists() else "base"
    candidates(ears, split, sets)
    free()
    scored = lip_scores(split, sets, ears, size)
    free()
    return sets, hyps, scored


def reranked(scored: dict, kind: str, alpha: float, beta: float) -> dict:
    return {key: {i: rerank(cs, kind, alpha, beta) for i, cs in clips.items()} for key, clips in scored.items()}


def voted(systems: list[dict]) -> dict:
    return {key: {i: " ".join(vote([score_words(s[key][i]) for s in systems])) for i in systems[0][key]}
            for key in systems[0]}


def by_condition(sets: dict, hyps: dict) -> dict[str, float]:
    refs = {name: {r["id"]: r["text"] for r in rows} for name, rows in sets.items()}
    return {f"{name}|{cond}": wer(errors(refs[name], h)) for (name, cond), h in hyps.items()}


def mean(d: dict[str, float]) -> float:
    return sum(d.values()) / len(d)


def build(choice: dict, hyps: dict, scored: dict) -> dict:
    """Transcripts of one described system."""
    if choice["type"] == "single":
        return hyps[choice["stage"]]
    if choice["type"] == "rerank":
        return reranked(scored, choice["kind"], choice["alpha"], choice["beta"])
    return voted([build(c, hyps, scored) for c in choice["members"]])


def label(choice: dict) -> str:
    if choice["type"] == "single":
        return NAMES[choice["stage"]]
    if choice["type"] == "rerank":
        return f"Parakeet re-ranked by {KINDS[choice['kind']]} (alpha {choice['alpha']}, beta {choice['beta']})"
    return "Word vote: " + "; ".join(label(c) for c in choice["members"])


# ------------------------------------------------------------------ stages

def compare() -> None:
    sets = {k: [r for r in v if crops(r) is not None] for k, v in rows_of("val").items()}
    sets = {k: v for k, v in sets.items() if v}
    assert sets, "no validation clip has mouth crops"
    notes, hyps = [], {}
    avsr = AutoAVSR()
    for name, rows in sets.items():
        hyps.setdefault("avsr", {})[name] = cached(f"lips.avsr.{name}", str(len(rows)),
                                                   lambda: {r["id"]: avsr.read(r) for r in rows})
    for size in SIZES:
        if not (ROOT / "pretrained" / f"usr2_{size}.pth").exists():
            notes.append(f"USR 2.0 {size}: the weights could not be downloaded, so it was not compared")
            continue
        model = None
        try:
            for name, rows in sets.items():
                def make():
                    nonlocal model
                    model = model or load_usr(size)
                    out = {}
                    for r in rows:
                        out[r["id"]] = model.transcribe(model.features(crops(r)), "v")
                        T.beat()
                    return out
                hyps.setdefault(size, {})[name] = cached(f"lips.{size}.{name}", str(len(rows)), make)
        except torch.cuda.OutOfMemoryError:
            hyps.pop(size, None)
            notes.append(f"USR 2.0 {size}: did not fit in the free GPU memory, so it was not compared")
        model = None
        free()
    refs = {name: {r["id"]: r["text"] for r in rows} for name, rows in sets.items()}
    err = {s: {n: errors(refs[n], h) for n, h in by.items()} for s, by in hyps.items()}
    res = {s: {n: round(wer(e), 2) for n, e in by.items()} for s, by in err.items()}
    usr = [s for s in res if s != "avsr"]
    best = min(usr, key=lambda s: mean(res[s])) if usr else None
    wins, diff = False, {}
    if best:
        main = "ami_dev" if "ami_dev" in sets else next(iter(sets))
        for name, rows in sets.items():
            diff[name] = [round(x, 2) for x in bootstrap(err[best][name], err["avsr"][name], groups(name, rows))]
        wins = diff[main][2] < 0 and mean(res[best]) < mean(res["avsr"])
    write(OUT / "compare.json", {"wer": res, "clips": {n: len(r) for n, r in sets.items()}, "size": best,
                                 "diff": diff, "wins": wins, "notes": notes})
    T.say(f"lips only: {res}; USR 2.0 {'wins' if wins else 'does not win'}")


def groups(name: str, rows: list[dict]) -> dict[str, str]:
    """AMI is resampled by speaker; the film sets are too small for that and go by clip."""
    return {r["id"]: r["speaker"] if name.startswith("ami") else r["id"] for r in rows}


def available() -> tuple[list[str], str | None]:
    stages = ["base"] + [s for s in ("audio", "av", "av_usr") if (RUNS / s / "best.pt").exists()]
    size = (read(OUT / "compare.json") or {}).get("size")
    if size and not (ROOT / "pretrained" / f"usr2_{size}.pth").exists():
        size = None
    return stages + (["usr_av"] if size else []), size


def combine() -> None:
    stages, size = available()
    sets, hyps, scored = gather("val", stages, size)
    options = [({"type": "single", "stage": s}, COST[s]) for s in stages]
    for kind in KINDS if size else ["avsr"]:
        grid = [({"type": "rerank", "kind": kind, "alpha": a, "beta": b}) for a in ALPHAS for b in BETAS]
        options.append((min(grid, key=lambda c: mean(by_condition(sets, build(c, hyps, scored)))), 2))
        T.beat()
    table = []
    for c, cost in options:
        by = by_condition(sets, build(c, hyps, scored))
        table.append({"choice": c, "cost": cost, "wer": round(mean(by), 3), "by": {k: round(v, 2) for k, v in by.items()}})
    table.sort(key=lambda r: (r["wer"], r["cost"]))
    for members in subsets(list(range(min(6, len(table))))):
        c = {"type": "vote", "members": [table[i]["choice"] for i in members]}
        by = by_condition(sets, build(c, hyps, scored))
        table.append({"choice": c, "cost": 2 + len(members), "wer": round(mean(by), 3),
                      "by": {k: round(v, 2) for k, v in by.items()}})
        T.beat()
    pick = int(choose([(r["wer"], r["cost"], f"{i:03d}") for i, r in enumerate(table)]))
    write(OUT / "combine.json", {"chosen": table[pick], "table": sorted(table, key=lambda r: r["wer"]),
                                 "stages": stages, "size": size})
    T.say(f"chosen on validation: {label(table[pick]['choice'])}, mean WER {table[pick]['wer']}")


def test() -> None:
    if (OUT / "test.json").exists():
        T.say("test: already done")
        return
    lock = OUT / "lock.json"                    # the choice is fixed before the first test clip is read
    if not lock.exists():
        stages, size = available()
        c = read(OUT / "combine.json")
        write(lock, c or {"chosen": {"choice": {"type": "single", "stage": stages[-1] if stages[-1] != "usr_av" else
                                                stages[-2]}}, "stages": stages, "size": size})
    c = read(lock)
    sets, hyps, scored = gather("test", c["stages"], c["size"])
    systems = {s: hyps[s] for s in c["stages"]}
    systems["chosen"] = build(c["chosen"]["choice"], hyps, scored)
    res = {}
    for name, rows in sets.items():
        refs, grp = {r["id"]: r["text"] for r in rows}, groups(name, rows)
        for cond in CONDS["test"]:
            old = errors(refs, hyps["base"][name, cond])
            for s, h in systems.items():
                e = errors(refs, h[name, cond])
                res[f"{s}|{name}|{cond}"] = [round(wer(e), 2)] + [round(x, 2) for x in bootstrap(e, old, grp)]
    write(OUT / "test.json", {"clips": {n: len(r) for n, r in sets.items()}, "wer": res, "chosen": c["chosen"]["choice"]})
    T.say("test: done")


def report() -> None:
    lines = ["# Alienware run: results", "", f"Written {time.strftime('%-d %B %Y, %H:%M')}. All figures are word error rates "
             "(%): lower is better. No TED clip was used to train, choose or score anything here.", ""]
    test_, comb, comp = read(OUT / "test.json"), read(OUT / "combine.json"), read(OUT / "compare.json")
    if test_:
        lines += ["## Final test", "", f"Chosen on validation, then tested once: **{label(test_['chosen'])}**.", ""]
        names = [s for s in ("base", "audio", "av", "av_usr", "usr_av", "chosen")
                 if any(k.startswith(f"{s}|") for k in test_["wer"])]
        for name, n in test_["clips"].items():
            conds = list(CONDS["test"])
            lines += [f"### {name} ({n} clips)", "", "| Model | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
            for s in names:
                cells = []
                for cond in conds:
                    w, d, lo, hi = test_["wer"][f"{s}|{name}|{cond}"]
                    cells.append(f"{w}" if s == "base" else f"{w} ({d:+.1f}; {lo:+.1f} to {hi:+.1f})")
                lines.append(f"| {'**Chosen**' if s == 'chosen' else NAMES[s]} | " + " | ".join(cells) + " |")
            lines.append("")
        lines += ["In brackets: the change from Parakeet as downloaded and its 95 % interval. An interval that crosses "
                  "0 is not evidence of a difference. The film set is very small.", ""]
    else:
        lines += ["## Final test", "", "Not finished.", ""]
    if comp:
        lines += ["## Lips only (validation)", "", "| Model | " + " | ".join(comp["clips"]) + " |",
                  "|---" * (len(comp["clips"]) + 1) + "|"]
        for s, by in comp["wer"].items():
            lines.append(f"| {'Auto-AVSR (present)' if s == 'avsr' else 'USR 2.0 ' + s} | " +
                         " | ".join(str(by.get(n, "-")) for n in comp["clips"]) + " |")
        lines += ["", f"USR 2.0 {'wins' if comp['wins'] else 'does not win'}"
                  + (f"; change with the {comp['size']} model: " + ", ".join(
                      f"{n} {d[0]:+.1f} ({d[1]:+.1f} to {d[2]:+.1f})" for n, d in comp["diff"].items()) if comp["size"] else "")
                  + ". Auto-AVSR is read here without its decoder, as our demo uses it."]
        lines += [f"- {n}" for n in comp["notes"]] + [""]
    if comb:
        lines += ["## Combinations (validation, best 10)", "", "| System | Mean |", "|---|---|"]
        lines += [f"| {label(r['choice'])} | {r['wer']} |" for r in comb["table"][:10]] + [""]
    lines += ["## Training", ""]
    for s in ("audio", "av", "av_usr"):
        h = RUNS / s / "history.jsonl"
        rows = [json.loads(x) for x in h.read_text().splitlines() if x.endswith("}")] if h.exists() else []
        if rows:
            best = min(rows, key=lambda r: r["mean"])
            lines.append(f"- {NAMES[s]}: validation {rows[0]['mean']} at the start, best {best['mean']} at step "
                         f"{best['step']}, last step {rows[-1]['step']}, "
                         f"{'finished' if (RUNS / s / 'DONE').exists() else 'not finished'}")
        else:
            lines.append(f"- {NAMES[s]}: not run")
    state = read(ROOT / "logs/all/state.json")
    if state:
        lines += ["", "## Steps", "", "| Step | Result | Hours | Note |", "|---|---|---|---|"]
        lines += [f"| {n} | {s['status']} | {s.get('active', 0) / 3600:.1f} | {s.get('why', '')} |"
                  for n, s in state["stages"].items()]
    lines += ["", "## Limits", "", "- One training run per model: small differences are not evidence.",
              "- USR 2.0 and Auto-AVSR were trained by their authors on data that includes TED talks (LRS3). "
              "Their weights are for research use.",
              "- Nothing live was changed. The choice above is a recommendation.", ""]
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "REPORT.md").write_text("\n".join(lines))
    T.say(f"report: {RUNS / 'REPORT.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["compare", "combine", "test", "report"])
    torch.set_num_threads(4)
    {"compare": compare, "combine": combine, "test": test, "report": report}[ap.parse_args().stage]()
