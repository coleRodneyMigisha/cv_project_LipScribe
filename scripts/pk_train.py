"""Train and test the Parakeet models (experiments/SPEC.md). Resumes from the last checkpoint.

  python scripts/pk_train.py audio     # adapt the top layers of Parakeet (audio only)
  python scripts/pk_train.py av        # lip adapter on top of the best audio model (audio-visual)
  python scripts/pk_train.py test      # once: base, adapted and audio-visual on the test sets
  PK_DATA=data_pk_smoke PK_RUNS=runs_pk_smoke python scripts/pk_train.py audio --smoke   # a few steps

Models are chosen on validation only (AMI dev, film_val, ted_val; clean and 0 dB). Step 0 is a
candidate, so a stage that never improves on its starting model keeps the starting model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve
from torch.utils.data import DataLoader, Dataset

from lipscribe.app.parakeet import ASR_ID, ctc_labels
from lipscribe.data.dataset import read_noise_pool
from lipscribe.preprocessing.features import rms_normalise
from lipscribe.preprocessing.noise import NoisePool
from lipscribe.training_pk import LipAdapter, score_words, word_errors

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.environ.get("PK_DATA", "data_pk")
RUNS = ROOT / os.environ.get("PK_RUNS", "runs_pk")
NOISE_SPLITS = ROOT / "Data/Noise_splits/splits.csv"
SEED = 7
TOP_LAYERS = 6

CFG = {
    "audio": {"steps": 6000, "accum": 4, "max_s": 48.0, "lr": 1.5e-5, "warmup": 300, "eval_every": 500,
              "patience": 6, "save_every": 100},
    "av": {"steps": 6000, "accum": 2, "max_s": 80.0, "lr": 2e-4, "warmup": 300, "eval_every": 500,
           "patience": 6, "save_every": 200},
}


def say(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def beat() -> None:
    (ROOT / "logs/train/heartbeat").touch()


def manifest(name: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text().splitlines()]


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------ data

class Clips(Dataset):
    """One clip -> Parakeet features, target ids and (audio-visual) lip features."""

    def __init__(self, rows, processor, train: bool, lips: bool, snr: float | None = None,
                 noise_split: str = "train"):
        self.rows, self.processor, self.train, self.lips, self.snr = rows, processor, train, lips, snr
        self.noise_split, self._noise = noise_split, None
        self.rirs = [r["audio"] for r in manifest("rirs")] if train else []

    def __len__(self):
        return len(self.rows)

    def noise(self) -> NoisePool:
        if self._noise is None:
            files = [f for f in read_noise_pool(NOISE_SPLITS, self.noise_split) if Path(ROOT / f).exists()]
            assert files, f"no noise files for split {self.noise_split}"
            self._noise = NoisePool([str(ROOT / f) for f in files])
        return self._noise

    def augment(self, a: np.ndarray, rng: random.Random) -> np.ndarray:
        if rng.random() < 0.25:                      # room echo, direct sound kept in place
            h, sr = sf.read(rng.choice(self.rirs), dtype="float32")
            h = h[:, 0] if h.ndim > 1 else h
            assert sr == SR
            peak = int(np.abs(h).argmax())
            wet = fftconvolve(a, h)[peak:peak + len(a)].astype(np.float32)
            a = wet * (float(np.abs(a).std()) / (float(np.abs(wet).std()) + 1e-8))
        if rng.random() < 0.7:
            snr = rng.uniform(-8.0, 20.0)
            if rng.random() < 0.3:                   # another voice instead of recorded noise
                other = sf.read(rng.choice(self.rows)["audio"], dtype="float32")[0]
                other = np.resize(other, len(a))
                gain = np.sqrt(np.mean(a ** 2) / (np.mean(other ** 2) + 1e-10) / 10 ** (max(snr, 3.0) / 10))
                a = a + gain * other
            else:
                a = np.asarray(self.noise().mix(a, snr, rng)[0], np.float32)
        return a

    def __getitem__(self, i):
        r = self.rows[i]
        a = sf.read(r["audio"], dtype="float32")[0]
        if self.train:
            a = self.augment(a, random.Random(random.getrandbits(48)))
        elif self.snr is not None:
            rng = random.Random(zlib.crc32(f"{r['id']}|{self.snr:g}".encode()))
            a = np.asarray(self.noise().mix(a, self.snr, rng)[0], np.float32)
        a = rms_normalise(np.asarray(a, np.float32))
        x = self.processor.feature_extractor(a, sampling_rate=SR, return_tensors="pt")
        frames = int(x["attention_mask"][0].sum())
        item = {"feats": x["input_features"][0, :frames], "text": r["text"],
                "target": self.processor.tokenizer(r["text"]).input_ids}
        if self.lips:
            if r["lips"]:
                z = np.load(r["lips"])
                item["lips"] = torch.from_numpy(z["feats"].astype(np.float32))
                item["valid"] = torch.from_numpy(z["valid"][:len(item["lips"])].copy())
            else:
                item["lips"], item["valid"] = torch.zeros(2, 768), torch.zeros(2, dtype=torch.bool)
        return item


def collate(items):
    pad = torch.nn.utils.rnn.pad_sequence
    out = {"feats": pad([x["feats"] for x in items], batch_first=True),
           "mask": pad([torch.ones(len(x["feats"]), dtype=torch.long) for x in items], batch_first=True),
           "targets": torch.tensor([t for x in items for t in x["target"]], dtype=torch.long),
           "target_lengths": torch.tensor([len(x["target"]) for x in items]),
           "texts": [x["text"] for x in items]}
    if "lips" in items[0]:
        out["lips"] = pad([x["lips"] for x in items], batch_first=True)
        out["valid"] = pad([x["valid"] for x in items], batch_first=True)
    return out


def batches(rows, max_s: float, rng: random.Random) -> list[list[int]]:
    """Clips of similar length together, each batch at most max_s seconds once padded."""
    order = sorted(range(len(rows)), key=lambda i: rows[i]["dur"] + rng.random())
    out, cur, longest = [], [], 0.0
    for i in order:
        longest_new = max(longest, rows[i]["dur"])
        if cur and longest_new * (len(cur) + 1) > max_s:
            out.append(cur)
            cur, longest_new = [], rows[i]["dur"]
        cur.append(i)
        longest = longest_new
    if cur:
        out.append(cur)
    rng.shuffle(out)
    return out


def loader(ds: Dataset, index_batches, workers: int = 6) -> DataLoader:
    return DataLoader(ds, batch_sampler=index_batches, collate_fn=collate, num_workers=workers, pin_memory=True,
                      worker_init_fn=lambda _: torch.set_num_threads(1), prefetch_factor=3 if workers else None)


# ------------------------------------------------------------------ model

class Model:
    def __init__(self, stage: str):
        from transformers import AutoModelForCTC, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(ASR_ID)
        self.asr = AutoModelForCTC.from_pretrained(ASR_ID, dtype=torch.float32).cuda().eval()
        self.asr.requires_grad_(False)
        self.blank = self.asr.config.vocab_size - 1
        self.labels = ctc_labels(self.processor.tokenizer.get_vocab(), self.blank + 1, self.blank)
        self.adapter = None
        if stage == "av":
            self.adapter = LipAdapter().cuda()

    def audio_params(self) -> list[tuple[str, torch.nn.Parameter]]:
        first = len(self.asr.encoder.layers) - TOP_LAYERS
        keep = tuple(f"encoder.layers.{i}." for i in range(first, len(self.asr.encoder.layers))) + ("ctc_head.",)
        return [(n, p) for n, p in self.asr.named_parameters() if n.startswith(keep)]

    def load_audio_weights(self, path: Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        missing = self.asr.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys[:3]

    def logits(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, T, V) float32 and the number of frames of each clip."""
        feats, mask = b["feats"].cuda(non_blocking=True), b["mask"].cuda(non_blocking=True)
        lengths = self.asr.encoder._get_subsampling_output_length(mask.sum(-1)).long()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.adapter is None:
                out = self.asr(input_features=feats, attention_mask=mask).logits
            else:
                with torch.no_grad():
                    h = self.asr.encoder(input_features=feats, attention_mask=mask).last_hidden_state
                h = self.adapter(h.float(), b["lips"].cuda(), b["valid"].cuda(), lengths.clamp(max=h.size(1)))
                out = self.asr.ctc_head(h)           # takes (B, T, D), as the model itself calls it
        return out.float(), lengths.clamp(max=out.size(1))

    def decode(self, logits: torch.Tensor, lengths: torch.Tensor) -> list[str]:
        ids = logits.argmax(-1).cpu().numpy()
        out = []
        for row, n in zip(ids, lengths.tolist()):
            row = row[:n]
            pieces = [self.labels[int(a)] for k, a in enumerate(row)
                      if a != self.blank and (k == 0 or a != row[k - 1])]
            out.append("".join(p for p in pieces if not p.startswith("⁇")).replace("▁", " ").strip())
        return out

    @torch.no_grad()
    def wer(self, rows, snr: float | None, noise_split: str, lips: bool) -> float:
        ds = Clips(rows, self.processor, train=False, lips=lips, snr=snr, noise_split=noise_split)
        errors = words = 0
        was = self.adapter.training if self.adapter is not None else False
        if self.adapter is not None:
            self.adapter.eval()
        for b in loader(ds, batches(rows, 60.0, random.Random(0)), workers=4):
            hyps = self.decode(*self.logits(b))
            for ref, hyp in zip(b["texts"], hyps):
                r = score_words(ref)
                errors += word_errors(r, score_words(hyp))
                words += len(r)
            beat()
        if self.adapter is not None:
            self.adapter.train(was)
        return 100.0 * errors / max(1, words)


def validate(model: Model, val: dict[str, list], lips: bool) -> dict:
    res = {}
    for name, rows in val.items():
        res[f"{name}|clean"] = model.wer(rows, None, "val", lips)
        res[f"{name}|0dB"] = model.wer(rows, 0.0, "val", lips)
    res["mean"] = float(np.mean(list(res.values())))
    return {k: round(v, 2) for k, v in res.items()}


# ------------------------------------------------------------------ training

def train(stage: str, smoke: bool) -> None:
    cfg = dict(CFG[stage])
    run = RUNS / stage
    run.mkdir(parents=True, exist_ok=True)
    if (run / "DONE").exists():
        say(f"{stage}: already finished")
        return
    torch.manual_seed(SEED)
    model = Model(stage)
    lips = stage == "av"

    rng = random.Random(SEED)
    if stage == "audio":
        libri = manifest("libri_train")
        rows = manifest("ami_train") + rng.sample(libri, min(12000, len(libri)))
    else:
        rows = [r for r in manifest("ami_train") if r["lips"]]
    val = {"ami": sorted(manifest("ami_dev"), key=lambda r: zlib.crc32(r["id"].encode()))[:600],
           "film": manifest("film_val"),
           "ted": sorted(manifest("ted_val"), key=lambda r: zlib.crc32(r["id"].encode()))[:300]}
    if smoke:
        cfg.update(steps=12, warmup=2, eval_every=6, save_every=3)
        rows = rows[:300]
        val = {k: v[:20] for k, v in val.items()}

    if stage == "av":
        best_audio = RUNS / "audio/best.pt"
        if best_audio.exists():
            model.load_audio_weights(best_audio)
            say("av: starting from the adapted audio model")
        else:
            say("av: starting from Parakeet as downloaded")
        params = list(model.adapter.parameters())
        model.adapter.train()
    else:
        named = model.audio_params()
        for _, p in named:
            p.requires_grad_(True)
        params = [p for _, p in named]
    say(f"{stage}: {len(rows)} clips, {sum(r['dur'] for r in rows) / 3600:.1f} h, "
        f"{sum(p.numel() for p in params) / 1e6:.1f} M trainable")

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.01, foreach=False)

    def lr_at(step: int) -> float:
        if step < cfg["warmup"]:
            return (step + 1) / cfg["warmup"]
        t = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    def weights() -> dict:
        if stage == "av":
            return {k: v.detach().cpu() for k, v in model.adapter.state_dict().items()}
        return {n: p.detach().cpu() for n, p in model.audio_params()}

    step, best, bad, epoch = 0, float("inf"), 0, 0
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if stage == "av":
            model.adapter.load_state_dict(ck["weights"])
        else:
            model.asr.load_state_dict(ck["weights"], strict=False)
        opt.load_state_dict(ck["optimizer"])
        step, best, bad, epoch = ck["step"], ck["best"], ck["bad"], ck["epoch"]
        say(f"{stage}: resumed at step {step}, best validation {best:.2f}")

    def save_last():
        atomic_save({"weights": weights(), "optimizer": opt.state_dict(), "step": step, "best": best,
                     "bad": bad, "epoch": epoch}, last)

    def evaluate_now():
        nonlocal best, bad
        res = validate(model, val, lips)
        improved = res["mean"] < best - 0.05
        if improved:
            best, bad = res["mean"], 0
            atomic_save(weights(), run / "best.pt")
        else:
            bad += 1
        with open(run / "history.jsonl", "a") as f:
            f.write(json.dumps({"step": step, "improved": improved, **res}) + "\n")
        say(f"{stage} step {step}: val WER {res['mean']:.2f} ({'new best' if improved else 'best %.2f' % best}) {res}")

    if step == 0 and best == float("inf"):
        evaluate_now()                       # the starting model is the one to beat
        save_last()

    ds = Clips(rows, model.processor, train=True, lips=lips)
    opt.zero_grad(set_to_none=True)
    micro, running, skipped = 0, [], 0
    while step < cfg["steps"] and bad < cfg["patience"]:
        plan = batches(rows, cfg["max_s"], random.Random(SEED * 1000 + epoch + step))
        for b in loader(ds, plan):
            try:
                logits, lengths = model.logits(b)
                lp = logits.log_softmax(-1).transpose(0, 1)
                loss = torch.nn.functional.ctc_loss(lp, b["targets"].cuda(), lengths, b["target_lengths"].cuda(),
                                                    blank=model.blank, zero_infinity=True)
                if not torch.isfinite(loss):
                    raise FloatingPointError("loss is not finite")
                (loss / cfg["accum"]).backward()
            except torch.cuda.OutOfMemoryError:          # the demos share this GPU
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                micro, skipped = 0, skipped + 1
                if skipped > 200:
                    raise
                time.sleep(2)
                continue
            running.append(float(loss.detach()))
            micro += 1
            if micro < cfg["accum"]:
                continue
            micro = 0
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * lr_at(step)
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            beat()
            if step % 50 == 0 or smoke:
                say(f"{stage} step {step}/{cfg['steps']} loss {np.mean(running[-200:]):.3f} skipped {skipped} "
                    f"peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
            if step % cfg["eval_every"] == 0:
                evaluate_now()
                save_last()
            elif step % cfg["save_every"] == 0:
                save_last()
            if step >= cfg["steps"] or bad >= cfg["patience"]:
                break
        epoch += 1
    if step % cfg["eval_every"]:
        evaluate_now()
    save_last()
    (run / "DONE").write_text(f"steps {step}, best validation WER {best:.2f}\n")
    say(f"{stage}: finished at step {step}, best validation WER {best:.2f}")


# ------------------------------------------------------------------ the one test run

def test() -> None:
    out = RUNS / "test.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    ami = sorted(manifest("ami_test"), key=lambda r: zlib.crc32(r["id"].encode()))[:1500]
    sets = {"ami": ami, "film": manifest("film_test"), "ted": manifest("ted_test")}
    for name in ("base", "audio", "av"):
        if name == "audio" and not (RUNS / "audio/best.pt").exists():
            continue
        if name == "av" and not (RUNS / "av/best.pt").exists():
            continue
        model = Model("av" if name == "av" else "audio")
        if name != "base" and (RUNS / "audio/best.pt").exists():
            model.load_audio_weights(RUNS / "audio/best.pt")
        if name == "av":
            model.adapter.load_state_dict(torch.load(RUNS / "av/best.pt", map_location="cpu", weights_only=True))
            model.adapter.eval()
        for s, rows in sets.items():
            for cond, snr in (("clean", None), ("0dB", 0.0), ("-5dB", -5.0), ("-10dB", -10.0)):
                key = f"{name}|{s}|{cond}"
                if key not in res:
                    res[key] = round(model.wer(rows, snr, "test", name == "av"), 2)
                    out.write_text(json.dumps(res, indent=1))
                    say(f"test {key}: {res[key]}")
        del model
        torch.cuda.empty_cache()
    (RUNS / "TEST_DONE").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audio", "av", "test"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    (ROOT / "logs/train").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage == "test":
        test()
    else:
        train(args.stage, args.smoke)
