"""Train the Parakeet models (experiments/SPEC.md). Resumes from the last checkpoint.

  python scripts/pk_train.py audio     # adapt the top layers of Parakeet (audio only)
  python scripts/pk_train.py av        # lip adapter on top of the best audio model (audio-visual)
  python scripts/pk_train.py av_usr    # the same with USR 2.0 lip features (only if USR 2.0 won)
  PK_DATA=data_pk_smoke PK_RUNS=runs_pk_smoke python scripts/pk_train.py audio --smoke   # a few steps

Models are chosen on validation only (AMI dev and film_val; clean and 0 dB). Step 0 is a
candidate, so a stage that never improves on its starting model keeps the starting model. A run
from before 24 December 2026 was also chosen on TED clips: it goes on only if its best model is the
same without them, otherwise it is moved to <stage>_chosen_with_ted and trained again.
The test sets are scored by scripts/pk_lips.py.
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
from lipscribe.fusion_pk import errors, wer
from lipscribe.training_pk import LipAdapter, scored_rows, usr_file, without_ted

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / os.environ.get("PK_DATA", "data_pk")
RUNS = ROOT / os.environ.get("PK_RUNS", "runs_pk")
NOISE_SPLITS = ROOT / "Data/Noise_splits/splits.csv"
SEED = 7
TOP_LAYERS = 6
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ASR = os.environ.get("PK_ASR", ASR_ID)         # a tiny model in the self-test

CFG = {
    "audio": {"steps": 6000, "accum": 4, "max_s": 48.0, "lr": 1.5e-5, "warmup": 300, "eval_every": 500,
              "patience": 6, "save_every": 100},
    "av": {"steps": 6000, "accum": 2, "max_s": 80.0, "lr": 2e-4, "warmup": 300, "eval_every": 500,
           "patience": 6, "save_every": 200},
}
CFG["av_usr"] = CFG["av"]


def say(msg: str) -> None:
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def beat() -> None:
    hb = ROOT / "logs/train/heartbeat"
    hb.parent.mkdir(parents=True, exist_ok=True)
    hb.touch()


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
                 noise_split: str = "train", lip_dim: int = 768):
        self.rows, self.processor, self.train, self.lips, self.snr = rows, processor, train, lips, snr
        self.noise_split, self._noise, self.lip_dim = noise_split, None, lip_dim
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

    def wave(self, i) -> np.ndarray:
        """The sound of one clip, with this dataset's noise, before level normalisation."""
        r = self.rows[i]
        a = sf.read(r["audio"], dtype="float32")[0]
        if self.train:
            a = self.augment(a, random.Random(random.getrandbits(48)))
        elif self.snr is not None:
            rng = random.Random(zlib.crc32(f"{r['id']}|{self.snr:g}".encode()))
            a = np.asarray(self.noise().mix(a, self.snr, rng)[0], np.float32)
        return np.asarray(a, np.float32)

    def __getitem__(self, i):
        r = self.rows[i]
        a = rms_normalise(self.wave(i))
        x = self.processor.feature_extractor(a, sampling_rate=SR, return_tensors="pt")
        frames = int(x["attention_mask"][0].sum())
        item = {"feats": x["input_features"][0, :frames], "text": r["text"], "id": r["id"],
                "target": self.processor.tokenizer(r["text"]).input_ids}
        if self.lips:
            if r["lips"]:
                z = np.load(r["lips"])
                item["lips"] = torch.from_numpy(z["feats"].astype(np.float32))
                item["valid"] = torch.from_numpy(z["valid"][:len(item["lips"])].copy())
            else:
                item["lips"], item["valid"] = torch.zeros(2, self.lip_dim), torch.zeros(2, dtype=torch.bool)
        return item


def collate(items):
    pad = torch.nn.utils.rnn.pad_sequence
    out = {"feats": pad([x["feats"] for x in items], batch_first=True),
           "mask": pad([torch.ones(len(x["feats"]), dtype=torch.long) for x in items], batch_first=True),
           "targets": torch.tensor([t for x in items for t in x["target"]], dtype=torch.long),
           "target_lengths": torch.tensor([len(x["target"]) for x in items]),
           "texts": [x["text"] for x in items], "ids": [x["id"] for x in items]}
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
    workers = min(workers, int(os.environ.get("PK_WORKERS", workers)))
    return DataLoader(ds, batch_sampler=index_batches, collate_fn=collate, num_workers=workers, pin_memory=DEV == "cuda",
                      worker_init_fn=lambda _: torch.set_num_threads(1), prefetch_factor=3 if workers else None)


# ------------------------------------------------------------------ model

def usr_size() -> str:
    """Which USR 2.0 won the lips-only comparison."""
    return json.loads((RUNS / "lips/compare.json").read_text())["size"]


def with_lips(rows: list[dict], stage: str) -> list[dict]:
    """The rows with the lip features this stage uses ("" where a clip has none)."""
    if stage != "av_usr":
        return rows
    paths = [usr_file(DATA, usr_size(), r["id"]) for r in rows]
    return [{**r, "lips": str(p) if p.exists() else ""} for r, p in zip(rows, paths)]


class Model:
    def __init__(self, stage: str):
        from transformers import AutoModelForCTC, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(ASR)
        self.asr = AutoModelForCTC.from_pretrained(ASR, dtype=torch.float32).to(DEV).eval()
        self.asr.requires_grad_(False)
        self.blank = self.asr.config.vocab_size - 1
        self.labels = ctc_labels(self.processor.tokenizer.get_vocab(), self.blank + 1, self.blank)
        self.stage, self.adapter, self.lip_dim = stage, None, 768
        if stage == "av_usr":
            from lipscribe.models.usr2 import SIZES
            self.lip_dim = SIZES[usr_size()]["adim"]
        if stage != "audio":
            self.adapter = LipAdapter(audio_dim=self.asr.config.encoder_config.hidden_size,
                                      lip_dim=self.lip_dim).to(DEV)

    @classmethod
    def trained(cls, stage: str) -> "Model":
        """A finished stage with its best weights; "base" is Parakeet as downloaded."""
        m = cls("audio" if stage == "base" else stage)
        if stage != "base" and (RUNS / "audio/best.pt").exists():
            m.load_audio_weights(RUNS / "audio/best.pt")
        if m.adapter is not None:
            m.adapter.load_state_dict(torch.load(RUNS / stage / "best.pt", map_location="cpu", weights_only=True))
            m.adapter.eval()
        return m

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
        feats, mask = b["feats"].to(DEV, non_blocking=True), b["mask"].to(DEV, non_blocking=True)
        lengths = self.asr.encoder._get_subsampling_output_length(mask.sum(-1)).long()
        with torch.autocast(DEV, dtype=torch.bfloat16):
            if self.adapter is None:
                out = self.asr(input_features=feats, attention_mask=mask).logits
            else:
                with torch.no_grad():
                    h = self.asr.encoder(input_features=feats, attention_mask=mask).last_hidden_state
                h = self.adapter(h.float(), b["lips"].to(DEV), b["valid"].to(DEV), lengths.clamp(max=h.size(1)))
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
    def transcribe(self, rows, snr: float | None, noise_split: str, use=None) -> dict[str, str]:
        """id -> sentence. use(id, log probabilities) receives each clip's CTC output if given."""
        lips = self.adapter is not None
        ds = Clips(with_lips(rows, self.stage), self.processor, train=False, lips=lips, snr=snr,
                   noise_split=noise_split, lip_dim=self.lip_dim)
        was = lips and self.adapter.training
        if lips:
            self.adapter.eval()
        out = {}
        for b in loader(ds, batches(rows, 60.0, random.Random(0)), workers=4):
            logits, lengths = self.logits(b)
            out.update(zip(b["ids"], self.decode(logits, lengths)))
            if use is not None:
                lp = logits.log_softmax(-1).cpu().numpy()
                for i, uid in enumerate(b["ids"]):
                    use(uid, lp[i, :int(lengths[i])])
            beat()
        if lips:
            self.adapter.train(was)
        return out


def validate(model: Model, val: dict[str, list]) -> dict:
    res = {}
    for name, rows in val.items():
        refs = {r["id"]: r["text"] for r in rows}
        for cond, snr in (("clean", None), ("0dB", 0.0)):
            res[f"{name}|{cond}"] = wer(errors(refs, model.transcribe(rows, snr, "val")))
    res["mean"] = float(np.mean(list(res.values())))
    return {k: round(v, 2) for k, v in res.items()}


# ------------------------------------------------------------------ training

def drop_ted(stage: str, cfg: dict) -> None:
    """Bring a run that was also chosen on TED clips in line with the choice without them."""
    run = RUNS / stage
    hist = run / "history.jsonl"
    if not hist.exists():
        return
    lines = hist.read_text().splitlines()
    rows = []
    for k, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:                  # a power cut can leave half a last line
            if k != len(lines) - 1:
                raise
    if not any(k.startswith("ted|") for h in rows for k in h):
        return
    v = without_ted(rows, cfg["patience"], cfg["steps"])
    last = run / "last.pt"
    if not v["same"] or not last.exists() or not (run / "best.pt").exists():
        retire(stage)
        return
    ck = torch.load(last, map_location="cpu", weights_only=True)
    ck["best"], ck["bad"] = v["best"], v["bad"]
    atomic_save(ck, last)
    if not v["over"]:
        (run / "DONE").unlink(missing_ok=True)
    tmp = run / "history.tmp"
    tmp.write_text("".join(json.dumps(h) + "\n" for h in v["history"]))
    hist.rename(run / "history_with_ted.jsonl")
    os.replace(tmp, hist)
    say(f"{stage}: the same model is best without TED (validation WER {v['best']:.2f}); going on from it")


def retire(stage: str) -> None:
    """Set a run aside (nothing is deleted), and any audio-visual run built on it."""
    for name in ([stage, "av", "av_usr"] if stage == "audio" else [stage]):
        if (RUNS / name).exists():
            k = 1
            while (RUNS / f"{name}_chosen_with_ted{'' if k == 1 else k}").exists():
                k += 1
            aside = RUNS / f"{name}_chosen_with_ted{'' if k == 1 else k}"
            (RUNS / name).rename(aside)
            say(f"{name}: its best model depended on TED clips; kept in {aside.name}, training again")


def train(stage: str, smoke: bool) -> None:
    cfg = dict(CFG[stage])
    run = RUNS / stage
    drop_ted(stage, cfg)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "DONE").exists():
        say(f"{stage}: already finished")
        return
    torch.manual_seed(SEED)
    model = Model(stage)
    lips = stage != "audio"

    rng = random.Random(SEED)
    if stage == "audio":
        libri = manifest("libri_train")
        rows = manifest("ami_train") + rng.sample(libri, min(12000, len(libri)))
    else:
        rows = [r for r in with_lips(manifest("ami_train"), stage) if r["lips"]]
    val = {k: v for k, v in (("ami", scored_rows(DATA, "ami_dev")), ("film", scored_rows(DATA, "film_val"))) if v}
    assert rows and val, "no training or validation clips"
    if smoke:
        cfg.update(steps=12, warmup=2, eval_every=6, save_every=3)
        rows = rows[:300]
        val = {k: v[:20] for k, v in val.items()}

    if lips:
        best_audio = RUNS / "audio/best.pt"
        if best_audio.exists():
            model.load_audio_weights(best_audio)
            say(f"{stage}: starting from the adapted audio model")
        else:
            say(f"{stage}: starting from Parakeet as downloaded")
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
        if lips:
            return {k: v.detach().cpu() for k, v in model.adapter.state_dict().items()}
        return {n: p.detach().cpu() for n, p in model.audio_params()}

    step, best, bad, epoch = 0, float("inf"), 0, 0
    last = run / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if lips:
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
        res = validate(model, val)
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

    ds = Clips(rows, model.processor, train=True, lips=lips, lip_dim=model.lip_dim)
    opt.zero_grad(set_to_none=True)
    micro, running, skipped = 0, [], 0
    while step < cfg["steps"] and bad < cfg["patience"]:
        plan = batches(rows, cfg["max_s"], random.Random(SEED * 1000 + epoch + step))
        for b in loader(ds, plan):
            try:
                logits, lengths = model.logits(b)
                lp = logits.log_softmax(-1).transpose(0, 1)
                loss = torch.nn.functional.ctc_loss(lp, b["targets"].to(DEV), lengths, b["target_lengths"].to(DEV),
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
                    f"peak {torch.cuda.max_memory_reserved() / 1e9 if DEV == 'cuda' else 0:.1f} GB")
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["audio", "av", "av_usr"])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    (ROOT / "logs/train").mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    train(args.stage, args.smoke)
