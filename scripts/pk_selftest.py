"""Rehearse the whole run in a few minutes with made-up clips and tiny models, in a temporary folder.

  python scripts/pk_selftest.py

It runs the real scripts (train, stop and resume, compare, combine, test, report) on this machine's
real library versions and GPU, so a broken step shows before the long jobs start. The scores mean
nothing. It writes nothing to data_pk or runs_pk.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
WORDS = "the cat sat on a mat and we saw it run to town then he had some tea with me".split()


def speech(text: str, rng: np.random.Generator) -> np.ndarray:
    """A tone per letter: nothing like speech, but it depends on the words."""
    t = np.arange(1600) / 16000
    a = np.concatenate([np.sin(2 * np.pi * (200 + 30 * (ord(c) - 95)) * t) if c != " " else 0 * t for c in text])
    return (0.2 * a + 0.005 * rng.standard_normal(len(a))).astype(np.float32)


def make_data(data: Path) -> None:
    rng, pick = np.random.default_rng(0), random.Random(0)
    (data / "a").mkdir(parents=True)
    (data / "crops").mkdir()
    sizes = {"ami_train": 24, "ami_dev": 8, "ami_test": 8, "film_val": 4, "film_test": 4, "libri_train": 8}
    for name, n in sizes.items():
        rows = []
        for i in range(n):
            text = " ".join(pick.choices(WORDS, k=pick.randint(4, 7)))
            wave = speech(text, rng)
            uid, frames = f"{name}_A_{i:04d}", len(wave) // 640
            sf.write(data / "a" / f"{uid}.flac", wave, 16000)
            lips = ""
            if name != "libri_train" and i != 1:            # one clip of each set has no video
                lips = str(data / "a" / f"{uid}.npz")
                np.savez(lips, feats=rng.standard_normal((frames, 768)).astype(np.float16), valid=np.ones(frames, bool))
                np.savez_compressed(data / "crops" / f"{uid}.npz", valid=np.ones(frames, bool),
                                    crops=rng.integers(0, 255, (frames, 96, 96)).astype(np.uint8))
                d = data / "lips_usr_tiny"
                d.mkdir(exist_ok=True)
                np.savez(d / f"{uid}.npz", feats=rng.standard_normal((frames, 32)).astype(np.float16),
                         valid=np.ones(frames, bool))
            rows.append({"id": uid, "speaker": f"s{i % 3}", "audio": str(data / "a" / f"{uid}.flac"), "lips": lips,
                         "text": text, "dur": round(len(wave) / 16000, 2)})
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    h = np.exp(-np.arange(800) / 100).astype(np.float32)
    sf.write(data / "a" / "rir.wav", h / h.max() * 0.9, 16000)
    (data / "rirs.jsonl").write_text(json.dumps({"audio": str(data / "a" / "rir.wav")}) + "\n")


def tiny_parakeet(dest: Path) -> None:
    from transformers import AutoConfig, AutoModelForCTC, AutoProcessor
    name = "nvidia/parakeet-ctc-0.6b"
    cfg = AutoConfig.from_pretrained(name)
    e = cfg.encoder_config
    e.hidden_size, e.num_hidden_layers, e.num_attention_heads, e.intermediate_size = 32, 7, 2, 64
    if getattr(e, "num_key_value_heads", None):
        e.num_key_value_heads = 2
    torch.manual_seed(0)
    AutoModelForCTC.from_config(cfg).float().save_pretrained(dest)
    AutoProcessor.from_pretrained(name).save_pretrained(dest)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="pk_selftest_", dir=ROOT))
    try:
        data, runs, usr = tmp / "data", tmp / "runs", ROOT / "pretrained/usr2_tiny.pth"
        make_data(data)
        tiny_parakeet(tmp / "asr")
        from lipscribe.models.usr2 import build
        torch.manual_seed(0)
        torch.save(build("tiny").state_dict(), usr)
        env = dict(os.environ, PK_DATA=str(data), PK_RUNS=str(runs), PK_ASR=str(tmp / "asr"), PK_USR_SIZES="tiny",
                   PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "asr_pkgs")]))

        def step(*args: str, ok: bool = True) -> None:
            print("self-test: " + " ".join(args), flush=True)
            r = subprocess.run([sys.executable, *args], cwd=ROOT, env=env)
            if ok and r.returncode:
                raise SystemExit(f"self-test failed at: {' '.join(args)} (exit {r.returncode})")

        step("scripts/pk_train.py", "audio", "--smoke")
        history = runs / "audio/history.jsonl"
        before = len(history.read_text().splitlines())
        (runs / "audio/DONE").unlink()                     # as after a crash at the very end: must resume
        step("scripts/pk_train.py", "audio", "--smoke")
        assert len(history.read_text().splitlines()) == before, "the resumed run started again"
        step("scripts/pk_train.py", "av", "--smoke")
        step("scripts/pk_lips.py", "compare")
        step("scripts/pk_lips.py", "combine")
        step("scripts/pk_train.py", "av_usr", "--smoke")
        step("scripts/pk_lips.py", "combine")
        step("scripts/pk_lips.py", "test")
        step("scripts/pk_lips.py", "report")
        res = json.loads((runs / "lips/test.json").read_text())
        want = {f"{s}|{n}|{c}" for s in ("base", "audio", "av", "av_usr", "usr_av", "chosen")
                for n in ("ami_test", "film_test") for c in ("clean", "0dB", "-5dB", "-10dB")}
        assert set(res["wer"]) == want, sorted(want ^ set(res["wer"]))
        print("self-test passed", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        (ROOT / "pretrained/usr2_tiny.pth").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
