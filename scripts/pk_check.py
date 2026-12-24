"""First step of the Alienware run: is everything there? Exit 1 = cannot run, 75 = try later.

It changes nothing. Things the run can do without are listed as notes.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLIX = Path.home() / "Desktop/lipscribe_flix"
MODULES = ["torch", "transformers", "numpy", "scipy", "soundfile", "av", "cv2", "mediapipe", "sentencepiece",
           "pyctcdecode"]
FILES = ["models/face_landmarker.task", "pretrained/vsr_trlrs2lrs3vox2avsp_base.pth", "pretrained/unigram5000.model",
         "pretrained/unigram5000_units.txt", "pretrained/avsr_prep/retinaface_20words_mean_face.npy"]
SITES = ["https://groups.inf.ed.ac.uk/ami/", "https://www.openslr.org/12/", "https://drive.usercontent.google.com/"]


def reachable(url: str) -> bool:
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30).close()
        return True
    except urllib.error.HTTPError:
        return True                       # it answered
    except OSError:
        return False


def need_gb() -> float:
    """Room for what is still to come: data 30, crops 6, weights 12, features and runs 12."""
    have = sum((ROOT / "pretrained" / f).stat().st_size for f in ("usr2_large.pth", "usr2_huge.pth")
               if (ROOT / "pretrained" / f).exists()) / 1e9
    return (18 if (ROOT / "data_pk/DONE").exists() else 48) + 12 - have


def main() -> int:
    bad, notes, wait = [], [], []
    for m in MODULES:
        try:
            importlib.import_module(m)
        except Exception as e:                     # a broken install can raise anything
            bad.append(f"Python module {m}: {type(e).__name__}: {e}")
    bad += [f"missing file: {f}" for f in FILES if not (ROOT / f).exists()]
    if not any(b.startswith("Python module torch") for b in bad):
        import torch
        if not torch.cuda.is_available():
            wait.append("PyTorch cannot see the GPU (nvidia-smi, driver, or a pending reboot)")
        else:
            print(f"GPU: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, "
                  f"bfloat16 {torch.cuda.is_bf16_supported()}")
    if not any("transformers" in b for b in bad):
        try:
            from transformers import AutoConfig, AutoProcessor
            AutoConfig.from_pretrained("nvidia/parakeet-ctc-0.6b", local_files_only=True)
            AutoProcessor.from_pretrained("nvidia/parakeet-ctc-0.6b", local_files_only=True)
        except Exception as e:
            bad.append(f"Parakeet is not in the Hugging Face cache: {e}")
    if not any(b.startswith("missing file") or "Python module" in b for b in bad):
        from lipscribe.data.dataset import read_noise_pool
        for pool in ("train", "val", "test"):
            files = read_noise_pool(ROOT / "Data/Noise_splits/splits.csv", pool)
            n = sum((ROOT / f).exists() for f in files)
            if n == 0:
                bad.append(f"no MUSAN {pool} noise files (Data/Noise_splits/splits.csv)")
            elif n < len(files):
                notes.append(f"{len(files) - n} of {len(files)} MUSAN {pool} files are missing")
    free, need = shutil.disk_usage(ROOT).free / 1e9, need_gb()
    if free < need:
        bad.append(f"disk: {free:.0f} GB free, about {need:.0f} GB needed")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    if ram < 14:
        notes.append(f"only {ram:.0f} GB of memory: USR 2.0 Huge may not load")
    for f in ("data/flix_v4c/film_val.csv", "data/flix_v4c/flix_test.csv"):
        if not (FLIX / f).exists():
            notes.append(f"{FLIX / f} is missing: that film set is left out")
    down = [u for u in SITES if not reachable(u)]
    if len(down) == len(SITES):
        wait.append("no network")
    elif down:
        notes.append("not answering now: " + ", ".join(down))
    for stage in ("audio", "av"):
        h = ROOT / "runs_pk" / stage / "history.jsonl"
        steps = []
        for x in h.read_text(errors="replace").splitlines() if h.exists() else []:
            try:
                steps.append(int(json.loads(x)["step"]))
            except (ValueError, KeyError, TypeError):
                pass                              # a power cut can leave half a line; this is only a note
        done = (ROOT / "runs_pk" / stage / "DONE").exists()
        print(f"9 December run, {stage}: " + (f"{'finished' if done else 'reached'} at step {steps[-1]}" if steps
                                            else "nothing yet"))
    print(f"disk: {free:.0f} GB free, about {need:.0f} needed; memory {ram:.0f} GB")
    for n in notes:
        print(f"note: {n}")
    if bad:
        print("cannot run: " + "; ".join(bad))
        return 1
    if wait:
        print("waiting: " + "; ".join(wait))
        return 75
    print("ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
