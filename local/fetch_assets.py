"""Download (Lite) or copy (Full) the model files the local run needs, and check them.

    python local/fetch_assets.py                      Lite: GRID models, from the GitHub release
    python local/fetch_assets.py --full-from DIR      Full: also the Any-speech models, copied from a
                                                       private copy of the Alienware's lipscribe_flix folder

Safe to re-run: files that are already present and correct are skipped. Called by local/setup.sh and
local/setup.ps1 (docs/LOCAL_RUN.md). Standard library only, so it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/coleRodneyMigisha/cv_project_LipScribe/releases/download/local-weights-v1"
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
            "float16/1/face_landmarker.task")

# (where it goes, where it comes from, sha256)
LITE = [
    ("checkpoints/p_proposed_best.pt", f"{RELEASE}/p_proposed_best.pt",
     "f142234b72d67515433e470a40511c5c1026f17f73562dd97c825aab3fe94439"),
    ("checkpoints/b1_audio_only_best.pt", f"{RELEASE}/b1_audio_only_best.pt",
     "2e82dc291b56962db8f9fe61761bffc1e4a44a26d278dd9f81818e6193e59342"),
    ("data/stats/feature_norm.npz", f"{RELEASE}/feature_norm.npz",
     "a0022a0d3fa352278b784b73df032051c6f8f5c3a73667e898f2a8958f70905a"),
    ("models/face_landmarker.task", FACE_URL,
     "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
]

# Full: copied from a private folder (these models were trained on TED clips and are not published;
# docs/DATA_LICENSING.md). Paths are the same in the source folder and in the repository.
FULL = [
    "runs/flix_v5/flix_v5_fusion_gated_ws_20261116-093641/best.pt",   # ws_v5, ears + lips
    "runs/flix_v5/flix_v5_fusion_wp_audio_20261116-000004/best.pt",   # twin_v5, ears only
    "lm/flix_libri_4gram.arpa",                                       # 4-gram language model
    "pretrained",                                                     # WavLM (Hugging Face cache) and Auto-AVSR prep
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            if total:
                print(f"\r    {done >> 20} / {total >> 20} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def fetch_lite() -> bool:
    ok = True
    for rel, url, digest in LITE:
        dest = REPO / rel
        if dest.exists() and sha256(dest) == digest:
            print(f"ok       {rel}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"download {rel}")
        try:
            download(url, dest)
        except Exception as e:  # network errors, HTTP errors
            print(f"  FAILED: {e}\n  Check your internet connection and run setup again.")
            ok = False
            continue
        if sha256(dest) != digest:
            print(f"  FAILED: {rel} is corrupt (checksum mismatch). Run setup again.")
            dest.unlink()
            ok = False
    return ok


def copy_full(src: Path) -> bool:
    ok = True
    for rel in FULL:
        s, d = src / rel, REPO / rel
        if not s.exists():
            print(f"MISSING  {rel} in {src}")
            ok = False
            continue
        if d.exists():
            print(f"ok       {rel}")
            continue
        print(f"copy     {rel}")
        d.parent.mkdir(parents=True, exist_ok=True)
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-from", type=Path, metavar="DIR",
                    help="private copy of the Alienware's lipscribe_flix folder (for Any speech)")
    a = ap.parse_args()
    ok = fetch_lite()
    if a.full_from:
        ok = copy_full(a.full_from.expanduser()) and ok
    print("All model files are in place." if ok else "Some files are missing; see the messages above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
