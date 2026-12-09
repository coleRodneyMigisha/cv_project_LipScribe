"""Prepare the Parakeet training data on the Alienware (experiments/SPEC.md). Resumable.

  python scripts/pk_data.py            # cwd = ~/Desktop/lipscribe_parakeet

Writes data_pk/: AMI speech segments (audio + lip features), LibriSpeech train-clean-100 audio,
room impulse responses, and the existing film and TED val/test clips in the same form. Each part
leaves a <name>.jsonl manifest when complete; a rerun skips what is finished.
"""
from __future__ import annotations

import contextlib
import gzip
import json
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import tarfile
import time
import xml.etree.ElementTree as ET
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from lipscribe.training_pk import ami_meetings, clean_text, read_words, segment_words

SR, FPS, PAD = 16000, 25, 0.2
ROOT = Path(__file__).resolve().parents[1]
SMOKE = bool(os.environ.get("PK_SMOKE"))     # one meeting per split, a little of everything else
OUT = ROOT / ("data_pk_smoke" if SMOKE else "data_pk")
RAW = OUT / "raw"
AMI = "https://groups.inf.ed.ac.uk/ami"
FLIX = Path.home() / "Desktop/lipscribe_flix"
LIPS_CKPT = ROOT / "pretrained/vsr_trlrs2lrs3vox2avsp_base.pth"
MIN_FREE_GB = 8


def beat(msg: str = "") -> None:
    """Progress line, and the heartbeat the watchdog reads."""
    (ROOT / "logs/train/heartbeat").touch()
    if msg:
        print(f"{time.strftime('%F %T')} {msg}", flush=True)


def check_disk() -> None:
    free = shutil.disk_usage(OUT).free / 1e9
    if free < MIN_FREE_GB:
        raise SystemExit(f"stopping: only {free:.1f} GB free (need {MIN_FREE_GB})")


def fetch(url: str, dest: Path) -> bool:
    """Resumable download; False if the server does not have the file."""
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(20):
        p = subprocess.Popen(["curl", "-sL", "--fail", "-C", "-", "--speed-limit", "5000", "--speed-time", "60",
                              "-o", str(part), "-w", "%{http_code}", url], stdout=subprocess.PIPE, text=True)
        while p.poll() is None:          # curl itself gives up on a stalled transfer
            time.sleep(5)
            beat()
        code = p.stdout.read().strip()
        if p.returncode == 0:
            part.rename(dest)
            return True
        if code == "404":
            return False
        time.sleep(min(120, 15 * (attempt + 1)))
    raise RuntimeError(f"could not download {url}")


@contextlib.contextmanager
def unpacking(archive: Path):
    """A damaged archive is deleted, so that the next start downloads it again."""
    try:
        yield
    except (zipfile.BadZipFile, tarfile.ReadError, EOFError, zlib.error, gzip.BadGzipFile):
        archive.unlink(missing_ok=True)
        raise


def write_manifest(name: str, rows: list[dict]) -> None:
    tmp = OUT / f"{name}.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.rename(OUT / f"{name}.jsonl")


class LipEncoder:
    def __init__(self):
        import torch

        from lipscribe.data.dataset import collate
        from lipscribe.models.pretrained import V4VisualOnly
        self.torch, self.collate = torch, collate
        self.model = V4VisualOnly({"head": "avsr_ctc",
                                   "visual_encoder_cfg": {"checkpoint": str(LIPS_CKPT)}}).cuda().eval()

    def __call__(self, crops: np.ndarray, valid: np.ndarray) -> np.ndarray:
        torch = self.torch
        n = len(crops)
        b = self.collate([{"utt_id": "x", "speaker": "x", "video": crops, "video_valid": valid,
                           "audio": np.zeros(n * 640, np.float32), "snr_db": float("inf"), "text": "",
                           "target": np.zeros(0, dtype=np.int64)}])
        with torch.no_grad(), torch.autocast("cuda"):
            h = self.model.visual_encoder(b["video"].cuda(), b["lengths"].cuda())
        return h[0, :n].float().cpu().numpy().astype(np.float16)


def save_lips(enc: LipEncoder, crops, valid, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, feats=enc(crops, valid), valid=np.asarray(valid, bool))
    return str(path)


# ------------------------------------------------------------------ AMI

def speaker_job(job: dict) -> list[dict]:
    """One person in one meeting: cut audio and mouth crops for each stretch of speech (CPU)."""
    import av
    import cv2

    from lipscribe.app import realworld as rwm
    cv2.setNumThreads(1)
    lm = rwm.Landmarker(ROOT / "models/face_landmarker.task")
    audio, sr = sf.read(job["audio"], dtype="float32")
    assert sr == SR, (job["audio"], sr)
    spans = []
    for k, (start, end, text) in enumerate(job["segments"]):
        k0 = max(0, int((start - PAD) * FPS))
        n = int(round((end + PAD) * FPS)) - k0
        spans.append({"k": k, "k0": k0, "n": n, "text": text, "frames": []})
    want: dict[int, list[dict]] = {}
    for s in spans:
        for i in range(s["k0"], s["k0"] + s["n"]):
            want.setdefault(i, []).append(s)

    rows: list[dict] = []

    def finish(s: dict) -> None:
        a = audio[s["k0"] * 640:(s["k0"] + s["n"]) * 640]
        if len(a) < SR:
            return
        uid = f"{job['uid']}_{s['k']:04d}"
        wav = OUT / "ami/audio" / f"{uid}.flac"
        sf.write(wav, a, SR)
        crops_path = None
        frames = s.pop("frames")
        if len(frames) >= s["n"] * 0.9:
            frames = frames + [frames[-1]] * (s["n"] - len(frames))
            tr = rwm.track_face(frames, lm, strict=False)
            if tr.face_frac >= 0.5:
                crops_path = OUT / "raw/crops" / f"{uid}.npz"
                np.savez(crops_path, crops=tr.crops, valid=tr.valid)
        rows.append({"id": uid, "speaker": job["speaker"], "audio": str(wav), "crops": str(crops_path or ""),
                     "text": s["text"], "dur": round(len(a) / SR, 2)})

    done: set[int] = set()
    if job["video"]:
        with av.open(job["video"]) as c:
            stream = c.streams.video[0]
            last = max(want) if want else -1
            for i, frame in enumerate(c.decode(stream)):
                if i > last:
                    break
                for s in want.get(i, []):
                    s["frames"].append(frame.to_ndarray(format="rgb24"))
                    if i == s["k0"] + s["n"] - 1:
                        finish(s)
                        done.add(s["k"])
    for s in spans:                              # no video, or the video ended early
        if s["k"] not in done:
            finish(s)
    return rows


def ami_files(meeting: str, speakers: list[dict]) -> list[tuple[str, Path]]:
    base = f"{AMI}/AMICorpusMirror/amicorpus/{meeting}"
    out = []
    for sp in speakers:
        out.append((f"{base}/audio/{meeting}.Headset-{sp['channel']}.wav",
                    RAW / meeting / f"{meeting}.Headset-{sp['channel']}.wav"))
        out.append((f"{base}/video/{meeting}.{sp['camera']}.avi", RAW / meeting / f"{meeting}.{sp['camera']}.avi"))
    return out


def prepare_ami(enc: LipEncoder) -> None:
    ann = RAW / "ann"
    if not (ann / "corpusResources/meetings.xml").exists():
        beat("AMI annotations")
        fetch(f"{AMI}/AMICorpusAnnotations/ami_public_manual_1.6.2.zip", RAW / "ann.zip")
        with unpacking(RAW / "ann.zip"), zipfile.ZipFile(RAW / "ann.zip") as z:
            z.extractall(ann, [n for n in z.namelist() if n.startswith(("words/", "corpusResources/"))])
    speakers = {}
    for m in ET.parse(ann / "corpusResources/meetings.xml").getroot().iter("meeting"):
        speakers[m.get("observation")] = [
            {"agent": s.get("nxt_agent"), "channel": s.get("channel"), "camera": s.get("camera"),
             "name": s.get("global_name")} for s in m.findall("speaker")]
    (OUT / "ami/audio").mkdir(parents=True, exist_ok=True)
    (OUT / "ami/lips").mkdir(parents=True, exist_ok=True)
    (RAW / "crops").mkdir(parents=True, exist_ok=True)
    meetings = ami_meetings()
    if SMOKE:
        meetings = [next(x for x in meetings if x[1] == s) for s in ("train", "dev", "test")]
    todo = [(m, s) for m, s in meetings if not (OUT / "ami" / f"{m}.jsonl").exists()]

    def download(meeting: str) -> None:
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda f: fetch(*f), ami_files(meeting, speakers[meeting])))

    with ThreadPoolExecutor(1) as ahead, mp.get_context("spawn").Pool(4, maxtasksperchild=8) as pool:
        pending = {}
        for i, (meeting, split) in enumerate(todo):
            check_disk()
            for m, _ in todo[i:i + 2]:
                if m not in pending:
                    pending[m] = ahead.submit(download, m)
            pending.pop(meeting).result()
            jobs = []
            for sp in speakers[meeting]:
                words = ann / "words" / f"{meeting}.{sp['agent']}.words.xml"
                audio = RAW / meeting / f"{meeting}.Headset-{sp['channel']}.wav"
                video = RAW / meeting / f"{meeting}.{sp['camera']}.avi"
                if words.exists() and audio.exists():
                    jobs.append({"uid": f"{meeting}_{sp['agent']}", "speaker": sp["name"], "audio": str(audio),
                                 "video": str(video) if video.exists() else "",
                                 "segments": segment_words(read_words(words))})
            rows = [r for part in pool.map(speaker_job, jobs) for r in part]
            for r in rows:
                crops = r.pop("crops")
                r["lips"] = ""
                r["split"] = split
                if crops:
                    z = np.load(crops)
                    r["lips"] = save_lips(enc, z["crops"], z["valid"], OUT / "ami/lips" / f"{r['id']}.npz")
                    os.remove(crops)
                beat()
            write_manifest(f"ami/{meeting}", rows)
            shutil.rmtree(RAW / meeting, ignore_errors=True)
            beat(f"AMI {meeting} ({split}): {len(rows)} segments, {sum(bool(r['lips']) for r in rows)} with lips, "
                 f"{i + 1}/{len(todo)}")
    for split in ("train", "dev", "test"):
        rows = [json.loads(line) for m, s in meetings if s == split
                for line in (OUT / "ami" / f"{m}.jsonl").read_text().splitlines()]
        write_manifest(f"ami_{split}", rows)
        beat(f"ami_{split}: {len(rows)} segments, {sum(r['dur'] for r in rows) / 3600:.1f} h")


# ------------------------------------------------------------------ LibriSpeech

def prepare_libri() -> None:
    if (OUT / "libri_train.jsonl").exists():
        return
    check_disk()
    beat("LibriSpeech train-clean-100 (OpenSLR 12, 6.3 GB)")
    # the smoke run uses the 330 MB development set in place of the training set
    part = "dev-clean" if SMOKE else "train-clean-100"
    tar_path = RAW / f"{part}.tar.gz"
    if not fetch(f"https://www.openslr.org/resources/12/{part}.tar.gz", tar_path):
        raise RuntimeError("LibriSpeech archive not found")
    out = OUT / "libri"
    out.mkdir(parents=True, exist_ok=True)
    texts, rows, n = {}, [], 0
    with unpacking(tar_path), tarfile.open(tar_path) as tar:
        for m in tar:                                  # one pass: the archive is compressed
            name = Path(m.name).name
            if name.endswith(".trans.txt"):
                for line in tar.extractfile(m).read().decode().splitlines():
                    uid, text = line.split(" ", 1)
                    texts[uid] = clean_text(text)
            elif name.endswith(".flac"):
                (out / name).write_bytes(tar.extractfile(m).read())
                n += 1
                if n % 2000 == 0:
                    check_disk()
                    beat(f"LibriSpeech: {n} utterances unpacked")
                if SMOKE and n >= 400:
                    break
    for wav in sorted(out.glob("*.flac")):
        dur = sf.info(str(wav)).duration
        if wav.stem in texts and dur <= 17:
            rows.append({"id": wav.stem, "speaker": wav.stem.split("-")[0], "audio": str(wav), "lips": "",
                         "text": texts[wav.stem], "dur": round(dur, 2)})
    os.remove(tar_path)
    assert rows, "no LibriSpeech utterances with transcripts"
    write_manifest("libri_train", rows)
    beat(f"libri_train: {len(rows)} utterances")


# ------------------------------------------------------------------ room echoes

def prepare_rirs(n: int = 800) -> None:
    if (OUT / "rirs.jsonl").exists():
        return
    check_disk()
    beat("room impulse responses (OpenSLR 28)")
    fetch("https://www.openslr.org/resources/28/rirs_noises.zip", RAW / "rirs.zip")
    (OUT / "rirs").mkdir(parents=True, exist_ok=True)
    with unpacking(RAW / "rirs.zip"), zipfile.ZipFile(RAW / "rirs.zip") as z:
        names = [x for x in z.namelist() if x.endswith(".wav") and
                 ("simulated_rirs/smallroom" in x or "simulated_rirs/mediumroom" in x)]
        rows = []
        for k, name in enumerate(random.Random(0).sample(names, min(n, len(names)))):
            dest = OUT / "rirs" / f"{k:04d}.wav"
            dest.write_bytes(z.read(name))
            rows.append({"audio": str(dest)})
    os.remove(RAW / "rirs.zip")
    write_manifest("rirs", rows)


# ------------------------------------------------------------------ the existing film and TED clips

def prepare_eval(enc: LipEncoder) -> None:
    from lipscribe.data.dataset import GridDataset
    sets = {"film_val": ("data/flix_v4c/film_val.csv", "data/flix_v4c/splits.csv", "val"),
            "ted_val": ("data/flix_v5/ted_val.csv", "data/flix_v5/splits.csv", "val"),
            "film_test": ("data/flix_v4c/flix_test.csv", "data/flix_v4/splits.csv", "test"),
            "ted_test": ("data/flix_v5/ted_test.csv", "data/flix_v5/splits.csv", "test")}
    here = os.getcwd()
    for name, (man, splits, part) in sets.items():
        if (OUT / f"{name}.jsonl").exists():
            continue
        os.chdir(FLIX)                     # the manifests use paths relative to this folder
        try:
            d = GridDataset(man, splits, part, snr_db=float("inf"), noise_splits="Data/Noise_splits/splits.csv",
                            visual_augment=False)
            rows = []
            (OUT / name).mkdir(parents=True, exist_ok=True)
            for i in range(min(len(d), 30) if SMOKE else len(d)):
                it = d[i]
                uid = d.rows[i]["utt_id"]
                a = np.asarray(it["audio"], np.float32)
                a = a / max(1.0, float(np.abs(a).max()) * 1.001)
                wav = OUT / name / f"{uid}.flac"
                sf.write(wav, a, SR)
                lips = save_lips(enc, np.asarray(it["video"]), np.asarray(it["video_valid"]), OUT / name / f"{uid}.npz")
                rows.append({"id": uid, "speaker": d.rows[i].get("speaker", ""), "audio": str(wav), "lips": lips,
                             "text": clean_text(d.rows[i]["transcript"]), "dur": round(len(a) / SR, 2)})
                beat()
        finally:
            os.chdir(here)
        write_manifest(name, rows)
        beat(f"{name}: {len(rows)} clips")


def main() -> None:
    (ROOT / "logs/train").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    enc = LipEncoder()
    prepare_eval(enc)
    prepare_rirs()
    prepare_libri()
    prepare_ami(enc)
    shutil.rmtree(RAW, ignore_errors=True)
    (OUT / "DONE").touch()
    beat("data ready")


if __name__ == "__main__":
    main()
