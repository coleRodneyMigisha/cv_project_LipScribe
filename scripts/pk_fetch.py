"""Download the published lip-model weights. Resumable, checked, and safe to interrupt.

  python scripts/pk_fetch.py            # everything missing

Google Drive sometimes answers with a "Quota exceeded" web page and a success code, so each piece
is checked for type and length, and a file gets its final name only at its exact size and when it
opens as a PyTorch file. Exit code 75 means "try again later" (backend/run_all.py waits, then does).
Files copied into weights_inbox/ by hand are used instead of downloading.
"""
from __future__ import annotations

import fcntl
import http.client
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FILES = {
    "vsr_trlrs2lrs3vox2avsp_base.pth": ("1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_", 1001892616),
    "usr2_large.pth": ("1XDNLfZMv_nn8ALiFmDh3asrJKGC2uHs1", 4053942110),
    "usr2_huge.pth": ("1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y", 7597175714),
}
CHUNK = 32 << 20
LATER = 75


class Later(Exception):
    """A temporary refusal: quota, network or server trouble."""


class NoRoom(SystemExit):
    """The disk is too full for this file."""


def beat() -> None:
    p = ROOT / "logs/train/heartbeat"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()


def piece(url: str, start: int, end: int, total: int) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            kind, rng = r.headers.get("Content-Type", ""), r.headers.get("Content-Range", "")
            if r.status != 206 or "html" in kind.lower():
                raise Later(f"the server sent {kind or 'an unknown type'} (status {r.status}), not the file: "
                            "probably Google Drive's download quota")
            if rng != f"bytes {start}-{end}/{total}":
                raise SystemExit(f"the file on the server has changed: {rng}, expected {total} bytes in all")
            data = r.read(end - start + 2)        # one byte more than asked shows a wrong length
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
        raise Later(f"network: {e}") from e
    if len(data) != end - start + 1:
        raise Later(f"connection cut after {len(data)} bytes")
    return data


def looks_right(path: Path, total: int) -> bool:
    return path.is_file() and path.stat().st_size == total and zipfile.is_zipfile(path)


def fetch(name: str, url: str, total: int, folder: Path, tries: int = 6, wait: float = 10.0) -> None:
    dest, part = folder / name, folder / f"{name}.part"
    if looks_right(dest, total):
        return
    if dest.exists():                             # follow a link, never overwrite what it points at
        raise SystemExit(f"{dest} exists but is not the expected file ({total} bytes); move it away")
    inbox = ROOT / "weights_inbox" / name
    if looks_right(inbox, total):
        shutil.move(inbox, dest)
        print(f"{name}: taken from weights_inbox", flush=True)
        return
    with open(part, "ab") as held:                # two at once would mix their pieces
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Later(f"{name}: another download of it is running") from None
        download(name, url, total, folder, tries, wait)


def download(name: str, url: str, total: int, folder: Path, tries: int, wait: float) -> None:
    dest, part = folder / name, folder / f"{name}.part"
    have = part.stat().st_size
    if have > total:
        os.truncate(part, 0)
        have = 0
    free = shutil.disk_usage(folder).free
    if free < total - have + 5e9:
        raise NoRoom(f"{name}: needs {(total - have) / 1e9:.1f} GB plus 5 GB spare, {free / 1e9:.1f} GB free")
    failed = 0
    while have < total:
        try:
            data = piece(url, have, min(have + CHUNK, total) - 1, total)
        except Later as e:
            failed += 1
            print(f"{name}: {e} (try {failed} of {tries})", flush=True)
            if failed >= tries:
                raise
            beat()
            time.sleep(wait * failed)
            continue
        failed = 0
        with open(part, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        have += len(data)
        beat()
        if have == total or have // CHUNK % 16 == 0:
            print(f"{name}: {have / 1e9:.2f} of {total / 1e9:.2f} GB", flush=True)
    if not looks_right(part, total):
        part.unlink()
        raise Later(f"{name}: the finished file does not open; starting it again")
    part.rename(dest)
    print(f"{name}: complete", flush=True)


def main() -> int:
    folder = ROOT / "pretrained"
    folder.mkdir(exist_ok=True)
    waiting = []
    for name, (gid, total) in FILES.items():
        try:
            fetch(name, URL.format(gid), total, folder)
        except (Later, NoRoom) as e:
            waiting.append(f"{name}: {e}")
    if waiting:
        print("try again later:\n  " + "\n  ".join(waiting), flush=True)
        return LATER
    return 0


if __name__ == "__main__":
    sys.exit(main())
