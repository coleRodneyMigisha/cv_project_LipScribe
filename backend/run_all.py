#!/usr/bin/env python3
"""Run every Alienware job unattended: checks, training, comparisons, test, report.

  python3 backend/run_all.py start     begin (or go on); also installs the 5-minute cron entry
  python3 backend/run_all.py status    what is done, what is running, what is waiting
  python3 backend/run_all.py stop      stop and stay stopped until "start"
  python3 backend/run_all.py watch     what cron calls: starts the job again if it is not running

Normally started from the laptop with backend/alienware.sh. Standard library only.

* A step that fails is tried again after a pause, then given up; steps that do not need it go on.
* A step that must wait (busy GPU, no network, Google Drive's quota) lets the next one run first.
* A step that shows no progress for its stall time is ended and tried again.
* After a crash or a reboot cron starts the job again and every step resumes where it was.
* Only running time counts towards the 72-hour limit. The last hours are kept for the test and report.
"""
from __future__ import annotations

import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "logs/all"
STATE, HEART = S / "state.json", ROOT / "logs/train/heartbeat"
OLD = Path(os.environ.get("PK_OLD", Path.home() / "Desktop/lipscribe_parakeet"))   # the 9 December copy
H = 3600.0
LIMIT = 72 * H
RESERVE = 8 * H                    # of the limit, kept for the last steps
LATER = 75                         # a step's exit code for "try me again later"
LOG_MAX = 200 << 20                # bytes; a longer step log is cut down to its last tenth
TICK = float(os.environ.get("PK_TICK", 10))
PAUSES = [60, 300, 900, 1800]      # seconds before each new try
LONG_RUN = 0.5 * H                 # a try that lasted this long does not count as a quick failure
MAX_TRIES, MAX_STARTS, MAX_WAIT = 5, 15, 24 * H
MARK = f"# lipscribe run_all {ROOT}"

PY = [".venv/bin/python", "-u"]
# name, command, needs (must be done), after (must be over, whatever the result), GPU MiB, free disk GB, stall seconds
STAGES = [
    dict(name="check", cmd=PY + ["scripts/pk_check.py"], stall=900),
    dict(name="selftest", cmd=PY + ["scripts/pk_selftest.py"], needs=["check"], gpu=2500, stall=1800, tries=2),
    dict(name="data", cmd=PY + ["scripts/pk_data.py"], needs=["check"], after=["selftest"], gpu=2500, disk=10,
         stall=2700),
    dict(name="audio", cmd=PY + ["scripts/pk_train.py", "audio"], needs=["data"], gpu=5500, disk=5, stall=1800),
    dict(name="av", cmd=PY + ["scripts/pk_train.py", "av"], needs=["data"], after=["audio"], gpu=5500, disk=5,
         stall=1800),
    dict(name="weights", cmd=PY + ["scripts/pk_fetch.py"], needs=["check"], stall=1800),
    dict(name="crops", cmd=PY + ["scripts/pk_data.py", "crops"], needs=["data"], disk=10, stall=2700),
    dict(name="compare", cmd=PY + ["scripts/pk_lips.py", "compare"], needs=["crops"], after=["weights"], gpu=7000,
         stall=1800),
    dict(name="combine", cmd=PY + ["scripts/pk_lips.py", "combine"], needs=["data"], after=["audio", "av", "compare"],
         gpu=7000, stall=3600),
    dict(name="usr_features", cmd=PY + ["scripts/pk_data.py", "usr"], needs=["compare"], after=["combine"], gpu=5000,
         disk=10, stall=2700, when="usr"),
    dict(name="av_usr", cmd=PY + ["scripts/pk_train.py", "av_usr"], needs=["usr_features"], gpu=5500, disk=5, stall=1800),
    dict(name="combine_again", cmd=PY + ["scripts/pk_lips.py", "combine"], needs=["av_usr"], after=["combine"], gpu=7000,
         stall=3600),
    dict(name="test", cmd=PY + ["scripts/pk_lips.py", "test"], needs=["data"], after=["combine", "combine_again"],
         gpu=7000, stall=3600, last=True),
    dict(name="report", cmd=PY + ["scripts/pk_lips.py", "report"], after=["test", "selftest", "weights"], stall=900,
         last=True, always=True),
]
OVER = ("done", "failed", "skipped", "out of time")
FRESH = dict(status="waiting", quick=0, starts=0, active=0.0, not_before=0.0, waited=0.0, why="")


def say(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    try:
        S.mkdir(parents=True, exist_ok=True)
        with open(S / "run.log", "a") as f:
            f.write(line + "\n")
    except OSError as e:                       # a full disk must not end the run
        try:
            print(f"{line} (run.log: {e})", file=sys.stderr, flush=True)
        except OSError:                        # job.log is on the same disk
            pass


def fits(value, default) -> bool:
    if isinstance(default, str):
        return isinstance(value, str)
    return isinstance(value, (int, float)) and 0 <= value < 1e12      # not inf, nan or negative


def load() -> dict:
    """The saved state. Whatever in it cannot be used starts afresh, and the file is kept aside."""
    try:
        raw = STATE.read_bytes()
    except FileNotFoundError:
        raw = b"{}"
    try:
        st = json.loads(raw)
    except ValueError:
        st = None
    damaged = not isinstance(st, dict)
    st = {} if damaged else st
    if not fits(st.setdefault("active", 0.0), 0.0):
        st["active"], damaged = 0.0, True
    saved = st.get("stages", {})
    if not isinstance(saved, dict):
        saved, damaged = {}, True
    st["stages"] = {}
    for d in STAGES:
        s = saved.get(d["name"], {})
        if not isinstance(s, dict):
            s, damaged = {}, True
        for k, v in FRESH.items():
            if not fits(s.setdefault(k, v), v):
                s[k], damaged = v, True
        st["stages"][d["name"]] = s
    if damaged:
        say("state.json is damaged; a copy is in state.damaged")
        try:
            (S / "state.damaged").write_bytes(raw)
        except OSError:
            pass
    return st


def save(st: dict) -> None:
    try:
        S.mkdir(parents=True, exist_ok=True)
        tmp = STATE.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, STATE)
    except OSError as e:                       # go on from memory; the next save may work
        say(f"could not save the state: {e}")


def gpu_free() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30)
        return int(out.stdout.split()[0])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


def usr_won() -> bool:
    try:
        return bool(json.loads((ROOT / "runs_pk/lips/compare.json").read_text())["wins"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def changed(path: Path) -> tuple | None:
    """Differs whenever the file was written or touched. The clock's time is not used: it can jump."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def trim(log: Path) -> None:
    """A step that prints without end must not fill the disk. It writes in append mode, so it goes on."""
    try:
        if log.stat().st_size <= LOG_MAX:
            return
        with open(log, "rb") as f:
            f.seek(-(LOG_MAX // 10), os.SEEK_END)
            tail = f.read(LOG_MAX // 10)
        os.truncate(log, 0)
        with open(log, "ab") as f:
            f.write(tail)
    except OSError as e:
        say(f"could not shorten {log.name}: {e}")


def last_line(log: Path) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(max(0, log.stat().st_size - 4000))
            lines = [x.strip() for x in f.read(4000).decode(errors="replace").splitlines() if x.strip()]
        return lines[-1][:200] if lines else ""
    except FileNotFoundError:
        return ""


def end_group(pgid: int) -> None:
    """End a step with all its workers."""
    for sig, wait in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        until = time.monotonic() + wait
        while time.monotonic() < until:
            try:
                os.waitpid(-pgid, os.WNOHANG)
            except ChildProcessError:
                pass
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.2)


def end_leftover() -> None:
    """End whatever a step left behind: its runner was killed, or a worker made a session of its own.

    Two copies of a step would fight over the GPU and write the same files. Every process of a step
    carries PK_RUN_ALL, so none is missed and no one else's is touched.
    """
    mark = f"PK_RUN_ALL={ROOT}".encode()
    groups = set()
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if mark in (p / "environ").read_bytes().split(b"\0"):
                groups.add(os.getpgid(int(p.name)))
        except OSError:
            continue
    for pgid in groups - {os.getpgrp()}:
        say(f"ending leftover processes (group {pgid})")
        end_group(pgid)


def pick(st: dict, now: float) -> tuple[dict | None, bool]:
    """-> the next step to run, and whether every step is over."""
    status = {n: s["status"] for n, s in st["stages"].items()}
    open_ = False
    for d in STAGES:
        s = st["stages"][d["name"]]
        if s["status"] in OVER:
            continue
        missing = [n for n in d.get("needs", []) if status[n] in OVER and status[n] != "done"]
        # a training that ran out of time or failed late has still saved its best model
        missing = [n for n in missing if not (n in ("audio", "av", "av_usr") and (ROOT / f"runs_pk/{n}/best.pt").exists())]
        if missing:
            close(st, d, "skipped", f"needs {', '.join(missing)}")
            status[d["name"]] = "skipped"
            continue
        if any(status[n] not in OVER for n in d.get("needs", []) + d.get("after", [])):
            open_ = True
            continue
        if d.get("when") == "usr" and not usr_won():
            close(st, d, "skipped", "USR 2.0 did not win the comparison")
            status[d["name"]] = "skipped"
            continue
        if not d.get("always") and st["active"] >= (LIMIT if d.get("last") else LIMIT - RESERVE):
            close(st, d, "out of time", "the 72-hour limit")
            status[d["name"]] = "out of time"
            continue
        open_ = True
        if s["not_before"] <= now or s["not_before"] - now > PAUSES[-1]:     # the second: the clock went back
            return d, False
    return None, not open_


def close(st: dict, d: dict, status: str, why: str = "") -> None:
    s = st["stages"][d["name"]]
    s["status"], s["why"] = status, why
    say(f"{d['name']}: {status}{' (' + why + ')' if why else ''}")
    save(st)


def later(st: dict, d: dict, why: str, pause: float) -> None:
    """Not the step's fault: come back to it, for up to a day."""
    s = st["stages"][d["name"]]
    s["waited"] += pause
    if s["waited"] > MAX_WAIT:
        close(st, d, "failed", f"gave up after a day: {why}")
        return
    s["status"], s["why"], s["not_before"] = "waiting", why, time.time() + pause
    say(f"{d['name']}: waiting, {why}")
    save(st)


def run_stage(st: dict, d: dict) -> None:
    s, log = st["stages"][d["name"]], S / f"{d['name']}.log"
    if s["starts"] >= MAX_STARTS:              # it keeps taking the runner or the machine down
        close(st, d, "failed", f"started {s['starts']} times without finishing")
        return
    if d.get("disk"):
        gb = shutil.disk_usage(ROOT).free / 1e9
        if gb < d["disk"]:
            later(st, d, f"free disk space: {gb:.0f} GB, needs {d['disk']}", 300)
            return
    if d.get("gpu") and not os.environ.get("PK_NO_GPU"):
        mb = gpu_free()
        if mb is None or mb < d["gpu"]:
            later(st, d, f"GPU memory free: {mb if mb is not None else 'unreadable'} MiB, needs {d['gpu']}", 300)
            return
    env = dict(os.environ, PYTHONPATH=".:asr_pkgs", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PK_RUN_ALL=str(ROOT))
    s.update(status="running", why="", starts=s["starts"] + 1)
    save(st)                                   # before it runs: the start counts even if we die now
    say(f"{d['name']}: started (try {s['starts']})")
    try:
        HEART.parent.mkdir(parents=True, exist_ok=True)
        HEART.touch()
        with open(log, "ab", buffering=0) as out:
            out.write(f"\n===== {time.strftime('%F %T')} try {s['starts']}\n".encode())
    except OSError as e:                       # a full disk is not the step's fault
        s["starts"] -= 1
        later(st, d, f"cannot write its log: {e}", 300)
        return
    began, stalled, late, halted = time.monotonic(), False, False, False
    with open(log, "a") as out:
        try:
            p = subprocess.Popen(d["cmd"], cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            close(st, d, "failed", f"could not start: {e}")
            return
        mark = saved = fresh = began
        seen = None
        limit = LIMIT if d.get("last") else LIMIT - RESERVE
        while p.poll() is None:
            time.sleep(min(TICK, 1) if time.monotonic() - began < 60 else TICK)
            now = time.monotonic()
            st["active"] += now - mark
            s["active"] += now - mark
            mark = now
            if now - saved > 30:
                save(st)
                saved = now
            stamp = changed(HEART), changed(log)
            if stamp != seen:
                seen, fresh = stamp, now
            trim(log)
            halted = (S / "stopped").exists()
            stalled = now - fresh > d["stall"]
            late = st["active"] > limit and not d.get("always")
            if halted or stalled or late:
                end_group(p.pid)
                break
        code = p.wait()
        end_group(p.pid)                      # data workers that outlived the step
    end_leftover()
    trim(log)
    ran = time.monotonic() - began
    if ran > 2 * LONG_RUN:
        s["waited"] = 0.0                      # it got somewhere: the day of waiting starts again
    if halted:
        s.update(status="waiting", why="stopped by hand", starts=s["starts"] - 1)
        save(st)
        return
    if late:
        close(st, d, "out of time", "the 72-hour limit")
        return
    if code == 0 and not stalled:
        close(st, d, "done")
        return
    if code == LATER and not stalled:
        s["starts"] -= 1
        later(st, d, last_line(log), 1800)
        return
    s["quick"] = 1 if ran > LONG_RUN else s["quick"] + 1
    why = f"no progress for {d['stall'] // 60} minutes" if stalled else f"exit code {code}: {last_line(log)}"
    if s["quick"] >= d.get("tries", MAX_TRIES) or s["starts"] >= MAX_STARTS:
        close(st, d, "failed", why)
        return
    pause = PAUSES[min(s["quick"] - 1, len(PAUSES) - 1)] * float(os.environ.get("PK_PAUSE", 1))
    s.update(status="waiting", why=why, not_before=time.time() + pause)
    say(f"{d['name']}: {why}; again in {pause:.0f} s")
    save(st)


# ------------------------------------------------------------------ the other jobs on this machine

def old(script: str, *args: str) -> None:
    path = OLD / "backend" / script
    if path.is_file() and OLD.resolve() != ROOT:
        try:
            subprocess.run(["bash", str(path), *args], cwd=OLD, timeout=180, stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except subprocess.TimeoutExpired:
            say(f"{script} {' '.join(args)} took too long")


def switch(script: str, word: str, logs: str) -> bool:
    """An old watchdog's "stop" or "start", tried until it takes.

    It does nothing, and still exits 0, while its own periodic check holds its lock.
    """
    flag, busy = OLD / logs / "disabled", OLD / logs / "lock"
    for _ in range(30):
        old(script, word)
        if not busy.exists() or flag.exists() == (word == "stop"):
            return True
        time.sleep(2)
    say(f"{script} {word} did not take")
    return False


def make_room() -> None:
    """Take over from the 9 December training and pause the private demo. The public demo is left alone."""
    if (OLD / "backend/run_train.sh").is_file():
        switch("run_train.sh", "stop", "logs/train")
    note = S / "demo_paused"
    if (OLD / "backend/run_private.sh").is_file() and not (OLD / "logs/private/disabled").exists():
        if note.exists() and not (OLD / "logs/private/lock").exists():
            return                             # noted, and this copy of the script leaves no trace of it
        note.touch()                           # written first: a crash here must still bring the demo back
        if switch("run_private.sh", "stop", "logs/private"):
            say("private demo paused")


def give_back() -> None:
    note = S / "demo_paused"
    if note.exists() and switch("run_private.sh", "start", "logs/private"):
        note.unlink(missing_ok=True)
        say("private demo started again")


def cron(on: bool) -> None:
    if os.environ.get("PK_NO_CRON"):
        return
    got = subprocess.run(["crontab", "-l"], capture_output=True)      # bytes: others' lines stay as they are
    error = got.stderr.decode(errors="replace").strip()
    if got.returncode and "no crontab" not in error.lower():
        raise SystemExit(f"cannot read the crontab, so it is not changed: {error}")
    before = got.stdout if got.returncode == 0 else b""
    lines = before.split(b"\n")
    if not lines[-1]:
        lines.pop()
    lines = [x for x in lines if not x.endswith(os.fsencode(MARK))]
    if on:
        lines.append(os.fsencode(f"*/5 * * * * {shutil.which('python3') or '/usr/bin/python3'} "
                                 f"'{ROOT}/backend/run_all.py' watch >/dev/null 2>&1 {MARK}"))
    after = b"".join(x + b"\n" for x in lines)
    if after != before:
        if before:
            (S / f"crontab.{time.strftime('%Y%m%d-%H%M%S')}").write_bytes(before)
        subprocess.run(["crontab", "-"], input=after, check=True)


# ------------------------------------------------------------------ commands

def lock():
    S.mkdir(parents=True, exist_ok=True)
    f = open(S / "lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def job() -> None:
    held = lock()
    if held is None:
        return
    st = load()
    end_leftover()
    for s in st["stages"].values():
        if s["status"] == "running":            # cut off by a crash or a reboot
            s["status"] = "waiting"
    save(st)
    make_room()
    while not (S / "stopped").exists():
        d, over = pick(st, time.time())
        if over:
            (S / "finished").touch()
            say("everything is over; see runs_pk/REPORT.md")
            break
        if d is None:
            time.sleep(TICK)
        else:
            run_stage(st, d)
    give_back()
    if (S / "finished").exists() and not (S / "demo_paused").exists():
        cron(False)


def watch() -> None:
    if (S / "stopped").exists():
        return
    if (S / "finished").exists():               # cut off, or refused, while tidying up
        if (held := lock()) is not None:
            give_back()
            if not (S / "demo_paused").exists():
                cron(False)
            held.close()
        return
    held = lock()
    if held is None:
        return                                  # the job is running
    held.close()
    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "job"], cwd=ROOT, start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=open(S / "job.log", "a"), stderr=subprocess.STDOUT)


def start() -> None:
    S.mkdir(parents=True, exist_ok=True)
    st = load()
    held = lock()
    if held is not None:                        # not running: give failed steps a new chance
        held.close()
        for d in STAGES:
            s = st["stages"][d["name"]]
            if s["status"] in ("failed", "skipped") or (s["status"] == "waiting" and s["not_before"]):
                s.update(status="waiting", quick=0, starts=0, not_before=0.0, waited=0.0, why="")
        if any(s["status"] not in OVER for s in st["stages"].values()):
            if (S / "finished").exists():
                st["stages"]["report"].update(status="waiting")
            (S / "finished").unlink(missing_ok=True)
        save(st)
    (S / "stopped").unlink(missing_ok=True)
    if (S / "finished").exists():
        print("already finished: see runs_pk/REPORT.md")
        return
    cron(True)
    watch()
    print("started")


def stop() -> None:
    S.mkdir(parents=True, exist_ok=True)
    (S / "stopped").touch()
    cron(False)
    for _ in range(90):
        held = lock()
        if held is not None:
            end_leftover()                      # the step of a runner that was killed
            give_back()
            held.close()
            if (S / "demo_paused").exists():
                print("the private demo could not be started again; run stop once more")
            print("stopped; progress is kept")
            return
        time.sleep(1)
    sys.exit("still stopping; try again in a minute")


def status() -> None:
    st = load()
    held = lock()
    running = held is None
    if held:
        held.close()
    word = "finished" if (S / "finished").exists() else "stopped by hand" if (S / "stopped").exists() else \
        "running" if running else "not running (cron starts it within 5 minutes)"
    print(f"{word}; {st['active'] / H:.1f} of {LIMIT / H:.0f} hours used")
    for n, s in st["stages"].items():
        print(f"  {n:14} {s['status']:12} {s['active'] / H:5.1f} h  {s['why'][:150]}")
        if s["status"] == "running":
            print(f"  {'':14} {last_line(S / (n + '.log'))[:180]}")


if __name__ == "__main__":
    commands = {"start": start, "stop": stop, "status": status, "watch": watch, "job": job}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
