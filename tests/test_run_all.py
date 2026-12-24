"""backend/run_all.py with made-up steps: failures, waits, hangs, kills, reboots, the time limit, cron."""
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="uses /proc and flock")


class Box:
    """A copy of the runner in a temporary folder, with its own steps and a fake crontab."""

    def __init__(self, tmp: Path, stages: str, **env):
        self.root = tmp / "run here"                     # a space in the path must not matter
        (self.root / "backend").mkdir(parents=True)
        (self.root / "work").mkdir()
        code = (REPO / "backend/run_all.py").read_text()
        code, n = re.subn(r"^STAGES = \[.*?^\]$", lambda _: "STAGES = [" + stages + "]", code, flags=re.S | re.M)
        assert n == 1
        self.script = self.root / "backend/run_all.py"
        self.script.write_text(code)
        bin_ = tmp / "bin"
        bin_.mkdir()
        self.tab = tmp / "crontab.txt"
        self.tab.write_text("*/5 * * * * someone elses job\n")
        fake = bin_ / "crontab"
        fake.write_text(f'#!/bin/sh\nif [ "$1" = "-l" ]; then cat "{self.tab}"; else cat > "{self.tab}"; fi\n')
        fake.chmod(0o755)
        smi = bin_ / "nvidia-smi"
        smi.write_text(f'#!/bin/sh\ncat "{tmp}/gpu" 2>/dev/null || echo 9000\n')
        smi.chmod(0o755)
        self.old = tmp / "old"
        self.env = dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}", PK_TICK="0.2", PK_PAUSE="0.005",
                        PK_OLD=str(self.old), **env)

    def __call__(self, cmd: str):
        return subprocess.run([sys.executable, str(self.script), cmd], env=self.env, capture_output=True, text=True,
                              timeout=60)

    def state(self) -> dict:
        return json.loads((self.root / "logs/all/state.json").read_text())

    def result(self, name: str) -> str:
        return self.state()["stages"][name]["status"]

    def until(self, test, limit: float = 30) -> None:
        end = time.time() + limit
        while time.time() < end:
            try:
                if test():
                    return
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(0.05)
        log = self.root / "logs/all/run.log"
        raise AssertionError(log.read_text() if log.exists() else "nothing was logged")

    def finished(self) -> bool:
        return (self.root / "logs/all/finished").exists()


@pytest.fixture
def box(tmp_path):
    made = []

    def make(stages, **env):
        made.append(Box(tmp_path, stages, **env))
        return made[-1]
    yield make
    for b in made:
        b("stop")


def sh(name: str, script: str, **more) -> str:
    return repr(dict(dict(name=name, cmd=["bash", "-c", script], stall=60), **more)) + ", "


def test_a_failed_step_is_retried_then_only_its_dependants_are_skipped(box):
    b = box(sh("good", "echo x >> work/good") + sh("flaky", "echo x >> work/f; [ $(wc -l < work/f) -ge 3 ]") +
            sh("bad", "echo x >> work/bad; echo why it broke; exit 3") + sh("child", "touch work/child", needs=["bad"]) +
            sh("other", "touch work/other", after=["bad"]) + sh("report", "touch work/report", after=["child"], always=True))
    assert "started" in b("start").stdout
    b.until(b.finished)
    got = {n: s["status"] for n, s in b.state()["stages"].items()}
    assert got == {"good": "done", "flaky": "done", "bad": "failed", "child": "skipped", "other": "done", "report": "done"}
    assert (b.root / "work/bad").read_text().count("x") == 5 and (b.root / "work/good").read_text().count("x") == 1
    assert "why it broke" in b.state()["stages"]["bad"]["why"]
    assert not (b.root / "work/child").exists()
    assert b.tab.read_text() == "*/5 * * * * someone elses job\n"        # its own entry is gone, the other is kept


def test_waiting_steps_let_others_run_and_come_back(box, tmp_path):
    (tmp_path / "gpu").write_text("100\n")
    b = box(sh("later", "test -f work/now || { echo quota; exit 75; }") + sh("gpu", "touch work/gpu", gpu=5000) +
            sh("cpu", "touch work/cpu"))
    b("start")
    b.until(lambda: b.result("cpu") == "done")
    s = b.state()["stages"]
    assert s["later"]["status"] == s["gpu"]["status"] == "waiting" and "quota" in s["later"]["why"]
    assert not (b.root / "work/gpu").exists()
    assert "run_all.py' watch" in b.tab.read_text() and "someone elses job" in b.tab.read_text()
    b("stop")
    (tmp_path / "gpu").write_text("9000\n")
    (b.root / "work/now").touch()
    b("start")
    b.until(b.finished)
    assert b.result("later") == b.result("gpu") == "done"


def test_a_hanging_step_is_ended_with_its_workers(box):
    b = box(sh("hang", "sleep 300 & echo $! > work/worker; [ -f work/again ] && { kill %1; exit 0; }; touch work/again; wait",
               stall=2))
    b("start")
    b.until(lambda: (b.root / "work/worker").read_text().strip())
    first = int((b.root / "work/worker").read_text())
    b.until(b.finished)
    assert b.result("hang") == "done" and not Path(f"/proc/{first}").exists()
    assert "no progress" in (b.root / "logs/all/run.log").read_text()


def job_pid(b) -> int:
    out = subprocess.run(["pgrep", "-f", f"{b.script} job"], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else 0


def test_killed_runner_is_started_again_by_cron_without_running_a_step_twice(box):
    b = box(sh("one", "echo x >> work/one") + sh("long", "echo $$ >> work/pids; [ -f work/go ] || exec sleep 300"))
    b("start")
    b.until(lambda: (b.root / "work/pids").read_text())
    step = int((b.root / "work/pids").read_text())
    b("watch")                                           # already running: nothing happens
    time.sleep(0.5)
    assert len((b.root / "work/pids").read_text().split()) == 1
    os.kill(job_pid(b), signal.SIGKILL)
    b.until(lambda: not job_pid(b))
    assert Path(f"/proc/{step}").exists()                # the step outlived its runner
    (b.root / "work/go").touch()
    b("watch")
    b.until(b.finished)
    assert not Path(f"/proc/{step}").exists()
    assert (b.root / "work/one").read_text() == "x\n" and b.result("long") == "done"


def test_a_damaged_state_file_does_not_stop_the_run(box):
    b = box(sh("one", "echo x >> work/one"))
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/state.json").write_text('{"stages": {"one"')
    b("start")
    b.until(b.finished)
    assert b.result("one") == "done"


def test_stop_keeps_progress_and_start_goes_on(box):
    b = box(sh("one", "echo x >> work/one") + sh("two", "touch work/two; [ -f work/go ] || sleep 300"))
    b("start")
    b.until(lambda: (b.root / "work/two").exists())
    assert "progress is kept" in b("stop").stdout and "run_all" not in b.tab.read_text()
    b("watch")                                           # stopped by hand: cron must not start it
    time.sleep(0.5)
    assert not job_pid(b) and "stopped by hand" in b("status").stdout
    (b.root / "work/go").touch()
    b("start")
    b.until(b.finished)
    assert (b.root / "work/one").read_text() == "x\n"


def test_time_limit_ends_training_but_keeps_the_report(box):
    b = box(sh("train", "touch work/t; sleep 300") + sh("next", "touch work/next", after=["train"]) +
            sh("report", "touch work/report", after=["next"], last=True, always=True))
    b.script.write_text(b.script.read_text().replace("LIMIT = 72 * H", "LIMIT = 6.0").replace("RESERVE = 8 * H", "RESERVE = 4.0"))
    b("start")
    b.until(b.finished)
    assert [b.result(n) for n in ("train", "next", "report")] == ["out of time", "out of time", "done"]
    assert not (b.root / "work/next").exists()


def test_old_training_is_stopped_and_the_private_demo_comes_back(box):
    b = box(sh("one", "touch work/one; until [ -f work/go ]; do sleep 0.1; done"))
    (b.old / "backend").mkdir(parents=True)
    for name in ("run_train.sh", "run_private.sh"):
        (b.old / "backend" / name).write_text(f'echo "{name} $1" >> calls\n')
    calls = b.old / "calls"
    b("start")
    b.until(lambda: (b.root / "work/one").exists())
    assert calls.read_text().split("\n")[:2] == ["run_train.sh stop", "run_private.sh stop"]
    os.kill(job_pid(b), signal.SIGKILL)                  # a crash must not lose the demo
    b.until(lambda: not job_pid(b))
    (b.root / "work/go").touch()
    b("watch")
    b.until(b.finished)
    b.until(lambda: calls.read_text().rstrip().endswith("run_private.sh start"))
    assert calls.read_text().count("run_private.sh stop") == 1


def test_a_demo_that_was_off_stays_off(box):
    b = box(sh("one", "true"))
    (b.old / "backend").mkdir(parents=True)
    (b.old / "logs/private").mkdir(parents=True)
    (b.old / "logs/private/disabled").touch()
    (b.old / "backend/run_private.sh").write_text('echo "$1" >> calls\n')
    b("start")
    b.until(b.finished)
    assert not (b.old / "calls").exists()


def test_the_real_plan_is_sound():
    sys.path.insert(0, str(REPO / "backend"))
    try:
        import run_all
    finally:
        sys.path.pop(0)
    seen = []
    for d in run_all.STAGES:
        for n in d.get("needs", []) + d.get("after", []):
            assert n in seen, f"{d['name']} waits for {n}, which comes later or does not exist"
        assert (REPO / d["cmd"][2]).is_file()
        seen.append(d["name"])
    assert seen[-1] == "report"
