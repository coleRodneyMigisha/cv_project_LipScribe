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
        raise AssertionError(log.open().read(20000) if log.exists() else "nothing was logged")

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
    b.until(lambda: b.tab.read_text() == "*/5 * * * * someone elses job\n")   # its own entry goes, the other stays


def test_a_runner_killed_just_after_finishing_still_takes_its_cron_entry_away(box):
    b = box(sh("one", "true"))
    before = b.tab.read_text()
    b("start")
    b.until(lambda: b.finished() and b.tab.read_text() == before)
    b.tab.write_text(before + f"*/5 * * * * x watch # lipscribe run_all {b.root}\n")      # as if it was cut off
    b("watch")
    assert b.tab.read_text() == before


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


def test_on_a_full_disk_the_run_waits_and_then_goes_on(box):
    b = box(sh("one", "touch work/one") + sh("child", "touch work/child", needs=["one"]))
    logs = b.root / "logs/all"
    logs.mkdir(parents=True)
    full = [logs / n for n in ("run.log", "job.log", "one.log", "state.tmp")]
    for f in full:
        os.symlink("/dev/full", f)
    b("start")
    time.sleep(3)
    assert job_pid(b), "the runner died"
    assert not (logs / "finished").exists() and not (b.root / "work/one").exists()
    for f in full:
        f.unlink()
    b("stop")
    b("start")
    b.until(b.finished)
    assert b.result("one") == b.result("child") == "done"


def test_an_endless_log_is_read_only_in_part(box):
    """/dev/full gives zeros for ever: reading "the rest" of it once used up the laptop's memory."""
    import resource
    b = box(sh("one", "true"))
    (b.root / "logs/all").mkdir(parents=True)
    os.symlink("/dev/full", b.root / "logs/all/one.log")
    code = f"import sys; sys.path.insert(0, {str(b.root / 'backend')!r}); import run_all as r; r.last_line(r.S / 'one.log')"
    cap = 500 << 20
    subprocess.run([sys.executable, "-c", code], env=b.env, check=True, timeout=20,
                   preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (cap, cap)))


@pytest.mark.parametrize("junk", ['{"active": 1e999}', '{"active": -5}', '{"stages": {"one": {"not_before": 1e999}}}'])
def test_impossible_numbers_in_the_state_do_not_stop_the_run(box, junk):
    b = box(sh("one", "true"))
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/state.json").write_text(junk)
    b("start")
    b.until(b.finished)
    assert b.result("one") == "done"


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


# ------------------------------------------------------------------ attacks on the unattended run

def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1][0] != "Z"
    except OSError:
        return False


def kill_runner(b) -> None:
    os.kill(job_pid(b), signal.SIGKILL)
    b.until(lambda: not job_pid(b))


def patch(b, old: str, new: str) -> None:
    text = b.script.read_text()
    assert old in text
    b.script.write_text(text.replace(old, new))


LONG = "echo $$ >> work/pids; [ -f work/go ] || exec sleep 60"


def test_a_step_the_runner_never_wrote_down_is_still_ended(box):
    b = box(sh("long", LONG))
    b("start")
    b.until(lambda: (b.root / "work/pids").read_text())
    step = int((b.root / "work/pids").read_text())
    kill_runner(b)
    state = b.state()
    state.pop("child", None)                             # killed between starting the step and saving it
    (b.root / "logs/all/state.json").write_text(json.dumps(state))
    (b.root / "work/go").touch()
    b("watch")
    b.until(b.finished)
    assert not alive(step)


def test_stop_also_ends_a_step_whose_runner_was_killed(box):
    b = box(sh("long", LONG))
    b("start")
    b.until(lambda: (b.root / "work/pids").read_text())
    step = int((b.root / "work/pids").read_text())
    kill_runner(b)
    assert "progress is kept" in b("stop").stdout
    assert not alive(step)


def test_a_worker_that_left_the_group_does_not_outlive_its_step(box):
    b = box(sh("daemon", "setsid sleep 60 > /dev/null 2>&1 & echo $! > work/worker"))
    b("start")
    b.until(b.finished)
    assert not alive(int((b.root / "work/worker").read_text()))


@pytest.mark.parametrize("junk", [b"[]", b"null", b'{"stages": []}', b'{"stages": {"one": 3}, "active": "x"}',
                                  b"\xff\xfe\0", b'{"stages": {"one": {"starts": "many"}}}'])
def test_a_foreign_state_file_does_not_stop_the_run(box, junk):
    b = box(sh("one", "echo x >> work/one"))
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/state.json").write_bytes(junk)
    assert "started" in b("start").stdout
    b.until(b.finished, 15)
    assert b.result("one") == "done"
    assert (b.root / "logs/all/state.damaged").read_bytes() == junk


@pytest.mark.parametrize("junk", ["[]", "null", '"x"', "{", "{}"])
def test_a_damaged_comparison_result_does_not_crash_the_runner(box, junk):
    b = box(sh("usr", "touch work/usr", when="usr"))
    (b.root / "runs_pk/lips").mkdir(parents=True)
    (b.root / "runs_pk/lips/compare.json").write_text(junk)
    b("start")
    b.until(b.finished, 15)
    assert b.result("usr") == "skipped"


@pytest.mark.parametrize("name", ["state.tmp", "run.log"])
def test_a_record_that_cannot_be_written_does_not_stop_the_run(box, name):
    b = box(sh("one", "touch work/one") + sh("two", "touch work/two"))
    (b.root / "logs/all" / name).mkdir(parents=True)       # as a full disk: the write raises
    b("start")
    b.until(b.finished, 15)
    assert (b.root / "work/two").exists()


def test_a_heartbeat_from_the_future_does_not_hide_a_hang(box):
    b = box(sh("hang", "[ -f work/again ] && exit 0; touch work/again; touch -d '+1 day' logs/train/heartbeat; exec sleep 60",
               stall=2))
    b("start")
    b.until(b.finished, 20)
    assert "no progress" in (b.root / "logs/all/run.log").read_text()


def test_a_removed_heartbeat_does_not_crash_the_runner(box):
    b = box(sh("one", "rm -f logs/train/heartbeat; sleep 1; touch work/one"))
    b("start")
    b.until(b.finished, 15)
    assert b.result("one") == "done" and "started (try 2)" not in (b.root / "logs/all/run.log").read_text()


def test_a_pause_set_before_the_clock_went_back_ends(box):
    b = box(sh("one", "touch work/one"))
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/state.json").write_text(json.dumps(
        {"stages": {"one": {"status": "waiting", "not_before": time.time() + 1e7}}}))
    b("watch")
    b.until(b.finished, 15)


def test_a_step_that_keeps_taking_the_runner_down_is_given_up(box):
    b = box(sh("boom", "echo x >> work/boom; kill -9 $PPID") + sh("other", "touch work/other"))
    b("start")
    for _ in range(25):
        if b.finished():
            break
        b("watch")
        time.sleep(0.5)
    b.until(b.finished, 5)
    assert b.result("boom") == "failed" and b.result("other") == "done"
    assert (b.root / "work/boom").read_text().count("x") == 15


def test_a_flood_of_output_does_not_fill_the_disk(box):
    b = box(sh("loud", "head -c 3000000 /dev/zero | tr '\\0' a; echo; sleep 2; echo the end"))
    if "LOG_MAX" in b.script.read_text():
        patch(b, "LOG_MAX = 200 << 20", "LOG_MAX = 1 << 20")
    b("start")
    b.until(b.finished)
    log = b.root / "logs/all/loud.log"
    assert log.stat().st_size < 1 << 20 and "the end" in log.read_text(errors="replace")


def test_a_step_waits_for_disk_space_instead_of_failing(box):
    b = box(sh("big", "touch work/big", disk=10**7) + sh("small", "touch work/small"))
    b("start")
    b.until(lambda: b.result("small") == "done")
    s = b.state()["stages"]["big"]
    assert s["status"] == "waiting" and "disk" in s["why"] and not (b.root / "work/big").exists()


def test_a_long_try_forgets_the_earlier_waiting(box):
    b = box(sh("dl", "[ -f work/b ] && exit 0; [ -f work/a ] && { touch work/b; sleep 2; echo quota; exit 75; }; "
               "touch work/a; echo quota; exit 75"))
    patch(b, "MAX_WAIT = 5, 15, 24 * H", "MAX_WAIT = 5, 15, 2000.0")
    patch(b, "LONG_RUN = 0.5 * H", "LONG_RUN = 0.5")
    patch(b, "last_line(log), 1800)", "last_line(log), 1.5)")
    patch(b, 's["waited"] += pause', 's["waited"] += 1500')
    b("start")
    b.until(b.finished)
    assert b.result("dl") == "done"


def test_other_cron_lines_are_kept_byte_for_byte(box):
    b = box(sh("one", "true"))
    theirs = b"# caf\xe9\n*/5 * * * * printf 'a\x0cb\\%s'\n\n@reboot x\n"
    b.tab.write_bytes(theirs)
    assert "started" in b("start").stdout
    b.until(b.finished)
    b.until(lambda: not job_pid(b))
    assert b.tab.read_bytes() == theirs


def private_demo(b) -> Path:
    """The real run_private.sh in the old copy, with a pretend server."""
    (b.old / "backend").mkdir(parents=True)
    (b.old / "logs/private").mkdir(parents=True)
    (b.old / "backend/run_private.sh").write_text((REPO / "backend/run_private.sh").read_text())
    b.env.update(PRIVATE_CMD="sleep 60", MIN_FREE_MB="0", PRIVATE_PORT="1")
    return b.old / "logs/private"


def hold(lock: Path, seconds: float) -> subprocess.Popen:
    """The demo's own watchdog is busy for a moment."""
    p = subprocess.Popen(["flock", str(lock), "sleep", str(seconds)])
    time.sleep(0.3)
    return p


def test_a_busy_demo_watchdog_does_not_leave_the_demo_running_or_off(box):
    b = box(sh("one", "touch work/one; until [ -f work/go ]; do sleep 0.1; done"))
    s = private_demo(b)
    try:
        busy = hold(s / "lock", 4)
        b("start")
        b.until(lambda: (b.root / "work/one").exists())
        assert (s / "disabled").exists()                 # really paused
        busy.wait()
        busy = hold(s / "lock", 4)
        (b.root / "work/go").touch()
        b.until(b.finished)
        b.until(lambda: not job_pid(b))
        busy.wait()
        assert not (s / "disabled").exists()             # really given back
    finally:
        if (s / "pid").exists() and alive(int((s / "pid").read_text())):
            os.kill(int((s / "pid").read_text()), signal.SIGKILL)


def test_a_demo_left_paused_after_the_end_is_given_back_by_cron(box):
    b = box(sh("one", "true"))
    (b.old / "backend").mkdir(parents=True)
    (b.old / "backend/run_private.sh").write_text('echo "$1" >> calls\n')
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/finished").touch()               # power went between the end and giving it back
    (b.root / "logs/all/demo_paused").touch()
    b("watch")
    assert (b.old / "calls").read_text() == "start\n" and not (b.root / "logs/all/demo_paused").exists()


def test_a_pause_that_was_noted_but_not_done_is_done(box):
    b = box(sh("one", "true"))
    (b.old / "backend").mkdir(parents=True)
    (b.old / "backend/run_private.sh").write_text(
        'echo "$1" >> calls; if [ $1 = stop ]; then touch logs/private/disabled; else rm -f logs/private/disabled; fi\n')
    (b.root / "logs/all").mkdir(parents=True)
    (b.root / "logs/all/demo_paused").touch()            # killed between the note and the stop
    (b.old / "logs/private").mkdir(parents=True)
    (b.old / "logs/private/lock").touch()                # left by the demo's own watchdog
    b("start")
    b.until(b.finished)
    b.until(lambda: not job_pid(b))
    assert (b.old / "calls").read_text() == "stop\nstart\n"


@pytest.mark.parametrize("history", ['{"step": 1, "lo{"step": 2}\n{"step": 3}\n', "3}\n[1]}\n", '{"a": 1}\n'])
def test_a_torn_training_history_does_not_fail_the_first_check(tmp_path, monkeypatch, history):
    import importlib.util
    import types
    spec = importlib.util.spec_from_file_location("pk_check", REPO / "scripts/pk_check.py")
    check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check)
    cuda = types.SimpleNamespace(is_available=lambda: False)
    fake = types.ModuleType("lipscribe.data.dataset")
    fake.read_noise_pool = lambda *a: ["run"]
    auto = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoConfig=auto, AutoProcessor=auto))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(sys.modules, "lipscribe", types.ModuleType("lipscribe"))
    monkeypatch.setitem(sys.modules, "lipscribe.data", types.ModuleType("lipscribe.data"))
    monkeypatch.setitem(sys.modules, "lipscribe.data.dataset", fake)
    for name, value in dict(ROOT=tmp_path, MODULES=[], FILES=[], SITES=[], need_gb=lambda: 0).items():
        monkeypatch.setattr(check, name, value)
    (tmp_path / "run").touch()
    (tmp_path / "runs_pk/audio").mkdir(parents=True)
    (tmp_path / "runs_pk/audio/history.jsonl").write_text(history)
    assert check.main() == 75                            # it got to the end: only the pretend GPU is missing
