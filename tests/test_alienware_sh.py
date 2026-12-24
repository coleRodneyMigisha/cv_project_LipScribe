"""backend/alienware.sh against a pretend Alienware: a folder, and an ssh that runs commands in it."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("git"), reason="Linux and git")
RUNNER = '''import sys, pathlib
w = sys.argv[1]
open("calls", "a").write(w + "\\n")
if w == "status":
    print("running; 0.1 of 72 hours used\\n  check          done\\n  selftest       done")
'''


@pytest.fixture
def world(tmp_path):
    here, home, bin_ = tmp_path / "laptop", tmp_path / "far home", tmp_path / "bin"
    for d in (here / "backend", home / "Desktop", bin_):
        d.mkdir(parents=True)
    shutil.copy(REPO / "backend/alienware.sh", here / "backend")
    (here / "backend/run_all.py").write_text(RUNNER)
    for d in ("lipscribe", "scripts", "experiments"):
        (here / d).mkdir()
        (here / d / "f.txt").write_text("v1")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]

    def commit():
        subprocess.run(["git", "init", "-q"], cwd=here, check=True)
        subprocess.run(["git", "add", "-A"], cwd=here, check=True)
        subprocess.run(git + ["commit", "-qm", "x", "--no-verify"], cwd=here, check=True)
    commit()
    old = home / "Desktop/lipscribe_parakeet"
    for d in ("models", "pretrained", "Data", ".venv"):
        (old / d).mkdir(parents=True)
    (old / "pretrained/lips.pth").write_text("weights")
    ssh = bin_ / "ssh"
    ssh.write_text(f'''#!/usr/bin/env bash
while [ "$1" = "-o" ]; do shift 2; done
shift
if [ -f "{tmp_path}/off" ]; then echo "ssh: connect to host x port 22: Connection timed out" >&2; exit 255; fi
case "$*" in *"tar xzf"*) if [ -f "{tmp_path}/cut" ]; then rm "{tmp_path}/cut"; head -c 100 >/dev/null; exit 255; fi ;; esac
cd "{home}" && HOME="{home}" exec bash -c "$*"
''')
    ssh.chmod(0o755)
    sleep = bin_ / "sleep"
    sleep.write_text(f'#!/bin/sh\necho z >> "{tmp_path}/slept"\n[ $(wc -l < "{tmp_path}/slept") -ge 3 ] && rm -f "{tmp_path}/off"\nexit 0\n')
    sleep.chmod(0o755)

    def run(*args):
        return subprocess.run(["bash", str(here / "backend/alienware.sh"), *args], capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, PATH=f"{bin_}:{os.environ['PATH']}"), stdin=subprocess.DEVNULL)
    return run, here, home / "Desktop/lipscribe_return", old, commit, tmp_path


def test_waits_for_the_machine_then_sends_links_and_starts(world):
    run, _, far, old, _, tmp = world
    (tmp / "off").touch()
    (tmp / "cut").touch()                       # and the connection drops during the first copy
    r = run()
    assert r.returncode == 0 and "All good" in r.stdout and "does not answer yet" in r.stdout, r.stdout + r.stderr
    assert (far / "calls").read_text().split()[0] == "start"
    assert (far / "models").resolve() == (old / "models").resolve()
    assert (far / "pretrained/lips.pth").read_text() == "weights" and not (far / "pretrained").is_symlink()
    assert (far / "runs_pk").resolve() == (old / "runs_pk").resolve()


def test_running_it_again_updates_the_code_and_keeps_the_work(world):
    run, here, far, old, commit, _ = world
    assert run().returncode == 0
    (far / "runs_pk/result").write_text("precious")
    (far / "pretrained/usr2_large.pth").write_text("downloaded")
    (here / "scripts/f.txt").write_text("v2")
    commit()
    assert run("start").returncode == 0
    assert (far / "scripts/f.txt").read_text() == "v2" and (old / "runs_pk/result").read_text() == "precious"
    assert (far / "pretrained/usr2_large.pth").read_text() == "downloaded"
    assert (old / "pretrained/lips.pth").read_text() == "weights"
    calls = (far / "calls").read_text().split()
    assert calls[calls.index("stop") + 1] == "start"            # stopped before its code was replaced
    assert not list(far.glob(".old_*")) and not (far / ".new").exists()


def test_status_says_so_when_the_machine_is_off(world):
    run, *_, tmp = world
    (tmp / "off").touch()
    r = run("status")
    assert r.returncode == 1 and "does not answer" in r.stdout
