"""The parakeet demo mode with a fake engine (no weights, no GPU) and its watchdog script."""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def test_rerank_lets_the_lips_choose_between_close_sentences():
    parakeet = pytest.importorskip("lipscribe.app.parakeet")
    hyps = [("pat the cat", -1.0), ("bat the cat", -1.2)]
    assert parakeet.rerank(hyps, lambda t: 0.0, alpha=0.2, beta=0.5) == "pat the cat"
    assert parakeet.rerank(hyps, lambda t: 0.0 if t.startswith("bat") else -10.0, 0.2, 0.5) == "bat the cat"
    assert parakeet.rerank([], lambda t: 0.0) == ""


def test_labels_keep_blank_empty_and_specials_unmatchable():
    parakeet = pytest.importorskip("lipscribe.app.parakeet")
    labels = parakeet.ctc_labels({"<unk>": 0, "▁The": 1, "s": 2}, size=4, blank=3)
    assert labels == ["⁇0", "▁the", "s", ""]


class FakeParakeet:
    def __init__(self, answers):
        self.answers = list(answers)

    def caption(self, *a, **k):
        r = self.answers.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _session(answers):
    session = pytest.importorskip("lipscribe.app.session")
    engines = session.Engines.__new__(session.Engines)
    engines.rw = engines.p4 = None
    engines.parakeet = FakeParakeet(answers)
    engines.failures = 0
    engines.gpu = threading.Lock()
    s = session.Session.__new__(session.Session)
    s.E, s.mode, s.snr, s.sid, s.language = engines, "parakeet", None, "t", "en"
    return session, s


def _run(s, greedy=False):
    return s._parakeet(np.zeros(16000), np.zeros((25, 96, 96)), np.zeros(25, bool), True, "k", greedy)


def test_luganda_replaces_both_captions_and_is_remembered():
    session, s = _session([{"ears": "", "lips": "", "language": "lg", "lips_used": False}])
    r = _run(s)
    assert r["ears"] == r["lips"] == session.LUGANDA_NOTE
    assert s.language == "lg"


def test_a_provisional_line_does_not_change_the_language():
    _, s = _session([{"ears": "", "lips": "", "language": "lg", "lips_used": False}])
    _run(s, greedy=True)
    assert s.language == "en"


def test_out_of_memory_is_retried_once_and_failures_are_counted():
    ok = {"ears": "a", "lips": "a", "language": "en", "lips_used": True}
    _, s = _session([RuntimeError("CUDA out of memory"), ok, ValueError("broken")])
    assert _run(s)["ears"] == "a" and s.E.failures == 0
    with pytest.raises(ValueError):
        _run(s)
    assert s.E.failures == 1


FAKE = '''
import http.server, json, os, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = not os.path.exists("broken")
        if not ok: os.remove("broken")
        self.send_response(200); self.end_headers()
        self.wfile.write(json.dumps({"ok": ok, "loading": False}).encode())
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("flock"), reason="Linux watchdog")
def test_watchdog_starts_restarts_after_a_crash_or_failure_and_backs_off(tmp_path):
    (tmp_path / "backend").mkdir()
    shutil.copy(REPO / "backend/run_private.sh", tmp_path / "backend")
    (tmp_path / "fake.py").write_text(FAKE)
    env = dict(os.environ, PRIVATE_PORT="18917", MIN_FREE_MB="0", MAX_STARTS="3",
               PRIVATE_CMD=f"{sys.executable} fake.py")
    state = tmp_path / "logs/private"

    def run(*args):
        subprocess.run(["bash", "backend/run_private.sh", *args], cwd=tmp_path, env=env, check=False, timeout=60)
        time.sleep(1.0)

    def pid():
        return int((state / "pid").read_text())

    try:
        run()
        first = pid()
        run()
        assert pid() == first                       # healthy: left alone
        os.kill(first, 9)
        time.sleep(0.5)
        run()
        second = pid()
        assert second != first                      # crashed: restarted
        (tmp_path / "broken").touch()
        run()
        third = pid()
        assert third != second                      # unhealthy: restarted
        os.kill(third, 9)
        time.sleep(0.5)
        run()
        assert "not starting" in (state / "watchdog.log").read_text()    # backed off
        run("start")
        assert pid() != third                       # by hand: allowed again
    finally:
        run("stop")
    assert not (state / "pid").exists()
    run()
    assert not (state / "pid").exists()             # stays stopped
