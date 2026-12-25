"""scripts/pk_fetch.py against a small server that behaves as badly as Google Drive can."""
import fcntl
import importlib.util
import io
import re
import select
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pk_fetch", REPO / "scripts/pk_fetch.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)


def archive() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("data.pkl", bytes(range(256)) * 1200)
    return buf.getvalue()


@pytest.fixture
def drive(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "ROOT", tmp_path)
    monkeypatch.setattr(F, "CHUNK", 50_000)
    monkeypatch.setattr(F.time, "sleep", lambda s: None)
    monkeypatch.setattr(F.shutil, "disk_usage", lambda p: type("U", (), {"free": 10 ** 12})())
    body, plan, seen = archive(), [], []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            a, b = map(int, re.findall(r"\d+", self.headers["Range"]))
            seen.append(a)
            how = plan.pop(0) if plan else "ok"
            if how == "quota":
                page = b"<!DOCTYPE html><title>Google Drive - Quota exceeded</title>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            if how == "error":
                self.send_error(503)
                return
            data = body[a:b + 1]
            self.send_response(206)
            self.send_header("Content-Type", "application/octet-stream")
            total = len(body) + (5 if how == "changed" else 0)
            self.send_header("Content-Range", f"bytes {a}-{b}/{total}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[:len(data) // 2] if how == "cut" else data)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/", body, plan, seen, tmp_path
    server.shutdown()


def test_bad_answers_are_never_saved(drive):
    url, body, plan, _, tmp = drive
    plan += ["ok", "quota", "cut", "error", "ok", "quota"]
    F.fetch("w.pth", url, len(body), tmp)
    assert (tmp / "w.pth").read_bytes() == body and not (tmp / "w.pth.part").exists()


def test_a_lasting_quota_keeps_the_part_and_goes_on_later(drive):
    url, body, plan, seen, tmp = drive
    plan += ["ok", "ok"] + ["quota"] * 6
    with pytest.raises(F.Later, match="quota"):
        F.fetch("w.pth", url, len(body), tmp)
    assert (tmp / "w.pth.part").stat().st_size == 100_000 and not (tmp / "w.pth").exists()
    seen.clear()
    F.fetch("w.pth", url, len(body), tmp)
    assert seen[0] == 100_000 and (tmp / "w.pth").read_bytes() == body


def test_a_damaged_part_is_started_again(drive):
    url, body, _, _, tmp = drive
    (tmp / "w.pth.part").write_bytes(b"\0" * len(body))
    with pytest.raises(F.Later, match="does not open"):
        F.fetch("w.pth", url, len(body), tmp)
    F.fetch("w.pth", url, len(body), tmp)
    assert (tmp / "w.pth").read_bytes() == body


def test_a_changed_file_is_refused_and_a_foreign_file_is_not_overwritten(drive):
    url, body, plan, _, tmp = drive
    plan += ["changed"]
    with pytest.raises(SystemExit, match="changed"):
        F.fetch("w.pth", url, len(body), tmp)
    (tmp / "x.pth").write_text("mine")
    with pytest.raises(SystemExit, match="move it away"):
        F.fetch("x.pth", url, len(body), tmp)
    assert (tmp / "x.pth").read_text() == "mine"


def test_a_file_copied_in_by_hand_is_used(drive):
    url, body, _, seen, tmp = drive
    (tmp / "weights_inbox").mkdir()
    (tmp / "weights_inbox/w.pth").write_bytes(body)
    F.fetch("w.pth", url, len(body), tmp)
    assert not seen and (tmp / "w.pth").read_bytes() == body


def test_a_full_disk_is_reported_before_the_download(drive, monkeypatch):
    url, body, _, seen, tmp = drive
    monkeypatch.setattr(F.shutil, "disk_usage", lambda p: type("U", (), {"free": 10 ** 9})())
    with pytest.raises(SystemExit, match="spare"):
        F.fetch("w.pth", url, len(body), tmp)
    assert not seen


def test_two_fetches_at_once_do_not_mix_the_part(drive):
    url, body, _, seen, tmp = drive
    held = open(tmp / "w.pth.part", "ab")
    fcntl.flock(held, fcntl.LOCK_EX)
    with pytest.raises(F.Later, match="another"):
        F.fetch("w.pth", url, len(body), tmp)
    assert not seen
    held.close()
    F.fetch("w.pth", url, len(body), tmp)
    assert (tmp / "w.pth").read_bytes() == body


def test_a_part_that_grew_too_long_is_not_given_the_final_name(drive, monkeypatch):
    url, body, _, _, tmp = drive
    real = F.piece

    def with_a_stranger(*a):                                  # something else appends to the part meanwhile
        monkeypatch.setattr(F, "piece", real)
        with open(tmp / "w.pth.part", "ab") as f:
            f.write(b"x" * 10)
        return real(*a)

    monkeypatch.setattr(F, "piece", with_a_stranger)
    with pytest.raises(F.Later):
        F.fetch("w.pth", url, len(body), tmp)
    assert not (tmp / "w.pth").exists()
    F.fetch("w.pth", url, len(body), tmp)
    assert (tmp / "w.pth").read_bytes() == body


def test_a_full_disk_is_waited_for_not_failed(drive, monkeypatch):
    url, body, _, _, tmp = drive
    monkeypatch.setattr(F, "FILES", {"w.pth": ("id", len(body))})
    monkeypatch.setattr(F, "URL", url + "{}")
    monkeypatch.setattr(F.shutil, "disk_usage", lambda p: type("U", (), {"free": 10 ** 9})())
    assert F.main() == 75


# ------------------------------------------------------------------ scripts/pk_data.py downloads that go wrong
# (need numpy and soundfile, as pk_data.py does)

def whole_file_server(body: bytes, kind: str = "application/octet-stream"):
    """A server that ignores Range and always sends all of body."""

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/x.wav"


@pytest.fixture
def data(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    monkeypatch.syspath_prepend(str(REPO))
    import scripts.pk_data as D
    monkeypatch.setattr(D.time, "sleep", lambda s: select.select([], [], [], 0.01))
    monkeypatch.setattr(D, "ROOT", tmp_path)
    monkeypatch.setattr(D, "OUT", tmp_path / "data_pk")
    monkeypatch.setattr(D, "RAW", tmp_path / "data_pk/raw")
    (tmp_path / "logs/train").mkdir(parents=True)
    return D, tmp_path / "x.wav", tmp_path / "x.wav.part"


def test_a_login_page_is_not_saved_as_the_file(data):
    D, dest, part = data
    server, url = whole_file_server(b"<html>Please log in to the network</html>", "text/html; charset=utf-8")
    try:
        with pytest.raises(RuntimeError, match="could not download"):
            D.fetch(url, dest)
    finally:
        server.shutdown()
    assert not dest.exists() and not part.exists()


def test_a_server_that_cannot_resume_is_started_from_the_beginning(data):
    D, dest, part = data
    part.write_bytes(b"the first ha")
    server, url = whole_file_server(b"the whole file")
    try:
        assert D.fetch(url, dest)
    finally:
        server.shutdown()
    assert dest.read_bytes() == b"the whole file"


def test_no_network_means_try_later(data, monkeypatch):
    D, dest, _ = data
    monkeypatch.setattr(D, "make_crops", lambda: D.fetch("http://127.0.0.1:1/x", dest))
    monkeypatch.setattr(D.sys, "argv", ["pk_data.py", "crops"])
    with pytest.raises(SystemExit) as e:
        D.main()
    assert e.value.code == 75


def test_a_video_that_does_not_open_is_not_kept(data, monkeypatch):
    D, *_ = data

    class Pool:
        def Pool(self, *a, **k):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def imap_unordered(self, f, jobs):
            raise ValueError("Invalid data found when processing input")

    def fetched(url, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"not a video")
        return True

    D.OUT.mkdir()
    monkeypatch.setattr(D, "mp", type("M", (), {"get_context": staticmethod(lambda how: Pool())}))
    monkeypatch.setattr(D, "annotations", lambda: (D.RAW, {"M1": [{"agent": "A", "camera": "C", "name": "p"}]}))
    monkeypatch.setattr(D, "read_words", lambda p: [])
    monkeypatch.setattr(D, "segment_words", lambda w: [])
    monkeypatch.setattr(D, "fetch", fetched)
    monkeypatch.setattr(D, "check_disk", lambda: None)
    with pytest.raises(ValueError):
        D.video_pass("crops", {"M1_A": {0}}, None)
    assert not (D.RAW / "M1").exists() and not (D.OUT / "ami/crops/M1.done").exists()
