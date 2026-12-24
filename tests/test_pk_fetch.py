"""scripts/pk_fetch.py against a small server that behaves as badly as Google Drive can."""
import importlib.util
import io
import re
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
