"""The local run (docs/LOCAL_RUN.md): asset list, pinned packages, and the launcher's missing-file check."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "local"))
import fetch_assets  # noqa: E402


def test_lite_assets_have_urls_and_checksums():
    assert len(fetch_assets.LITE) == 4
    for rel, url, digest in fetch_assets.LITE:
        assert not Path(rel).is_absolute() and ".." not in rel
        assert url.startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_full_assets_are_relative_paths():
    for rel in fetch_assets.FULL:
        assert not Path(rel).is_absolute() and ".." not in rel


def test_sha256(tmp_path):
    f = tmp_path / "x"
    f.write_bytes(b"lipscribe")
    import hashlib
    assert fetch_assets.sha256(f) == hashlib.sha256(b"lipscribe").hexdigest()


def _pins(path):
    pins = {}
    for line in (REPO / path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, ver = line.split("==")
            pins[name.strip().lower()] = ver.strip()
    return pins


def test_lite_pins_match_the_backend():
    lite, backend = _pins("local/requirements-lite.txt"), _pins("backend/requirements.txt")
    assert lite, "requirements-lite.txt has no pinned packages"
    for name, ver in lite.items():
        if name in backend and name != "av":            # av: 18.1.0 was yanked; local uses 18.1.1
            assert backend[name] == ver, f"{name}: local {ver}, backend {backend[name]}"


@pytest.mark.skipif(all((REPO / r).exists() for r, _, _ in fetch_assets.LITE),
                    reason="model files present: the launcher would start a real server")
def test_launcher_refuses_without_model_files():
    r = subprocess.run([sys.executable, str(REPO / "local" / "run.py"), "--no-browser"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 1
    assert "Missing model files" in r.stdout
