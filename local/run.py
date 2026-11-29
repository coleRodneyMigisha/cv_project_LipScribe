"""Start LipScribe on this computer and open it in the browser (docs/LOCAL_RUN.md).

    python local/run.py            Lite: GRID sentences (P4 + B1)
    python local/run.py --full     also Any speech (needs setup with --full-from)

The page is served at http://localhost:8800 (browsers allow the camera on localhost). No access code.
Press Ctrl+C to stop. Normally started through local/run.sh or local/run.ps1.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_assets import FULL, LITE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true", help="also load the Any speech models")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    need = [r for r, _, _ in LITE] + (FULL if a.full else [])
    missing = [r for r in need if not (REPO / r).exists()]
    if missing:
        print("Missing model files:\n  " + "\n  ".join(missing))
        print("Run the setup first (docs/LOCAL_RUN.md)." if not a.full else
              "Run the setup with --full-from (docs/LOCAL_RUN.md), or start without --full.")
        return 1

    env = dict(os.environ)
    env.update(DEMO_MODELS="any,grid" if a.full else "grid", DEMO_CODE="",
               PYTHONPATH=str(REPO) + os.pathsep + env.get("PYTHONPATH", ""),
               HF_HOME=str(REPO / "pretrained" / "hf"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    url = f"http://localhost:{a.port}"
    print(f"Starting LipScribe ({'Lite + Any speech' if a.full else 'Lite: GRID sentences'}) ...")
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.server:app", "--host", "127.0.0.1",
                               "--port", str(a.port), "--ws-max-size", "16777216"], cwd=REPO, env=env)
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                print("The server stopped while starting; see the messages above.")
                return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3) as r:
                    h = json.load(r)
                if h.get("error"):
                    print("The models could not be loaded:", h["error"])
                    return 1
                if h.get("ok"):
                    break
            except OSError:
                pass
            time.sleep(1)
        print(f"Models loaded in {time.time() - t0:.0f} s: {h.get('models')}")
        print(f"\n  Open {url}  (Ctrl+C to stop)\n")
        if not a.no_browser:
            webbrowser.open(url)
        server.wait()
    except KeyboardInterrupt:
        print("\nStopping ...")
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
