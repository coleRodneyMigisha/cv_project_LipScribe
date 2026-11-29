# Run LipScribe on your own laptop

One setup command, one start command. It runs on the laptop's processor (no GPU needed), and after setup it
works without internet. Open **http://localhost:8800**, allow the camera and microphone, and caption GRID
sentences with both models side by side: **Ears only** (B1) and **Ears + lips** (P4).

## Quick start

Get the code first (once): `git clone https://github.com/coleRodneyMigisha/cv_project_LipScribe.git`, then
open a terminal in that folder.

| Your computer | Setup (once, about 1 GB of downloads) | Start |
|---|---|---|
| **Windows** (PowerShell) | `powershell -ExecutionPolicy Bypass -File local\setup.ps1` | `powershell -ExecutionPolicy Bypass -File local\run.ps1` |
| **macOS** (Terminal) | `bash local/setup.sh` | `bash local/run.sh` |
| **Ubuntu / Linux** | `bash local/setup.sh` | `bash local/run.sh` |

The start command opens the page in your browser. **Ctrl+C** in the terminal stops LipScribe.

Try it: choose **GRID sentences**, record a clip, and say a GRID sentence such as **"bin blue at f two
now"** or **"lay green in s one again"** (command, colour, preposition, letter, digit, adverb). The
GRID models know only GRID's 51 words, so other speech gives GRID-like guesses; that is expected, and it
is why the real-world models exist (below).

### What the setup does

1. Installs **uv**, a Python manager, if you do not have it. You do not need Python installed yourself.
2. Makes a private Python 3.12 environment in `.venv-local` (inside the project folder; delete the
   folder to remove everything).
3. Installs the pinned packages in `local/requirements-lite.txt`.
4. Downloads the model files and checks each one against its SHA-256 checksum (`local/fetch_assets.py`):

| File | From | Size |
|---|---|---|
| `checkpoints/p_proposed_best.pt` (P4, ears + lips) | this repository's release `local-weights-v1` | 74 MB |
| `checkpoints/b1_audio_only_best.pt` (B1, ears only) | the same release | 14 MB |
| `data/stats/feature_norm.npz` (feature normalisation) | the same release | 3 KB |
| `models/face_landmarker.task` (MediaPipe face model) | Google's official URL | 4 MB |

Running the setup again is safe: it skips whatever is already in place.

### Requirements

- **Windows 10 or 11** or **Ubuntu** (or any 64-bit Linux): any recent laptop.
- **macOS: a Mac with Apple Silicon (M1 or later) on macOS 14 Sonoma or newer.** PyTorch no longer
  supports Intel Macs or older macOS; the setup checks and tells you.
- About **3 GB of free disk space** and **4 GB of RAM**.
- A browser with camera access: Chrome, Edge, Firefox or Safari. The camera works because the page is on
  `localhost`.

## Measured on a CPU-only laptop

Ubuntu, 4 CPU cores, 7 GB RAM, no GPU, 30 Nov 2026, from a fresh clone:

| Step | Time |
|---|---|
| Setup (packages already in uv's cache) | 24 s; a first-time setup also downloads about 1 GB |
| Models loaded at start | 4 s or less |
| First 1.5 s clip captioned (warm-up) | 7.6 s |
| Each clip after that | 2.1 to 3.0 s |

Both models gave "lay green in s one again" for the test clip, the same captions as the Alienware.

Checked without the hardware: on 30 Nov the pinned packages resolved for Windows (x86-64) and for macOS
14 and 15 on Apple Silicon (`uv pip compile --python-platform ...`). Windows and the Mac had not yet run
the setup themselves.

## Full: Any speech (optional, Linux and macOS)

The real-world models (ws_v5 and twin_v5, "Any speech") were trained on clips from TED talks. TED's terms of
use exclude machine-learning training without TED's written permission, so these models are **not
published** (`docs/DATA_LICENSING.md`). Team members can run them from a **private** copy of the
Alienware's `lipscribe_flix` folder:

```bash
bash local/setup.sh --full-from /path/to/lipscribe_flix   # copies about 5 GB; builds kenlm
bash local/run.sh --full
```

- `kenlm` (the language-model library) is built from source and needs a C++ compiler and CMake:
  Ubuntu `sudo apt install build-essential cmake`; macOS `xcode-select --install`. Not supported on
  Windows; use Lite there.
- Needs about 8 GB of RAM and is slow on a laptop processor. On 30 Nov it had run only on the Alienware,
  not on a laptop.

## Troubleshooting

| Problem | What to do |
|---|---|
| `uv` not found right after setup installed it | Close and reopen the terminal, then run the setup again |
| A download failed | Check the internet connection and run the setup again; finished files are kept |
| "checksum mismatch" | The file was damaged in transit; run the setup again |
| The page says the camera is blocked | Allow camera and microphone for `localhost` in the browser settings, then reload |
| "That model isn't loaded" | Lite has only GRID sentences; switch the toggle to **GRID sentences** |
| Port 8800 is in use | Start on another port: `bash local/run.sh --port 8801` (Windows: `... local\run.ps1 --port 8801`) and open that port |
| Windows: "running scripts is disabled" | Use the full command with `-ExecutionPolicy Bypass`, as in the table above |
