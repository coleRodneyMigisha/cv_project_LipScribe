"""scripts/pk_data.py on a made-up two-person meeting: no network, no face model, no weights."""
import json
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
av = pytest.importorskip("av")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


class Here:
    """A process pool that works in this process, so the fakes below reach the job."""

    def Pool(self, *a, **k):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    map = staticmethod(lambda f, xs: [f(x) for x in xs])
    imap_unordered = staticmethod(lambda f, xs: (f(x) for x in xs))


def video(path: Path, frames: int) -> None:
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=25)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            f = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 40 + i, np.uint8), format="rgb24")
            for p in s.encode(f):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


@pytest.fixture
def world(tmp_path, monkeypatch):
    import scripts.pk_data as D
    from lipscribe.app import realworld
    site = tmp_path / "site"
    site.mkdir()
    words = '<r>' + "".join(f'<w starttime="{0.4 + 0.4 * i}" endtime="{0.7 + 0.4 * i}">{w}</w>'
                            for i, w in enumerate("we will look at the plan".split())) + '</r>'
    seats = "".join(f'<speaker nxt_agent="{a}" channel="{i}" camera="Closeup{i + 1}" global_name="p{i}"/>'
                    for i, a in enumerate("AB"))
    names = ["ES2002a", "ES2003a", "ES2004a"]
    with zipfile.ZipFile(site / "ami_public_manual_1.6.2.zip", "w") as z:
        z.writestr("corpusResources/meetings.xml",
                   "<r>" + "".join(f'<meeting observation="{m}">{seats}</meeting>' for m in names) + "</r>")
        for m in names:
            for a in "AB":
                z.writestr(f"words/{m}.{a}.words.xml", words)
    for m in names:
        for i in range(2):
            sf.write(site / f"{m}.Headset-{i}.wav", np.random.default_rng(i).normal(0, 0.1, 16000 * 4).astype("float32"), 16000)
        video(site / f"{m}.Closeup1.avi", 100)           # B's camera file is missing on the server
    asked = []

    def fetch(url, dest):
        asked.append(Path(url).name)
        src = site / Path(url).name
        if not src.exists():
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dest)
        return True

    monkeypatch.setattr(D, "ROOT", tmp_path)
    monkeypatch.setattr(D, "OUT", tmp_path / "data")
    monkeypatch.setattr(D, "RAW", tmp_path / "data/raw")
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(D, "FLIX", tmp_path / "no films here")
    monkeypatch.setattr(D, "MIN_FREE_GB", 0)
    monkeypatch.setattr(D, "fetch", fetch)
    monkeypatch.setattr(D, "ami_meetings", lambda: list(zip(names, ("train", "dev", "test"))))
    monkeypatch.setattr(D.mp, "get_context", lambda how: Here())
    monkeypatch.setattr(realworld, "Landmarker", lambda path: None)

    def track(frames, lm, strict=True, faces=None):       # each crop carries its frame's brightness
        crops = np.stack([np.full((96, 96), int(f.mean()), np.uint8) for f in frames])
        return SimpleNamespace(crops=crops, valid=np.ones(len(frames), bool), face_frac=1.0)
    monkeypatch.setattr(realworld, "track_face", track)
    (tmp_path / "data").mkdir()
    (tmp_path / "logs/train").mkdir(parents=True)
    return D, tmp_path / "data", asked


def encode(crops, valid):
    return np.asarray(crops)[:, 0, :8].astype(np.float16)


def rows(out, name):
    return [json.loads(x) for x in (out / f"{name}.jsonl").read_text().splitlines()]


def test_fresh_run_keeps_crops_of_scored_clips_only(world):
    D, out, asked = world
    D.prepare_eval(encode)                                # no film folder: goes on without
    D.prepare_ami(encode)
    dev = rows(out, "ami_dev")
    assert [r["id"] for r in dev] == ["ES2003a_A_0000", "ES2003a_B_0000"]
    assert dev[0]["lips"] and not dev[1]["lips"] and dev[0]["text"] == "we will look at the plan"
    assert sorted(p.stem for p in (out / "crops").glob("*.npz")) == ["ES2003a_A_0000", "ES2004a_A_0000"]
    asked.clear()
    D.make_crops()
    assert not asked                                      # everything is there already


def test_crops_and_features_are_made_again_from_the_same_frames(world, monkeypatch):
    D, out, asked = world
    D.prepare_ami(encode)
    first = {p.stem: np.load(p)["crops"] for p in (out / "crops").glob("*.npz")}
    shutil.rmtree(out / "crops")                          # as after the 9 December run
    shutil.rmtree(out / "raw")
    asked.clear()
    D.make_crops()
    assert {a.split(".")[-1] for a in asked} == {"zip", "avi"}       # no audio is fetched again
    for uid, crops in first.items():
        assert np.array_equal(np.load(out / "crops" / f"{uid}.npz")["crops"], crops)
    (D.RUNS / "lips").mkdir(parents=True)
    (D.RUNS / "lips/compare.json").write_text('{"size": "tiny"}')
    import torch
    from lipscribe.models import usr2
    monkeypatch.setattr(usr2, "USR2", lambda *a: SimpleNamespace(features=lambda c: torch.zeros(len(c), 32)))
    D.make_usr_features()
    train = [r for r in rows(out, "ami_train") if r["lips"]]
    z = np.load(out / "lips_usr_tiny" / f"{train[0]['id']}.npz")
    old = np.load(train[0]["lips"])
    assert z["feats"].shape == (len(old["feats"]), 32) and len(z["valid"]) == len(old["valid"])
    asked.clear()
    D.make_usr_features()
    assert not asked
