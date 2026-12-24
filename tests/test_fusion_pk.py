"""Word votes, re-ranking, the choice on validation, dropping TED from old runs, USR 2.0's wrapper."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import numpy as np  # noqa: E402

from lipscribe import fusion_pk as fu  # noqa: E402
from lipscribe import training_pk as pk  # noqa: E402
from lipscribe.models import usr2  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def v(*s):
    return " ".join(fu.vote([x.split() for x in s]))


def test_vote():
    assert v("the cat sat", "the bat sat", "a cat sat") == "the cat sat"
    assert v("the cat sat down", "the cat sat", "the cat sat") == "the cat sat"
    assert v("cat sat", "the cat sat", "the cat sat") == "the cat sat"
    assert v("one", "two", "three") == "one"                     # no majority: the first system
    assert v("", "yes", "yes") == "yes" and v("", "", "") == ""
    assert v("same words", "same words", "same words") == "same words"


def test_rerank_and_missing_lip_scores():
    c = [{"text": "pat", "audio": -1.0, "avsr": -9.0}, {"text": "bat", "audio": -1.2, "avsr": -1.0}]
    assert fu.rerank(c, "avsr", 0.0, 0.0) == "pat" and fu.rerank(c, "avsr", 0.2, 0.0) == "bat"
    assert fu.rerank(c, "usr_ctc", 0.5, 0.0) == "pat" and fu.rerank([], "avsr", 1, 1) == ""


def test_choice_prefers_the_simple_system_unless_the_gain_is_real():
    assert fu.choose([(10.0, 0, "a"), (9.95, 5, "b")]) == "a"
    assert fu.choose([(10.0, 0, "a"), (9.5, 5, "b")]) == "b"


def test_bootstrap_direction_and_no_difference():
    old = {str(i): (2, 10) for i in range(40)}
    new = {str(i): (1, 10) for i in range(40)}
    assert fu.bootstrap(new, old, {}) == (-10.0, -10.0, -10.0)
    assert fu.bootstrap(old, old, {})[0] == 0.0


def h(step, improved, ami, film, ted):
    return {"step": step, "improved": improved, "ami|clean": ami, "film|clean": film, "ted|clean": ted, "mean": 0}


def test_old_run_kept_only_if_ted_did_not_decide():
    r = pk.without_ted([h(0, True, 20, 20, 10), h(500, True, 18, 18, 9), h(1000, False, 19, 19, 12)], 6, 6000)
    assert r["same"] and r["best"] == 18 and r["bad"] == 1 and not r["over"]
    assert not any(k.startswith("ted") for x in r["history"] for k in x)
    r = pk.without_ted([h(0, True, 20, 20, 10), h(500, True, 21, 21, 3)], 6, 6000)
    assert not r["same"]
    r = pk.without_ted([h(i * 500, i == 0, 20, 20, 10) for i in range(7)], 6, 6000)
    assert r["same"] and r["over"]


def old_run(runs, history):
    (runs / "audio").mkdir(parents=True)
    (runs / "av").mkdir()
    (runs / "audio/history.jsonl").write_text("".join(json.dumps(x) + "\n" for x in history) + '{"step": 99')
    torch.save({"w": torch.zeros(1)}, runs / "audio/best.pt")
    torch.save({"best": 1.0, "bad": 0, "step": 500}, runs / "audio/last.pt")
    (runs / "audio/DONE").touch()


def test_taking_over_an_old_run(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO))
    T = pytest.importorskip("scripts.pk_train")
    monkeypatch.setattr(T, "RUNS", tmp_path / "a")
    old_run(tmp_path / "a", [h(0, True, 20, 20, 10), h(500, True, 18, 18, 9)])
    T.drop_ted("audio", T.CFG["audio"])
    ck = torch.load(tmp_path / "a/audio/last.pt")
    assert ck["best"] == 18 and not (tmp_path / "a/audio/DONE").exists()       # it had stopped too early
    assert "ted" not in (tmp_path / "a/audio/history.jsonl").read_text()
    T.drop_ted("audio", T.CFG["audio"])                                        # again: nothing to do
    monkeypatch.setattr(T, "RUNS", tmp_path / "b")
    old_run(tmp_path / "b", [h(0, True, 20, 20, 10), h(500, True, 21, 21, 3)])
    T.drop_ted("audio", T.CFG["audio"])
    assert not (tmp_path / "b/audio").exists() and not (tmp_path / "b/av").exists()
    assert (tmp_path / "b/audio_chosen_with_ted/best.pt").exists() and (tmp_path / "b/av_chosen_with_ted").exists()


def test_usr_pieces_give_the_text_back():
    for text in ("hello world", "don't stop", "the quick brown fox jumps over the lazy dog"):
        assert usr2.decode(usr2.encode(text)) == text
    assert usr2.encode("your") == [1046] and usr2.encode("") == []


def test_usr_reads_scores_and_survives_short_clips(tmp_path):
    torch.manual_seed(0)
    model = usr2.build("tiny")
    torch.save({f"_orig_mod.model.backbone.{k}": x for k, x in model.state_dict().items()}, tmp_path / "m.pth")
    u = usr2.USR2(tmp_path / "m.pth", "tiny", "cpu", beam=4)
    for n in (3, 30):
        crops = np.random.default_rng(0).integers(0, 255, (n, 96, 96)).astype(np.uint8)
        wave = np.zeros(n * 640 - 100, np.float32)
        for f, how in ((u.features(crops), "v"), (u.features(None, np.zeros(n * 640, np.float32)), "a"),
                       (u.features(crops, wave), "av")):
            assert f.shape == (n, 32) and isinstance(u.transcribe(f, how), str)
            s = u.score(f, ["hello", "", "a far longer sentence than three frames can ever hold"], how)
            assert len(s) == 3 and all(np.isfinite(x).all() for x in s)
    # the attention score is the decoder's own, one token at a time
    f, ids = u.features(crops), usr2.encode("the cat")
    y, total = [u.sos], 0.0
    for i in ids + [u.eos]:
        lp, _ = u.model.decoder.score(torch.tensor(y), None, f, "v")
        total += float(lp[i])
        y.append(i)
    assert abs(total - u.score(f, ["the cat"])[0][1]) < 1e-3


def test_nothing_reads_ted_clips():
    for f in ("scripts/pk_data.py", "scripts/pk_train.py", "scripts/pk_lips.py", "scripts/pk_check.py"):
        code = (REPO / f).read_text()
        assert "ted_val" not in code and "ted_test" not in code and "flix_v5" not in code, f
