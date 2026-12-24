"""Segmentation, scoring and the lip adapter used by the Parakeet training."""
import pytest

torch = pytest.importorskip("torch")
pk = pytest.importorskip("lipscribe.training_pk")


def test_segments_split_at_pauses_and_clean_spelled_letters():
    words = [(0.0, 0.4, "Okay"), (0.5, 0.9, "the"), (1.0, 1.6, "L_C_D_"), (5.0, 5.2, "Um"), (5.3, 6.4, "yes")]
    assert pk.segment_words(words) == [(0.0, 1.6, "okay the l c d"), (5.0, 6.4, "um yes")]


def test_scoring_ignores_apostrophes_and_fillers():
    assert pk.score_words("Um, I don't know. Mm-hmm") == ["i", "dont", "know"]
    assert pk.word_errors(["a", "b", "c"], ["a", "x", "c", "d"]) == 2


def test_splits_do_not_share_meetings():
    meetings = pk.ami_meetings()
    assert len({m for m, _ in meetings}) == len(meetings) == 68


def test_untrained_adapter_changes_nothing_and_no_video_never_does():
    torch.manual_seed(0)
    ad = pk.LipAdapter(audio_dim=16, lip_dim=8, dim=12, layers=1, heads=2).eval()
    audio, lips = torch.randn(2, 5, 16), torch.randn(2, 9, 8)
    valid = torch.ones(2, 9, dtype=torch.bool)
    lengths = torch.tensor([5, 4])
    assert torch.equal(ad(audio, lips, valid, lengths), audio)
    torch.nn.init.ones_(ad.out.weight)
    valid[1] = False
    out = ad(audio, lips, valid, lengths)
    assert not torch.equal(out[0], audio[0]) and torch.equal(out[1], audio[1])
