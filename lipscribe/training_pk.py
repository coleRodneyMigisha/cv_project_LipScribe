"""Shared pieces of the Parakeet training: AMI segmentation, scoring and the lip fusion module.

Used by scripts/pk_data.py and scripts/pk_train.py (experiments/SPEC.md).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import torch
from torch import nn

FILLERS = {"um", "uh", "mm", "hmm", "mmhmm", "uhhuh", "mhm", "erm", "er", "ah", "eh"}

# AMI's official full-corpus split, a scenario-meeting subset (each series has meetings a-d)
AMI_SERIES = {
    "train": ["ES2002", "ES2005", "ES2006", "ES2007", "ES2008", "ES2009",
              "IS1000", "IS1001", "IS1003", "TS3005", "TS3008", "TS3009"],
    "dev": ["ES2003", "IS1008"],
    "test": ["ES2004", "IS1009", "TS3003"],
}


def ami_meetings() -> list[tuple[str, str]]:
    return [(s + x, split) for split, series in AMI_SERIES.items() for s in series for x in "abcd"]


def clean_text(text: str) -> str:
    """Lower case, letters and apostrophes only (AMI writes spelled letters as L_C_D_)."""
    text = text.lower().replace("’", "'").replace("_", " ")
    return " ".join(re.sub(r"[^a-z' ]+", " ", text).split())


def score_words(text: str) -> list[str]:
    """Words as scored: no apostrophes (our transcripts have none) and no fillers."""
    text = clean_text(text.replace("-", "")).replace("'", "")
    return [w for w in text.split() if w not in FILLERS]


def word_errors(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1]


def read_words(xml_path) -> list[tuple[float, float, str]]:
    """(start, end, word) from an AMI words file; punctuation and non-words are skipped."""
    out = []
    for el in ET.parse(xml_path).getroot():
        if el.tag != "w" or el.get("punc") == "true" or not el.get("starttime") or not el.get("endtime"):
            continue
        out.append((float(el.get("starttime")), float(el.get("endtime")), (el.text or "").strip()))
    return sorted(out)


def segment_words(words, max_gap: float = 0.6, max_s: float = 10.0, min_s: float = 1.0):
    """Words of one speaker -> (start, end, text) stretches, cut at pauses or at max_s."""
    segs, cur = [], []
    for w in words:
        if cur and (w[0] - cur[-1][1] > max_gap or w[1] - cur[0][0] > max_s):
            segs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        start, end = s[0][0], s[-1][1]
        text = clean_text(" ".join(w[2] for w in s))
        if min_s <= end - start <= max_s + 1.0 and score_words(text):
            out.append((start, end, text))
    return out


class LipAdapter(nn.Module):
    """Adds a correction from the lips to Parakeet's encoder output (12.5 frames a second).

    The output layer starts at zero, so an untrained adapter changes nothing: the model begins as
    the audio-only model exactly.
    """

    def __init__(self, audio_dim: int = 1024, lip_dim: int = 768, dim: int = 384, layers: int = 4,
                 heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.norm_a = nn.LayerNorm(audio_dim)
        self.norm_v = nn.LayerNorm(lip_dim * 2)
        self.audio = nn.Linear(audio_dim, dim)
        self.lips = nn.Linear(lip_dim * 2, dim)
        self.no_video = nn.Parameter(torch.zeros(dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(dim, audio_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def pair_frames(lips: torch.Tensor, valid: torch.Tensor, t: int):
        """25 fps features (B, Tv, D) and a frame mask -> (B, t, 2D) and which of the t have video."""
        b, tv, d = lips.shape
        need = 2 * t
        if tv < need:
            lips = nn.functional.pad(lips, (0, 0, 0, need - tv))
            valid = nn.functional.pad(valid, (0, need - tv))
        return lips[:, :need].reshape(b, t, 2 * d), valid[:, :need].reshape(b, t, 2).any(-1)

    def forward(self, audio: torch.Tensor, lips: torch.Tensor, valid: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        t = audio.size(1)
        v, has = self.pair_frames(lips, valid, t)
        v = torch.where(has[..., None], self.lips(self.norm_v(v)), self.no_video.expand(audio.size(0), t, -1))
        x = self.audio(self.norm_a(audio)) + v
        pos = torch.arange(t, device=x.device, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, x.size(-1), 2, device=x.device) * (-9.21 / x.size(-1)))
        enc = torch.zeros(t, x.size(-1), device=x.device)
        enc[:, 0::2], enc[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
        pad = torch.arange(t, device=x.device)[None] >= lengths[:, None]
        x = self.encoder(x + enc, src_key_padding_mask=pad)
        # clips with no usable video at all are left exactly as the audio model heard them
        any_video = has.any(1)[:, None, None].to(audio.dtype)
        return audio + self.out(x).to(audio.dtype) * any_video
