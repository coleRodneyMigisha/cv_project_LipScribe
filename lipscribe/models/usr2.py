"""USR 2.0 (Haliassos et al., 2026) as a ready-made lip reader, for the Alienware experiments.

It takes the same 96x96 mouth crops as Auto-AVSR and raw 16 kHz audio. ``modality`` is "v" (lips
only), "a" (sound only) or "av". Unlike our Auto-AVSR wrapper it keeps the attention decoder.
The published weights were trained on LRS3 (TED talks) among others: research use only.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

UNITS = Path(__file__).resolve().parents[1] / "third_party/usr2/unigram1000_units.txt"
SIZES = {                          # conf/model/backbone/*.yaml of the original repository
    "tiny": dict(adim=32, aheads=2, eunits=64, elayers=1, dlayers=1),          # tests only
    "base": dict(adim=512, aheads=8, eunits=2048, elayers=12, dlayers=6),      # tests only
    "large": dict(adim=1024, aheads=16, eunits=4096, elayers=24, dlayers=9),
    "huge": dict(adim=1280, aheads=16, eunits=5120, elayers=32, dlayers=9),
}
MEAN, STD, CROP = 0.421, 0.165, 88


@lru_cache(maxsize=1)
def tokens() -> list[str]:
    return ["<blank>"] + [x.split()[0] for x in UNITS.read_text(encoding="utf8").splitlines()] + ["<eos>"]


@lru_cache(maxsize=1)
def _pieces() -> dict[str, int]:
    return {t: i for i, t in enumerate(tokens()) if t not in ("<blank>", "<unk>", "<eos>")}


def encode(text: str) -> list[int]:
    """Text -> word pieces, fewest pieces per word (the unigram model itself is not published)."""
    table, longest = _pieces(), max(map(len, _pieces()))
    ids: list[int] = []
    for word in re.sub(r"[^A-Z' ]+", " ", text.upper()).split():
        w = "▁" + word
        best: list[list[int] | None] = [[]] + [None] * len(w)
        for end in range(1, len(w) + 1):
            for start in range(max(0, end - longest), end):
                i = table.get(w[start:end])
                if i is not None and best[start] is not None and \
                        (best[end] is None or len(best[start]) + 1 < len(best[end])):
                    best[end] = best[start] + [i]
        ids += best[-1] if best[-1] is not None else [1]
    return ids


def decode(ids) -> str:
    t = tokens()
    return " ".join("".join(t[int(i)] for i in ids if 1 < int(i) < len(t) - 1).replace("▁", " ").split()).lower()


def build(size: str):
    from lipscribe.third_party.usr2.espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
    c = SIZES[size]
    return E2E(len(tokens()), SimpleNamespace(idim=512, ddim=c["adim"], dheads=c["aheads"], dunits=c["eunits"],
                                              gamma_init=0.1, **c))


class USR2:
    def __init__(self, checkpoint: str | Path, size: str, device: str | torch.device = "cuda", beam: int = 20,
                 ctc_weight: float = 0.1):
        from lipscribe.third_party.usr2.espnet.nets.batch_beam_search import BatchBeamSearch
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
        if any(k.startswith("model.backbone.") for k in state):
            state = {k.replace("model.backbone.", "", 1): v for k, v in state.items()
                     if k.startswith("model.backbone.")}
        self.model = build(size)
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.eval().requires_grad_(False)
        if self.device.type == "cuda":              # the encoder is most of the model: half precision
            self.model.encoder.to(torch.bfloat16)
        self.model.to(self.device)
        self.dim = SIZES[size]["adim"]
        self.sos = self.eos = len(tokens()) - 1
        self.search = BatchBeamSearch(beam_size=beam, vocab_size=len(tokens()), scorers=self.model.scorers(),
                                      weights={"decoder": 1.0 - ctc_weight, "ctc": ctc_weight}, sos=self.sos,
                                      eos=self.eos, token_list=tokens(), pre_beam_score_key="decoder")

    def video(self, crops: np.ndarray) -> torch.Tensor:
        """uint8 [T, 96, 96] -> [1, T, 88, 88] as the original demo prepares it."""
        x = torch.from_numpy(np.ascontiguousarray(crops)).to(self.device).float() / 255.0
        o = (x.shape[-1] - CROP) // 2
        return ((x[:, o:o + CROP, o:o + CROP] - MEAN) / STD)[None]

    @torch.no_grad()
    def features(self, crops: np.ndarray | None, wave: np.ndarray | None = None) -> torch.Tensor:
        """[T, D] float32 at 25 frames a second."""
        v = a = None
        dtype = next(self.model.encoder.parameters()).dtype
        if crops is not None:
            v = self.video(crops).to(dtype)
        if wave is not None:
            n = len(crops) * 640 if crops is not None else len(wave) // 640 * 640
            w = np.asarray(wave, np.float32)[:n]
            a = torch.from_numpy(np.pad(w, (0, n - len(w)))).to(self.device, dtype)[None, :, None]
        return self.model.encoder(xs_v=v, xs_a=a)[0].float()

    @torch.no_grad()
    def transcribe(self, feats: torch.Tensor, modality: str) -> str:
        hyps = self.search(x=feats, modality=modality, maxlenratio=1.0, minlenratio=0.0)
        return decode(hyps[0].yseq[1:-1]) if hyps else ""

    @torch.no_grad()
    def score(self, feats: torch.Tensor, texts: list[str], modality: str = "v") -> list[tuple[float, float]]:
        """(CTC, attention) log-likelihood of each sentence given these features."""
        dec = self.model.decoder
        layer = {"v": dec.out_layer_v, "a": dec.out_layer_a, "av": dec.out_layer_av}[modality]
        ctc = {"v": self.model.ctc_v, "a": self.model.ctc_a, "av": self.model.ctc_av}[modality]
        lp = ctc.log_softmax(feats[None])[0].float().cpu()
        out = []
        for text in texts:
            ids = encode(text)
            if ids:
                c = -torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([ids]), [len(lp)], [len(ids)],
                                                  blank=0, reduction="sum")
            else:
                c = lp[:, 0].sum()
            y = torch.tensor([[self.sos] + ids], device=self.device)
            mask = torch.ones(1, y.size(1), y.size(1), dtype=torch.bool, device=self.device).tril()
            h, _ = dec(y, mask, feats[None], None)
            target = torch.tensor(ids + [self.eos], device=self.device)
            att = layer(h)[0].float().log_softmax(-1).gather(1, target[:, None]).sum()
            out.append((float(c) if torch.isfinite(c) else -1e4, float(att)))
        return out
