"""The "parakeet" demo mode: NVIDIA Parakeet CTC for the sound, a lip model to re-rank, Luganda detection.

Nothing here was trained by us. For one stretch of speech:

* language: ``facebook/mms-lid-126`` (CC BY-NC 4.0) gives the probability of Luganda. Above
  ``LID_THRESHOLD`` the English captions are held back; the models cannot transcribe Luganda.
* ears: ``nvidia/parakeet-ctc-0.6b`` (CC BY 4.0), greedy.
* ears + lips: Parakeet proposes up to ``NBEST`` sentences and the larger Auto-AVSR visual model
  (``vsr_trlrs2lrs3vox2avsp_base``; research use only until its data terms are checked) re-ranks
  them by CTC likelihood. Used only when the face passes the usual rules.

``ALPHA`` and ``BETA`` were chosen on film_val + ted_val (8 December 2026).
"""
from __future__ import annotations

import random
import zlib
from pathlib import Path

import numpy as np
import torch

from lipscribe.data.dataset import collate
from lipscribe.preprocessing.features import rms_normalise

SR = 16000
ASR_ID = "nvidia/parakeet-ctc-0.6b"
LID_ID = "facebook/mms-lid-126"
LIPS_CKPT = "pretrained/vsr_trlrs2lrs3vox2avsp_base.pth"
ALPHA, BETA, NBEST, WIDTH = 0.2, 0.5, 20, 64
LID_THRESHOLD = 0.9      # probability of Luganda needed to hold back English
MIN_LID_S = 1.5          # shorter stretches keep the language of the one before


def rerank(hyps: list[tuple[str, float]], lip_score, alpha: float = ALPHA, beta: float = BETA) -> str:
    """hyps: (sentence, audio log score). Returns the sentence with the best combined score."""
    if not hyps:
        return ""
    return max(hyps, key=lambda h: h[1] + alpha * lip_score(h[0]) + beta * len(h[0].split()))[0]


def ctc_labels(vocab: dict[str, int], size: int, blank: int) -> list[str]:
    """pyctcdecode labels in id order: blank is "", special tokens never match a real character."""
    inv = {i: t for t, i in vocab.items()}
    out = []
    for i in range(size):
        t = inv.get(i, f"⁇{i}")
        if i == blank:
            t = ""
        elif t in ("<unk>", "<s>", "</s>", "<pad>"):
            t = f"⁇{i}"
        out.append(t.lower())
    return out


class ParakeetEngine:
    """Models loaded once; ``caption`` runs one stretch of speech."""

    def __init__(self, root: str | Path, lips: str | Path = LIPS_CKPT, device: str | None = None,
                 noise_splits: str | Path = "Data/Noise_splits/splits.csv"):
        from pyctcdecode import build_ctcdecoder
        from transformers import (
            AutoFeatureExtractor,
            AutoModelForCTC,
            AutoProcessor,
            Wav2Vec2ForSequenceClassification,
        )

        from lipscribe.models.pretrained import V4VisualOnly

        root = Path(root)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        half = torch.float16 if self.device.type == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(ASR_ID)
        self.asr = AutoModelForCTC.from_pretrained(ASR_ID, dtype=torch.float32).to(self.device).eval()
        size = self.asr.config.vocab_size
        self.blank = size - 1
        self.labels = ctc_labels(self.processor.tokenizer.get_vocab(), size, self.blank)
        self.decoder = build_ctcdecoder(self.labels)

        self.lid_features = AutoFeatureExtractor.from_pretrained(LID_ID)
        self.lid = Wav2Vec2ForSequenceClassification.from_pretrained(LID_ID, dtype=half).to(self.device).eval()
        self.lug = next(int(i) for i, name in self.lid.config.id2label.items() if name == "lug")

        path = Path(lips) if Path(lips).is_absolute() else root / lips
        if not path.is_file():
            raise FileNotFoundError(f"lip checkpoint not found: {path}")
        self.lips = V4VisualOnly({"head": "avsr_ctc",
                                  "visual_encoder_cfg": {"checkpoint": str(path)}}).to(self.device).eval()
        self.noise_splits = root / noise_splits
        self._pool = None

    # -------------------------------------------------------------- pieces

    def _noisy(self, wave: np.ndarray, snr_db: float | None, key: str) -> np.ndarray:
        wave = np.asarray(wave, dtype=np.float32)
        if snr_db is not None and np.isfinite(snr_db):
            if self._pool is None:
                from lipscribe.data.dataset import read_noise_pool
                from lipscribe.preprocessing.noise import NoisePool
                files = [f for f in read_noise_pool(self.noise_splits, "test") if Path(f).exists()]
                if not files:
                    raise RuntimeError(f"no MUSAN test noise files (looked in {self.noise_splits})")
                self._pool = NoisePool(files)
            rng = random.Random(zlib.crc32(f"{key}|{snr_db:g}".encode()))
            wave = np.asarray(self._pool.mix(wave, float(snr_db), rng)[0], dtype=np.float32)
        return rms_normalise(wave)

    @torch.no_grad()
    def p_luganda(self, wave: np.ndarray) -> float:
        x = self.lid_features(wave, sampling_rate=SR, return_tensors="pt").input_values
        x = x.to(self.device, dtype=self.lid.dtype)
        return float(self.lid(x).logits[0].float().softmax(-1)[self.lug])

    @torch.no_grad()
    def log_probs(self, wave: np.ndarray) -> np.ndarray:
        x = self.processor(wave, sampling_rate=SR, return_tensors="pt")
        x = {k: v.to(self.device) for k, v in x.items() if torch.is_tensor(v)}
        return self.asr(**x).logits[0].float().log_softmax(-1).cpu().numpy()

    def greedy(self, lp: np.ndarray) -> str:
        ids = lp.argmax(-1)
        pieces = [self.labels[int(a)] for k, a in enumerate(ids)
                  if a != self.blank and (k == 0 or a != ids[k - 1])]
        return " ".join("".join(p for p in pieces if not p.startswith("⁇")).replace("▁", " ").split())

    def nbest(self, lp: np.ndarray) -> list[tuple[str, float]]:
        out: dict[str, float] = {}
        for beam in self.decoder.decode_beams(np.ascontiguousarray(lp, dtype=np.float32), beam_width=WIDTH):
            text = " ".join(beam[0].replace("▁", " ").split())
            out.setdefault(text, float(beam[-2]))
            if len(out) >= NBEST:
                break
        return list(out.items())

    @torch.no_grad()
    def lip_log_probs(self, crops: np.ndarray, valid: np.ndarray) -> torch.Tensor:
        n = len(crops)
        batch = collate([{"utt_id": "seg", "speaker": "demo", "video": crops, "video_valid": valid,
                          "audio": np.zeros(n * 640, np.float32), "snr_db": float("inf"), "text": "",
                          "target": np.zeros(0, dtype=np.int64)}])
        batch = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in batch.items()}
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            o = self.lips(batch)
        return o["log_probs"][:int(o["lengths"][0]), 0].float().cpu()

    @staticmethod
    def lip_score(lp: torch.Tensor, text: str) -> float:
        from lipscribe.data import subword
        ids = [int(i) for i in subword.encode(text)] if text else []
        if not ids:
            return float(lp[:, 0].sum())
        v = -torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([ids]), [lp.shape[0]], [len(ids)],
                                          blank=0, reduction="sum")
        return float(v) if torch.isfinite(v) else -1e4

    # -------------------------------------------------------------- one stretch of speech

    def caption(self, wave: np.ndarray, crops: np.ndarray, valid: np.ndarray, lips_ok: bool,
                snr_db: float | None = None, key: str = "", greedy: bool = False,
                previous_language: str = "en") -> dict:
        """-> {ears, lips, language ("en" or "lg"), lips_used}. Luganda: both captions empty."""
        wave = self._noisy(wave, snr_db, key)
        language = previous_language
        if len(wave) >= MIN_LID_S * SR:
            language = "lg" if self.p_luganda(wave) >= LID_THRESHOLD else "en"
        if language == "lg":
            return {"ears": "", "lips": "", "language": "lg", "lips_used": False}
        lp = self.log_probs(wave)
        ears = self.greedy(lp)
        used = bool(lips_ok) and not greedy and bool(ears)
        lips = ears
        if used:
            visual = self.lip_log_probs(crops, valid)
            lips = rerank(self.nbest(lp), lambda t: self.lip_score(visual, t))
        return {"ears": ears, "lips": lips, "language": "en", "lips_used": used}
