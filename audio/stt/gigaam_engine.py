"""One GigaAM model per worker, one RNN-T stream per complete VAD segment."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import logging
from pathlib import Path
import re
from typing import Any, Iterable
import unicodedata

import numpy as np

from core.config import SttCfg, cfg
from core.gigaam_snapshot import prepare_snapshot


log = logging.getLogger(__name__)
_BLACKLIST_SPACE_RE = re.compile(r"\s+")
_BLACKLIST_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_SAMPLE_RATE = 16_000


@dataclass(frozen=True, slots=True)
class Transcript:
    text: str
    raw_text: str
    # Cumulative hypotheses of the successful attempt, including the flush tail.
    partials: tuple[tuple[str, str], ...] = ()


class GigaAMEngine:
    def __init__(self, config: SttCfg) -> None:
        self._config = config
        self._model: Any = None
        self._blacklist_phrases: set[str] = set()
        self._blacklist_words: set[str] = set()
        self.active_device = "disabled"
        if not config.enabled:
            return

        directory = cfg.paths.root / Path(config.model_path).expanduser()
        self._directory = prepare_snapshot(directory, download=not config.local_files_only)
        import torch

        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cpu" and not re.fullmatch(r"cuda(?::\d+)?", device):
            raise ValueError(f"Unsupported audio.stt.device: {device}")
        self.active_device = device
        self._load_blacklist()
        try:
            self._load_model()
        except RuntimeError as exc:
            if not self._is_cuda_oom(exc):
                raise
        else:
            return
        # The exception traceback may still own CUDA tensors inside the except block.
        self._switch_to_cpu()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModel

        self._model = AutoModel.from_pretrained(
            str(self._directory),
            trust_remote_code=True,
            local_files_only=True,
            language=self._config.language,
            device=self.active_device,
            fp16_encoder=self.active_device.startswith("cuda"),
        ).eval()
        if self.active_device.startswith("cuda"):
            # Pay the first CUDA kernel setup cost before opening the microphone.
            self._decode(torch.zeros(_SAMPLE_RATE, dtype=torch.float32))
        log.info("GigaAM loaded on %s from %s", self.active_device, self._directory)

    def _is_cuda_oom(self, exc: RuntimeError) -> bool:
        import torch

        return self.active_device.startswith("cuda") and (
            isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        )

    def _switch_to_cpu(self) -> None:
        import torch

        log.warning("GigaAM ran out of CUDA memory. Retrying once on CPU.")
        self._model = None
        self.active_device = "cpu"
        gc.collect()
        torch.cuda.empty_cache()
        self._load_model()

    def transcribe(
        self, batch_pcm: np.ndarray | bytes | Iterable[int], *, sample_rate: int
    ) -> Transcript | None:
        """Convert mono PCM to a CPU tensor so a failed GPU attempt can be replayed."""
        if not self._config.enabled:
            return None
        if sample_rate <= 0:
            raise ValueError("STT sample_rate must be positive")
        if isinstance(batch_pcm, (bytes, bytearray, memoryview)):
            pcm = np.frombuffer(batch_pcm, dtype="<i2")
        elif isinstance(batch_pcm, np.ndarray):
            if batch_pcm.ndim > 1 and batch_pcm.shape[1:] != (1,):
                raise ValueError("STT expects mono PCM")
            pcm = batch_pcm.reshape(-1)
        else:
            pcm = np.fromiter(batch_pcm, dtype=np.int16)
        if pcm.size == 0:
            return None

        import torch

        audio = torch.from_numpy(pcm.astype(np.float32) / 32768.0)
        if sample_rate != _SAMPLE_RATE:
            # Segments are independent. Never carry resampler state across silence.
            from torchaudio.functional import resample

            audio = resample(audio, sample_rate, _SAMPLE_RATE)
        if self._model is None:
            self._load_model()
        try:
            return self._decode(audio)
        except RuntimeError as exc:
            if not self._is_cuda_oom(exc):
                raise
        self._switch_to_cpu()
        return self._decode(audio)

    def _decode(self, audio: Any) -> Transcript | None:
        stream = self._model.create_stream(
            future_context_ms=self._config.future_context_ms,
            language=self._config.language,
        )
        # Packet size is independent of the model's future context. A delta
        # may be whitespace, part of a word, or an exact repetition.
        def packets():
            for packet in audio.split(_SAMPLE_RATE):
                yield stream.transcribe_partial(packet)
            yield stream.flush()

        text = raw = ""
        partials: list[tuple[str, str]] = []
        for result in packets():
            text += result["e2e"].text
            raw += result["raw"].text
            current = text.strip()
            if current and (not partials or partials[-1][0] != current):
                partials.append((current, raw.strip()))

        text = text.strip()
        filtered = self._apply_blacklist(text) if text else None
        if not filtered:
            return None
        if filtered != text:
            # A forbidden word can straddle two packets.
            partials = [(filtered, raw.strip())]
        return Transcript(filtered, raw.strip(), tuple(partials))

    def _load_blacklist(self) -> None:
        self._blacklist_phrases.clear()
        self._blacklist_words.clear()

        path = self._get_blacklist_path()
        if path is None:
            log.info("audio.stt.gigaam: blacklist disabled (blacklist_path not configured)")
            return

        try:
            content = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            log.info("audio.stt.gigaam: blacklist file not found at %s", path)
            return
        except OSError:
            log.exception("audio.stt.gigaam: failed to read blacklist at %s", path)
            return

        section = "phrases"
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parsed_section = _parse_blacklist_section(line)
            if parsed_section is not None:
                section = parsed_section
                continue
            if section == "words":
                normalized_word = self._normalize_blacklist_word(line)
                if normalized_word:
                    self._blacklist_words.add(normalized_word)
                continue
            normalized_phrase = self._normalize_blacklist_phrase(line)
            if normalized_phrase:
                self._blacklist_phrases.add(normalized_phrase)
        log.info(
            "audio.stt.gigaam: blacklist loaded from %s (%d phrases, %d words)",
            path,
            len(self._blacklist_phrases),
            len(self._blacklist_words),
        )

    def _get_blacklist_path(self) -> Path | None:
        blacklist_path = self._config.blacklist_path
        if not blacklist_path:
            return None
        try:
            path = Path(blacklist_path).expanduser()
        except (TypeError, ValueError):
            return None
        return cfg.paths.root / path

    def _is_blacklisted(self, phrase: str) -> bool:
        if not self._blacklist_phrases:
            return False
        candidate = self._normalize_blacklist_phrase(phrase)
        if not candidate:
            return False
        return candidate in self._blacklist_phrases

    def _apply_blacklist(self, phrase: str) -> str | None:
        if self._is_blacklisted(phrase):
            return None
        if not self._blacklist_words:
            return phrase
        filtered = self._remove_blacklisted_words(phrase)
        if not self._normalize_blacklist_phrase(filtered):
            return None
        return filtered

    @staticmethod
    def _normalize_blacklist_phrase(phrase: str) -> str:
        """Normalize text for blacklist matching.

        Rules:
        - trim and collapse whitespace,
        - compare case-insensitively,
        - ignore Unicode punctuation and symbol marks,
        - preserve token boundaries when punctuation appears inside the text.
        """

        if not phrase:
            return ""

        collapsed = _BLACKLIST_SPACE_RE.sub(" ", str(phrase)).strip().casefold()
        if not collapsed:
            return ""

        normalized_chars: list[str] = []
        for ch in collapsed:
            category = unicodedata.category(ch)
            if category.startswith(("P", "S")):
                normalized_chars.append(" ")
                continue
            normalized_chars.append(ch)
        return _BLACKLIST_SPACE_RE.sub(" ", "".join(normalized_chars)).strip()

    @classmethod
    def _normalize_blacklist_word(cls, word: str) -> str:
        normalized = cls._normalize_blacklist_phrase(word)
        if " " in normalized:
            return ""
        return normalized

    def _remove_blacklisted_words(self, phrase: str) -> str:
        if not phrase or not self._blacklist_words:
            return phrase

        parts: list[str] = []
        cursor = 0
        removed = False
        for match in _BLACKLIST_WORD_RE.finditer(phrase):
            word = self._normalize_blacklist_word(match.group(0))
            if word not in self._blacklist_words:
                continue
            parts.append(phrase[cursor : match.start()])
            cursor = match.end()
            removed = True
        if not removed:
            return phrase
        parts.append(phrase[cursor:])
        return _cleanup_blacklisted_word_removal("".join(parts))


def _parse_blacklist_section(line: str) -> str | None:
    value = line.strip().casefold()
    if value in {"[phrases]", "phrases:", "фразы:", "[фразы]"}:
        return "phrases"
    if value in {"[words]", "words:", "слова:", "[слова]"}:
        return "words"
    return None


def _cleanup_blacklisted_word_removal(text: str) -> str:
    value = _BLACKLIST_SPACE_RE.sub(" ", str(text or "")).strip()
    if not value:
        return ""
    value = re.sub(r"^[\s,.;:!?…]+", "", value)
    value = re.sub(r"\s+([,.;:!?…])", r"\1", value)
    value = re.sub(r"([,.;:])\s*([,.;:])", r"\1", value)
    value = re.sub(r"([!?…])\s*([!?…])", r"\1", value)
    value = re.sub(r"([,.;:])\s*([!?…])", r"\2", value)
    value = re.sub(r"\(\s*\)", "", value)
    value = re.sub(r"\[\s*\]", "", value)
    value = re.sub(r"\{\s*\}", "", value)
    value = _BLACKLIST_SPACE_RE.sub(" ", value).strip()
    value = re.sub(r"^[\s,.;:!?…]+", "", value)
    return value.strip()
