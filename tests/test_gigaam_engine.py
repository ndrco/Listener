from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from audio.stt import GigaAMEngine, Transcript
from audio.stt import gigaam_engine
from core import gigaam_snapshot as snapshot
from core.config import SttCfg

ROOT = Path(__file__).resolve().parents[1]


def packet(text="", raw=""):
    return {"e2e": SimpleNamespace(text=text), "raw": SimpleNamespace(text=raw)}


class Stream:
    def __init__(self, packets, tail=None):
        self.packets = iter(packets)
        self.tail = tail or packet()
        self.audio = []
        self.flushed = 0

    def transcribe_partial(self, waveform):
        self.audio.append(waveform)
        return next(self.packets)

    def flush(self):
        self.flushed += 1
        if isinstance(self.tail, Exception):
            raise self.tail
        return self.tail


@pytest.fixture
def factory(monkeypatch, tmp_path):
    loads, streams = [], []
    monkeypatch.setattr(gigaam_engine, "prepare_snapshot", lambda directory, download: tmp_path)

    def load(engine):
        loads.append(engine.active_device)
        stream = streams.pop(0)
        if isinstance(stream, Exception):
            raise stream
        engine._model = SimpleNamespace(create_stream=lambda **kw: stream)

    monkeypatch.setattr(GigaAMEngine, "_load_model", load)
    return loads, streams


def settings(**overrides):
    return SttCfg(enabled=True, **{"device": "cpu", "blacklist_path": None, **overrides})


def test_pinned_load_once_and_new_stream_per_utterance(monkeypatch, tmp_path):
    from transformers import AutoModel

    loads, streams = [], []
    monkeypatch.setattr(gigaam_engine, "prepare_snapshot", lambda path, download: tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def create_stream(**kwargs):
        streams.append(kwargs)
        return Stream([packet()], packet("Стоп!", "стоп"))

    def load(path, **kwargs):
        loads.append((path, kwargs))
        return SimpleNamespace(eval=lambda: SimpleNamespace(create_stream=create_stream))

    monkeypatch.setattr(AutoModel, "from_pretrained", load)
    engine = GigaAMEngine(settings(device="auto", language="auto", future_context_ms=320))
    for _ in range(2):
        result = engine.transcribe([1, 2], sample_rate=16000)
        assert result.text == "Стоп!"
    assert loads == [(str(tmp_path), dict(
        trust_remote_code=True, local_files_only=True, language="auto",
        device="cuda", fp16_encoder=True,
    ))]
    # One discarded CUDA warmup and two independent utterances.
    assert streams == [{"language": "auto", "future_context_ms": 320}] * 3


def test_engine_preserves_deltas_repeats_spaces_and_flush(factory):
    _, streams = factory
    stream = Stream(
        [packet("да", "да"), packet(" да", " да"), packet(" распоз", " распо")],
        packet("наю!", "знаю"),
    )
    streams.append(stream)
    engine = GigaAMEngine(settings())
    pcm = np.zeros(32003, np.int16)
    pcm[:3] = [-32768, 0, 32767]
    result = engine.transcribe(pcm.tobytes(), sample_rate=16000)
    assert result.text == "да да распознаю!"
    assert result.raw_text == "да да распознаю"
    assert result.partials[1] == ("да да", "да да")
    assert result.partials[-1] == (result.text, result.raw_text)
    assert stream.flushed == 1
    audio = torch.cat(stream.audio)
    assert audio.ndim == 1 and audio.dtype == torch.float32
    np.testing.assert_array_equal(audio.numpy(), pcm / 32768.0)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_resample_complete_segment(factory, rate):
    _, streams = factory
    stream = Stream([packet()])
    streams.append(stream)
    engine = GigaAMEngine(settings())
    assert engine.transcribe(np.zeros(rate, np.int16), sample_rate=rate) is None
    assert stream.audio[0].shape == (16000,)
    assert stream.flushed == 1
    assert engine.transcribe(b"", sample_rate=rate) is None
    assert stream.flushed == 1
    with pytest.raises(ValueError, match="mono"):
        engine.transcribe(np.zeros((12, 2), np.int16), sample_rate=rate)


def test_load_oom_fallback(factory):
    loads, streams = factory
    streams.extend([torch.cuda.OutOfMemoryError("OOM"), Stream([])])
    engine = GigaAMEngine(settings(device="cuda:0"))
    assert loads == ["cuda:0", "cpu"]
    assert engine.active_device == "cpu"


def test_flush_oom_replays_entire_segment_only_once(factory):
    loads, streams = factory
    gpu = Stream([packet("Не публиковать")], RuntimeError("CUDA out of memory"))
    cpu = Stream([packet("Стоп", "стоп")], packet("!"))
    streams.extend([gpu, cpu])
    engine = GigaAMEngine(settings(device="cuda"))
    result = engine.transcribe([200, -200], sample_rate=16000)
    assert result == Transcript("Стоп!", "стоп", (("Стоп", "стоп"), ("Стоп!", "стоп")))
    assert loads == ["cuda", "cpu"]
    assert engine.active_device == "cpu"
    assert torch.equal(gpu.audio[0], cpu.audio[0])
    assert gpu.flushed == cpu.flushed == 1


def test_non_oom_and_cpu_failures_are_not_silence(factory):
    loads, streams = factory
    streams.append(Stream([packet()], RuntimeError("decoder failed")))
    engine = GigaAMEngine(settings(device="cuda"))
    with pytest.raises(RuntimeError, match="decoder failed"):
        engine.transcribe([1], sample_rate=16000)
    assert loads == ["cuda"]
    streams.extend([Stream([packet()], RuntimeError("CUDA out of memory")),
                    Stream([packet()], RuntimeError("CPU out of memory"))])
    engine = GigaAMEngine(settings(device="cuda"))
    with pytest.raises(RuntimeError, match="CPU out of memory"):
        engine.transcribe([1], sample_rate=16000)
    assert loads == ["cuda", "cuda", "cpu"]


def test_blacklist_after_flush(factory, tmp_path):
    _, streams = factory
    path = tmp_path / "filter.txt"
    path.write_text("[phrases]\nСпасибо\n[words]\n1988\n")
    streams.append(Stream([packet("Спаси")], packet("бо!")))
    engine = GigaAMEngine(settings(blacklist_path=str(path)))
    assert engine.transcribe([1], sample_rate=16000) is None
    streams.append(Stream([packet("19", "19")], packet("88, Ура!", "88 ура")))
    engine = GigaAMEngine(settings(blacklist_path=str(path)))
    result = engine.transcribe([1], sample_rate=16000)
    assert result.text == "Ура!"
    assert result.partials == (("Ура!", "1988 ура"),)


def test_required_snapshot_files_and_offline_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot, "urlopen", lambda *a, **k: pytest.fail("network"))
    with pytest.raises(FileNotFoundError) as error:
        snapshot.prepare_snapshot(tmp_path)
    for name in snapshot.SHA256:
        assert name in str(error.value)
    assert GigaAMEngine(SttCfg(enabled=False)).transcribe([1], sample_rate=16000) is None


def test_snapshot_download_verifies_before_install_and_never_overwrites(tmp_path, monkeypatch):
    name = "modeling_gigaam.py"
    path = tmp_path / name
    monkeypatch.setattr(snapshot, "SHA256", {name: hashlib.sha256(b"ok").hexdigest()})
    calls = []

    def download(url, timeout):
        calls.append(url)
        return BytesIO(b"broken" if len(calls) == 1 else b"ok")

    monkeypatch.setattr(snapshot, "urlopen", download)
    with pytest.raises(ValueError, match="SHA-256"):
        snapshot.prepare_snapshot(tmp_path, download=True)
    assert not list(tmp_path.iterdir())
    assert snapshot.prepare_snapshot(tmp_path, download=True) == tmp_path
    assert path.read_bytes() == b"ok"
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        snapshot.prepare_snapshot(tmp_path, download=True)
    assert path.read_bytes() == b"modified"
    assert calls == [f"{snapshot.MODEL_URL}/{name}"] * 2


def test_gigaam_engine_blacklist_splits_phrases_and_words():
    engine = GigaAMEngine(SttCfg(enabled=False))
    engine._blacklist_phrases = {  # pylint: disable=protected-access
        engine._normalize_blacklist_phrase("Спасибо"),  # pylint: disable=protected-access
        engine._normalize_blacklist_phrase("Всем пока"),  # pylint: disable=protected-access
    }
    engine._blacklist_words = {  # pylint: disable=protected-access
        engine._normalize_blacklist_word("1988"),  # pylint: disable=protected-access
    }

    assert engine._apply_blacklist("Спасибо!") is None  # pylint: disable=protected-access
    assert engine._apply_blacklist("Всем пока...") is None  # pylint: disable=protected-access
    assert (
        engine._apply_blacklist("Спасибо, Марина!") == "Спасибо, Марина!"
    )  # pylint: disable=protected-access
    assert (
        engine._apply_blacklist("Спасибо, спасибо!") == "Спасибо, спасибо!"
    )  # pylint: disable=protected-access
    assert (
        engine._apply_blacklist("1988, 1988! Ура! Здорово! 1888!")
        == "Ура! Здорово! 1888!"
    )  # pylint: disable=protected-access
    assert engine._apply_blacklist("1988, 1988.") is None  # pylint: disable=protected-access
    assert engine._apply_blacklist("19880") == "19880"  # pylint: disable=protected-access


def test_gigaam_engine_loads_blacklist_sections(tmp_path):
    blacklist = tmp_path / "blacklist.txt"
    blacklist.write_text(
        """
        [phrases]
        Спасибо

        [words]
        1988
        """,
        encoding="utf-8",
    )
    engine = GigaAMEngine(SttCfg(enabled=False, blacklist_path=str(blacklist)))

    engine._load_blacklist()  # pylint: disable=protected-access

    assert engine._blacklist_phrases == {"спасибо"}  # pylint: disable=protected-access
    assert engine._blacklist_words == {"1988"}  # pylint: disable=protected-access


def test_project_blacklist_blocks_thanks_for_attention_hallucination():
    engine = GigaAMEngine(
        SttCfg(
            enabled=False,
            blacklist_path=str(ROOT / "config" / "blacklist.txt"),
        )
    )
    engine._load_blacklist()  # pylint: disable=protected-access

    assert engine._apply_blacklist("Спасибо за внимание!") is None  # pylint: disable=protected-access
