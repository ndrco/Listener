from __future__ import annotations

import asyncio
import logging
from threading import Event as ThreadEvent, get_ident
from types import SimpleNamespace

import pytest

from agents.audio_agent import AudioAgent
from audio.stt import StreamingTranscriber, Transcript, streaming
from audio.writer import BufferedSpeechWriter, SpeechSegment
from core.bus import Event, EventBus
from core.config import SttCfg, cfg


class RecordingBus:
    def __init__(self):
        self.events = []

    async def publish(self, topic, **payload):
        self.events.append((topic, payload))


def segment(index=1):
    return SpeechSegment(
        data=b"\x01\x02" * 16,
        sample_rate=16000,
        channels=1,
        start_timestamp=123.25,
        end_timestamp=123.75,
        duration_ms=500.0,
        frames=50,
        voice_frames=45,
        segment_id=f"seg-{index}",
        metadata={"vad_probability_max": 0.95, "phrase_id": f"phrase-{index}",
                  "pcm_data": b"private", "data": b"private"},
    )


def writer():
    return SimpleNamespace(queue=asyncio.Queue(), dropped_segments=0)


class FakeEngine:
    active_device = "cpu"

    def __init__(self, config):
        self.config = config

    def transcribe(self, data, *, sample_rate):
        assert (data, sample_rate) == (segment().data, 16000)
        return Transcript("Да, да!", "да да", (("Да", "да"), ("Да, да!", "да да")))


@pytest.mark.asyncio
async def test_ordered_pipeline_one_llm_event_per_segment(monkeypatch):
    monkeypatch.setattr(streaming, "GigaAMEngine", FakeEngine)
    config = SttCfg(enabled=True, partial_topic="test/partial", final_topic="test/final")
    bus, source = RecordingBus(), writer()
    agent = AudioAgent(bus=bus)
    async with StreamingTranscriber(
        source, stt_config=config, bus=bus, llm_queue_maxsize=2, on_final=agent._on_final_transcript,
    ) as transcriber:
        for i in [1, 2]:
            await source.queue.put(segment(i))
        await asyncio.wait_for(source.queue.join(), timeout=2)
        assert [transcriber.llm_queue.get_nowait() for _ in range(2)] == ["Да, да!"] * 2
        assert transcriber.status()["device"] == "cpu"
    expected = [config.partial_topic] * 2 + [config.final_topic, cfg.events.llm.input_text]
    assert [topic for topic, _ in bus.events] == expected * 2
    for i, (_, payload) in enumerate(bus.events):
        assert payload["segment_id"] == f"seg-{i // 4 + 1}"
        assert payload["phrase_id"] == f"phrase-{i // 4 + 1}"
        assert payload["start_timestamp"] == 123.25
        assert payload["confidence"] == pytest.approx(0.95)
        assert payload["stt_started_ns"] > 0 and payload["stt_ms"] >= 0
        assert payload["stt_device"] == "cpu"
        assert not any(isinstance(v, bytes) for v in payload.values())
        assert payload["is_final"] == (i % 4 >= 2)
        assert payload["text"] == ("Да" if i % 4 == 0 else "Да, да!")
        assert payload["raw_text"] == ("да" if i % 4 == 0 else "да да")


@pytest.mark.asyncio
async def test_load_and_transcribe_run_in_same_background_thread(monkeypatch):
    release = ThreadEvent()
    ids = []

    class Engine(FakeEngine):
        def __init__(self, config):
            ids.append(get_ident())
            assert release.wait(2)

        def transcribe(self, *args, **kwargs):
            ids.append(get_ident())
            assert release.wait(2)
            return super().transcribe(*args, **kwargs)

    monkeypatch.setattr(streaming, "GigaAMEngine", Engine)
    source = writer()
    transcriber = StreamingTranscriber(source, bus=RecordingBus(), stt_config=SttCfg(enabled=True))
    start = asyncio.create_task(transcriber.start())
    try:
        for i in [1, 2]:
            async with asyncio.timeout(1):
                while len(ids) != i:
                    await asyncio.sleep(0.005)
            assert ids[-1] != get_ident()
            release.set()
            if i == 1:
                await start
                release.clear()
                await source.queue.put(segment())
        await asyncio.wait_for(source.queue.join(), timeout=2)
        assert ids[0] == ids[1]
    finally:
        release.set()
        await transcriber.stop()


@pytest.mark.asyncio
async def test_error_then_silence_then_success(monkeypatch, caplog):
    results = iter([RuntimeError("decoder failed"), None, Transcript("стоп", "стоп")])

    class Engine(FakeEngine):
        def transcribe(self, data, *, sample_rate):
            item = next(results)
            if isinstance(item, Exception):
                raise item
            return item

    monkeypatch.setattr(streaming, "GigaAMEngine", Engine)
    source, bus = writer(), RecordingBus()
    config = SttCfg(enabled=True)
    caplog.set_level(logging.ERROR, logger=streaming.log.name)
    async with StreamingTranscriber(source, bus=bus, stt_config=config) as transcriber:
        for i in range(3):
            await source.queue.put(segment(i))
            await asyncio.wait_for(source.queue.join(), timeout=2)
            status = transcriber.status()
            if i == 0:
                assert status["state"] == "failed"
                assert "decoder failed" in status["error"]
            else:
                assert status["state"] == "started" and not status["error"]
    assert "transcription failed for segment #1 (device=cpu)" in caplog.text
    assert len(bus.events) == 1 and bus.events[0][1]["text"] == "стоп"


@pytest.mark.asyncio
async def test_startup_error_is_visible_and_worker_is_released(monkeypatch):
    def fail(config):
        raise FileNotFoundError("missing model")

    monkeypatch.setattr(streaming, "GigaAMEngine", fail)
    transcriber = StreamingTranscriber(writer(), stt_config=SttCfg(enabled=True))
    with pytest.raises(FileNotFoundError, match="missing model"):
        await transcriber.start()
    assert transcriber.status()["state"] == "failed"
    assert transcriber._executor is None


def frame(number):
    return Event("frame", {
        "sample_rate": 16000, "channels": 1, "voice_activity": True,
        "data": number.to_bytes(2, "little") * 160, "timestamp": number * .01,
    })


@pytest.mark.asyncio
@pytest.mark.parametrize("limits", [dict(max_segment_duration_ms=30), dict(max_segment_bytes=960)])
async def test_continuous_voice_survives_limits_without_pre_roll_overlap(limits):
    source = BufferedSpeechWriter(bus=EventBus(), **limits)
    frames = [frame(n) for n in range(1, 9)]
    for item in frames:
        await source._on_processed_frame(item)
    await source.close()
    assert source.queue.qsize() == 3
    segments = [source.queue.get_nowait() for _ in range(3)]
    assert len({s.segment_id for s in segments}) == 3
    assert b"".join(s.data for s in segments) == b"".join(f.payload["data"] for f in frames)


@pytest.mark.asyncio
async def test_full_queue_drops_oldest_without_blocking_shutdown():
    source = BufferedSpeechWriter(bus=EventBus(), queue_maxsize=1, max_segment_duration_ms=20)
    for n in range(1, 4):
        await source._on_processed_frame(frame(n))
    await asyncio.wait_for(source.close(), timeout=1)
    assert source.dropped_segments == 1
    assert source.queue.get_nowait().data == frame(3).payload["data"]
    source.queue.task_done()
    await asyncio.wait_for(source.queue.join(), timeout=1)


@pytest.mark.asyncio
@pytest.mark.parametrize("roll, silent_ms, expected", [
    (50, 600, 2), (800, 600, 1), (800, 950, 2)
])
async def test_pause_between_vad_regions(roll, silent_ms, expected):
    # The VAD has already spent its own silence window before becoming inactive.
    source = BufferedSpeechWriter(bus=EventBus(), post_roll_ms=roll, pre_roll_ms=0)
    states = [True] * 20 + [False] * (silent_ms // 10) + [True] * 20 + [False] * 105
    for n, active in enumerate(states):
        event = frame(n)
        event.payload["voice_activity"] = active
        await source._on_processed_frame(event)
    assert source.queue.qsize() == expected
    segments = [source.queue.get_nowait() for _ in range(expected)]
    assert sum(s.voice_frames for s in segments) == 40
    await source.close()
