"""Translate completed VAD segments into ordered, text-only STT events."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
import logging
import time
from typing import Any, Awaitable, Callable

from core import perf
from core.bus import EventBus, bus as default_bus
from core.config import SttCfg, cfg
from audio.writer import BufferedSpeechWriter, SpeechSegment
from .gigaam_engine import GigaAMEngine

log = logging.getLogger(__name__)
FinalCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


class StreamingTranscriber:
    def __init__(
        self,
        writer: BufferedSpeechWriter,
        *,
        stt_config: SttCfg | None = None,
        bus: EventBus | None = None,
        llm_queue_maxsize: int = 0,
        on_final: FinalCallback | None = None,
    ) -> None:
        self._writer = writer
        self._bus = bus or default_bus
        self._config = stt_config or cfg.audio.stt
        self._engine: GigaAMEngine | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._task: asyncio.Task[None] | None = None
        self._on_final = on_final
        # AudioAgent uses the callback. Do not retain a second unread copy forever.
        self._queue_size = llm_queue_maxsize if llm_queue_maxsize > 0 else 32
        self._llm_queue: asyncio.Queue[str] | None = None
        if on_final is None or llm_queue_maxsize > 0:
            self._llm_queue = asyncio.Queue(self._queue_size)
        self._segment_index = 0
        self._last_error: str | None = None
        self._queue_ms: float | None = None

    @property
    def llm_queue(self) -> asyncio.Queue[str]:
        if self._llm_queue is None:
            self._llm_queue = asyncio.Queue(self._queue_size)
        return self._llm_queue

    def status(self) -> dict[str, Any]:
        state = "started" if self._task and not self._task.done() else "stopped"
        if not self._config.enabled:
            state = "disabled"
        elif self._last_error:
            state = "failed"
        return {
            "state": state,
            "device": self._engine.active_device if self._engine else None,
            "error": self._last_error,
            "queue_depth": self._writer.queue.qsize(),
            "queue_ms": self._queue_ms,
            "dropped_segments": self._writer.dropped_segments,
        }

    async def start(self) -> None:
        if self._task is not None:
            return
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="GigaAM")
        try:
            self._engine = await asyncio.get_running_loop().run_in_executor(
                self._executor, GigaAMEngine, self._config
            )
        except (Exception, asyncio.CancelledError) as exc:
            self._last_error = f"GigaAM startup failed: {exc}"
            await self.stop()
            raise
        self._last_error = None
        self._task = asyncio.create_task(self._run(), name="StreamingTranscriber")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if self._executor:
            await asyncio.to_thread(self._executor.shutdown, cancel_futures=True)
            self._executor = None
        self._engine = None

    async def __aenter__(self) -> StreamingTranscriber:
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.stop()

    async def _run(self) -> None:
        queue = self._writer.queue
        while True:
            try:
                segment = await asyncio.wait_for(queue.get(), timeout=self._config.queue_wait_s)
            except asyncio.TimeoutError:
                continue
            try:
                await self._process_segment(segment)
            except Exception as exc:
                self._last_error = f"GigaAM transcription failed: {exc}"
                log.exception(
                    "audio.stt: transcription failed for segment #%d (device=%s)",
                    self._segment_index, self._engine.active_device,
                )
            finally:
                queue.task_done()

    async def _process_segment(self, segment: SpeechSegment) -> None:
        self._segment_index += 1
        engine = self._engine
        assert engine is not None
        if not self._config.enabled:
            return
        if segment.channels != 1:
            raise ValueError(f"GigaAM requires mono PCM, received {segment.channels} channels")
        metadata = dict(segment.metadata)
        metadata.pop("pcm_data", None)
        metadata.pop("data", None)
        segment_id = segment.segment_id or metadata.get("segment_id") or perf.new_id("seg")
        started = perf.now_ns()
        self._queue_ms = perf.elapsed_ms(metadata.pop("queued_ns", None), started)
        perf.emit(
            "stt", "gigaam_start", segment_id=segment_id, device=engine.active_device,
            duration_ms=segment.duration_ms, bytes=len(segment.data), queue_ms=self._queue_ms,
        )
        result = await asyncio.get_running_loop().run_in_executor(
            self._executor, partial(engine.transcribe, segment.data, sample_rate=segment.sample_rate)
        )
        self._last_error = None
        elapsed = perf.elapsed_ms(started)
        perf.emit(
            "stt", "gigaam_done", segment_id=segment_id, device=engine.active_device,
            duration_ms=elapsed, results=int(result is not None),
        )
        if result is None:
            return

        phrase_id = metadata.get("phrase_id") or perf.new_id("phrase")
        metadata.update(
            segment_id=segment_id,
            phrase_id=phrase_id,
            segment_index=self._segment_index,
            start_timestamp=segment.start_timestamp,
            end_timestamp=segment.end_timestamp,
            duration_ms=segment.duration_ms,
            sample_rate=segment.sample_rate,
            channels=segment.channels,
            frames=segment.frames,
            voice_frames=segment.voice_frames,
            confidence=self._estimate_confidence(metadata),
            stt_started_ns=started,
            stt_ms=elapsed,
            stt_queue_ms=self._queue_ms,
            stt_device=engine.active_device,
        )
        for text, raw_text in result.partials:
            await self._safe_publish(
                self._config.partial_topic,
                dict(metadata, text=text, raw_text=raw_text, is_final=False),
            )
        payload = dict(
            metadata, text=result.text, raw_text=result.raw_text, is_final=True,
            timestamp=time.time(), reason="segment_end",
        )
        await self._safe_publish(self._config.final_topic, payload)
        perf.emit(
            "stt", "final_published", segment_id=segment_id, phrase_id=phrase_id,
            stt_ms=elapsed, text=perf.text_preview(result.text),
        )
        if self._llm_queue is not None:
            try:
                self._llm_queue.put_nowait(result.text)
            except asyncio.QueueFull:
                log.warning("audio.stt: LLM queue full, dropping transcript from queue")
        if self._on_final is not None:
            try:
                callback = self._on_final(result.text, payload)
                if callback is not None:
                    await callback
            except Exception:
                log.exception("audio.stt: final callback failed")

    @staticmethod
    def _estimate_confidence(metadata: dict[str, Any]) -> float:
        """This is VAD confidence, independent of the words predicted by ASR."""
        best = 0.0
        for key in ("confidence", "vad_probability_max", "vad_probability_avg",
                    "webrtc_probability_max", "silero_probability_max"):
            try:
                best = max(best, float(metadata.get(key)))
            except (TypeError, ValueError):
                continue
        return best

    async def _safe_publish(self, topic: str, payload: dict[str, Any]) -> None:
        try:
            await self._bus.publish(topic, **payload)
        except Exception:
            log.exception("audio.stt: failed to publish %s", topic)
