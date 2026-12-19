"""Audio agent orchestrating microphone → processing → STT pipeline."""

from __future__ import annotations

import asyncio
import contextlib
import logging

from audio.microphone import MicrophoneStream
from audio.processing import AudioProcessor
from audio.writer import BufferedSpeechWriter
from audio.stt.streaming import StreamingTranscriber
from core.bus import EventBus, bus as default_bus
from core.config import cfg

log = logging.getLogger(__name__)

_MIC_RETRIES = 3
_MIC_RETRY_DELAY = 1.0
_FRAME_TIMEOUT = 3.0


class AudioAgent:
    """High level coordinator for the audio capture and STT pipeline."""

    def __init__(self, *, bus: EventBus | None = None) -> None:
        self._bus = bus or default_bus

        self._microphone: MicrophoneStream | None = None
        self._processor: AudioProcessor | None = None
        self._writer: BufferedSpeechWriter | None = None
        self._transcriber: StreamingTranscriber | None = None

        self._exit_stack: contextlib.AsyncExitStack | None = None
        self._microphone_task: asyncio.Task[None] | None = None

        self._capture_error: str | None = None
        self._stt_error: str | None = None
        self._running: bool = False
        self._paused: bool = False
        self._stopping: bool = False

    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------
    async def start(self) -> None:
        if self._running:
            return

        self._paused = False
        self._exit_stack = contextlib.AsyncExitStack()

        self._stt_error = None
        self._capture_error = None
        try:
            self._writer = BufferedSpeechWriter.from_config(bus=self._bus)
            self._transcriber = StreamingTranscriber(
                self._writer,
                bus=self._bus,
                on_final=self._on_final_transcript,
            )
            try:
                # Avoid recording while the model is loading.
                await self._transcriber.start()
            except Exception as exc:
                self._stt_error = str(exc)
                raise
            self._processor = await self._exit_stack.enter_async_context(
                AudioProcessor(bus=self._bus, publish_only=True)
            )
            await self._open_microphone()
            self._running = True
            self._microphone_task = asyncio.create_task(
                self._run_microphone_loop(), name="AudioAgent.microphone"
            )
            log.info("AudioAgent: pipeline started")
        except (Exception, asyncio.CancelledError):
            log.exception("AudioAgent: failed to start pipeline")
            await self._shutdown_resources()
            raise

    async def pause(self) -> None:
        if self._paused:
            return
        self._paused = True
        await self._shutdown_resources()
        log.info("AudioAgent: paused")

    async def resume(self) -> None:
        if not self._paused:
            return
        await self.start()

    async def close(self) -> None:
        self._paused = False
        await self._shutdown_resources()
        log.info("AudioAgent: stopped")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    async def _shutdown_resources(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        try:
            if (
                not self._running
                and self._microphone_task is None
                and self._exit_stack is None
                and self._transcriber is None
                and self._writer is None
            ):
                return

            self._running = False

            task = self._microphone_task
            self._microphone_task = None
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

            if self._microphone is not None:
                await self._microphone.stop()
                self._microphone = None

            if self._transcriber is not None:
                try:
                    await self._transcriber.stop()
                except Exception:
                    log.exception("AudioAgent: failed to stop transcriber")
                self._transcriber = None

            if self._writer is not None:
                try:
                    await self._writer.close()
                except Exception:
                    log.exception("AudioAgent: failed to close writer")
                self._writer = None

            if self._exit_stack is not None:
                try:
                    await self._exit_stack.aclose()
                except Exception:
                    log.exception("AudioAgent: failed to close audio contexts")
                self._exit_stack = None

            self._microphone = None
            self._processor = None
        finally:
            self._stopping = False

    def stt_status(self) -> dict:
        if self._transcriber is not None:
            return self._transcriber.status()
        return {"state": "failed" if self._stt_error else "stopped", "error": self._stt_error}

    def capture_status(self) -> dict:
        return {
            "state": "started" if self._running and not self._capture_error else "failed",
            "error": self._capture_error,
            "aec": self._processor.aec_status() if self._processor else "disabled",
        }

    async def _open_microphone(self) -> None:
        for attempt in range(_MIC_RETRIES):
            if attempt:
                await asyncio.sleep(_MIC_RETRY_DELAY)
            microphone = MicrophoneStream(bus=self._bus, queue_maxsize=32)
            try:
                await microphone.__aenter__()
                await microphone.wait_for_frame(timeout=_FRAME_TIMEOUT)
            except (Exception, asyncio.CancelledError) as exc:
                await microphone.stop()
                self._capture_error = str(exc) or "Microphone failed to start"
                if isinstance(exc, asyncio.CancelledError) or attempt + 1 == _MIC_RETRIES:
                    raise
                log.warning("AudioAgent: microphone unavailable (%s), retrying", exc)
                continue
            self._microphone = microphone
            self._capture_error = None
            return

    async def _run_microphone_loop(self) -> None:
        processor = self._processor
        assert processor is not None
        try:
            while self._running:
                microphone = self._microphone
                assert microphone is not None
                try:
                    # Silence still supplies PCM blocks. A timeout means no callbacks.
                    chunk = await asyncio.wait_for(anext(microphone), timeout=_FRAME_TIMEOUT)
                except (TimeoutError, StopAsyncIteration, OSError, RuntimeError) as exc:
                    self._capture_error = str(exc) or "Microphone lost input frames"
                    log.warning("AudioAgent: %s, reopening input", self._capture_error)
                    await microphone.stop()
                    self._microphone = None
                    await self._open_microphone()
                    continue
                await processor.submit(chunk)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._capture_error = str(exc) or "Audio capture failed"
            self._running = False
            log.exception("AudioAgent: capture stopped")
            if cfg.service.strict_startup:
                await self._bus.publish(
                    cfg.events.app.stop, source="audio", reason=self._capture_error, fatal=True
                )
            if not self._stopping:
                asyncio.create_task(self._shutdown_resources())

    async def _on_final_transcript(self, text: str, payload: dict[str, object]) -> None:
        enriched = dict(payload)
        enriched.setdefault("text", text)
        enriched.setdefault("source", "stt")
        enriched.pop("pcm_data", None)
        try:
            await self._bus.publish(cfg.events.llm.input_text, **enriched)
        except Exception:
            log.exception("AudioAgent: failed to publish llm/input_text event")


__all__ = ["AudioAgent"]
