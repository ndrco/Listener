"""Forward accepted phrases to an independent Codex conversation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import suppress
import logging
import uuid

from core.bus import Event, EventBus, bus as default_bus
from core.codex_cli import CodexError, CodexSession, check_codex
from core.config import cfg
from core.sound_indicators import INDICATOR_FORWARDED, emit_indicator

log = logging.getLogger(__name__)


class CodexInputAgent:
    def __init__(
        self, *, bus: EventBus | None = None,
        on_barge_in_interrupt: Callable[[], Awaitable[int]] | None = None,
    ) -> None:
        self._bus = bus or default_bus
        self._interrupt = on_barge_in_interrupt
        self._source = cfg.events.llm.accepted_phrase
        self._target = cfg.events.llm.assistant_reply
        self._queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue(maxsize=8)
        self._worker: asyncio.Task | None = None
        self._turn: asyncio.Task | None = None
        self._error: str | None = None
        self._dropped = 0

    async def start(self) -> None:
        if self._worker:
            return
        if self._target in {self._source, cfg.events.llm.input_text}:
            raise ValueError("Codex reply topic must differ from speech input topics")
        command = await asyncio.to_thread(check_codex, cfg.assistant.codex_command)
        session = CodexSession(command, cfg.assistant.timeout_s)
        self._error = None
        self._worker = asyncio.create_task(self._run(session), name="Listener.codex")
        self._bus.subscribe(self._source, self._on_phrase)

    def status(self) -> dict:
        state = "started" if self._worker and not self._worker.done() else "stopped"
        return {
            "state": "failed" if self._error else state, "error": self._error,
            "busy": self._turn is not None, "queue_depth": self._queue.qsize(),
            "dropped": self._dropped,
        }

    async def _on_phrase(self, event: Event) -> None:
        text = str(event.payload.get("text") or "").strip()
        if event.topic != self._source or not self._worker or not text:
            return
        if event.payload.get("speech_gate_barge_in"):
            await self.clear_pending_messages()
            if self._interrupt:
                await self._interrupt()
        try:
            self._queue.put_nowait((text, str(event.payload.get("phrase_id") or "")))
        except asyncio.QueueFull:
            self._dropped += 1
            log.warning("Codex queue full, dropping incoming phrase")

    async def _run(self, session: CodexSession) -> None:
        while True:
            text, phrase_id = await self._queue.get()
            try:
                self._turn = asyncio.create_task(session.ask(text), name="Listener.codex.turn")
                reply = await self._turn
                self._error = None
                await self._bus.publish(
                    self._target, provider="codex", run_id=uuid.uuid4().hex,
                    phrase_id=phrase_id, text=reply,
                )
                await emit_indicator(INDICATOR_FORWARDED)
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
            except Exception as exc:
                self._error = str(exc) if isinstance(exc, CodexError) else "Codex request failed"
                log.error("Listener: %s", self._error)
            finally:
                self._turn = None
                self._queue.task_done()

    async def clear_pending_messages(self) -> int:
        count = 0
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()
            count += 1
        if self._turn and self._turn.cancel():
            count += 1
        return count

    async def close(self) -> None:
        if self._worker:
            self._bus.unsubscribe(self._source, self._on_phrase)
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
            self._worker = None
        await self.clear_pending_messages()
