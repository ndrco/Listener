from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import main as main_module  # noqa: E402
from core.bus import Event  # noqa: E402
from core.config import cfg  # noqa: E402


class FakeBus:
    def __init__(self) -> None:
        self.subscriptions: dict[str, list] = {}
        self.stopped = False

    def start(self) -> None:
        return None

    def subscribe(self, pattern: str, handler) -> None:
        self.subscriptions.setdefault(pattern, []).append(handler)

    async def publish(self, topic: str, **payload) -> None:
        for handler in self.subscriptions.get(topic, []):
            await handler(Event(topic=topic, payload=payload))

    async def stop(self) -> None:
        self.stopped = True


class FakeIndicators:
    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None


class FakeAudioAgent:
    fail_start = False

    def stt_status(self):
        return {"state": "started"}

    def capture_status(self):
        return {"state": "started"}

    async def start(self) -> None:
        if self.fail_start:
            raise RuntimeError("audio boom")

    async def close(self) -> None:
        return None


class FakeSpeakerAgent:
    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def interrupt(self, *, reason: str) -> int:
        return 0


class FakeOpenClawInputAgent:
    def __init__(self, *, on_barge_in_interrupt) -> None:
        self.on_barge_in_interrupt = on_barge_in_interrupt

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def clear_pending_messages(self) -> int:
        return 0


class FakeCodexInputAgent(FakeOpenClawInputAgent):
    def status(self):
        return {"state": "started", "busy": False}


class FakeSpeechGateAgent:
    def __init__(
        self,
        *,
        on_local_stop,
        on_local_speaker_on=None,
        on_local_speaker_off=None,
    ) -> None:
        self.on_local_stop = on_local_stop
        self.on_local_speaker_on = on_local_speaker_on
        self.on_local_speaker_off = on_local_speaker_off

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None


class FakeControlAgent:
    instances: list["FakeControlAgent"] = []

    def __init__(self, *, speech_gate, speaker, status_provider, shutdown_handler) -> None:
        self.status_provider = status_provider
        self.shutdown_handler = shutdown_handler
        self.ready_status = None
        self.closed = False
        self.instances.append(self)

    async def start(self) -> None:
        self.ready_status = self.status_provider()
        await self.shutdown_handler("test")

    async def close(self) -> None:
        self.closed = True


def _patch_runtime(monkeypatch) -> FakeBus:
    fake_bus = FakeBus()
    FakeAudioAgent.fail_start = False
    FakeControlAgent.instances = []
    monkeypatch.setattr(main_module, "load", lambda: None)
    monkeypatch.setattr(main_module, "configure_logging", lambda *, debug, info: None)
    async def _fake_restore_all_ducking():
        return {"restored": False}
    monkeypatch.setattr(main_module, "restore_all_ducking", _fake_restore_all_ducking)
    monkeypatch.setattr(main_module, "bus", fake_bus)
    monkeypatch.setattr(main_module, "indicators", FakeIndicators())
    monkeypatch.setattr(main_module, "AudioAgent", FakeAudioAgent)
    monkeypatch.setattr(main_module, "SpeakerAgent", FakeSpeakerAgent)
    monkeypatch.setattr(main_module, "OpenClawInputAgent", FakeOpenClawInputAgent)
    monkeypatch.setattr(main_module, "CodexInputAgent", FakeCodexInputAgent)
    monkeypatch.setattr(main_module, "SpeechGateAgent", FakeSpeechGateAgent)
    monkeypatch.setattr(main_module, "ControlAgent", FakeControlAgent)
    return fake_bus


def test_main_best_effort_startup_does_not_raise_when_critical_component_fails(monkeypatch):
    async def _runner() -> None:
        old_strict = cfg.service.strict_startup
        old_speaker_enabled = cfg.speaker.enabled
        fake_bus = _patch_runtime(monkeypatch)
        FakeAudioAgent.fail_start = True
        cfg.service.strict_startup = False
        cfg.speaker.enabled = False
        try:
            await main_module.main()
        finally:
            cfg.service.strict_startup = old_strict
            cfg.speaker.enabled = old_speaker_enabled

        assert fake_bus.stopped is True
        assert FakeControlAgent.instances[0].closed is True
        assert FakeControlAgent.instances[0].ready_status["ready"] is False

    asyncio.run(_runner())


def test_main_strict_startup_raises_when_critical_component_fails(monkeypatch):
    async def _runner() -> None:
        old_strict = cfg.service.strict_startup
        old_speaker_enabled = cfg.speaker.enabled
        fake_bus = _patch_runtime(monkeypatch)
        FakeAudioAgent.fail_start = True
        cfg.service.strict_startup = True
        cfg.speaker.enabled = False
        try:
            with pytest.raises(RuntimeError, match="strict startup failed"):
                await main_module.main()
        finally:
            cfg.service.strict_startup = old_strict
            cfg.speaker.enabled = old_speaker_enabled

        assert fake_bus.stopped is True
        assert FakeControlAgent.instances[0].closed is True

    asyncio.run(_runner())


def test_readiness_tracks_live_stt_errors_and_recovery():
    status = main_module.RuntimeStatus()
    stt = {"state": "started", "device": "cuda", "error": None}
    status.watch("stt", lambda: stt)
    assert status.as_dict()["ready"]
    stt.update(state="failed", error="decoder error")
    assert not status.as_dict()["ready"]
    assert status.as_dict()["last_error"] == "decoder error"
    stt.update(state="started", device="cpu", error=None)
    assert status.as_dict()["components"]["stt"]["device"] == "cpu"
    assert status.as_dict()["ready"]


@pytest.mark.asyncio
async def test_strict_runtime_capture_failure_exits_with_error(monkeypatch):
    bus = _patch_runtime(monkeypatch)

    async def lose_input(self):
        await bus.publish(cfg.events.app.stop, source="audio", reason="no frames", fatal=True)

    monkeypatch.setattr(FakeControlAgent, "start", lose_input)
    monkeypatch.setattr(cfg.service, "strict_startup", True)
    with pytest.raises(RuntimeError, match="no frames"):
        await main_module.main()
    assert bus.stopped


@pytest.mark.asyncio
async def test_audio_agent_reopens_input_then_reports_exhausted_retries(monkeypatch):
    from agents import audio_agent

    bus = FakeBus()
    errors = []

    async def on_stop(event):
        errors.append(event.payload)

    bus.subscribe(cfg.events.app.stop, on_stop)
    instances = []

    class Mic:
        def __init__(self, **kwargs):
            instances.append(self)
            self.closed = False

        async def __aenter__(self):
            return self

        async def wait_for_frame(self, timeout):
            if len(instances) > 2:
                raise RuntimeError("no callback")

        async def __anext__(self):
            raise StopAsyncIteration

        async def stop(self):
            self.closed = True

    class Processor:
        def aec_status(self):
            return "disabled"

    monkeypatch.setattr(audio_agent, "MicrophoneStream", Mic)
    monkeypatch.setattr(audio_agent, "_MIC_RETRY_DELAY", 0)
    monkeypatch.setattr(cfg.service, "strict_startup", True)
    agent = audio_agent.AudioAgent(bus=bus)
    agent._processor = Processor()
    await agent._open_microphone()
    agent._running = True
    await agent._run_microphone_loop()
    assert len(instances) == 2 + audio_agent._MIC_RETRIES
    assert all(mic.closed for mic in instances)
    assert agent.capture_status()["state"] == "failed"
    assert errors == [{"source": "audio", "reason": "no callback", "fatal": True}]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["codex", "local", "openclaw"])
async def test_main_routes_only_selected_assistant(monkeypatch, provider):
    _patch_runtime(monkeypatch)
    monkeypatch.setattr(cfg.assistant, "provider", provider)
    monkeypatch.setattr(cfg.openclaw, "enabled", True)
    monkeypatch.setattr(cfg.service, "strict_startup", True)
    calls = []

    async def record_start(self):
        calls.append(type(self))

    monkeypatch.setattr(FakeOpenClawInputAgent, "start", record_start)
    await main_module.main()
    assert calls == {"codex": [FakeCodexInputAgent], "local": [], "openclaw": [FakeOpenClawInputAgent]}[provider]
    status = FakeControlAgent.instances[0].status_provider()
    assert status["ready"]
    if provider == "codex":
        assert status["components"]["codex_input"]["ok"]
        assert "openclaw_input" not in status["components"]
