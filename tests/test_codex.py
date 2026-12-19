"""Codex voice path without a real login, microphone, speakers or network."""

import asyncio
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.codex_input_agent import CodexInputAgent
from agents.speaker_agent import SpeakerAgent
from agents.speech_gate_agent import SpeechGateAgent
from core.bus import Event, EventBus
from core.codex_cli import CodexError, CodexSession, check_codex
from core.config import AssistantCfg, Config, cfg
from core.runtime_state import RuntimeStateStore
from speaker.config import SpeakerConfig
from utils import doctor, listenerctl


@pytest.fixture
def cli(tmp_path, monkeypatch):
    executable = tmp_path / "fake codex"
    executable.write_text(f"#!{sys.executable}\n" + r'''
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
if args == ["login", "status"]:
    print("never log login data", file=sys.stderr)
    sys.exit(int(os.environ.get("TEST_LOGIN_RC", 0)))
text = sys.stdin.read()
with Path(__file__).with_name("requests").open("a") as out:
    print(json.dumps([args, text, os.getpid()]), file=out)
if text == "slow":
    time.sleep(20)
if text == "error":
    print("never log private errors", file=sys.stderr)
    sys.exit(7)
if text == "invalid":
    print("private malformed data")
    sys.exit()
tid = "05a67748-b88a-4256-864c-e0f9f4f4dbae"
if text == "another":
    tid = "05a67748-b88a-4256-864c-e0f9f4f4dbaf"
print(json.dumps({"type": "thread.started", "thread_id": tid}))
print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "draft"}}))
Path(args[args.index("--output-last-message")+1]).write_text("Ответ получен.\n", encoding="utf-8")
if text != "unfinished":
    print(json.dumps({"type": "turn.completed"}))
''', encoding="utf-8")
    executable.chmod(0o700)
    monkeypatch.setattr(cfg, "assistant", AssistantCfg("codex", str(executable), 3))
    monkeypatch.setattr(cfg.indicators, "enabled", False)
    return executable


def requests(cli):
    return [json.loads(line) for line in (cli.parent / "requests").read_text().splitlines()]


@pytest.mark.asyncio
async def test_cli_uses_stdin_only_and_resumes_its_own_thread(cli):
    session = CodexSession(check_codex(str(cli)), 3)
    prompt = "--last $(echo test)\nПривет"
    assert await session.ask(prompt) == "Ответ получен."
    assert await session.ask("Продолжай") == "Ответ получен."
    first, second = requests(cli)
    assert first[1] == prompt and prompt not in first[0]
    assert "resume" not in first[0]
    assert second[0][-3:] == ["resume", session.thread_id, "-"]
    for args, _, _ in (first, second):
        assert args[args.index("--sandbox") + 1] == "read-only"
        assert "--ignore-user-config" in args and "--last" not in args
        disabled = {value for flag, value in zip(args, args[1:]) if flag == "--disable"}
        assert {"shell_tool", "apps", "plugins", "shell_snapshot", "hooks"} <= disabled
        assert 'web_search="disabled"' in args
        assert not Path(args[args.index("--output-last-message") + 1]).exists()
    with pytest.raises(CodexError, match="unexpected"):
        await session.ask("another")


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["error", "invalid", "unfinished", "slow"])
async def test_cli_rejects_failures_and_kills_timed_out_child(cli, text):
    session = CodexSession(str(cli), 0.4 if text == "slow" else 3)
    with pytest.raises(CodexError) as error:
        await session.ask(text)
    assert "private" not in str(error.value)
    assert session.thread_id is None
    if text == "slow":
        assert "timed out" in str(error.value)
        with pytest.raises(ProcessLookupError):
            os.kill(requests(cli)[0][2], 0)


def test_codex_preflight_skips_openclaw_even_when_speaker_enabled(cli, monkeypatch):
    config = Config()
    config.assistant = cfg.assistant
    config.openclaw.enabled = config.speaker.enabled = config.speaker.emoji_display.enabled = True
    monkeypatch.setattr(doctor.socket, "create_connection", lambda *a, **k: pytest.fail("gateway"))
    assert doctor.gateway_errors(config) == []
    monkeypatch.setenv("TEST_LOGIN_RC", "1")
    assert doctor.gateway_errors(config) == ["Codex login unavailable. Run codex login in your terminal."]
    cli.unlink()
    assert "not found" in doctor.gateway_errors(config)[0]
    config.assistant.provider = "local"
    assert doctor.gateway_errors(config) == []


def test_provider_validation_and_legacy_default():
    assert AssistantCfg.parse({}).provider == "openclaw"
    with pytest.raises(ValueError, match="assistant.provider"):
        AssistantCfg.parse({"provider": "typo"})
    with pytest.raises(ValueError, match="timeout"):
        AssistantCfg.parse({"timeout_s": -1})


@pytest.mark.asyncio
async def test_only_accepted_phrase_reaches_codex_and_local_speaker(cli):
    speech = SimpleNamespace(speak=AsyncMock())
    config = SpeakerConfig()
    config.enabled = True
    config.playback.ducking.enabled = False
    bus = EventBus()
    speaker = SpeakerAgent(
        bus=bus, config=config, speech=speech, state_store=RuntimeStateStore(None),
        gateway_factory=lambda *_: pytest.fail("OpenClaw must stay off"),
    )
    agent = CodexInputAgent(bus=bus)
    replies = asyncio.Queue()
    bus.subscribe(cfg.events.llm.assistant_reply, replies.put)
    bus.start()
    try:
        await speaker.start()
        await speaker.set_enabled(False)
        await speaker.set_enabled(True)
        assert speaker._gateway_task is None
        status = listenerctl.format_speaker_status(speaker.get_status())
        assert "provider=codex" in status and "gateway=" not in status
        await agent.start()
        await bus.publish(cfg.events.llm.input_text, text="ignored")
        await bus.publish(cfg.events.llm.accepted_phrase, text="Привет", phrase_id="phrase-1",
                          raw_text="private", audio=b"private")
        reply = await asyncio.wait_for(replies.get(), 4)
        assert reply.payload["phrase_id"] == "phrase-1"
        assert reply.payload["text"] == "Ответ получен."
        await asyncio.wait_for(speaker._playback._queue.join(), timeout=2)
        assert [x[1] for x in requests(cli)] == ["Привет"]
        speech.speak.assert_awaited_once()
        assert speech.speak.await_args.args[0].text == "Ответ получен."
    finally:
        await agent.close()
        await speaker.close()
        await bus.stop()


@pytest.mark.asyncio
async def test_local_stop_cancels_codex_discards_backlog_and_allows_next_turn(cli, monkeypatch):
    monkeypatch.setattr(cfg.speech_gate, "assistant_names", ["Кодекс"])
    monkeypatch.setattr(cfg.speech_gate, "patterns_file", "config/speech_gate_patterns.json")
    monkeypatch.setattr(cfg.speech_gate, "identity_file", None)
    abort = AsyncMock()
    monkeypatch.setattr("agents.speech_gate_agent.abort_openclaw_chat_session", abort)
    bus = EventBus()
    agent = CodexInputAgent(bus=bus)
    monkeypatch.setattr(cfg.speech_gate, "mode", "chatty")
    gate = SpeechGateAgent(bus=bus, on_local_stop=agent.clear_pending_messages,
                           state_store=RuntimeStateStore(None))
    try:
        await gate.start()
        await agent.start()
        await agent._on_phrase(Event(agent._source, {"text": "slow"}))
        async with asyncio.timeout(3):
            while not (cli.parent / "requests").exists():
                await asyncio.sleep(.01)
        await agent._on_phrase(Event(agent._source, {"text": "backlog"}))
        await gate._on_input_text(Event(cfg.events.llm.input_text, {"text": "Кодекс, стоп"}))
        await asyncio.wait_for(agent._queue.join(), 3)
        abort.assert_not_called()
        assert agent.status()["state"] == "started"
        with pytest.raises(ProcessLookupError):
            os.kill(requests(cli)[0][2], 0)
        for text, state in [("error", "failed"), ("next", "started")]:
            await agent._on_phrase(Event(agent._source, {"text": text}))
            await asyncio.wait_for(agent._queue.join(), 3)
            assert agent.status()["state"] == state
        assert [x[1] for x in requests(cli)] == ["slow", "error", "next"]
    finally:
        await agent.close()
        await gate.close()


def test_codex_config_does_not_read_openclaw_files(tmp_path, monkeypatch):
    from core import config
    from llm.speech_gate import SpeechDirectionGate

    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({
        "assistant": {"provider": "codex"},
        "openclaw": {"enabled": True},
        "speech_gate": {"assistant_names": ["Кодекс", "Codex"]},
    }))
    monkeypatch.setattr(config, "cfg", Config())
    monkeypatch.setattr("llm.speech_gate.cfg", config.cfg)
    monkeypatch.setattr(SpeakerConfig, "from_openclaw_defaults",
                        lambda: pytest.fail("unexpected OpenClaw config read"))
    monkeypatch.setattr(SpeechDirectionGate, "_discover_openclaw_identity_paths",
                        lambda *_: pytest.fail("unexpected identity lookup"))
    config.load(str(settings))
    assert not config.cfg.openclaw.enabled
    assert SpeechDirectionGate().find_leading_assistant_name("Кодекс, привет") == "кодекс"
