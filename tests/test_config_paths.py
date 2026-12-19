from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.config import Paths, cfg, load  # noqa: E402


def test_load_resolves_project_relative_runtime_paths(monkeypatch, tmp_path):
    project_root = tmp_path / "project"
    project_root.mkdir()
    config_dir = project_root / "config"
    models_dir = project_root / "models"
    stt_snapshot = models_dir / "local-model"
    speech_gate_dir = models_dir / "gate"
    silero_path = models_dir / "silero.jit"

    config_dir.mkdir()
    stt_snapshot.mkdir(parents=True)
    speech_gate_dir.mkdir(parents=True)
    silero_path.write_bytes(b"")
    (config_dir / "silero.json").write_text("{}", encoding="utf-8")
    (config_dir / "speech_gate_patterns.json").write_text("{}", encoding="utf-8")
    (config_dir / "blacklist.txt").write_text("1988\n", encoding="utf-8")

    config_path = config_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "control": {
                    "enabled": True,
                    "host": "127.0.0.1",
                    "port": 18791,
                    "token": "",
                    "max_ttl_seconds": 123.0,
                    "state_path": "state/runtime_state.json",
                },
                "service": {
                    "strict_startup": True,
                },
                "speech_gate": {
                    "patterns_file": "config/speech_gate_patterns.json",
                    "identity_file": ".openclaw/workspace/IDENTITY.md",
                    "model": {"path": "models/gate"},
                },
                "audio": {
                    "processing": {
                        "vad": {
                            "model_path": "models/silero.jit",
                            "model_config_path": "config/silero.json",
                        }
                    },
                    "stt": {
                        "model_path": "models/local-model",
                        "future_context_ms": 320,
                        "blacklist_path": "config/blacklist.txt",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    real_paths = cfg.paths
    monkeypatch.chdir(tmp_path)
    try:
        monkeypatch.setattr(
            cfg,
            "paths",
            Paths(root=project_root),
        )
        load(str(config_path))

        assert cfg.speech_gate.patterns_file == str(
            (config_dir / "speech_gate_patterns.json").resolve()
        )
        assert cfg.speech_gate.identity_file == str(
            (project_root / ".openclaw" / "workspace" / "IDENTITY.md").resolve()
        )
        assert cfg.speech_gate.model.path == str(speech_gate_dir.resolve())
        assert cfg.audio.processing.vad.model_path == str(silero_path.resolve())
        assert cfg.audio.processing.vad.model_config_path == str(
            (config_dir / "silero.json").resolve()
        )
        assert cfg.audio.stt.model_path == str(stt_snapshot.resolve())
        assert cfg.audio.stt.future_context_ms == 320
        assert cfg.audio.stt.blacklist_path == str((config_dir / "blacklist.txt").resolve())
        assert cfg.control.enabled is True
        assert cfg.control.host == "127.0.0.1"
        assert cfg.control.port == 18791
        assert cfg.control.token is None
        assert cfg.control.max_ttl_seconds == 123.0
        assert cfg.control.state_path == str((project_root / "state" / "runtime_state.json").resolve())
        assert cfg.service.strict_startup is True
    finally:
        cfg.paths = real_paths
        load(str(ROOT / "config" / "config.json"))


def test_legacy_config_ignores_model_and_warns(tmp_path, caplog):
    config = tmp_path / "legacy.json"
    config.write_text(json.dumps({"audio": {"stt": {
        "enabled": True, "device": "cpu", "model": "avazir/faster-distil-whisper-large-v3-ru",
        "compute_type": "int8", "download_root": "models/whisper", "language": None,
    }, "buffer": {"queue_maxsize": 0}}}))
    try:
        load(str(config))
        assert "legacy Whisper" in caplog.text
        assert cfg.audio.stt.model_path == str((ROOT / "models/gigaam-multilingual-v2").resolve())
        assert cfg.audio.stt.device == "cpu" and cfg.audio.stt.language == "auto"
        assert cfg.audio.stt.local_files_only
        assert cfg.audio.buffer.queue_maxsize > 0
        assert not hasattr(cfg.audio.stt, "compute_type")
    finally:
        load()


def test_stt_rejects_unsupported_future_context(tmp_path):
    import pytest

    config = tmp_path / "bad.json"
    config.write_text('{"audio": {"stt": {"future_context_ms": 200}}}')
    try:
        with pytest.raises(ValueError, match="future_context_ms"):
            load(str(config))
    finally:
        load()
