from core.config import Config
from utils import doctor


def test_gateway_probe_checks_selected_transport_and_hides_credentials(monkeypatch):
    config = Config()
    config.speaker.enabled = config.speaker.emoji_display.enabled = False
    config.openclaw.enabled = True
    config.openclaw.gateway_url = "ws://user:secret@localhost:18789/?token=hidden"

    def offline(*args, **kwargs):
        raise OSError("private diagnostic")

    monkeypatch.setattr(doctor.socket, "create_connection", offline)
    assert doctor.gateway_errors(config) == ["OpenClaw gateway TCP connection failed on port 18789"]
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    config.openclaw.transport = "cli"
    assert doctor.gateway_errors(config) == ["OpenClaw CLI executable is missing"]


def test_disabled_features_skip_missing_files_and_imports(tmp_path, monkeypatch):
    config = Config()
    config.paths.root = tmp_path
    (tmp_path / "state").mkdir()
    config.audio.stt.enabled = config.audio.processing.enabled = False
    config.speech_gate.enable = config.speaker.enabled = config.speaker.emoji_display.enabled = False
    config.openclaw.enabled = False
    imports = []
    monkeypatch.setattr(doctor, "import_module", imports.append)
    monkeypatch.setattr(doctor, "distributions", lambda: [])
    monkeypatch.setattr(doctor, "_pactl", lambda *args: "mic")
    assert doctor.runtime_errors(config) == []
    assert imports == ["sounddevice"]
    config.audio.stt.enabled = True
    config.audio.stt.model_path = str(tmp_path / "missing")
    errors = " ".join(doctor.runtime_errors(config))
    assert "model.safetensors" in errors and "vad_config.json" in errors
