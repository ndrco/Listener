"""Non-recording Listener preflight. Run with python -m utils.doctor [--system]."""

from __future__ import annotations

import argparse
from ctypes.util import find_library
from importlib import import_module
from importlib.metadata import distributions
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
from urllib.parse import urlsplit


def system_errors() -> list[str]:
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("Use Python 3.12 for the supported profiles")
    if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
        errors.append("Missing Python.h for the selected interpreter")
    for library, package in (("portaudio", "libportaudio2"), ("sndfile", "libsndfile1")):
        if not find_library(library):
            errors.append(f"Missing library from {package}")
    for command, package in (
        ("cc", "build-essential"), ("make", "build-essential"),
        ("pactl", "pulseaudio-utils"), ("parec", "pulseaudio-utils"),
        ("pw-cat", "pipewire-bin"), ("ffmpeg", "ffmpeg"),
    ):
        if not shutil.which(command):
            errors.append(f"Missing {command} from {package}")
    return errors


def _pactl(*args: str) -> str:
    try:
        return subprocess.run(
            ["pactl", *args], check=True, capture_output=True, timeout=3, text=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def gateway_errors(config) -> list[str]:
    """Probe the selected transport. Never print URLs, credentials or command arguments."""
    if config.assistant.provider == "local":
        return []
    if config.assistant.provider == "codex":
        from core.codex_cli import CodexError, check_codex

        try:
            check_codex(config.assistant.codex_command)
        except CodexError as exc:
            return [str(exc)]
        return []
    endpoints = set()
    errors = []
    speaker = config.speaker
    if config.openclaw.enabled:
        if config.openclaw.transport == "cli":
            if not shutil.which(config.openclaw.command):
                errors.append("OpenClaw CLI executable is missing")
        else:
            endpoints.add(config.openclaw.gateway_url or speaker.gateway.url)
    if speaker.enabled or speaker.emoji_display.enabled:
        endpoints.add(speaker.gateway.url)
    for endpoint in sorted(endpoints):
        try:
            url = urlsplit(endpoint)
            if url.scheme not in {"ws", "wss"} or not url.hostname:
                raise ValueError
            port = url.port or (443 if url.scheme == "wss" else 80)
            with socket.create_connection((url.hostname, port), timeout=2):
                pass
        except ValueError:
            errors.append("Invalid OpenClaw WebSocket URL")
        except OSError:
            errors.append(f"OpenClaw gateway TCP connection failed on port {port}")
    return errors


def runtime_errors(config) -> list[str]:
    from core.gigaam_snapshot import prepare_snapshot

    errors = []
    modules = {"sounddevice"}
    files = []
    root = config.paths.root
    audio, speaker = config.audio, config.speaker
    vad, aec = audio.processing.vad, audio.processing.aec
    if audio.stt.enabled:
        modules.update(("torch", "torchaudio", "transformers", "sentencepiece", "omegaconf",
                        "safetensors.torch", "soundfile", "onnx", "onnxruntime"))
        try:
            prepare_snapshot(Path(audio.stt.model_path))
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
        if audio.stt.blacklist_path:
            files.append(Path(audio.stt.blacklist_path))
    if audio.processing.enabled and vad.enabled:
        if vad.pipeline != "silero":
            modules.add("webrtcvad")
        if vad.pipeline != "webrtc":
            modules.add("torch")
            files.extend([Path(vad.model_path or ""), Path(vad.model_config_path or "")])
    if audio.processing.enabled and aec.enabled:
        modules.add("livekit.rtc.apm")
    if config.speech_gate.enable:
        modules.update(("torch", "transformers"))
        gate = Path(config.speech_gate.model.path)
        files.append(gate / "config.json")
        for alternatives in (("model.safetensors", "pytorch_model.bin"), ("tokenizer.json", "vocab.txt")):
            if not any((gate / name).is_file() for name in alternatives):
                errors.append(f"Missing {alternatives[0]} or {alternatives[1]} in {gate}")
        if config.speech_gate.patterns_file:
            files.append(Path(config.speech_gate.patterns_file))
    backends = set()
    if speaker.enabled:
        backends.update((speaker.tts.backend, speaker.tts.fallback_backend))
    if speaker.file_render.enabled:
        renderer = speaker.file_render.backend
        if renderer == "shared":
            renderer = speaker.tts.backend
        if renderer != "piper":
            backends.add(renderer)
    if "piper" in backends:
        modules.update(("piper.voice", "onnxruntime"))
        files.extend([Path(speaker.piper.model), Path(speaker.piper.model + ".json")])
        if not shutil.which(speaker.piper.command):
            errors.append("Missing speaker.piper.command executable")
    if "voxcpm2" in backends:
        vox = speaker.voxcpm2
        files.extend(Path(vox.model_path) / f for f in ("model.safetensors", "config.json",
                                                         "audiovae.pth", "tokenizer.json"))
        if vox.reference_wav_path:
            files.append(Path(vox.reference_wav_path))
        if vox.python == sys.executable:
            modules.update(("voxcpm", "torchcodec"))
        elif not shutil.which(vox.python):
            errors.append("Missing VoxCPM2 worker interpreter")
    if "cosyvoice3" in backends:
        cosy = speaker.cosyvoice3
        files.extend([Path(cosy.model_path) / "cosyvoice3.yaml", Path(cosy.prompt_wav_path),
                      Path(cosy.repo_path) / "cosyvoice/cli/frontend.py"])
        if not Path(cosy.wetext_path).is_dir():
            errors.append("Missing CosyVoice3 WeText directory")

    for path in files:
        if not (root / path).is_file():
            errors.append(f"Missing file {path}")
    for module in sorted(modules):
        try:
            import_module(module)
        except Exception as exc:
            errors.append(f"Import failed for {module} ({type(exc).__name__})")
    packages = {dist.name.lower() for dist in distributions()}
    if "cosyvoice3" not in backends:
        for name in sorted(packages & {"faster-whisper", "ctranslate2", "openai-whisper"}):
            errors.append(f"Unexpected package in Listener profile: {name}")
    if {"onnxruntime", "onnxruntime-gpu"} <= packages:
        errors.append("Conflicting ONNX Runtime packages")
    try:
        with tempfile.TemporaryFile(dir=root / "state"):
            pass
    except OSError:
        errors.append("state/ is missing or not writable")

    if not _pactl("get-default-source"):
        errors.append("Audio server or default input unavailable")
    if audio.processing.enabled and aec.enabled and aec.playback_source == "loopback":
        if aec.loopback_source_name == "@DEFAULT_MONITOR@":
            sink = _pactl("get-default-sink")
            names = {line.split()[1] for line in _pactl("list", "short", "sources").splitlines()
                     if len(line.split()) >= 2}
            if not sink or f"{sink}.monitor" not in names:
                errors.append("Monitor for the current output is unavailable")
    return errors + gateway_errors(config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", action="store_true", help="Only check build and OS requirements")
    args = parser.parse_args()
    errors = system_errors()
    if not args.system:
        from core.config import cfg, load

        load()
        errors.extend(runtime_errors(cfg))
    for error in errors:
        print(f"FAIL  {error}")
    print(f"Listener preflight on Python {sys.version.split()[0]} finished with {len(errors)} issue(s)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
