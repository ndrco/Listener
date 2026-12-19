# Installation

[Русская версия](INSTALL_RUS.md)

This guide targets Linux, PipeWire and Python 3.12 with Codex CLI for voice
conversations. Section 3 also covers local-only use. Section 7 is specific to
OpenClaw installations. For Windows see `config/config.windows.example.json`.

For an existing deployment, start with [upgrading](#upgrade-an-existing-installation).
For a fresh installation follow sections 1–5. All paths are relative to the project root.

## Upgrade an existing installation

1. Back up `config/config.json` outside Git and record the target of `.venv`.
   Build a Python 3.12 environment in a fresh directory as in section 2.
   Keep the previous environment and models until validation is complete.
2. Update `audio.stt` to the [GigaAM settings](docs/stt.md#audiostt-configuration).
   Remove Whisper fields including `model`, `download_root` and `compute_type`.
   Download and verify the GigaAM snapshot as in section 3. For CPU hosts set
   `speech_gate.model.device="cpu"`.
3. Choose `assistant.provider` explicitly. For [Codex voice conversations](docs/codex.md),
   copy the assistant names into `speech_gate.assistant_names` and keep
   `events.llm.assistant_reply` distinct from the input topics.
   Older configurations without `assistant` keep using OpenClaw.
4. If the previous `audio.buffer` used `post_roll_ms=50`, set `post_roll_ms=800`
   and `max_silence_ms=1000` to allow longer pauses. Check `queue_maxsize=8`.
   The [pause test](docs/audio.md#testing-pauses) runs without an assistant.
5. Stop the old instance before switching environments. Run `utils.doctor`,
   start Listener and verify `ready --json`. To roll back, stop Listener,
   restore the previous code, configuration and environment together, then
   start it again.

## 1. System packages

Keep the distribution's PipeWire. Install the audio libraries and WebRTC VAD build tools.

```bash
sudo apt-get update
sudo apt-get install -y build-essential libportaudio2 libsndfile1 pulseaudio-utils \
  pipewire-bin ffmpeg ca-certificates jq
```

The `sounddevice` wheel uses `libportaudio2`. Install `portaudio19-dev` if a source
build requests `portaudio.h`.

## 2. Python 3.12 and runtime profiles

Run the commands from the Listener checkout. Choose one environment setup.
On Ubuntu 24.04 use the system Python 3.12.

```bash
sudo apt-get install -y python3.12-venv python3.12-dev
python3.12 -m venv .venv-py312-v1
```

On Kubuntu 26.04 use [uv](https://docs.astral.sh/uv/guides/install-python/).
This also works on Ubuntu 24.04 and leaves `/usr/bin/python3` unchanged.

```bash
export UV_PYTHON_INSTALL_DIR="$PWD/.venv-python"
uv python install 3.12 --no-bin
uv venv --seed --python 3.12 --managed-python .venv-py312-v1
```

Choose one profile. All include GigaAM, SpeechGate, LiveKit, Piper and `rutextnorm`.
Use `python -m pip` for the packages. With `uv pip` the extra Torch index can hide the
required `setuptools` version on PyPI.

| Runtime | Requirements file |
| --- | --- |
| CPU | `requirements.txt` |
| NVIDIA CUDA 12.8 | `requirements-cu128-py312.txt` |
| NVIDIA CUDA 12.8 + VoxCPM2 | `requirements-voxcpm2-cu128-py312.txt` |

```bash
. .venv-py312-v1/bin/activate
python -m utils.doctor --system
python -m pip install --upgrade pip
profile=requirements.txt
python -m pip install -r "$profile" -r requirements-test.txt
python -m pip check
python -m pytest -q
```

The example chooses CPU. For NVIDIA change `profile` to the matching file above.
Only tests require `requirements-test.txt`. After the checks pass on a fresh install,
run `ln -s .venv-py312-v1 .venv`. Piper and the service use this link.
For upgrades build in a new final directory, record `readlink .venv` and stop the
service before switching. If `.venv` is already a symlink, use
`ln -sfn .venv-py312-v2 .venv`. Restore the recorded target the same way to roll back.
Back up any existing real `.venv` directory separately.

## 3. Local models and checks

```bash
.venv/bin/python -m utils.gigaam_model
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python utils/silero_vad_model_downloader.py
```

The first command downloads missing files for a pinned
[GigaAM Multilingual v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2)
revision to `models/gigaam-multilingual-v2`. The offline check verifies the SHA-256
of code and weights. To share files with another application set `audio.stt.model_path`
to an absolute directory. Each process uses its own Python environment and memory.
By default Listener loads local files, selects CUDA when available and retries a
segment on CPU if CUDA runs out of memory. On CPU hosts set `speech_gate.model.device`
to `cpu`.

Place the classifier and tokenizer under `models/directed-ruElectra-small-fp16/`.
Piper needs `models/ru_RU-irina-medium.onnx` and `models/ru_RU-irina-medium.onnx.json`.
Disable `speaker.enabled` temporarily if the voice is unavailable. To render files
while Piper handles live replies, install the VoxCPM2 profile and set
`speaker.file_render.backend="voxcpm2"`. See the [synthesis guide](docs/neural-tts.md)
for model and reference paths. The old CosyVoice3 profile
`requirements-unified-cu128-py312.txt` still requires `openai-whisper`.

### Choose the assistant

The [shipped configuration](config/config.json) selects `codex`. For this
provider install [Codex CLI](https://developers.openai.com/codex/cli/) for the
same user as Listener. Run `codex login`, choose ChatGPT and verify the login.

```bash
codex --version
codex login status
```

- **`codex`** sends accepted text to a dedicated CLI session. In `normal`
  mode, phrases can pass without an assistant name. See [Codex voice
  conversations](docs/codex.md) for settings, timeout and access restrictions.
- **`local`** keeps recognition, SpeechGate and the local API running without
  forwarding text to an assistant. Set `"provider": "local"` under `assistant`
  before starting the microphone. This mode requires no assistant CLI.
- **`openclaw`** uses the setup in section 7.

### Preflight

```bash
.venv/bin/python -m utils.doctor
```

This checks dependencies, models, write access to `state/`, the audio server
and the selected provider without recording or sending prompts to a model.
A failure returns exit code 1. Review the `FAIL` lines. The SpeechGate classifier
needs `config.json`, either `model.safetensors` or `pytorch_model.bin` and either
`tokenizer.json` or `vocab.txt` in `speech_gate.model.path`.

## 4. Audio Devices

List all audio devices and PipeWire/PulseAudio sources:

```bash
.venv/bin/python utils/list_devices.py
```

List only monitor/loopback candidates:

```bash
.venv/bin/python utils/list_devices.py --monitors
```

For Linux AEC, `config/config.json` can use Pulse/PipeWire source aliases:

```json
{
  "audio": {
    "processing": {
      "aec": {
        "enabled": true,
        "playback_source": "loopback",
        "loopback_backend": "auto",
        "loopback_source_name": "@DEFAULT_MONITOR@"
      }
    }
  }
}
```

Quick microphone check:

```bash
.venv/bin/python utils/meter_fast.py --duration 10
```

AEC check:

```bash
.venv/bin/python utils/AEC_meter.py --aec --pulse \
  --mic-source @DEFAULT_SOURCE@ \
  --loopback-source @DEFAULT_MONITOR@ \
  --duration 30
```

## 5. Run Listener

Make sure another Listener instance or service is not already using the
microphone. To test recognition and pauses without forwarding text, run
the [local microphone test](docs/audio.md#testing-pauses) first and close it.

```bash
.venv/bin/python main.py
```

Check readiness, filtering and playback from another terminal.

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready --json
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py speaker status
```

For `codex`, run `.venv/bin/python -m utils.dialogues` and try a
[first conversation](docs/codex.md#first-conversation). With `local`,
no assistant replies are expected. Stop the manual process with `Ctrl+C`
before installing the service.

## 6. Install as a service

After the manual test, stop `main.py`. To run Listener when you log in to
Linux, install the user service from the project root. Passing `--start`
also starts it immediately. For a first trial without enabling automatic
startup, add `--no-enable` on first installation.

```bash
.venv/bin/python utils/install_user_service.py --start
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready --json
```

Allow time for model loading before checking readiness. For startup
failures, inspect `journalctl --user -u listener.service -n 80`.
To stop the service and disable automatic startup, run
`systemctl --user disable --now listener.service`. The [systemd guide](docs/service.md)
covers previewing the unit, audio recovery, restarting and removal.

## 7. Optional OpenClaw integration

Skip this section for `codex` and `local`. To forward phrases to OpenClaw,
set `assistant.provider="openclaw"` and `openclaw.enabled=true`. Configure
the gateway and make sure `openclaw.session_key` matches
`speaker.gateway.session_key`. See [gateway and skill setup](docs/openclaw.md).

## 8. Tests

```bash
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Expected result: the full test suite passes.
