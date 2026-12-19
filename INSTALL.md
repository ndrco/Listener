# Installation

[Русская версия](INSTALL_RUS.md)

This guide targets Linux, PipeWire and Python 3.12 with Codex CLI for voice
conversations. Section 3 also covers local-only use. Section 7 is specific to
OpenClaw installations. For Windows see `config/config.windows.example.json`.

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

The checked-in `config/config.json` selects `assistant.provider="codex"`.
Install [Codex CLI](https://developers.openai.com/codex/cli/) and run these checks
under the same user account as Listener

```bash
codex --version
codex login status
.venv/bin/python -m utils.doctor
```

If signed out, run `codex login` and choose ChatGPT. Set `assistant.codex_command`
to an absolute executable path if needed for systemd. Tested with CLI 0.146.0.
The diagnostic checks local login, dependencies, models, write access to `state/`
and the audio server without recording or sending model prompts. Errors return 1.

- **`codex`** forwards accepted text via stdin to [`codex exec`](https://learn.chatgpt.com/docs/non-interactive-mode).
  The first turn creates a dedicated conversation. Subsequent turns resume its
  exact ID until Listener restarts. The CLI may save history to disk. The current
  IDE chat is independent. Select `local` before starting capture to disable forwarding.
- **`local`** keeps recognition, SpeechGate and the local API available without
  forwarding phrases to an assistant. File rendering depends on the TTS settings.
- **`openclaw`** uses the integration in section 7. Older configurations without
  an `assistant` section retain their original routing.

Listener runs the CLI in a temporary directory in `read-only` mode, ignoring the
user `config.toml`. It disables shell commands, shell snapshots, web search, apps,
plugins and hooks for each voice turn to reduce startup time. These settings apply
only to CLI processes launched by Listener. In `normal` mode, SpeechGate can forward
phrases without a wake word. By default it also accepts follow-up speech during
the 10 seconds after an accepted request. `assistant.timeout_s` defaults
to 120. Only the final answer reaches `llm/assistant_reply`. Saying “Кодекс, стоп”
interrupts the local process, clears the queue and stops playback. Muting replies
leaves forwarding enabled. Failed turns are never automatically resubmitted or
routed to another provider.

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

```bash
.venv/bin/python main.py
```

In another terminal, check the local control API:

```bash
curl -s http://127.0.0.1:18790/ | jq
curl -s http://127.0.0.1:18790/speech-gate/status | jq
curl -s http://127.0.0.1:18790/speaker/status | jq
```

Switch SpeechGate to temporary chatty mode:

```bash
.venv/bin/python utils/listenerctl.py chatty --ttl 60
```

Return to normal:

```bash
.venv/bin/python utils/listenerctl.py normal
```

Check Speaker runtime state:

```bash
.venv/bin/python utils/listenerctl.py speaker status
```

## 6. Install As A Service

Run Listener manually once before installing it as a service. This makes audio
device, model, and assistant configuration errors much easier to see directly in
the terminal.

After the manual smoke test works, install a Linux `systemd --user` service for
the current checkout:

```bash
.venv/bin/python utils/install_user_service.py
systemctl --user start listener.service
```

Check liveness and readiness:

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

Follow logs:

```bash
journalctl --user -u listener.service -f
```

Gracefully stop the running service:

```bash
.venv/bin/python utils/listenerctl.py stop --reason manual
```

For the full service workflow, including start-on-login, restart, uninstall,
custom checkout paths, and strict startup mode, see
[docs/service.md](docs/service.md).

Runtime mode changes are saved in `state/runtime_state.json` on the installed
machine. Fresh releases do not include this file, so a new installation starts
from `config/config.json`.

## 7. Optional OpenClaw integration

Listener sends accepted phrases to OpenClaw through:

```bash
openclaw gateway call chat.send
```

Minimal config:

```json
{
  "assistant": {"provider": "openclaw"},
  "openclaw": {
    "enabled": true,
    "command": "openclaw",
    "source_topic": "llm/accepted_phrase",
    "session_key": "main"
  }
}
```

Install the bundled OpenClaw skills:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
mkdir -p "$OPENCLAW_WORKSPACE/skills"
for skill in listener-control listener-speaker-off listener-tts-file; do
  rm -rf "$OPENCLAW_WORKSPACE/skills/$skill"
  cp -R "openclaw/skills/$skill" "$OPENCLAW_WORKSPACE/skills/"
done
```

Add local Listener notes to OpenClaw `TOOLS.md`:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
cat >> "$OPENCLAW_WORKSPACE/TOOLS.md" <<EOF

### Listener
- LISTENER_HOME=$(pwd)
- Control URL: http://127.0.0.1:18790
- Use: $OPENCLAW_WORKSPACE/skills/listener-control/scripts/listener-control
EOF
```

Run the command from the Listener repository root so `LISTENER_HOME` is written
as the current project path. The skill helper also falls back to env variables,
Listener `config/config.json`, and common local paths.

Optionally add a short persistent note to OpenClaw `AGENTS.md` so the agent
recognizes that some chat messages may arrive from Listener as voice
transcripts:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
cat >> "$OPENCLAW_WORKSPACE/AGENTS.md" <<'EOF'

## Listener Voice Input

Some messages may come from Listener as voice transcripts through OpenClaw
chat.send. When the user asks to change listening behavior, use the
listener-control skill: chatty for conversation mode, mute for name-only mode,
standby only with TTL, and normal to return to default filtering. For disabling
spoken replies, use listener-speaker-off or `listener-control speaker off`.
EOF
```

After that, OpenClaw can use the `listener-control` skill for phrases like:

- "turn on conversation mode" -> `chatty --ttl 600`
- "quiet mode" -> `mute`
- "do not listen for five minutes" -> `standby --ttl 300`
- "return to normal listening" -> `normal`
- "turn active listening on" -> `chatty --ttl 600`
- "turn active listening off" -> `mute`

With a persistent VoxCPM2 or CosyVoice3 backend, `listener-tts-file` lets
OpenClaw save text as WAV through Listener's existing worker. It depends on the
installed `listener-control` helper for local path, URL and token discovery.
See [docs/neural-tts.md](docs/neural-tts.md#render-wav-files-without-another-tts-process).

Listener also reads OpenClaw assistant identity from the OpenClaw workspace
`IDENTITY.md` automatically. Supported keys are `Name:` and `Имя:`.

Spoken replies also depend on OpenClaw Gateway chat events. A healthy state is:

- OpenClaw Gateway reachable at `speaker.gateway.url`;
- `listenerctl speaker status` shows `agent=running gateway=connected`;
- no `error=...` field in the status output.

## 8. Tests

```bash
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Expected result: the full test suite passes.
