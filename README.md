# Listener

[Русская версия](README_RUS.md)

Listener recognizes speech locally with GigaAM Multilingual v2. SpeechGate
selects directed phrases. Codex CLI receives the accepted text and Piper speaks
the reply. The [configuration](config/config.json) uses a dedicated Codex
conversation with ChatGPT sign-in, independent of the current IDE chat.

Open [Listener Dialogues](utils/dialogues.py) in a browser with
`.venv/bin/python -m utils.dialogues`. On Linux, add a menu shortcut with
`.venv/bin/python -m utils.dialogues --install`. Remove the printed
`listener-dialogues.desktop` file to uninstall the shortcut.

The viewer checks `$CODEX_HOME/sessions` (usually `~/.codex/sessions`) once a
second for Listener questions and final replies. You can search past sessions
with Listener stopped. It excludes local commands and intermediate messages.
Deleting a local CLI session also removes it from this view. The reader depends
on the local log format tested with Codex CLI 0.146.0.

The viewer uses loopback and a temporary access key. If the browser fails to
open, add `--no-browser` and open the printed private link on this machine.
Keep the link private. The viewer exits after five minutes without polling.
Launch it again from the menu or terminal for a new link.

**Before starting** check `codex login status`. In `codex` mode, accepted text
is sent to Codex. Set `assistant.provider="local"` to test without forwarding.
See the [setup guide](INSTALL.md#3-local-models-and-checks).

The project is Linux-first, with Windows compatibility kept through the
platform-specific sample config in `config/config.windows.example.json`.

## Features

- Microphone capture through `sounddevice`.
- Linux PipeWire/PulseAudio loopback for AEC monitor sources.
- Windows WASAPI loopback compatibility.
- LiveKit AEC, optional NS/HPF/AGC, custom noise suppression and VAD.
- Hybrid VAD pipeline: WebRTC + Silero.
- GigaAM Multilingual v2 with CPU fallback on CUDA memory exhaustion.
- SpeechGate with “Кодекс” and “Codex” as assistant names and local voice commands.
- Runtime SpeechGate control API and `utils/listenerctl.py`.
- Optional short audio indicators for rejected, forwarded and local control events.
- Integrated local Speaker playback through Piper, VoxCPM2, or CosyVoice3.
- WAV rendering through a shared neural worker or a dedicated VoxCPM2 process.
- Bundled OpenClaw workspace skills for runtime control and WAV rendering.

## Pipeline

```text
Microphone -> AudioProcessor -> BufferedSpeechWriter -> StreamingTranscriber
           -> llm/input_text -> SpeechGateAgent -> llm/accepted_phrase
           -> CodexInputAgent -> codex exec
```

Reply path when spoken replies are enabled:

```text
Codex -> llm/assistant_reply -> SpeakerAgent -> SpeechEngine -> local playback
Client -> Control API -> neural worker -> WAV file
```

Core modules:

- `agents/` - runtime orchestration.
- `audio/` - microphone, processing, buffering and STT.
- `core/` - config, event bus and logging.
- `llm/` - SpeechGate directed-speech logic.
- `utils/` - diagnostics and control CLI.
- `openclaw/skills/` - OpenClaw workspace skill bundle.

## Quick Start

Choose CPU, CUDA or CUDA with VoxCPM2 and set up `.venv` using
[the installation guide](INSTALL.md). Use Python 3.12 via uv on Kubuntu 26.04.
Prepare Silero VAD, SpeechGate and the Piper voice. From the project root run

```bash
.venv/bin/python -m utils.gigaam_model
.venv/bin/python -m utils.doctor
.venv/bin/python main.py
```

In another terminal:

```bash
curl -s http://127.0.0.1:18790/ | jq
.venv/bin/python utils/listenerctl.py status
```

## Run As A Service

Linux users should run Listener as a `systemd --user` service after the first
manual smoke test succeeds:

```bash
.venv/bin/python utils/install_user_service.py --start
.venv/bin/python utils/listenerctl.py ready
journalctl --user -u listener.service -f
```

The installer writes a unit for the current checkout path. See
[docs/service.md](docs/service.md) for installation, readiness checks, logs,
restart, uninstall, and strict-startup behavior.

## Configuration

Main runtime settings live in `config/config.json`.

Important sections:

- `control` - local runtime HTTP API for SpeechGate mode control.
- `assistant` selects `codex`, `local` or `openclaw` and configures Codex CLI and timeout.
- `openclaw` configures the optional OpenClaw integration.
- `speaker` - integrated assistant reply TTS, Piper playback and TTS ducking.
- `indicators` - short notification tones for SpeechGate/OpenClaw events.
- `speech_gate` - directed-speech rules, identity file and classifier settings.
- `audio.input` - microphone sample rate, channels, chunk size and device.
- `audio.processing` - AEC, VAD, AGC, high-pass and noise suppression.
- `audio.buffer` - speech segment buffering before STT.
- `audio.stt` - GigaAM snapshot and streaming settings.
- `events` - internal EventBus topic names.

Piper uses Listener's `.venv/bin/python3` and
`models/ru_RU-irina-medium.onnx` by default. On a fresh clone you should either:

- set `speaker.enabled=false` for the first run; or
- install `piper-tts`, place a compatible model and its JSON sidecar under
  `models/` for spoken replies.

The primary SpeechGate pattern source is `config/speech_gate_patterns.json`.
Set `speech_gate.assistant_names` in the main configuration. The `openclaw`
profile also discovers names from `IDENTITY.md`.

When `indicators.enabled=true`, Listener plays short tones for four cases:

- phrase rejected by SpeechGate;
- Codex reply received or phrase forwarded to OpenClaw,
- local voice command handled inside Listener;
- local stop command received.

Each of these can be toggled independently through `indicators.rejected`,
`indicators.forwarded`, `indicators.local_handled`, and
`indicators.interrupted`.

`indicators.ducking` can lower other PulseAudio/PipeWire streams while each
short tone is playing. Unlike Speaker's own TTS ducking, indicator ducking also
ducks any currently playing Speaker stream, so local stop/interruption beeps are
audible.

## Performance Diagnostics

Listener has optional structured latency logs. Enable them in
`config/config.json`:

```json
"performance": {
  "enabled": true,
  "log_level": "info",
  "include_text_preview": true,
  "text_preview_chars": 80
}
```

Then run Listener and search for compact perf lines:

```bash
.venv/bin/python main.py 2>&1 | tee /tmp/listener-perf.log
rg "perf\\.(input|stt|speech_gate|openclaw|speaker)" /tmp/listener-perf.log
rg "stage=(speech_to_openclaw|tts_segment)" /tmp/listener-perf.log
```

Useful first metrics are `speech_to_openclaw_ms`, `stt_ms`,
`speech_gate_ms`, `openclaw_send_ms`, `synth_ms`, and
`playback_start_delay_ms`. As a rough target, short local phrases should avoid
multi-second pauses before OpenClaw, and spoken replies should not restore
ducking or fade out between sentences in the same run.

For input-only latency testing, temporarily set `speaker.enabled=false`. To
isolate STT/OpenClaw from SpeechGate classifier cost, set
`speech_gate.mode="chatty"`. For the lowest VAD latency comparison, set
`audio.processing.vad.pipeline="webrtc"`.

## Models

Model weights are intentionally not tracked in git.

Default expected paths:

- `models/silero_vad_v6.jit`
- `models/directed-ruElectra-small-fp16`
- `models/gigaam-multilingual-v2`
- `config/blacklist.txt`

Download Silero VAD:

```bash
.venv/bin/python utils/silero_vad_model_downloader.py
```

Check the local GigaAM snapshot with `.venv/bin/python -m utils.gigaam_model --check`.
Use `audio.stt.model_path` to select another directory. Piper requires
`models/ru_RU-irina-medium.onnx` and its `.onnx.json` sidecar.
Use `speaker.enabled=false` temporarily if the voice is unavailable.

## Linux Audio Setup

List devices:

```bash
.venv/bin/python utils/list_devices.py
```

List PipeWire/PulseAudio monitor sources for loopback/AEC:

```bash
.venv/bin/python utils/list_devices.py --monitors
```

Recommended Linux AEC defaults:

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

Useful diagnostics:

```bash
.venv/bin/python utils/meter_fast.py --duration 10
.venv/bin/python utils/AEC_meter.py --aec --pulse \
  --mic-source @DEFAULT_SOURCE@ \
  --loopback-source @DEFAULT_MONITOR@ \
  --duration 30
```

More details: [docs/audio.md](docs/audio.md).

## Optional OpenClaw Setup

Enable OpenClaw forwarding:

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
- Use: \$LISTENER_HOME/.venv/bin/python \$LISTENER_HOME/utils/listenerctl.py
EOF
```

Run the command from the Listener repository root so `LISTENER_HOME` is written
as the current project path.

To let OpenClaw control neural TTS style with leading emoji, append the bundled
prompt fragment to its workspace instructions once:

```bash
OPENCLAW_WORKSPACE="$(openclaw config get agents.defaults.workspace)"
sed -n '1,$p' openclaw/prompts/listener-tts-style.md >> "$OPENCLAW_WORKSPACE/AGENTS.md"
```

Listener uses only an allowlist: arbitrary emoji names never become model
instructions. A leading emoji changes the style for the current reply; a
trailing emoji remains display-only.

Listener auto-discovers OpenClaw's assistant name from workspace `IDENTITY.md`
using `Name:` or `Имя:`. Full guide: [docs/openclaw.md](docs/openclaw.md).

## Speaker And Emoji Output

With `assistant.provider="codex"` Speaker receives the final text on
`llm/assistant_reply` and splits it into speech segments. Saying “Кодекс, стоп”
cancels the current CLI process, clears pending inputs and interrupts playback.
With `assistant.provider="openclaw"` Speaker consumes gateway events.
Piper is the default. See the [synthesis guide](docs/neural-tts.md) for additional voices.

Russian numeric text normalization is shared by Piper, VoxCPM2 and CosyVoice3,
including Piper fallback and neural WAV rendering. It is enabled with
`speaker.tts.normalize_numbers=true`. All three profiles include `rutextnorm`.

With `speaker.file_render.backend="shared"` the active neural worker also renders files.
Piper alone has no file renderer. To keep Piper for playback, install the VoxCPM2
profile and select `"voxcpm2"` for files. The first file request starts its own worker.
Test rendering with

```bash
.venv/bin/python utils/listenerctl.py tts-file render \
  --text '😌 A calm recorded message.' --filename calm-message --wait
```

The renderer has a bounded queue, writes atomically below
`speaker.file_render.output_dir`, and uses the same leading-emoji style
allowlist as spoken replies. Install the `listener-tts-file` OpenClaw skill to
let the model invoke this path. Details and API endpoints are in
[docs/neural-tts.md](docs/neural-tts.md#render-wav-files-without-another-tts-process).

On Linux, Piper WAV playback prefers `paplay`. Persistent neural TTS streams
PCM through an isolated `pacat` process (or `pw-cat` fallback) instead of
loading PortAudio inside Listener. One lightweight player is reused for every
segment of an OpenClaw run; CosyVoice3/VoxCPM2 still use exactly one model
worker. The default 150 ms prebuffer is applied once per reply and protects
playback from short generation stalls. `sounddevice` remains an explicit
legacy streaming backend for platforms that do not provide these commands.

Piper playback requires

- Python environment with `piper` available through `speaker.piper.command`;
- a valid voice model at `speaker.piper.model`;
- a playback command such as `/usr/bin/paplay`.

Typical config shape:

```json
{
  "speaker": {
    "enabled": true,
    "tts_mode": "persistent",
    "queue_size": 4,
    "tts": {
      "normalize_numbers": true
    },
    "piper": {
      "command": "/home/re/src/Listener/.venv/bin/python3",
      "model": "/path/to/voice.onnx",
      "volume": 1.0
    },
    "playback": {
      "backend": "auto",
      "command": "/usr/bin/paplay",
      "streaming_backend": "auto",
      "prebuffer_ms": 150,
      "latency_ms": 100,
      "queue_ms": 2000,
      "restart_attempts": 1,
      "ducking": {
        "enabled": true
      }
    }
  }
}
```

When OpenClaw streams a long response, Listener queues sentence-sized segments.
With `speaker.tts_mode="persistent"` the selected worker stays warm. Neural
playback starts ducking only after its prebuffer is ready, keeps the isolated
player open between segments, and restores volume after that process has
drained the final PCM. A player crash can cut the current segment, but it
cannot terminate Listener or reload the TTS model.

Emoji are handled before text reaches Piper. Listener strips emoji from the
spoken text, optionally sends the extracted symbols to a separate HTTP
`emoji-display` daemon, and continues speaking even if that daemon is offline.
Emoji-only segments can be displayed without creating empty TTS playback.

```json
{
  "speaker": {
    "emoji_display": {
      "enabled": false,
      "url": "http://127.0.0.1:18791",
      "send": "last",
      "mode": "replace",
      "hold_ms": 2200,
      "clear_on_interrupt": true
    }
  }
}
```

`speaker.emoji_display.send` can be `last`, `first`, or `none`; the legacy
value `all` is accepted as `last`. Listener never queues display symbols: if a
text segment contains several emoji, only the latest extracted emoji is sent.
Listener only talks to the HTTP service and does not open serial/COM ports
itself.

Quick checks:

```bash
.venv/bin/python utils/listenerctl.py speaker status
curl -s http://127.0.0.1:18790/speaker/status | jq
```

If you do not want spoken replies during initial setup, disable them:

```json
{
  "speaker": {
    "enabled": false
  }
}
```

## Runtime SpeechGate Control

When `main.py` is running, SpeechGate modes can be changed without restarting:

```bash
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py mute --reason "quiet mode"
.venv/bin/python utils/listenerctl.py chatty --ttl 600
.venv/bin/python utils/listenerctl.py standby --ttl 300
.venv/bin/python utils/listenerctl.py normal
.venv/bin/python utils/listenerctl.py speech_gate_reset --reason "recover voice"
.venv/bin/python utils/listenerctl.py speaker status
.venv/bin/python utils/listenerctl.py speaker off
.venv/bin/python utils/listenerctl.py speaker on
```

The status line includes mode, temporary/permanent state, expiry time, and
restore mode.

If a bad barge-in/interrupt incident leaves Listener's own voice or beeps
ducked, run `speech_gate_reset`. It forces `speech_gate` back to `normal`,
re-enables `speaker`, interrupts stuck playback, and restores any remembered
PulseAudio/PipeWire sink-input volumes. On PipeWire it also normalizes the
Speaker/Listener route settings stored by WirePlumber, which covers cases where
the active playback stream already disappeared.

HTTP examples:

```bash
curl -s http://127.0.0.1:18790/speech-gate/status | jq
curl -s -X POST http://127.0.0.1:18790/speech-gate/mode \
  -H 'Content-Type: application/json' \
  -d '{"mode":"chatty","ttl_seconds":60,"source":"curl"}' | jq
curl -s -X POST http://127.0.0.1:18790/speech-gate/reset \
  -H 'Content-Type: application/json' \
  -d '{"source":"curl","reason":"recover voice"}' | jq
curl -s http://127.0.0.1:18790/speaker/status | jq
```

Modes:

- `normal` - regular directed-speech filtering.
- `mute` - only assistant-name calls pass.
- `chatty` - all non-empty phrases pass.
- `standby` - all phrases are blocked; TTL is required.

Listener can also handle a small set of voice-only mode commands locally before
anything is forwarded to the assistant.

- `Имя, помолчи` -> `mute`
- `Имя, говори` -> `normal`
- `Имя, отключись` -> `standby`
- `Имя, включи озвучку` or `Имя, верни озвучку` -> spoken replies `on`
- `Имя, отключи озвучку` or `Имя, выключи озвучку` -> spoken replies `off`
- `Имя, стоп` stops the selected assistant request and playback.

These local commands are swallowed by `SpeechGateAgent` and are not forwarded as
regular chat input.

When integrated Speaker is enabled, `Имя, стоп` and explicit barge-in phrases
also interrupt local TTS playback and clear queued spoken segments. OpenClaw can
toggle spoken replies through the bundled skill with `speaker on`, `speaker off`
and `speaker status`. A dedicated `listener-speaker-off` skill is also bundled
for the narrow "stop speaking answers aloud" case.

## Speaker Troubleshooting

The most useful first signal is `speaker status`:

- `agent=running provider=codex` means Speaker is waiting for local Codex replies. Check `components.codex_input` with `ready --json` for CLI status.
- `agent=running gateway=connected` means Listener is subscribed to OpenClaw Gateway;
- `speaker=off` means spoken replies are disabled by config or runtime control;
- `error=...` points to the last gateway, Piper, or playback failure;
- `queue` and `current` show whether speech is waiting or actively playing.

For runtime diagnostics, start Listener in DEBUG mode and inspect Speaker logs:

```bash
.venv/bin/python main.py 2>&1 | tee /tmp/listener-speaker.log
rg "SpeakerAgent: (connected|final event needs history check|history check produced|queued speech segment|speaking assistant reply|speech failed|interrupted|dropped)" /tmp/listener-speaker.log
rg "EmojiDisplay|extracted .* emoji|emoji-only" /tmp/listener-speaker.log
```

This is especially helpful when a final sentence is visible in OpenClaw but was
not spoken: the log chain shows whether the tail was missing from gateway
streaming, dropped from the queue, interrupted, or failed in Piper/playback.

If other apps remain quiet after an interrupt, use the recovery endpoint:

```bash
.venv/bin/python utils/listenerctl.py speech_gate_reset --reason "recover ducking"
```

For a user service the same recovery path is exposed as reload:

```bash
systemctl --user reload listener.service
```

If Speaker itself sounds quiet, check `speaker.piper.volume` first. If the WAV
is normal but the live stream is quiet, inspect PipeWire/PulseAudio stream
volume and route settings; `speech_gate_reset` normalizes the Speaker stream to
100% and restores remembered ducking baselines.

## Tests

```bash
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m pytest -q
```

Expected result: the full test suite passes.

## Documentation

- [INSTALL.md](INSTALL.md) - fresh setup and first run.
- [docs/audio.md](docs/audio.md) - audio processing, VAD and AEC.
- [docs/stt.md](docs/stt.md) - GigaAM Multilingual v2 STT and SpeechGate.
- [docs/openclaw.md](docs/openclaw.md) - OpenClaw forwarding and control skill.
- [docs/neural-tts.md](docs/neural-tts.md) - VoxCPM2/CosyVoice3 installation,
  sizing and style instructions.
- [docs/service.md](docs/service.md) - running Listener as a `systemd --user` service.
- [docs/release.md](docs/release.md) - release checklist.

## License

MIT. See [LICENSE](LICENSE).
