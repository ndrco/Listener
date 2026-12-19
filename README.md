# Listener

[Русская версия](README_RUS.md) · [Install or upgrade](INSTALL.md) · [Voice conversations](docs/codex.md) · [Tune pauses](docs/audio.md#testing-pauses)

Talk to Codex through a microphone and follow the conversation in a browser.
GigaAM Multilingual v2 recognizes speech on your computer. SpeechGate selects
directed phrases and Piper reads the answers aloud. In normal mode you can ask
a question with or without saying “Кодекс”.

**What reaches the assistant.** The [shipped configuration](config/config.json)
selects `codex`. Listener processes microphone audio locally and sends accepted
text to Codex CLI. To test without forwarding, select `local` before starting
capture. Both options work without OpenClaw.

## Quick Start

1. Follow the [installation guide](INSTALL.md) for Python 3.12 on Linux. Choose
   CPU, CUDA 12.8 or CUDA 12.8 with VoxCPM2. Prepare GigaAM, Silero VAD, the
   SpeechGate classifier and a Piper voice. Model weights stay outside Git.
2. Select `assistant.provider` in `config/config.json`. When upgrading, check
   this section explicitly. Older configurations without it retain OpenClaw routing.

| Provider | What happens to accepted phrases |
| --- | --- |
| `codex` | Codex CLI maintains a dedicated conversation. Run `codex login`, choose ChatGPT and verify with `codex login status`. |
| `local` | Recognition, SpeechGate and the local API run without sending requests to an assistant. |
| `openclaw` | Also set `openclaw.enabled` to true to forward through the gateway. See [OpenClaw setup](docs/openclaw.md). |

Run both checks from the project root. Neither records audio.

```bash
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python -m utils.doctor
```

Start one instance of Listener. This opens the microphone.

```bash
.venv/bin/python main.py
```

In another terminal, check readiness and open history for `codex` mode.

```bash
.venv/bin/python utils/listenerctl.py ready
.venv/bin/python utils/listenerctl.py status
.venv/bin/python -m utils.dialogues
```

If `status` shows `standby`, first say “Кодекс, говори”.
With the default Russian settings, say “Кодекс, сколько будет семь плюс пять?”.
Look for the question and final answer in the browser. Press `Ctrl+C` in the
first terminal to stop Listener.

## Read the conversation

**Listener Dialogues** refreshes roughly once a second. You can search past
conversations even with the microphone off. Voice turns stay separate from
the current IDE chat. Restart Listener to start a new conversation.

```bash
.venv/bin/python -m utils.dialogues --install
```

This adds a Linux application menu shortcut. Remove the generated
`listener-dialogues.desktop` file at the printed path to uninstall it.
If the browser fails to open, launch the viewer with `--no-browser`. The link
contains a temporary access key. Keep it private.
[History, access and troubleshooting](docs/codex.md).

## Pauses and voice commands

Listener waits **800 ms** after the voice activity detector reports inactivity
(`audio.buffer.post_roll_ms`). Speech that resumes during the wait stays in
the same question. A longer interval accommodates longer pauses and delays
the response. [Compare settings locally](docs/audio.md#testing-pauses) without
calling Codex.

In `normal` mode, an accepted request opens a **10-second** attention window
for follow-up phrases. Filtering and playback have separate controls.
Listener handles these Russian commands locally.

| Say | Effect |
| --- | --- |
| “Кодекс, помолчи” | `mute` requires an assistant name at the beginning of each phrase. |
| “Кодекс, отключись” | `standby` blocks ordinary phrases. The microphone stays active for local commands. |
| “Кодекс, говори” | Return to `normal`, including from `standby`. |
| “Кодекс, отключи озвучку” | Stop reading answers aloud. Questions still go to Codex and replies remain in history. |
| “Кодекс, включи озвучку” | Enable spoken replies. |
| “Кодекс, стоп” | Cancel the current Codex request, clear the queue and stop playback. |

Check [SpeechGate mode](docs/stt.md) and playback from a terminal.

```bash
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py speaker status
.venv/bin/python utils/listenerctl.py ready --json
```

## Pipeline

```text
Microphone → echo and noise suppression → WebRTC + Silero VAD → speech buffer
           → GigaAM → llm/input_text → SpeechGate → llm/accepted_phrase
           → Codex CLI → llm/assistant_reply → Speaker → Piper → speakers
                       ↘ CLI session log → Listener Dialogues
```

- **Audio.** Listener uses LiveKit and a PipeWire/PulseAudio monitor for
  echo cancellation. Run `.venv/bin/python utils/list_devices.py --monitors`
  to list sources. See the [WASAPI example](config/config.windows.example.json)
  for Windows.
- **Recognition.** `audio.stt.device="auto"` uses CUDA when available. GigaAM
  retries on CPU if CUDA runs out of memory. Check `components.stt` for the
  active device and dropped segments.
- **Playback.** Piper is the default. See [VoxCPM2 and CosyVoice3](docs/neural-tts.md)
  for neural speech synthesis and WAV rendering. With Piper alone,
  `speaker.file_render.backend="shared"` cannot render WAV files through the API.
- **Control.** The [systemd user service](docs/service.md) starts Listener
  from the current checkout. The control API listens on `127.0.0.1:18790`.
  Runtime mode changes are stored locally in `state/runtime_state.json`.

## Diagnostics

| Symptom | First check |
| --- | --- |
| No recognized speech | Inspect `components.audio` and `components.stt` in `ready --json`. See [microphone and AEC](docs/audio.md). |
| Question without an answer | Check `components.codex_input.error` and `queue_depth`. See [Codex diagnostics](docs/codex.md#troubleshooting). |
| Visible answer but no audio | Check `speaker status`, the Piper model and output device. See [playback settings](docs/neural-tts.md#codex-replies-and-piper). |
| Audio stays quiet after an interruption | `.venv/bin/python utils/listenerctl.py speech_gate_reset` restores volume, enables playback and returns the gate to `normal`. |

For latency measurements, enable `performance.enabled` in the configuration
and restart Listener. Set `performance.include_text_preview=false` to exclude
text previews from metrics. Check the service journal for individual stages.

```bash
journalctl --user -u listener.service -n 300 | grep -E 'perf\.(input|stt|speech_gate|speaker|summary)'
```

`queue_ms` measures the wait for recognition and `stt_ms` measures GigaAM
processing time. Look for the decision in `perf.speech_gate`. At
`stage=tts_segment` check `synth_ms` and `playback_start_delay_ms`. These
intervals exclude Codex response time. Disable `performance.enabled` and
restart Listener when finished.

## Tests

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pytest -q
```

[Release checks](docs/release.md) · [MIT License](LICENSE)
