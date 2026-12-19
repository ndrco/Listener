# Speech recognition with GigaAM Multilingual v2

[Русская версия](stt_RUS.md)

## Provision the model

Install a Python 3.12 [Listener profile](../INSTALL.md). Run from the project root

```bash
.venv/bin/python -m utils.gigaam_model
.venv/bin/python -m utils.gigaam_model --check
```

The first command downloads missing files from the pinned [RNN-T revision](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8).
The second verifies them offline. Before loading the model, `core/gigaam_snapshot.py`
checks the SHA-256 of seven files including code, weights, tokenizers and built-in
VAD. A mismatch stops STT startup and identifies the file. Move that file aside
before running the download again. Processes using the same snapshot can share
the directory on disk. Each process allocates its own memory.

## `audio.stt` configuration

| Key | In `config/config.json` | Purpose |
|---|---|---|
| `enabled` | `true` | Enable speech recognition. |
| `model_path` | `models/gigaam-multilingual-v2` | Absolute or project-relative snapshot directory. |
| `local_files_only` | `true` | Set to `false` to allow downloads of missing pinned files at startup. |
| `device` | `auto` | Use CUDA if available, otherwise CPU. Accepts `cpu`, `cuda` and `cuda:0`. |
| `language` | `ru` | Set to `auto` for language detection. |
| `future_context_ms` | `640` | Model context in milliseconds. Supported values are 160, 320 and 640. Measure application latency separately. |
| `blacklist_path` | `config/blacklist.txt` | Filter for complete transcripts. Set to `null` to disable. |
| `queue_wait_s` | `0.2` | Timeout in seconds when waiting for the next segment. |

When migrating, remove `model`, `download_root`, `compute_type` and Whisper decoder
options. Listener warns about obsolete settings. Event names come from
`events.audio.stt_partial` and `events.audio.stt_final`.

## From audio to text

1. `AudioAgent` creates a `StreamingTranscriber`. Its single worker loads the
   `GigaAMEngine` before microphone capture. CPU runs in FP32. CUDA uses an
   FP16 encoder and warms up with one second of silence.
2. `BufferedSpeechWriter` delivers finished VAD segments in order. When a segment
   reaches its size or duration limit, speech continues at the next frame.
   If `audio.buffer.queue_maxsize` (8) is reached the oldest waiting segment
   is discarded. `/ready` reports `dropped_segments`.
3. `engine.transcribe(pcm, sample_rate=rate)` converts mono PCM16 to a 1-D
   float32 tensor scaled by 1/32768 at 16 kHz. Each segment starts a new RNN-T
   stream. The engine submits up to 16,000 samples at a time, concatenates
   `e2e` and `raw` deltas in order and calls `flush()` once.
4. On CUDA memory exhaustion the engine releases the model, switches to CPU and
   retries loading or decoding once. Hypotheses stay in memory until the attempt
   succeeds. Failures appear in `components.stt.error`.
5. Empty or blocked phrases return `None`. Other results are `Transcript` objects.
   After filtering the complete phrase, the transcriber publishes cumulative
   `audio/stt/partial` events and one `audio/stt/final`. Subscribers receive
   these events only after the segment ends.

The final `text` is forwarded once to `llm/input_text`. `raw_text` preserves
the unfiltered raw transcript. STT and LLM events carry `segment_id`, `phrase_id`,
start time, `stt_device`, queue wait `stt_queue_ms` and recognition time `stt_ms`.
The `confidence` field measures voice activity. STT and LLM events contain no PCM.

## Directed-Speech Gating

The [speech buffer](audio.md#testing-pauses) sets phrase boundaries before
recognition. SpeechGate reads completed text from `llm/input_text`. The agent
handles name-prefixed local commands first, then applies the selected mode.

| Mode | Phrases published to `llm/accepted_phrase` |
| --- | --- |
| `normal` | Directed speech with or without a name, plus follow-ups during the attention window. |
| `mute` | Only phrases starting with a configured assistant name. |
| `chatty` | All nonempty phrases that pass the transcript filter. |
| `standby` | Blocks ordinary phrases. Local commands such as “Кодекс, говори” still work. |

In `normal` mode, outside the attention window, the gate applies these checks.

1. An assistant name scores 1.0. Otherwise, command verbs, question words,
   modal markers and polite phrases contribute to the rules score. A score of
   at least 0.7 (`rules_threshold`) passes immediately.
2. Other phrases need both a classifier probability of at least 0.7
   (`model.threshold`) and a score of `0.6 × ml + 0.4 × rules` of at least
   0.5 (`final_threshold`). The classifier retries on CPU after CUDA memory
   exhaustion. If unavailable, the gate compares the rules score alone with
   `final_threshold`.
3. A phrase accepted by these checks opens a 10-second attention window.
   Follow-ups inside the window pass immediately. A continuation marker at the
   end of a phrase adds five seconds. Changing modes clears the window.

`speech_gate.enable=false` bypasses mode and score filtering. To prevent
forwarding, select `assistant.provider=local`. See the [Codex guide](codex.md).

### Runtime Mode Switching

During operation, `main.py` starts the local control API at
`http://127.0.0.1:18790`. It is easier to use it through the CLI:

```bash
.venv/bin/python utils/listenerctl.py speech-gate status
.venv/bin/python utils/listenerctl.py speech-gate set-mode mute --reason "quiet mode"
.venv/bin/python utils/listenerctl.py speech-gate set-mode chatty --ttl 600
.venv/bin/python utils/listenerctl.py speech-gate set-mode standby --ttl 300
.venv/bin/python utils/listenerctl.py speech-gate set-mode normal
.venv/bin/python utils/listenerctl.py speech-gate reset --reason "recover voice"
```

`normal` cancels a temporary mode. `mute` and `chatty` can be permanent or
temporary. Via HTTP API and `listenerctl` mode `standby` is accepted only with
TTL to keep voice control from locking. Any runtime switching
resets the attention window.

Section `control` in `config/config.json`:

```json
{
  "control": {
    "enabled": true,
    "host": "127.0.0.1",
    "port": 18790,
    "token": null,
    "max_ttl_seconds": 86400
  }
}
```

The CLI reads `LISTENER_CONTROL_URL` and `LISTENER_CONTROL_TOKEN`. If `host` is not
loopback, Listener requires a non-empty `control.token`.

The same control API also provides runtime management of the built-in Speaker:

```bash
.venv/bin/python utils/listenerctl.py speaker status
.venv/bin/python utils/listenerctl.py speaker off
.venv/bin/python utils/listenerctl.py speaker on
```

`speech-gate reset` restores `normal`, enables spoken replies and recovers
volume after an interruption. To check the default local API over HTTP,
use the following endpoints.

```bash
curl -s http://127.0.0.1:18790/ready | jq
curl -s http://127.0.0.1:18790/speech-gate/status | jq
curl -s http://127.0.0.1:18790/speaker/status | jq
```

For workspace skills, see the [OpenClaw guide](openclaw.md).

### `speech_gate` Setup

`speech_gate` section keys in `config/config.json` and their purpose:

| Key | Purpose | In `config/config.json` |
|------|----------|--------------|
| `enable` | Enables or disables the gate. When `false`, utterances pass without rule or ML checks and attention mode is unused. | `true` |
| `rules_threshold` | Rule threshold. If the score from dictionaries (name, verbs, and markers) exceeds it, the phrase is treated as directed speech without running ML. | `0.7` |
| `final_threshold` | Final threshold after combining rules and ML (`0.6 * ml + 0.4 * rules`). Utterances below it are ignored. | `0.5` |
| `attention_window_seconds` | Duration of attention mode after a successful directed utterance; subsequent utterances pass without filtering. | `10.0` |
| `attention_extension_seconds` | The attention window is extended by how many seconds when continuation markers are detected ("and more", "as well as", etc.). | `5.0` |
| `patterns_file` | Path to JSON token lists (`command_verbs`, `continuation_patterns`, etc.). Relative paths are resolved from the project root. `assistant_names` in this file is ignored. | `"config/speech_gate_patterns.json"` |
| `assistant_names` | Assistant names in the main configuration. | `["Кодекс", "Codex"]` |
| `identity_file` | Explicit identity file path. For OpenClaw, `null` or `"auto"` enables discovery through `OPENCLAW_IDENTITY_FILE`, `OPENCLAW_WORKSPACE`, `OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH`, `~/.openclaw/openclaw.json`, and `~/.openclaw-*` profile directories. Explicit relative paths are resolved from the Listener root. | `null` |
| `model.path` | `directed-ruElectra-small-fp16` model directory for speech direction classifier. | `"models/directed-ruElectra-small-fp16"` |
| `model.device` | Classifier inference device (`cpu`, `cuda`, `cuda:0`, etc.). | `"cuda"` |
| `model.threshold` | The probability threshold for the model response (before mixing with the rule). | `0.7` |
| `model.max_length` | The maximum length of the input text tokenization for the classifier. | `64` |

### Audible Indicators

Listener can play short notification tones for key voice-path transitions. The
configuration is stored in the `indicators` section of `config/config.json`.

| Key | Purpose | In `config/config.json` |
|------|----------|--------------|
| `enabled` | Turns on/off the audible indicators. | `true` |
| `backend` | `auto`, `pacat`, `pwcat`, `sounddevice`, `winsound`, or `none`. Linux `auto` prefers crash-isolated `pacat`; Windows prefers `winsound`. | `"auto"` |
| `command` | Optional explicit path to the `pacat`/`pw-cat` executable. | `""` |
| `latency_ms` | Requested subprocess playback latency. | `50` |
| `timeout_s` | Maximum time allowed for one indicator process. | `5.0` |
| `output_device_index` | Output audio-device index for signals. `null` uses the default system device. | `null` |
| `sample_rate` | Sampling frequency of synthesized signals. | `24000` |
| `volume` | The signal volume is in the range `0.0..1.0`. | `0.5` |
| `queue_maxsize` | Maximum signals in the playback queue. In case of overflow, new signals are discarded. | `8` |
| `rejected` | Play a signal when a phrase is rejected by SpeechGate. | `false` |
| `forwarded` | Play a tone on a Codex reply or successful OpenClaw submission. | `true` |
| `local_handled` | Play a tone when Listener handles a local control command. | `true` |
| `interrupted` | Play a signal when a reply is interrupted. | `true` |

The shipped configuration disables the rejection tone. The `forwarded` tone
plays when Codex replies or when submission to OpenClaw succeeds. This
example also disables the local command tone.

```json
{
  "indicators": {
    "enabled": true,
    "backend": "auto",
    "latency_ms": 50,
    "rejected": false,
    "forwarded": true,
    "local_handled": false,
    "interrupted": true
  }
}
```

### Format `speech_gate_patterns.json`

The file contains pattern lists used by the gate to calculate the `rules` score.
Its top-level value is an object containing arrays of strings. Example:

```json
{
  "command_verbs": ["включи", "останови", "покажи"],
  "politeness_markers": ["пожалуйста", "будь добра"],
  "question_markers": ["как", "почему", "зачем"],
  "modal_markers": ["можешь", "нужно ли", "давай"],
  "continuation_patterns": ["и ещё", "а также", "тогда"],
  "local_mute_commands": ["замолчи", "помолчи"],
  "local_normal_commands": ["говори", "слушай"],
  "local_standby_commands": ["выключись", "не слушай"],
  "local_speaker_on_commands": ["включи озвучку", "верни озвучку"],
  "local_speaker_off_commands": ["отключи озвучку", "выключи озвучку"],
  "local_abort_commands": ["стоп", "хватит"],
  "local_barge_in_commands": ["нет", "не так", "подожди", "точнее"]
}
```

The assistant name is not stored in `speech_gate_patterns.json`; the
`assistant_names` field is ignored there. Configure `speech_gate.assistant_names`
in `config/config.json`. Codex recognizes “Кодекс” and “Codex” as assistant names.
“Кодекс, стоп” cancels the local request and playback.

Only `openclaw` mode automatically searches for `IDENTITY.md`
first through the environment variables `OPENCLAW_IDENTITY_FILE`, `OPENCLAW_WORKSPACE`,
`OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH`, then via configs
`~/.openclaw/openclaw.json`, `~/.openclaw-dev/openclaw.json` and
`~/.openclaw-*/openclaw.json`. If OpenClaw stores its workspace elsewhere,
set the path manually:

```json
{
  "speech_gate": {
    "identity_file": "/path/to/openclaw/workspace/IDENTITY.md"
  }
}
```

Example of identity file contents:

```markdown
Name: Kissa
Имя: Кисса
```

Any fields may be omitted. Listener can combine lists from the file with
additional inline patterns from `config/config.json`, if defined there,
but the project recommends keeping the main dictionary in
`config/speech_gate_patterns.json` and leaving inline lists in `config/config.json`
empty. This avoids duplicate definitions and semantic
intersections between ordinary command verbs and local control phrases.
If the configured file is missing or unreadable, Listener logs a warning and the gate
continues using only inline patterns from
`config/config.json` and the name from the identity file.

### Local voice commands

Start with a name in `speech_gate.assistant_names`. “Кодекс, помолчи” selects
`mute`, “Кодекс, говори” restores `normal`, and “Кодекс, отключись” enters
`standby` without a timer. “Кодекс, отключи озвучку” turns spoken replies off
and “Кодекс, включи озвучку” turns them back on. These commands stay in
Listener. Capture and recognition continue during `standby`.

“Кодекс, стоп” interrupts the current request and playback. Phrases starting
with a name and a `local_barge_in_commands` prefix, such as “Кодекс, точнее,
сравни только цены”, contain a new request. If the gate accepts one, Listener
cancels the current Codex turn, clears the queue and sends the correction.
OpenClaw uses `sessions.steer` with `chat.send` as a fallback.

Keep ordinary task verbs in `command_verbs` and Listener controls in
`local_*_commands`.

## Transcript filter

If set to `audio.stt.blacklist_path`, Listener reads the blacklist from this
file. The format supports two sections:

- `[phrases]` — exact phrases. A recognized phrase is discarded in full only when,
  after punctuation removal and case normalization, it exactly matches an entry.
- `[words]` - individual words. These words are cut from the recognized text by
word boundaries; the rest of the phrase remains.

Matching is performed in a normalized form:

- letter case is ignored;
- punctuation marks and symbols do not affect the comparison;
- words will not match as substrings: `1988` does not match `19880`.

Example:

```text
[phrases]
Спасибо
Всем пока

[words]
1988
```

In this mode, `Спасибо!` and `Всем пока...` will be discarded entirely, but
`Спасибо, Марина!` and `Спасибо, спасибо!` will go further. Phrase
`1988, 1988! Ура! Здорово! 1888!` will turn into
`Ура! Здорово! 1888!`; to remove `1888`, it must be added to `[words]`.

## Audio Agent

For ease of integration, all components are combined by the agent
`agents.audio_agent.AudioAgent`. It starts the microphone stream, processes
audio and controls transcription by publishing events to the system bus.

### Pipeline Architecture

1. **MicrophoneStream** — captures PCM from the selected device and broadcasts
frames to the `cfg.events.audio.raw_frame` bus (default is `audio/raw_frame`).
2. **AudioProcessor** — accepts frames via `submit()` and performs VAD,
noise reduction and other processing, publishing the result as
`cfg.events.audio.processed_frame` and `cfg.events.audio.voice_activity` events.
3. **BufferedSpeechWriter** — subscribes to processed-frame and VAD events, collects
preroll/postroll speech segments and puts them in the `writer.queue` queue.
4. **StreamingTranscriber** — reads segments from the
queue, calls `GigaAMEngine` and sends intermediate hypotheses
(`cfg.audio.stt.partial_topic`, i.e. `cfg.events.audio.stt_partial`) and
final phrases (`cfg.audio.stt.final_topic`, i.e.
`cfg.events.audio.stt_final`). In the standard `AudioAgent`, the final text is
also published to `cfg.events.llm.input_text` for language-model consumers.

## State Control

* `await AudioAgent.pause()` — suspends the pipeline, closing the active
components.
* `await AudioAgent.resume()` — Resumes operation by reinitializing the flow
and restarting audio processing.
* `await AudioAgent.close()` — terminates the agent and
frees up all resources.

Methods are protected from repeated calls and correctly handle the cancellation of background
tasks. This allows you to safely embed an audio pipeline into the manager
system orchestrator and flexibly control speech capture modes.
