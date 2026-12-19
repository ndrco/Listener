# Listener as a user service

[Русская версия](service_RUS.md)

Listener should run as a foreground Python process supervised by systemd. Use a
user service on Linux, because Listener needs access to the user's microphone,
PipeWire/PulseAudio session, and the selected assistant environment.

## Before Installing

Build the [Python 3.12 environment](../INSTALL.md), point `.venv` to the
tested directory and prepare the models. Review `config/config.json` for
the service account.

- `audio.input.device_index` selects the microphone and
  `audio.processing.aec.loopback_source_name` selects the output monitor.
- On CPU hosts keep `audio.stt.device="auto"` and set
  `speech_gate.model.device="cpu"`.
- Prepare the Piper voice or temporarily set `speaker.enabled=false`.
- For `assistant.provider="codex"` check `codex login status`. Choose
  `local` to disable forwarding. Gateway settings apply only to
  [OpenClaw](openclaw.md).

Run the model and dependency checks without recording audio.

```bash
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python -m utils.doctor
```

Start Listener manually if it is not already running.

```bash
.venv/bin/python main.py
```

In another terminal:

```bash
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

Stop the manual process with `Ctrl+C`, or:

```bash
.venv/bin/python utils/listenerctl.py stop --reason smoke-test
```

## Install

The easiest path is the installer script. It reads the bundled template,
rewrites it for the current checkout path, installs it into
`~/.config/systemd/user`, reloads systemd, and enables the service:

```bash
.venv/bin/python utils/install_user_service.py
```

Start immediately during install:

```bash
.venv/bin/python utils/install_user_service.py --start
```

Preview the generated unit without writing anything:

```bash
.venv/bin/python utils/install_user_service.py --dry-run
```

The installer replaces `@PROJECT_ROOT@` in `deploy/systemd/listener.service`
with the absolute project path and quotes command paths. To validate the generated
unit before installing it, write the preview to a temporary directory

```bash
unit_dir=$(mktemp -d)
.venv/bin/python utils/install_user_service.py --dry-run > "$unit_dir/listener.service"
systemd-analyze --user verify "$unit_dir/listener.service"
```

## Run

```bash
systemctl --user start listener.service
systemctl --user status listener.service
.venv/bin/python utils/listenerctl.py health
.venv/bin/python utils/listenerctl.py ready
```

`health` checks the control API. In `ready --json`, `components.audio` shows
capture and AEC status. `components.stt` reports the device, error and queue.
Three seconds without frames, even in silence, trigger up to three attempts
to reopen the microphone. Readiness is false while capture is down. In strict
mode, exhausting retries exits with an error so systemd can restart Listener.
`monitor_unavailable` means AEC lacks a reference from the current output.
In Codex mode, `components.codex_input` reports busy status, queue depth and
request failures. A successful CLI login check at startup establishes local
readiness. Model connectivity is tested only when a request runs.
In OpenClaw mode, check gateway connectivity
separately using `utils.doctor` and the journal.

If `ready` prints `listener=not_ready`, inspect the component list and the last
error:

```bash
.venv/bin/python utils/listenerctl.py ready --json
```

## Logs

```bash
journalctl --user -u listener.service -f
```

Listener writes to stdout/stderr, and journald handles collection and rotation.

## Stop and Restart

Choose the command that matches the task. These are independent operations.

| Task | Command | Effect |
| --- | --- | --- |
| Apply microphone, pause, model or assistant settings | `systemctl --user restart listener.service` | A new process reads `config/config.json`. The next Codex request starts a new conversation. |
| Recover volume after interruption | `systemctl --user reload listener.service` | Runs `speech_gate_reset`, keeping the process and Codex context alive. |
| Release the microphone | `systemctl --user stop listener.service` | Stops the service. Start it again with `systemctl --user start listener.service`. |

`reload` restores `normal` mode, enables spoken replies, interrupts playback
and restores volume. On PipeWire/WirePlumber this includes levels saved in
`state/ducking_state.json`. For a terminal process the equivalent is
`.venv/bin/python utils/listenerctl.py speech_gate_reset --reason manual`.
Edits to the configuration file require a restart.

`ExecStop` calls `listenerctl stop` and ignores failure when Listener has
already exited via `/shutdown`. After `TimeoutStopSec`, systemd terminates
any remaining process.

### Codex conversations under systemd

The [listener.service template](../deploy/systemd/listener.service) sets
`PATH=%h/.local/bin:/usr/local/bin:/usr/bin:/bin`. If your terminal finds
`codex` elsewhere, put the path from `command -v codex` in
`assistant.codex_command` and restart the service. Check
`components.codex_input` with `.venv/bin/python utils/listenerctl.py ready --json`.

Open [Listener Dialogues](codex.md) as the same user and with the same
`CODEX_HOME` as the service. The viewer runs independently without opening
the microphone. History remains available across service restarts.

## Strict Startup

By default Listener keeps the existing best-effort startup behavior. To make
service startup fail when a critical component cannot start, enable this in
`config/config.json`:

```json
{
  "service": {"strict_startup": true}
}
```

Critical components include audio capture, STT, SpeechGate, the selected assistant transport and
Speaker when `speaker.enabled=true`.

SpeechGate mode and playback changes persist in `state/runtime_state.json`.
A restart may restore `standby` or disabled playback. Check `listenerctl.py status`
and `listenerctl.py speaker status` after starting the service. The runtime state
file stays on the machine and is excluded from releases.

Recommended rollout:

```bash
.venv/bin/python utils/listenerctl.py ready
systemctl --user restart listener.service
journalctl --user -u listener.service -n 80
```

## Remove

```bash
systemctl --user disable --now listener.service
rm ~/.config/systemd/user/listener.service
systemctl --user daemon-reload
```

## Troubleshooting

- `connection_failed` from `listenerctl`: the service is not running, failed
  during startup, or `control.host`/`control.port` differs from the default.
- `listener=not_ready`: the process is alive, but one or more critical
  components failed. Use `listenerctl ready --json` and `journalctl`.
- No microphone input: run `utils/list_devices.py`, then set
  `audio.input.device_index` or the system default input device.
- No spoken replies: check `speaker.enabled`, Piper paths, and
  `listenerctl speaker status`.
- For a `codex_input` failure, check the CLI path, `codex login status` and service log.
- If using OpenClaw and no phrases arrive, check `speech_gate` mode, OpenClaw Gateway
  settings, and `listenerctl ready`.
