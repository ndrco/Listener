# Listener as a user service

[Русская версия](service_RUS.md)

Listener should run as a foreground Python process supervised by systemd. Use a
user service on Linux, because Listener needs access to the user's microphone,
PipeWire/PulseAudio session, and the selected assistant environment.

## Before Installing

Follow the [installation guide](../INSTALL.md) to create a versioned Python 3.12
environment for your profile. Use uv on Kubuntu 26.04. Point `.venv` to the
tested environment and prepare the models. Check local files and services
without recording audio

```bash
.venv/bin/python -m utils.gigaam_model --check
.venv/bin/python -m utils.doctor
```

Then configure `config/config.json` for this machine:

- `audio.input.device_index` if the default microphone is wrong.
- `audio.processing.aec.loopback_source_name` if AEC should use a specific monitor source.
- `audio.stt.device` and `speech_gate.model.device`, especially on CPU-only machines.
- `speaker.enabled=false` for the first run, or set real `speaker.piper.command` and `speaker.piper.model` paths.
- `assistant.provider` selects `codex`, `local` or `openclaw`. For Codex, check
  `codex login status` under the service account. Set `assistant.codex_command`
  to an absolute path if needed for the service PATH.
- For OpenClaw only, set `openclaw.gateway_url`, `openclaw.gateway_token`, and `openclaw.session_key` if your OpenClaw Gateway is not using the defaults.

Run one manual smoke test before creating the service:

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

```bash
.venv/bin/python utils/listenerctl.py speech_gate_reset --reason manual
systemctl --user reload listener.service
.venv/bin/python utils/listenerctl.py stop --reason manual
systemctl --user restart listener.service
systemctl --user stop listener.service
```

The systemd unit uses `listenerctl stop` for graceful shutdown. The `ExecStop`
command is best-effort, so the unit does not fail if Listener already stopped
itself through `/shutdown`. If the process does not exit within
`TimeoutStopSec`, systemd will terminate it.

`systemctl --user reload listener.service` is wired to Listener's soft recovery
path. It runs `listenerctl.py speech_gate_reset --reason systemd-reload`,
which returns `speech_gate` to `normal`, re-enables `speaker`, interrupts
stuck reply playback, and forces ducking volumes to restore without restarting
the Python process. On PipeWire/WirePlumber systems it also restores persisted
ducking baselines from `state/ducking_state.json` and normalizes the
Speaker/Listener output route settings, so reload is the first recovery command
to try after a bad barge-in or interrupted long response.

## Strict Startup

By default Listener keeps the existing best-effort startup behavior. To make
service startup fail when a critical component cannot start, enable this in
`config/config.json`:

```json
"service": {
  "strict_startup": true
}
```

Critical components are audio input, SpeechGate, the selected assistant transport, and
Speaker when `speaker.enabled=true`.

Runtime mode changes are stored locally in `state/runtime_state.json`. That file
is created by Listener on the installed machine and is intentionally not shipped
in releases.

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
