# Voice conversations with Codex

[Русская версия](codex_RUS.md) · [Installation](../INSTALL.md) · [Home](../README.md)

Listener uses a dedicated Codex CLI conversation. Signing in with ChatGPT
authorizes the CLI. Voice turns stay separate from the current IDE chat.
Open **Listener Dialogues** to read them, even after Listener has stopped.

## First conversation

After [installing the models](../INSTALL.md#3-local-models-and-checks), check
these fields in [config/config.json](../config/config.json). Merge them into
the existing sections when upgrading. Older configurations without `assistant`
keep their previous OpenClaw routing.

```json
{
  "assistant": {
    "provider": "codex",
    "codex_command": "codex",
    "timeout_s": 120
  },
  "openclaw": {"enabled": false},
  "speech_gate": {"assistant_names": ["Кодекс", "Codex"]}
}
```

1. Run `codex login status` as the user running Listener. If needed, run
   `codex login` and choose ChatGPT. Set `assistant.codex_command` to the
   absolute executable path if it is outside the service's `PATH`.
2. Run `.venv/bin/python -m utils.doctor` from the project root. This checks
   local prerequisites without recording audio or submitting a model prompt.
3. If Listener is stopped, run `.venv/bin/python main.py`. In another terminal
   run `.venv/bin/python -m utils.dialogues`.
4. If Listener is in `standby`, first say “Кодекс, говори”.
   With the default Russian model settings, say “Кодекс, назови столицу Италии”.
   Wait for the reply, then ask “Кодекс, на какой реке стоит этот город?”.
   Check that both exchanges appear in one conversation and the second answer
   refers to Rome. You can turn off playback for this test.

### What reaches Codex

GigaAM recognizes audio locally. SpeechGate evaluates the completed text,
handles local commands and publishes accepted phrases on `llm/accepted_phrase`.
In `normal` mode, questions can pass without a name. An accepted request also
opens a 10-second attention window. Use `mute` to require a leading name.
To disable forwarding entirely, set `assistant.provider` to `local` **before
starting capture**. Turning off playback leaves forwarding enabled.

Listener sends text to `codex exec` on standard input. Each voice turn runs
in a temporary directory with `--sandbox read-only` and `--ignore-user-config`.
Listener disables shell tools, shell snapshots, web search, apps, plugins and
hooks for these CLI invocations only.

After the first successful turn, Listener remembers the conversation ID.
Subsequent turns run serially via `codex exec resume`. Only the final answer
goes to `llm/assistant_reply` for speech synthesis. A timeout or error does
not trigger automatic resubmission or a switch to another provider. Saying
“Кодекс, стоп” cancels the running CLI process, clears the input queue and
stops playback. The context of previous replies remains available.

To start a new conversation, **restart Listener**. For a terminal session,
press `Ctrl+C` and start `main.py` again. For a [user service](service.md),
run `systemctl --user restart listener.service`. The first request creates the
new entry. Refreshing the page and `systemctl --user reload` both preserve
the current conversation.

## History and live updates

| Task | Command from the project root |
| --- | --- |
| Open the browser viewer | `.venv/bin/python -m utils.dialogues` |
| Print a local link without launching a browser | `.venv/bin/python -m utils.dialogues --no-browser` |
| Install a Linux application menu shortcut | `.venv/bin/python -m utils.dialogues --install` |

The shortcut starts the viewer on demand. To remove it, delete only the
`listener-dialogues.desktop` file at the printed path. Recreate it if you move
the project or interpreter.

- The page polls for changes in the local CLI history roughly once per second.
  The question appears when the CLI logs the request. The answer appears when
  it logs the final text. Partial GigaAM results, rejected phrases, local voice
  commands and intermediate Codex messages are excluded.
- Search covers questions and answers. Selecting an older session keeps it open
  when a new message arrives. Use **К последнему** to follow the latest session
  again and **Вниз** to scroll to the bottom of the current one.
- **Открыть в Codex** uses a `codex://threads/…` link. It needs a registered
  handler with access to that session. The browser viewer works independently.

The viewer starts its own server on `127.0.0.1` with a random port and a
temporary key. Keep the link private and out of reports. The server exits after
five minutes without page requests. Reopen the viewer for a fresh link. The
Listener control port `18790` is independent of the viewer.

The source is `$CODEX_HOME/sessions`, normally `~/.codex/sessions`. The reader
selects `rollout-*.jsonl` files for `exec` sessions whose working directory
matches `listener-codex-*`. The format was tested with Codex CLI 0.146.0.
Listener keeps no separate transcript database. Removing a local session
file removes that conversation from the viewer. Closing the page or removing
the shortcut leaves the logs intact.

## Troubleshooting

While Listener is running, check its state from another terminal.

```bash
.venv/bin/python utils/listenerctl.py ready --json
.venv/bin/python utils/listenerctl.py status
.venv/bin/python utils/listenerctl.py speaker status
```

| Symptom | Check |
| --- | --- |
| No questions appear | Check `components.audio`, `components.stt` and the SpeechGate mode. Say “Кодекс, говори” to leave `standby`. The `local` provider creates no Codex history. |
| A question has no answer | Inspect `busy`, `queue_depth` and `error` under `components.codex_input`. Up to eight requests can wait. A full queue drops the incoming phrase and increments `dropped`. |
| The answer is visible but silent | Check `speaker=on`, `agent=running`, `provider=codex`, the Piper voice and the output device. Say “Кодекс, включи озвучку” to enable speech. |
| You hear the answer but history is empty | Clear the search. Check that the service and viewer share the same user and `CODEX_HOME`, and that the CLI saves local history in a compatible format. |
| The page shows “Нет связи” | Relaunch the viewer. If necessary use `--no-browser` and open the complete printed link on this machine. |
| A pause splits one question into two | [Compare pause settings locally](audio.md#testing-pauses) and restart Listener after editing the configuration. |

`ready` reports component state. A successful `codex login status` at startup
confirms local login. The first request tests whether the model responds.
