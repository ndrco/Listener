"""One private Codex CLI conversation per Listener process."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import uuid


class CodexError(RuntimeError):
    """A diagnostic safe to publish in /ready. Never include CLI output."""


def check_codex(command: str) -> str:
    """Check the local executable and login without submitting a prompt."""
    executable = shutil.which(os.path.expanduser(command))
    if not executable:
        raise CodexError("Codex CLI not found. Check assistant.codex_command and PATH.")
    executable = os.path.abspath(executable)
    try:
        result = subprocess.run(
            [executable, "login", "status"], timeout=8, check=False,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CodexError("Unable to check Codex CLI login status") from exc
    if result.returncode:
        raise CodexError("Codex login unavailable. Run codex login in your terminal.")
    return executable


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    with suppress(ProcessLookupError):
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    try:
        await asyncio.wait_for(process.wait(), 2)
    except TimeoutError:
        with suppress(ProcessLookupError):
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        await process.wait()


class CodexSession:
    """Run turns serially. Only resume a thread obtained from our own CLI."""

    def __init__(self, executable: str, timeout_s: float) -> None:
        self.executable = executable
        self.timeout_s = timeout_s
        self.thread_id: str | None = None

    async def ask(self, text: str) -> str:
        # Keep prompts out of argv and out of the user's active project.
        with tempfile.TemporaryDirectory(prefix="listener-codex-") as directory:
            answer = Path(directory) / "reply.txt"
            # Voice turns only need text. Skip integration startup on both new
            # and resumed turns without changing the user's CLI configuration.
            args = [
                self.executable, "-a", "never", "exec", "--ignore-user-config",
                "--sandbox", "read-only", "--disable", "shell_tool",
                "--disable", "apps", "--disable", "plugins",
                "--disable", "shell_snapshot", "--disable", "hooks",
                "-c", 'web_search="disabled"', "--skip-git-repo-check",
                "--json", "--output-last-message", str(answer),
            ]
            if self.thread_id:
                args.extend(["resume", self.thread_id])
            args.append("-")
            try:
                process = await asyncio.create_subprocess_exec(
                    *args, cwd=directory, start_new_session=os.name == "posix",
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
            except OSError as exc:
                raise CodexError("Unable to start Codex CLI") from exc

            try:
                async with asyncio.timeout(self.timeout_s):
                    stdout, _ = await process.communicate(text.encode("utf-8"))
            except TimeoutError as exc:
                await _terminate(process)
                raise CodexError("Codex reply timed out") from exc
            except asyncio.CancelledError:
                await _terminate(process)
                raise
            if process.returncode:
                raise CodexError(f"Codex CLI failed (exit {process.returncode})")

            thread_id = self.thread_id
            completed = False
            try:
                for line in stdout.splitlines():
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    if event["type"] == "thread.started":
                        current = str(uuid.UUID(event["thread_id"]))
                        if thread_id and current != thread_id:
                            raise CodexError("Codex returned an unexpected conversation")
                        thread_id = current
                    elif event["type"] == "turn.failed":
                        raise CodexError("Codex turn failed")
                    elif event["type"] == "turn.completed":
                        completed = True
                # JSONL also contains intermediate messages. Only speak the final file.
                reply = answer.read_text(encoding="utf-8").strip()
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                raise CodexError("Invalid response from Codex CLI") from exc
            if not thread_id or not completed or not reply:
                raise CodexError("Incomplete response from Codex CLI")
            self.thread_id = thread_id
            return reply
