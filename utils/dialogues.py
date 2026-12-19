"""Read-only, on-demand browser for the Codex exec sessions created by Listener."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import time
import webbrowser

WEB = Path(__file__).resolve().parents[1] / "web" / "dialogues"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
    "/style.css": ("style.css", "text/css"),
}
ID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}")


def timestamp(value: str) -> float:
    return datetime.fromisoformat(value).timestamp()


def read_dialogue(path: Path) -> dict | None:
    """Only show Listener questions and final answers. Skip a line being written."""
    with path.open("rb") as stream:
        first = stream.readline(256 * 1024)
        if b"listener-codex-" not in first:
            return None
        meta = json.loads(first)
        info = meta["payload"]
        thread = info.get("id", "")
        if (meta["type"] != "session_meta" or info.get("source") != "exec"
                or not ID.fullmatch(thread) or not path.name.endswith(f"-{thread}.jsonl")
                or not re.fullmatch(r"listener-codex-[\w-]+", Path(info.get("cwd", "")).name)):
            return None

        messages = []
        pending = None
        for line in stream:
            if not line.endswith(b"\n") or b"event_msg" not in line:
                continue
            try:
                event = json.loads(line)
                if event["type"] != "event_msg":
                    continue
                payload = event["payload"]
                kind = payload["type"]
                when = timestamp(event["timestamp"])
                text = payload.get("message")
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            if kind in {"task_complete", "turn_aborted", "error"}:
                pending = None
            if not isinstance(text, str) or not text.strip():
                continue
            if kind == "user_message":
                role = "user"
                pending = when
            elif kind == "agent_message" and payload.get("phase") == "final_answer":
                role = "assistant"
                pending = None
            else:
                continue
            messages.append({"role": role, "time": when, "text": text})
    if not messages:
        return None
    return {"id": thread, "messages": messages, "pending": pending}


@dataclass
class Entry:
    stamp: tuple[int, int, int]
    dialogue: dict | None


class History:
    """Cache per file, including negative matches, for the life of this viewer."""

    def __init__(self, root: Path):
        self.root = root
        self.entries: dict[Path, Entry] = {}
        self.lock = threading.Lock()
        self.version = 0

    def snapshot(self, previous: str | None = None) -> tuple[str, bytes | None]:
        with self.lock:
            entries = {}
            changed = False
            for path in self.root.glob("????/??/??/rollout-*.jsonl"):
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    st = path.stat()
                    stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
                    old = self.entries.get(path)
                    if old and stamp == old.stamp:
                        entries[path] = old
                        continue
                    try:
                        dialogue = read_dialogue(path)
                    except (ValueError, KeyError, TypeError, AttributeError):
                        dialogue = None
                    entries[path] = Entry(stamp, dialogue)
                    if dialogue != (old.dialogue if old else None):
                        changed = True
                except OSError:
                    continue
            if changed or self.entries.keys() - entries.keys():
                self.version += 1
            self.entries = entries
            tag = f'"{self.version}"'
            if tag == previous:
                return tag, None
            data = [item.dialogue for item in entries.values() if item.dialogue]
            data.sort(key=lambda item: item["messages"][-1]["time"], reverse=True)
            return tag, json.dumps(data, ensure_ascii=False).encode("utf-8")


class Viewer(ThreadingHTTPServer):
    def __init__(self, history: History):
        super().__init__(("127.0.0.1", 0), Handler)
        self.history = history
        self.key = secrets.token_urlsafe(32)
        self.host = f"127.0.0.1:{self.server_port}"
        self.origin = f"http://{self.host}"
        self.last_seen = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    server: Viewer

    def log_message(self, *args):
        # Do not log request paths, authentication or conversation data.
        pass

    def reply(self, status: int, data: bytes = b"", kind: str = "text/plain", tag=None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
                         "object-src 'none'; form-action 'none'")
        if tag:
            self.send_header("ETag", tag)
        self.end_headers()
        if data:
            self.wfile.write(data)

    def do_GET(self) -> None:
        if (self.headers.get("Host") != self.server.host
                or self.headers.get("Origin", self.server.origin) != self.server.origin):
            return self.reply(403)
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self.reply(200, (WEB / name).read_bytes(), mime)
        if self.path != "/api/dialogues":
            return self.reply(404)
        key = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(key, f"Bearer {self.server.key}".encode()):
            return self.reply(401)
        self.server.last_seen = time.monotonic()
        tag, body = self.server.history.snapshot(self.headers.get("If-None-Match"))
        if body is None:
            return self.reply(304, tag=tag)
        self.reply(200, body, "application/json", tag)


def install_shortcut() -> Path:
    """Create a per-user menu entry. Do not start a service or replace other launchers."""
    data = Path(os.environ.get("XDG_DATA_HOME") or "~/.local/share").expanduser()
    target = data / "applications" / "listener-dialogues.desktop"
    target.parent.mkdir(parents=True, exist_ok=True)

    def argument(path: str) -> str:
        # Desktop files parse backslash escapes before Exec argument quoting.
        escaped = re.sub(r'([\\"$`])', r'\\\1', path)
        return '"' + escaped.replace("\\", "\\\\").replace("%", "%%") + '"'

    script = str(Path(__file__).resolve())
    if any(c in sys.executable + script for c in "\r\n"):
        raise ValueError("Invalid launcher path")
    text = (
        "[Desktop Entry]\nType=Application\nName=Диалоги Listener\n"
        "Name[en]=Listener Dialogues\nComment=Локальная история голосовых разговоров\n"
        f"Exec={argument(sys.executable)} {argument(script)}\n"
        f"Icon={WEB / 'mark.svg'}\n"
        "Terminal=false\nCategories=Utility;\nStartupNotify=false\n"
    )
    try:
        with target.open("x", encoding="utf-8") as file:
            file.write(text)
    except FileExistsError:
        if target.is_symlink() or target.read_text(encoding="utf-8") != text:
            raise SystemExit(f"Отличающийся ярлык сохранён без изменений: {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--no-browser", action="store_true", help="Print a private URL instead.")
    action.add_argument("--install", action="store_true", help="Install the Linux application shortcut.")
    args = parser.parse_args()
    if args.install:
        print(install_shortcut())
        return
    home = Path(os.environ.get("CODEX_HOME") or "~/.codex").expanduser()
    with Viewer(History(home / "sessions")) as server:
        # Fragments stay in the browser. The key is never part of an HTTP request URL.
        url = server.origin + "/#" + server.key
        server.timeout = 1
        if args.no_browser or not webbrowser.open(url):
            print(url, flush=True)
        try:
            while time.monotonic() - server.last_seen < 300:
                server.handle_request()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
