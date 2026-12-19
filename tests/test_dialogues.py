"""Contract checks for the local Codex transcript viewer."""

from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import uuid

import pytest

from utils import dialogues


def record(path, kind, message=None, *, phase=None, timestamp="2026-12-19T07:09:20Z"):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps({
            "type": "event_msg", "timestamp": timestamp,
            "payload": {"type": kind, "message": message, "phase": phase},
        }) + "\n")


def session(root, *, cwd="/tmp/listener-codex-r12as8ed", source="exec"):
    folder = root / "2026/12/19"
    folder.mkdir(exist_ok=True, parents=True)
    thread = str(uuid.uuid4())
    path = folder / f"rollout-2026-12-19T12-00-00-{thread}.jsonl"
    path.write_text(json.dumps({
        "type": "session_meta", "payload": {"source": source, "cwd": cwd, "id": thread}
    }) + "\n")
    return path


def test_only_listener_questions_and_final_answers_are_read(tmp_path):
    other = session(tmp_path, cwd="/tmp/other-listener-codex-example")
    ide = session(tmp_path, source="vscode")
    for path in (other, ide):
        record(path, "user_message", "secret")
    path = session(tmp_path)
    record(path, "user_message", "Проверка")
    record(path, "agent_message", "secret", phase="commentary")
    record(path, "token_count", "secret")
    record(path, "agent_message", "Ответ", phase="final_answer")
    record(path, "task_complete")
    _, payload = dialogues.History(tmp_path).snapshot()
    assert b"secret" not in payload
    item, = json.loads(payload)
    assert item["pending"] is None
    assert [(m["role"], m["text"]) for m in item["messages"]] == [
        ("user", "Проверка"), ("assistant", "Ответ")
    ]


def test_history_refresh_and_incomplete_writes(tmp_path):
    history = dialogues.History(tmp_path)
    empty, data = history.snapshot()
    assert json.loads(data) == []
    path = session(tmp_path)
    record(path, "task_started")
    assert history.snapshot(empty) == (empty, None)
    record(path, "user_message", "Как слышно?")
    tag, data = history.snapshot(empty)
    assert tag != empty and json.loads(data)[0]["pending"]
    record(path, "turn_aborted")
    tag, data = history.snapshot(tag)
    assert json.loads(data)[0]["pending"] is None
    with path.open("ab") as file:
        file.write(b'invalid\n{"type":"event_msg","payload":{"type":"user_message","message":"retry"}')
    assert history.snapshot(tag) == (tag, None)
    with path.open("ab") as file:
        file.write(b',"timestamp":"2026-12-19T07:10:00Z"}\n')
    updated, data = history.snapshot(tag)
    assert updated != tag and len(json.loads(data)[0]["messages"]) == 2
    new = session(tmp_path)
    record(new, "user_message", "Следующая", timestamp="2026-12-19T07:20:00Z")
    latest, data = history.snapshot(updated)
    assert json.loads(data)[0]["messages"][0]["text"] == "Следующая"
    path.unlink()
    new.unlink()
    assert json.loads(history.snapshot(latest)[1]) == []


def test_viewer_is_local_and_requires_key(tmp_path):
    record(session(tmp_path), "user_message", "test question")
    with dialogues.Viewer(dialogues.History(tmp_path)) as app:
        worker = threading.Thread(target=app.serve_forever, kwargs={"poll_interval": .025})
        worker.start()
        try:
            def get(path="/api/dialogues", **headers):
                client = HTTPConnection(*app.server_address, timeout=3)
                try:
                    client.request("GET", path, headers=headers)
                    response = client.getresponse()
                    return response.status, response.read(), response.headers
                finally:
                    client.close()

            assert app.server_address[0] == "127.0.0.1"
            auth = {"Authorization": f"Bearer {app.key}"}
            assert get()[0] == get(Authorization="Bearer invalid")[0] == 401
            assert get(Origin="https://example.com", **auth)[0] == 403
            assert get(Host="example.com", **auth)[0] == 403
            assert get("/config/config.json", **auth)[0] == 404
            for path in dialogues.ASSETS:
                status, body, headers = get(path)
                assert status == 200 and body
                assert b"test question" not in body and app.key.encode() not in body
                assert "frame-ancestors 'none'" in headers["Content-Security-Policy"]
            status, body, headers = get(**auth)
            assert status == 200 and b"test question" in body
            assert headers["Cache-Control"] == "no-store"
            assert get(**auth, **{"If-None-Match": headers["ETag"]})[:2] == (304, b"")
        finally:
            app.shutdown()
            worker.join(timeout=3)


def test_menu_install_does_not_replace_a_custom_shortcut(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = dialogues.install_shortcut()
    assert path == tmp_path / "applications/listener-dialogues.desktop"
    assert str(Path(dialogues.__file__).resolve()) in path.read_text()
    assert dialogues.install_shortcut() == path
    path.write_text("custom")
    with pytest.raises(SystemExit):
        dialogues.install_shortcut()
    assert path.read_text() == "custom"
