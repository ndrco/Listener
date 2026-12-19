from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from utils.install_user_service import build_unit_text  # noqa: E402


def test_build_unit_text_rewrites_template_project_root(tmp_path):
    project_root = tmp_path / "My Listener"
    unit_text = build_unit_text(project_root)

    assert "@PROJECT_ROOT@" not in unit_text
    assert f"WorkingDirectory={project_root.resolve()}" in unit_text
    assert f'ExecStart="{project_root}/.venv/bin/python" "{project_root}/main.py"' in unit_text
    assert f'ExecStop=-"{project_root}/.venv/bin/python"' in unit_text
    assert "speech_gate_reset --reason systemd-reload" in unit_text
    assert "Environment=PATH=%h/.local/bin:" in unit_text
    assert "After=default.target" not in unit_text
    assert "WantedBy=default.target" in unit_text


def test_unit_escapes_systemd_specifiers(tmp_path):
    text = build_unit_text(tmp_path / "100% Listener")
    assert "100%% Listener" in text
    assert "PATH=%h/" in text
