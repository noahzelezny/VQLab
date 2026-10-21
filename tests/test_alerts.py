"""core/box/alerts.py: the [alerts] command gets the step and a report."""
import sys

from vqlab.core.box import alerts


def test_alert_runs_the_configured_command(tmp_path, monkeypatch):
    out = tmp_path / "got"
    script = tmp_path / "bell.py"
    script.write_text(f"import sys; open({str(out)!r}, 'w').write('|'.join(sys.argv[1:]))")
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'[alerts]\ncommand = "{sys.executable} {script}"\n')
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    monkeypatch.setattr(alerts.memory, "top_holders", lambda n=5: [])
    assert alerts.alert("night-fit", "paused for memory")
    assert out.read_text() == "night-fit|paused for memory"


def test_no_command_no_alert(tmp_path, monkeypatch):
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "none.toml"))
    assert alerts.alert("s", "failed") is False
