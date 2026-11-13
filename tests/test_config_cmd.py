"""vqlab config init writes a config that the resolver reads back, refuses to
overwrite, and creates the storage directories."""
import pytest

from vqlab import config as C
from vqlab.agents import config_cmd


def test_init_roundtrip(tmp_path, monkeypatch):
    for v in C._ENV.values():
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "c.toml"))
    C._file_paths.cache_clear()
    config_cmd.main(["init", "--root", str(tmp_path / "lab")])
    C._file_paths.cache_clear()
    assert C.scratch() == tmp_path / "lab" / "scratch" and C.scratch().is_dir()
    assert C.fit_store() == [tmp_path / "lab" / "fits"]
    with pytest.raises(SystemExit):
        config_cmd.main(["init", "--root", str(tmp_path / "other")])
    C._file_paths.cache_clear()


def test_show_reports_the_hub_owner(tmp_path, monkeypatch, capsys):
    for v in C._ENV.values():
        monkeypatch.delenv(v, raising=False)
    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[paths]\nlab = "{tmp_path}/lab"\n')
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    C._file_paths.cache_clear()
    C._file_table.cache_clear()
    config_cmd.show()
    assert "no [hub] owner" in capsys.readouterr().out
    cfg.write_text(f'[paths]\nlab = "{tmp_path}/lab"\n[hub]\nowner = "alice"\n')
    C._file_paths.cache_clear()
    C._file_table.cache_clear()
    config_cmd.show()
    assert "hub       owner='alice'" in capsys.readouterr().out
    C._file_paths.cache_clear()
    C._file_table.cache_clear()
