"""config.hub_repo: an artifact directory's Hub repo id."""
import pytest

from vqlab import config as C


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.delenv("VQLAB_HUB_OWNER", raising=False)
    path = tmp_path / "c.toml"
    path.write_text("")
    monkeypatch.setenv("VQLAB_CONFIG", str(path))
    C._file_table.cache_clear()
    yield path
    C._file_table.cache_clear()


def test_hub_repo_prefix_then_owner_then_config_then_refuses(cfg, monkeypatch):
    assert C.hub_repo("someone--Model-VQ-3bpw") == "someone/Model-VQ-3bpw"
    assert C.hub_repo("someone--Model-VQ-3bpw", owner="bob") == "bob/Model-VQ-3bpw"
    with pytest.raises(C.RepoIdError, match=r"\[hub\] owner"):
        C.hub_repo("Model-VQ-3bpw")
    cfg.write_text('[hub]\nowner = "alice"\n')
    C._file_table.cache_clear()
    assert C.hub_owner() == "alice"
    assert C.hub_repo("Model-VQ-3bpw") == "alice/Model-VQ-3bpw"
    monkeypatch.setenv("VQLAB_HUB_OWNER", "bob")
    assert C.hub_repo("Model-VQ-3bpw") == "bob/Model-VQ-3bpw"


@pytest.mark.parametrize("name", ["--x", "x--"])
def test_hub_repo_refuses_an_empty_side(cfg, name):
    with pytest.raises(C.RepoIdError, match="one side is empty"):
        C.hub_repo(name)


@pytest.mark.parametrize("name,owner", [("a/b--c", None), ("M", "a/b"), ("M", "a b"),
                                         ("x y--M", None)])
def test_hub_repo_refuses_an_invalid_repo_id(cfg, name, owner):
    with pytest.raises(C.RepoIdError, match="not a Hub repo id"):
        C.hub_repo(name, owner=owner)


def test_check_repo():
    assert C.check_repo("alice/M-VQ") == "alice/M-VQ"
    for bad in ("alice", "/M", "alice/", "a/b/c", "a/b--c", "a /b"):
        with pytest.raises(C.RepoIdError):
            C.check_repo(bad)
