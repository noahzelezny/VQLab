"""bench/speed_pair_knurlogic: the command line."""
import pytest

from vqlab.bench import speed_pair_knurlogic as spk


class _Reached(Exception):
    pass


def test_runs_on_the_installed_knurlogic_without_a_source_tree(monkeypatch):
    # 2026-10-19: the F208 speed preflight died at argparse for want of
    # --knurlogic-src, though knurlogic is a dependency and importable
    monkeypatch.delenv("KNURLOGIC_SRC", raising=False)
    monkeypatch.setattr(spk, "KSRC", "")
    seen = []

    def fake_mcp(src=""):
        seen.append(src)
        raise _Reached

    monkeypatch.setattr(spk, "_mcp", fake_mcp)
    with pytest.raises(_Reached):
        spk.main(["arm-a", "arm-b"])
    assert seen == [""]
