"""selftest/records_checks.py: stage [4b/7], build records -- including
geo-build --pool's recipe checks -- runs green on the CPU (its fixtures are
seconds of k-means; the fitter stage before it supplies ctx.f1)."""
import os
import pathlib

from vqlab import selftest
from vqlab.selftest import fit_checks, records_checks, synthetic_model


def test_the_build_records_stage_passes(tmp_path, monkeypatch):
    # children inherit the CPU pin (tests/cpu_site) and a private fit store
    here = pathlib.Path(__file__).parent
    monkeypatch.setenv("PYTHONPATH",
                       os.pathsep.join([str(here / "cpu_site"), str(here.parent / "src")]))
    monkeypatch.setenv("VQLAB_FIT_STORE", str(tmp_path / "fitstore"))
    monkeypatch.setattr(selftest, "PASS", [])
    monkeypatch.setattr(selftest, "FAIL", [])
    ctx = selftest.Ctx(tmp=tmp_path, src=tmp_path / "src")
    synthetic_model.make_source(ctx.src)
    assert fit_checks.check_fitter(ctx) is not False
    records_checks.check_build_records(ctx)
    assert not selftest.FAIL, selftest.FAIL
    assert any("--pool-strict" in n for n in selftest.PASS)
