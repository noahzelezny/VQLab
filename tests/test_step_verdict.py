"""records/step_verdict.py: exit 75 is a memory pause, not a failure."""
import os

from vqlab.records.step_verdict import step_verdict


def test_tempfail_is_paused(tmp_path):
    (tmp_path / "err").write_text("PAUSED-MEMORY: x\n")
    v = step_verdict(os.EX_TEMPFAIL, None, tmp_path / "err")
    assert v["verdict"] == "paused" and not v["ok"] and "PAUSED-MEMORY: x" in v["stderr_tail"]
    assert step_verdict(1)["verdict"] == "fail"
