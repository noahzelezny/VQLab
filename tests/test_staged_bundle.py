"""core/artifacts/staged_bundle.py: the one composition of a staged model.py."""
import pytest

from vqlab.core.artifacts import staged_bundle as SB

BUNDLE = ("_cfg = {}\nclass VQSwitchLinear: pass\ndef _reach_vq(r, p): pass\n"
          "def _attach_vq(o, l, m): pass\nclass Model: pass\n")
STAGED = {"vq_stages": {"modules": {}}}


def test_unstaged_config_leaves_the_bundle_alone():
    assert SB.compose(BUNDLE, {}) is BUNDLE


def test_compose_appends_the_current_stage_text_and_split_inverts_it():
    text = SB.compose(BUNDLE, STAGED)
    assert text.endswith(SB.stage_suffix())
    assert SB.split(text) == (BUNDLE, True)
    assert SB.split(BUNDLE) == (BUNDLE, False)
    assert SB.split(text.replace("acc = acc + ", "acc = acc - "))[1] is False


def test_refuses_a_non_bundle_and_a_staged_one():
    with pytest.raises(SB.StagedBundleError, match="not a VQ MoE bundle"):
        SB.compose("x = 1\n", STAGED)
    with pytest.raises(SB.StagedBundleError, match="already"):
        SB.compose(SB.compose(BUNDLE, STAGED), STAGED)


def test_tools_reading_plain_switch_stacks_refuse_a_staged_model(staged_artifact):
    from vqlab.selftest import synthetic_model as sm
    with pytest.raises(SystemExit, match="refinement stages"):
        SB.refuse_staged(sm.load_bundled(staged_artifact), "kernel-truth")
    SB.refuse_staged(sm.load_bundled(staged_artifact.parent / "base"), "x")
