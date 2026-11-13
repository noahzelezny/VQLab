"""family/registry.dense_fitter_names: the dense fitter's spelling of a
runtime module, per family."""
from vqlab.family.registry import dense_fitter_names

QWEN = "language_model.model.layers.3.mlp.gate_proj"


def test_a_moe_family_has_no_dense_spelling():
    assert dense_fitter_names(QWEN, "qwen4_exp") == []


def test_gemma_spells_a_module_as_itself():
    assert dense_fitter_names(QWEN, "gemma4_e4b") == [QWEN]


def test_qwen_dense_remaps_to_the_source_spelling():
    assert dense_fitter_names(QWEN, "qwen3_8_dense") == [
        "model.language_model.layers.3.mlp.gate_proj"]


def test_no_family_means_every_dense_family():
    assert dense_fitter_names(QWEN, None) == sorted(
        {QWEN, "model.language_model.layers.3.mlp.gate_proj"})


def test_a_name_no_template_matches_has_no_spelling():
    assert dense_fitter_names("model.norm", "qwen3_8_dense") == []


def test_a_dense_data_entry_has_its_spelling(tmp_path):
    """A dense family dropped in as data registers only with the dense fitter
    (never FAMILY); it still answers for its own name and for None, which is
    what vq_train.teacher_key asks. Data entries load at import, so a child."""
    import json
    import os
    import subprocess
    import sys
    d = tmp_path / "toy_dense"
    d.mkdir()
    (d / "entry.json").write_text(json.dumps({
        "kind": "dense", "src_key": "backbone.blocks.{li}.ffn.{key}.weight", "layers": "0-1",
        "remap": ["backbone.blocks.{li}.ffn.{key}", "model.layers.{li}.mlp.{key}"]}))
    code = ("from vqlab.family.registry import dense_families, dense_fitter_names as f\n"
            "m = 'model.layers.1.mlp.up_proj'\n"
            "print('toy_dense' in dense_families(), f(m, 'toy_dense'), f(m, None))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False,
                       env={**os.environ, "VQLAB_FAMILIES_DIR": str(tmp_path)})
    want = "backbone.blocks.1.ffn.up_proj"
    assert p.stdout.split()[0] == "True", p.stderr
    assert p.stdout.count(want) == 2, p.stdout
