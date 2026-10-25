"""active-bytes reads the routed-expert count under every family's spelling."""

from vqlab.bench.active_bytes import _component
from vqlab.core.artifacts.artifact import routed_experts


def test_glm_n_routed_experts():
    assert routed_experts({"n_routed_experts": 288, "num_experts_per_tok": 8}) == (288, 8)


def test_glm_nested_text_config():
    cfg = {"text_config": {"n_routed_experts": 288, "num_experts_per_tok": 8}}
    assert routed_experts(cfg) == (288, 8)


def test_qwen_and_mixtral_spellings():
    assert routed_experts({"num_experts": 512, "num_experts_per_tok": 10}) == (512, 10)
    assert routed_experts({"num_local_experts": 8, "num_experts_per_tok": 2}) == (8, 2)


def test_dense_config_has_norouted_experts():
    assert routed_experts({"hidden_size": 4096}) == (None, None)


def test_glm_shared_experts_billed_dense():
    assert _component("model.layers.3.mlp.shared_experts.up_proj.weight")[1] == "dense"
    assert _component("model.layers.3.mlp.switch_mlp.up_proj.weight")[1] == "routed"


def test_moe_layout_reads_every_familys_expert_spelling():
    import pytest

    from vqlab.core.artifacts.artifact import MoeLayout, moe_layout
    qwen = {"num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512}
    assert moe_layout({"text_config": qwen}) == MoeLayout(256, 8, 512, 512)
    glm = {"n_routed_experts": 160, "num_experts_per_tok": 8, "moe_intermediate_size": 1536,
           "n_shared_experts": 1}
    assert moe_layout(glm) == MoeLayout(160, 8, 1536, 1536)
    mixtral = {"num_local_experts": 8, "num_experts_per_tok": 2, "intermediate_size": 14336}
    assert moe_layout(mixtral) == MoeLayout(8, 2, 14336, 0)
    assert moe_layout({"hidden_size": 64, "intermediate_size": 128}) is None
    with pytest.raises(ValueError, match="unknown MoE layout"):
        moe_layout({"num_experts": 8, "num_experts_per_tok": 2})
