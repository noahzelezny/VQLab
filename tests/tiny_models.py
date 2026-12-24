"""Tiny random models of the streamed-scorer families, shared by the
scorer tests (test_stream_score, test_validate_scorer, test_layer_leverage,
test_pipeline_train): one home, so no test module imports another."""
import json

import mlx.core as mx
import pytest

# A tiny random qwen3_5 / qwen3_5_moe (the 397B's family): one linear-
# attention layer (GatedDeltaNet, recurrent state) and one full-attention
# layer, chunk 4, so rows longer than a chunk carry state across chunks.
TINY = {
    "hidden_size": 32, "num_hidden_layers": 2, "full_attention_interval": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 4,
    "intermediate_size": 24, "vocab_size": 96, "rms_norm_eps": 1e-6, "hidden_act": "silu",
    "max_position_embeddings": 4096, "attn_output_gate": True,
    "rope_parameters": {"rope_type": "default", "rope_theta": 10000000,
                        "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1],
                        "mrope_interleaved": True},
}
MOE = {"model_type": "qwen3_5_moe_text", "num_experts": 6, "num_experts_per_tok": 2,
       "moe_intermediate_size": 12, "shared_expert_intermediate_size": 10,
       "tie_word_embeddings": False}
DENSE = {"model_type": "qwen3_5_text", "tie_word_embeddings": True}


def tiny_factory(moe: bool):
    """(config, a builder of fresh copies of ONE random model): a streamed
    pass drops every layer it walks, so each pass gets its own copy."""
    import importlib

    import mlx.utils
    mod = importlib.import_module("mlx_lm.models.qwen3_5_moe" if moe else "mlx_lm.models.qwen3_5")
    cfg = {"model_type": "qwen3_5_moe" if moe else "qwen3_5",
           "text_config": {**TINY, **(MOE if moe else DENSE)}}
    mx.random.seed(1234)
    first = mod.Model(mod.ModelArgs.from_dict(cfg))
    weights = mlx.utils.tree_flatten(first.parameters())
    mx.eval([w for _, w in weights])

    def build():
        m = mod.Model(mod.ModelArgs.from_dict(cfg))
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


class Tok:
    """A toy chat template over the tiny vocabulary (one template for
    teacher and student: the teacher dir is its own student template)."""
    eos_token_id = 0

    def get_vocab(self):
        return {f"t{i}": i for i in range(96)}

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        ids = [1, 2] + [5 + len(m["content"]) for m in messages]
        return ids + ([3, 4] if add_generation_prompt else [])


def tiny_artifact(d, cfg, weights):
    """The tiny model as a dir memory_need prices from (config + weights)."""
    d.mkdir()
    (d / "config.json").write_text(json.dumps(cfg))
    mx.save_safetensors(str(d / "model.safetensors"), dict(weights))
    return d


# A tiny random qwen4_exp (Qwen3.8-Flash-Next's family): two gated-delta
# layers that are also PLE layers (n-gram lookup, the PLE conv window) and
# two QSA attention layers whose indexer budget (4) is below the row
# lengths, hyper-connections tiled x2, chunk 4.
QWEN4 = {
    "hidden_size": 32, "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "full_attention"] * 2,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 96,
    "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 12,
    "shared_expert_intermediate_size": 10,
    "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 8, "linear_value_head_dim": 8,
    "hc_count": 2, "hc_lowrank": 8,
    "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
    "indexer_budget": 4, "indexer_compress_ratio": 2,
    "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 500,
    "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 2,
    "ple_embed_dim": 16, "ple_layer_ids": [1, 3], "eos_token_id": 0,
    "rope_parameters": {"rope_theta": 10000, "partial_rotary_factor": 0.5,
                        "mrope_section": [2, 1, 1]},
}


def tiny_qwen4_factory():
    """tiny_factory for qwen4_exp, through the vendored architecture
    (the one stream-score loads it with)."""
    import mlx.utils

    from vqlab.family import model_loader
    if not model_loader.install_vendored_arch():
        pytest.skip("knurlogic (the qwen4_exp architecture) is not installed")
    from mlx_lm.models import qwen4_exp
    cfg = {"model_type": "qwen4_exp", "text_config": QWEN4}
    mx.random.seed(1234)
    first = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(cfg))
    weights = mlx.utils.tree_flatten(first.parameters())
    mx.eval([w for _, w in weights])

    def build():
        m = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict(cfg))
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


# A tiny random glm5_next: two KDA layers (conv window, recurrent state) and
# two DSA layers whose indexer budget (8) is below the longest row, so it
# selects pooled keys from its own cache; hc 4.
GLM5 = {
    "vocab_size": 96, "hidden_size": 32, "intermediate_size": 16, "moe_intermediate_size": 8,
    "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 2,
    "n_shared_experts": 1, "n_routed_experts": 8, "routed_scaling_factor": 2.5,
    "kv_lora_rank": 8, "q_lora_rank": 16, "qk_rope_head_dim": 0, "v_head_dim": 8,
    "qk_nope_head_dim": 8, "qk_head_dim": 8, "num_experts_per_tok": 2,
    "first_k_dense_replace": 1, "max_position_embeddings": 4096, "rms_norm_eps": 1e-5,
    "index_topk": 8, "index_head_dim": 8, "index_n_heads": 4, "index_kpool": 4,
    "layer_types": ["linear_attention", "deepseek_sparse_attention"] * 2,
    "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"], "indexer_types": ["full"] * 4,
    "linear_attn_config": {"num_heads": 2, "head_dim": 8, "short_conv_kernel_size": 4,
                           "gate_lower_bound": -5.0},
    "hc_mult": 4,
}
# A tiny random deepseek_v4: layer 0 hash-routed (its tid2eid drawn at
# random, so each row's ids pick its experts), layers 1-2 score-routed with
# compressor and indexer attention past a sliding window of 4; hc 2.
DS4 = {
    "vocab_size": 96, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2,
    "q_lora_rank": 16, "o_lora_rank": 16, "o_groups": 2, "head_dim": 16,
    "qk_rope_head_dim": 8, "sliding_window": 4, "compress_ratios": [0, 4, 4],
    "index_n_heads": 2, "index_head_dim": 8, "index_topk": 2, "moe_intermediate_size": 32,
    "n_routed_experts": 8, "num_experts_per_tok": 2, "num_hash_layers": 1, "hc_mult": 2,
    "max_position_embeddings": 4096,
}


# A tiny random mistral5: linear and sparse attention, dense and MoE blocks
# and one block with no FFN, the sparse attention's budget (3) below the
# row lengths; wide residual of 3. As its own config.json spells it.
MISTRAL5 = {
    "hidden_size": 64, "intermediate_size": 128, "vocab_size": 96, "num_attention_heads": 2,
    "head_dim": 32, "hybrid_layer_pattern": "M-MM*EME", "num_residuals": 3, "max_forget": 0.1,
    "num_hidden_layers": 5, "layer_types": ["linear_attention"] * 3 + [
        "full_attention", "linear_attention"], "num_key_value_heads": 1,
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 16,
            "conv_kernel_size": 4, "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": -20.0}},
    "dsa": {"topk": 3, "n_heads": 2, "head_dim": 32, "norm_eps": 1e-6},
    "moe": {"num_experts": 4, "num_experts_per_tok": 2, "expert_latent_dim": 64,
            "expert_hidden_dim": 128, "routed_scale": 3.16, "router_bias_space": "score"},
}


def tiny_vendored_factory(model_type: str):
    """tiny_factory for a family whose architecture is knurlogic's (the
    copy stream-score loads): glm5_next's text model, deepseek_v4 or mistral5."""
    import importlib

    import mlx.utils

    from vqlab.family import model_loader
    if not model_loader.install_vendored_arch():
        pytest.skip(f"knurlogic (the {model_type} architecture) is not installed")
    if model_type == "glm5_next":
        lang = importlib.import_module("mlx_lm.models.glm5_next.language")
        args = lang.TextConfig.from_dict({"model_type": "glm5_next_text", **GLM5})
        cls, cfg = lang.LanguageModel, {"model_type": "glm5_next", "text_config": GLM5}
    elif model_type == "mistral5":
        mod = pytest.importorskip("mlx_lm.models.mistral5",
                                  reason="this knurlogic has no mistral5 architecture")
        cfg = {"model_type": "mistral5", "text_config": MISTRAL5}
        cls, args = mod.Model, mod.ModelArgs.from_dict(cfg)
    else:
        mod = importlib.import_module("mlx_lm.models.deepseek_v4")
        args = mod.ModelArgs.from_dict(DS4)
        cls, cfg = mod.Model, {"model_type": "deepseek_v4", **DS4}
    mx.random.seed(1234)
    weights = mlx.utils.tree_flatten(cls(args).parameters())
    weights = [(k, mx.random.randint(0, 8, w.shape).astype(w.dtype) if k.endswith("tid2eid")
                else w) for k, w in weights]
    mx.eval([w for _, w in weights])

    def build():
        m = cls(args)
        m.load_weights(weights)
        m.eval()
        return m
    return cfg, build, weights


def tiny_build(mt: str):
    """A builder of fresh copies of one tiny random model of family `mt`."""
    if mt in ("qwen3_5_moe", "qwen3_5"):
        return tiny_factory(moe=mt == "qwen3_5_moe")[1]
    if mt == "qwen4_exp":
        return tiny_qwen4_factory()[1]
    return tiny_vendored_factory(mt)[1]
