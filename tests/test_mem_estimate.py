"""core/source/mem_estimate.py: the shared memory pricing primitives."""
from vqlab.core.source import mem_estimate

GIB = 2**30
# the 27B dense teacher's text config (Qwen3.8-27B: the shapes the pricing reads)
DENSE_27B = {"hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320}


def test_topk_forward_is_weights_logits_mlp_activations_and_slices():
    cfg = {"hidden_size": 8, "intermediate_size": 16}
    assert mem_estimate.mlp_width(cfg) == 8 + 3 * 16
    assert mem_estimate.topk_forward_bytes(100, 1, 1024, 10, cfg) == \
        100 + 1024 * 10 * 2 + 1024 * 56 * 2 + 512 * 10 * 4 * 4


def test_the_27b_targets_pass_at_32768_prices_at_or_over_its_measured_peak():
    """The 27B teacher's targets pass at 32768 tokens x 1 row was priced
    67.9 GiB without the MLP activations and with two slice copies, and
    measured 71.6 (2026-10-24): the corrected terms price it at or above."""
    vocab, tokens = DENSE_27B["vocab_size"], 32768
    old_terms = (mem_estimate.logits_bytes(tokens, vocab, mem_estimate.BF16_BYTES)
                 + mem_estimate.logits_bytes(512, vocab, copies=2))
    weights = int(67.9 * GIB) - old_terms
    got = mem_estimate.topk_forward_bytes(weights, 1, tokens, vocab, DENSE_27B)
    assert got - int(67.9 * GIB) == (tokens * (5120 + 3 * 17408) * 2
                                     + mem_estimate.logits_bytes(512, vocab, copies=2))
    assert got >= 71.6 * GIB


def test_row_ids_are_priced_only_for_a_ple_family():
    """qwen4_exp's PLE layers read a row's ids and n-gram history all walk
    long; a family without PLE layers holds none."""
    ple = {"model_type": "qwen4_exp", "text_config": {"hidden_size": 8, "ple_layer_ids": [1]}}
    assert mem_estimate.row_ids_bytes_per_token(ple) == 2 * 4
    assert mem_estimate.row_ids_bytes_per_token({"hidden_size": 8}) == 0
    assert mem_estimate.row_ids_bytes_per_token({"hidden_size": 8, "ple_layer_ids": []}) == 0


def test_logits_bytes_counts_copies_of_the_vocabulary():
    assert mem_estimate.logits_bytes(6, 10) == 240
    assert mem_estimate.logits_bytes(6, 10, mem_estimate.BF16_BYTES, copies=3) == 360


def test_cache_bytes_is_kv_over_the_tokens_plus_recurrent_state():
    cfg = {"text_config": {"num_hidden_layers": 2, "num_attention_heads": 4,
                           "num_key_value_heads": 2, "hidden_size": 32}}
    per = mem_estimate.kv_bytes_per_token(cfg)
    assert per == 2 * 2 * 2 * 8 * 2
    assert mem_estimate.cache_bytes(cfg, 3, 5) == 3 * 5 * per


def test_kv_step_is_mlx_lms_batch_cache_step():
    from mlx_lm.models.cache import BatchKVCache
    assert BatchKVCache.step == mem_estimate.KV_STEP


def test_a_batch_cache_pads_every_row_to_the_longest_in_kv_steps():
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 32}
    per = mem_estimate.kv_bytes_per_token(cfg)
    # three rows, the longest 300 tokens: each held at 512 (two 256-token steps)
    assert mem_estimate.batch_cache_bytes(cfg, [10, 300, 40]) == 3 * 512 * per
    assert mem_estimate.batch_cache_bytes(cfg, [256]) == 256 * per
    assert mem_estimate.batch_cache_bytes(cfg, []) == 0


def test_held_caches_are_each_their_own_row_unpadded_by_the_others():
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 32}
    per = mem_estimate.kv_bytes_per_token(cfg)
    assert mem_estimate.held_cache_bytes(cfg, [10, 300]) == (256 + 512) * per
    assert mem_estimate.held_cache_bytes(cfg, []) == 0


def test_adam_param_bytes_count_master_moments_update_gradient_and_copy():
    # fp32 master, m, v, adam_step's fp32 output; a bf16 gradient
    assert mem_estimate.adam_param_bytes(10, 2, in_weights=True) == 10 * (16 + 2)
    # a new fp32 adapter also holds itself
    assert mem_estimate.adam_param_bytes(10, 4, in_weights=False) == 10 * (16 + 4 + 4)


def test_attention_scores_bytes_is_quadratic_in_the_row():
    cfg = {"hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 2}
    assert mem_estimate.attention_scores_bytes(cfg, 1, 10) == 3 * 2 * 100 * 4
    assert mem_estimate.attention_scores_bytes(cfg, 2, 20, layers_live=3) == 3 * 3 * 2 * 2 * 400 * 4


# the 27B teacher's hybrid layout (Qwen3.8-27B's text config: every 4th layer full)
HYBRID_27B = {**DENSE_27B, "num_hidden_layers": 64, "num_attention_heads": 24,
              "num_key_value_heads": 4, "head_dim": 256, "full_attention_interval": 4,
              "linear_num_key_heads": 16, "linear_num_value_heads": 48,
              "linear_key_head_dim": 128, "linear_value_head_dim": 128}


def test_a_chunked_targets_pass_is_one_chunks_forward_beside_the_rows_cache():
    cfg = {"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
           "num_attention_heads": 2}
    cache = mem_estimate.batch_cache_bytes(cfg, [1024, 1024])
    assert mem_estimate.topk_forward_bytes(100, 2, 1024, 10, cfg, chunk=256) == \
        100 + cache + 512 * 10 * 2 + 512 * 56 * 2 + 512 * 10 * 4 * 4
    # a chunk at or past the row is one pass plus the cache
    assert mem_estimate.topk_forward_bytes(100, 1, 64, 10, cfg, chunk=4096) == \
        mem_estimate.topk_forward_bytes(100, 1, 64, 10, cfg) \
        + mem_estimate.batch_cache_bytes(cfg, [64])


def test_a_27b_row_of_32768_fits_a_96_gib_box_only_when_chunked():
    weights, vocab = int(51.7 * GIB), DENSE_27B["vocab_size"]
    whole = mem_estimate.topk_forward_bytes(weights, 1, 32768, vocab, HYBRID_27B)
    chunked = mem_estimate.topk_forward_bytes(weights, 1, 32768, vocab, HYBRID_27B, 2048)
    assert whole > 72 * GIB and chunked < 58 * GIB


def test_mistral5_prices_its_streams_indexer_and_state():
    from tiny_models import MISTRAL5
    cfg = {"text_config": MISTRAL5}
    assert mem_estimate.hidden_bytes_per_token(cfg) == 64 * 3 * 2
    assert mem_estimate.kv_bytes_per_token(cfg) == (32 + 32 + 32) * 2      # K, V, index key
    # 4 linear blocks: 3 cached positions of q (2x32), k (3x2x32), v (3x2x16)
    # in bf16, and the fp32 [2, 16, 32] state
    conv, state = 3 * (64 + 192 + 96) * 2, 2 * 16 * 32 * 4
    assert mem_estimate.recurrent_bytes_per_sequence(cfg) == 4 * (conv + state)
