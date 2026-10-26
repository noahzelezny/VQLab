"""core/source/mem_estimate.py: the shared memory pricing primitives."""
from vqlab.core.source import mem_estimate


def test_topk_forward_is_weights_plus_one_batchs_logits():
    assert mem_estimate.topk_forward_bytes(100, 1, 1024, 10) == \
        100 + 1024 * 10 * 2 + 512 * 10 * 4 * 2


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
