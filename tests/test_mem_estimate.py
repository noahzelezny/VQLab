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
