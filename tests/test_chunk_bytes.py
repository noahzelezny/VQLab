"""selftest/chunk_bytes.py: the measurement behind mem_estimate's saved-copy
coefficients, on the tiny shape (CPU, seconds)."""
import pytest

from vqlab.selftest import chunk_bytes

pytestmark = pytest.mark.usefixtures("cpu")


def test_the_chunk_flags_save_bytes_per_token_on_the_tiny_layer():
    shape = {**chunk_bytes.SHAPE_TINY, "hidden_size": 64, "moe_intermediate_size": 64,
             "num_experts_per_tok": 4}
    got = {s.piece: s for s in chunk_bytes.measure(shape, tokens=(256, 512), chunk=32)}
    assert set(got) == {"linear-attn", "moe", "full-attn"}
    assert got["linear-attn"].saved > 0 and got["full-attn"].saved > 0
    # the chunked MoE's partial gradient sums are cut each chunk: none
    # stays as the next one's input, so its bytes do not grow with them
    assert got["moe"].chunked < got["moe"].whole / 4
    assert all(s.whole > 0 for s in got.values())
