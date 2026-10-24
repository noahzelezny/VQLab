"""core/box/device.py: MLX's default device set for a block, then restored."""
import mlx.core as mx
import pytest

from vqlab.core.box.device import default_device


def test_the_previous_device_comes_back_even_when_the_block_raises():
    before = mx.default_device()
    with default_device("cpu"):
        assert mx.default_device() == mx.cpu
    assert mx.default_device() == before
    with pytest.raises(RuntimeError), default_device("cpu"):
        raise RuntimeError
    assert mx.default_device() == before
    with default_device("gpu"):
        assert mx.default_device() == before
    with pytest.raises(ValueError, match="unknown MLX device"), default_device("tpu"):
        pass
