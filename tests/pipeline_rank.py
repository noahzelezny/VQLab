"""One rank of test_distill.py's pipelined `fit distill train`, started under
mlx.launch: the CLI as is, its loader replaced by the tiny llama's weights
(the test artifact carries no tokenizer), as the in-process CLI tests
replace it with monkeypatch."""
import sys
from pathlib import Path

from vqlab.family import model_loader
from vqlab.fit import distill
from vqlab.selftest import synthetic_model as sm


def load(path, lazy=False):
    """The tiny llama with the artifact's weights, without a tokenizer."""
    del lazy
    m = sm.tiny_lm()
    m.load_weights(str(Path(path) / "model.safetensors"))
    return m, None


if __name__ == "__main__":
    model_loader.load_artifact = load
    sys.exit(distill.main(sys.argv[1:]))
