"""Making a loaded VQ model trainable: which parameters train, and the
differentiable forward they train through.

The ONLY place that knows how to train VQ modules. runtime/** is spliced
verbatim into every bundle, so no training code may live there; this module
swaps the runtime classes' __call__ for a graph-only decode while a
`train_graph` block is open and restores it on exit.

THE TRAINING GRAPH. A VQ weight is `codebook[codes] * scales` (the
runtime's own `vq_dense._decode`, pure mx ops), so it is differentiable in
the codebook (a scatter-add over code indices) and the scales; codes are
frozen. Dense VQLinear decodes its whole weight, exactly the runtime's
large-N decode-then-GEMM arm. VQSwitchLinear decodes only the experts the
batch routes to and multiplies with `gather_mm`: an unrouted expert is
absent from the graph, so its scales get exactly zero gradient, while the
codebook (shared by every expert of a tensor) learns from every routed
token. The fused Metal kernels are never differentiable and never run in
train mode: every fused entry point of the runtime module raises while the
block is open (`FusedKernelCalled`).
The model is also put in training mode for the span: mlx-lm's own switch
from kernels with no vjp to plain mx ops (linear attention's gated delta,
`use_kernel=not self.training`).

TRAINABLE GROUPS (`--train`, Group):
  codebooks  VQ codebooks [K, d] (VQLinear, VQSwitchLinear)
  scales     VQ per-group scales (vq_scales)
  affine     scales/biases of affine-quantized NON-expert linears
             (attention, linear-attention projections, a quantized shared
             expert): what mlx-lm's DWQ tunes. Expert stacks
             (QuantizedSwitchLinear) and embeddings stay frozen.
  norms      RMSNorm/LayerNorm weights
VQEmbedding, codes, routers and bf16 weights are always frozen.
"""
from __future__ import annotations

import contextlib
import enum
from collections.abc import Iterator

import mlx.core as mx
import numpy as np
from mlx import nn

from vqlab.runtime.vq_dense import _decode, _unpack_rows


class Group(enum.Enum):
    """A set of parameters `--train` can select."""
    CODEBOOKS = "codebooks"
    SCALES = "scales"
    AFFINE = "affine"
    NORMS = "norms"


DEFAULT_GROUPS = frozenset({Group.CODEBOOKS, Group.SCALES})

# the runtime entry points that dispatch a Metal kernel; any of them running
# inside a train step means the graph is not the one being differentiated
FUSED_ENTRIES = ("_fused", "_prefill", "_dense_fused", "_resolve_kernel", "wdec_decode",
                 "_expand_weights", "_decode_chunk", "_gemmseg_prefill")


class FusedKernelCalled(RuntimeError):
    """A fused (non-differentiable) runtime kernel was reached in train mode."""


def parse_groups(spec: str) -> frozenset[Group]:
    """`--train` -> groups. Plain names give the set exactly
    ("codebooks"); `+name` adds to the default codebooks+scales ("+affine",
    "+affine,+norms"); both together add to the named set
    ("codebooks,+norms")."""
    plain, plus = set(), set()
    for tok in (t.strip() for t in spec.split(",") if t.strip()):
        try:
            (plus if tok.startswith("+") else plain).add(Group(tok.lstrip("+")))
        except ValueError:
            raise ValueError(f"unknown trainable group {tok!r}; choose from "
                             f"{', '.join(g.value for g in Group)}") from None
    groups = frozenset((plain or DEFAULT_GROUPS) | plus)
    if not groups:
        raise ValueError("no trainable group selected")
    return groups


def module_keys(module: nn.Module, groups: frozenset[Group]) -> list[str]:
    """The parameter names of `module` (its own, not its children's) that
    `groups` make trainable."""
    cls = type(module).__name__
    keys = []
    if cls in ("VQLinear", "VQSwitchLinear"):
        if Group.CODEBOOKS in groups:
            keys.append("codebook")
        if Group.SCALES in groups:
            keys.append("vq_scales")
    elif cls == "QuantizedLinear" and Group.AFFINE in groups and "biases" in module:
        keys += ["scales", "biases"]
    elif cls.endswith("Norm") and Group.NORMS in groups and "weight" in module:
        keys.append("weight")
    return keys


def unfreeze(model: nn.Module, groups: frozenset[Group]) -> list[str]:
    """Freeze `model`, then unfreeze exactly the selected groups. Returns the
    trainable parameter paths (sorted)."""
    model.freeze()
    paths = []
    for name, m in model.named_modules():
        keys = module_keys(m, groups)
        if keys:
            m.unfreeze(keys=keys, recurse=False)
            paths += [f"{name}.{k}" if name else k for k in keys]
    return sorted(paths)


# ------------------------------------------------------------ graph calls
def dense_graph_call(self, x: mx.array) -> mx.array:
    """VQLinear in train mode: the runtime's decode-then-GEMM arm, whole
    weight, no kernel."""
    in_d, out_d = self.input_dims, self.output_dims
    codes = self.codes
    if self.pack_bits:
        codes = _unpack_rows(codes, in_d // int(self.codebook.shape[1]), self.pack_bits)
    w = _decode(codes, self.codebook.astype(mx.float16), self.vq_scales,
                self.group_size, out_d, in_d)
    xf = x.reshape(-1, in_d)
    return (xf @ w.T.astype(xf.dtype)).reshape(*x.shape[:-1], out_d)


def switch_graph_call(self, x: mx.array, indices: mx.array,
                      sorted_indices: bool = False) -> mx.array:
    """VQSwitchLinear in train mode: decode the routed experts only, then
    gather_mm, with the runtime's fp16 compute and output cast."""
    if self.skipzero:
        raise NotImplementedError("train mode does not cover skip-zero (row_table) modules")
    in_d, out_d = self.input_dims, self.output_dims
    n_exp = int(self.codes.shape[0])
    used = np.unique(np.array(indices))
    remap = np.zeros(n_exp, dtype=np.uint32)
    remap[used] = np.arange(len(used), dtype=np.uint32)
    sel = mx.array(used.astype(np.uint32))
    rows = len(used) * out_d
    codes = self.codes[sel].reshape(rows, -1)
    if self.pack_bits:
        codes = _unpack_rows(codes, in_d // int(self.codebook.shape[1]), self.pack_bits)
    scales = self.vq_scales[sel].reshape(rows, -1)
    w = _decode(codes, self.codebook.astype(mx.float16), scales,
                in_d // int(scales.shape[-1]), rows, in_d).reshape(len(used), out_d, in_d)
    # fp16, as the runtime computes; the CPU's gather_mm is fp32-only
    ct = mx.float16 if mx.default_device() == mx.gpu else mx.float32
    xe = x.astype(ct)
    y = mx.gather_mm(xe, w.swapaxes(-1, -2).astype(ct), rhs_indices=mx.array(remap)[indices],
                     sorted_indices=sorted_indices)
    return y.astype(x.dtype).reshape(*indices.shape, 1, out_d)


GRAPH_CALLS = {"VQLinear": dense_graph_call, "VQSwitchLinear": switch_graph_call}


def _refuse(name: str):
    def fused(*_args, **_kw):
        raise FusedKernelCalled(f"{name} reached in train mode: the fused kernels are not "
                                f"differentiable and must not run while training")
    return fused


def _first_layer(model: nn.Module) -> nn.Module | None:
    """The first decoder layer (a module named `...layers.0`), for
    per-layer gradient checkpointing."""
    for name, m in model.named_modules():
        if name == "layers.0" or name.endswith(".layers.0"):
            return m
    return None


@contextlib.contextmanager
def train_graph(model: nn.Module, checkpoint_layers: bool = True) -> Iterator[None]:
    """While open: the model is in training mode (mlx-lm's switch off its
    non-differentiable kernels), the VQ classes run their graph calls, every fused
    entry of their runtime module raises, and (checkpoint_layers) each
    decoder layer recomputes its activations in backward instead of storing
    them, so a decoded weight is never held across layers. Classes are
    found on the loaded model by name, and the fused entries in the globals
    of the code that defines them: a bundle's runtime is its own module
    (loaded from model.py, not always registered in sys.modules), not
    vqlab.runtime."""
    from mlx_lm.tuner.trainer import grad_checkpoint
    classes = {type(m) for _, m in model.named_modules() if type(m).__name__ in GRAPH_CALLS}
    calls, entries = [], []
    for g in {id(c.__call__.__globals__): c.__call__.__globals__ for c in classes}.values():
        for name in FUSED_ENTRIES:
            if name in g:
                entries.append((g, name, g[name]))
                g[name] = _refuse(name)
    was_training = model.training
    model.train(True)
    for cls in classes:
        calls.append((cls, cls.__call__))
        cls.__call__ = GRAPH_CALLS[cls.__name__]
    layer = _first_layer(model) if checkpoint_layers else None
    if layer is not None:
        calls.append((type(layer), type(layer).__call__))
        grad_checkpoint(layer)
    try:
        yield
    finally:
        for cls, call in reversed(calls):
            cls.__call__ = call
        for g, name, val in entries:
            g[name] = val
        model.train(was_training)


def parity(model: nn.Module, tokens: np.ndarray) -> dict:
    """Training-graph logits vs the runtime's on `tokens` [B, S]: the tuned
    parameters are only worth exporting if the graph they were tuned in
    computes what the runtime computes. Returns max |diff|, that relative to
    max |logit|, and argmax agreement."""
    x = mx.array(tokens)
    ref = model(x).astype(mx.float32)
    mx.eval(ref)
    with train_graph(model, checkpoint_layers=False):
        got = model(x).astype(mx.float32)
        mx.eval(got)
    diff = float(mx.max(mx.abs(got - ref)).item())
    scale = float(mx.max(mx.abs(ref)).item()) or 1.0
    agree = float(mx.mean(mx.argmax(got, -1) == mx.argmax(ref, -1)).item())
    return {"tokens": int(x.size), "max_abs_diff": diff, "max_rel_diff": diff / scale,
            "argmax_agreement": agree}
