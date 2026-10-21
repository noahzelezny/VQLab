"""Making a loaded VQ model trainable: which parameters train, and the
differentiable forward they train through.

The ONLY place that knows how to train VQ modules. runtime/** is spliced
verbatim into every bundle, so no training code may live there; this module
swaps the runtime classes' __call__ for a graph-only decode while a
`train_graph` block is open and restores it on exit.

THE TRAINING GRAPH. A VQ weight is `codebook[codes] * scales` (the
runtime's own `vq_dense._decode`, pure mx ops), so it is differentiable in
the codebook (a scatter-add over code indices) and the scales; codes are
frozen. The codebook gather carries its own vjp (`gather_codebook`): mlx's
autodiff scatter-adds the fp16 cotangent with fp16 atomics, a
compare-and-swap loop that serialises on the few hot rows a skewed code
histogram has (~11 s of a 12 s step on Qwen3.5-2B at 256 tokens); the
custom vjp adds in float32, whose atomics are native, and is the more
exact sum besides. Dense VQLinear decodes its whole weight, exactly the
runtime's large-N decode-then-GEMM arm. VQSwitchLinear decodes only the
experts the batch routes to and multiplies with `gather_mm`: an unrouted
expert is absent from the graph, so its scales get exactly zero gradient, while the
codebook (shared by every expert of a tensor) learns from every routed
token. The fused Metal kernels are never differentiable and never run in
train mode: every fused entry point of the runtime module raises while the
block is open (`FusedKernelCalled`).
The model is also put in training mode for the span: mlx-lm's own switch
from kernels with no vjp to plain mx ops (linear attention's gated delta,
`use_kernel=not self.training`). That ops path is a per-token loop (~27 s
a forward+backward on a 2B model at 256 tokens, past Metal's buffer limit
at 1024), so for the span it is rerouted to the runtime's chunked form of
the same rule (`runtime/gated_delta_chunked.py`, WY/UT, T/C sequential
steps, pure mx ops and so differentiable; equal to the ops to float32
rounding, forward and gradient). Only this block reroutes; serving keeps
its kernels.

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
import importlib
import sys
from collections.abc import Callable, Iterator

import mlx.core as mx
import numpy as np
from mlx import nn

from vqlab.runtime import gated_delta_chunked as gdn_chunked
from vqlab.runtime.vq_dense import _unpack_rows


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


# linear attention's entry into the gated-delta scan, as the arch modules
# name it (mlx-lm / mlx-vlm gated_delta_update, knurlogic's vendored
# gated_delta), and the per-token ops paths behind it in the gated_delta
# module it calls: the one that defines it, or one it imports inside its
# body (knurlogic's `from knurlogic.engine.gated_delta import recurrence`)
RECURRENCE_CALLERS = ("gated_delta_update", "gated_delta")
RECURRENCE_OPS = ("gated_delta_ops", "gated_delta_chunked", "ops")


# a gate that underflowed to 0.0 has log -inf, whose decay ratios are NaN;
# the smallest normal float32 decays the state to 0 just as surely
_GATE_FLOOR = float(np.finfo(np.float32).tiny)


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
@mx.custom_function
def gather_codebook(codebook: mx.array, codes: mx.array) -> mx.array:
    """codebook[codes] in fp16: the runtime's gather, bit for bit."""
    return codebook.astype(mx.float16)[codes]


@gather_codebook.vjp
def _gather_codebook_vjp(primals: tuple[mx.array, mx.array], cotangent: mx.array,
                         _output: mx.array) -> tuple[mx.array, mx.array]:
    """dL/dcodebook as a float32 scatter-add (native atomics, not fp16's
    compare-and-swap loop); codes are integer and get none."""
    codebook, codes = primals
    grad = mx.zeros(codebook.shape, mx.float32).at[codes].add(cotangent.astype(mx.float32))
    return grad.astype(codebook.dtype), mx.zeros_like(codes)


def _decode_graph(codes: mx.array, codebook: mx.array, scales: mx.array,
                  group_size: int, out_d: int, in_d: int) -> mx.array:
    """`vq_dense._decode` with the gather through `gather_codebook`: the same
    ops in the same order, so the same fp16 weight."""
    w = gather_codebook(codebook, codes.reshape(-1)).reshape(out_d, -1, group_size)
    return (w * scales[..., None]).reshape(out_d, in_d)


def dense_graph_call(self, x: mx.array) -> mx.array:
    """VQLinear in train mode: the runtime's decode-then-GEMM arm, whole
    weight, no kernel."""
    in_d, out_d = self.input_dims, self.output_dims
    codes = self.codes
    if self.pack_bits:
        codes = _unpack_rows(codes, in_d // int(self.codebook.shape[1]), self.pack_bits)
    w = _decode_graph(codes, self.codebook, self.vq_scales,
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
    w = _decode_graph(codes, self.codebook, scales,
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


def _recurrence_namespaces(model: nn.Module) -> list[dict]:
    """The globals of every gated_delta module the model's own code calls
    into, found through its classes' __call__ globals rather than by
    package: a bundle's arch may be registered under another package's
    name (knurlogic's vendored qwen3_5 is `mlx_lm.models.qwen3_5`)."""
    found: dict[int, dict] = {}
    for g in {id(g): g for g in (type(m).__call__.__globals__
                                 for _, m in model.named_modules())}.values():
        for fn in (g[n] for n in RECURRENCE_CALLERS if hasattr(g.get(n), "__code__")):
            found[id(fn.__globals__)] = fn.__globals__
            for mod in fn.__code__.co_names:
                if mod.endswith("gated_delta") and "." in mod:
                    ns = vars(sys.modules.get(mod) or importlib.import_module(mod))
                    found[id(ns)] = ns
    return [g for g in found.values() if str(g.get("__name__", "")).endswith("gated_delta")]


def chunked_scan(per_token: Callable[..., tuple[mx.array, mx.array]]
                 ) -> Callable[..., tuple[mx.array, mx.array]]:
    """`per_token` (gated_delta_ops' signature: q, k [B, T, Hk, Dk], v
    [B, T, Hv, Dv], g, beta [B, T, Hv], state, mask) computed by the
    chunked recurrence: y in q's dtype, the state float32, as the ops.
    A masked position's y is 0 (the kernel's value; the ops emit a
    throwaway product there, and padding is never scored). Per-Dk gates
    (g [B, T, Hv, Dk]), which the chunked core does not take, and single
    tokens stay on `per_token`."""
    def scan(q, k, v, g, beta, state=None, mask=None):
        if g.shape != beta.shape or q.shape[1] == 1:
            return per_token(q, k, v, g, beta, state, mask)
        if state is None:
            b, _, _, dk = q.shape
            state = mx.zeros((b, *v.shape[-2:], dk), dtype=mx.float32)
        lg = mx.log(mx.maximum(g.astype(mx.float32), _GATE_FLOOR))
        y, s = gdn_chunked.gated_delta_chunked(q, k, v, lg, beta, state, mask)
        return y.astype(q.dtype), s
    return scan


@contextlib.contextmanager
def train_graph(model: nn.Module, checkpoint_layers: bool = True) -> Iterator[None]:
    """While open: the model is in training mode (mlx-lm's switch off its
    non-differentiable kernels), linear attention's per-token ops scan runs
    the chunked recurrence instead, the VQ classes run their graph calls, every fused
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
    for g in _recurrence_namespaces(model):
        for name in RECURRENCE_OPS:
            if callable(g.get(name)):
                entries.append((g, name, g[name]))
                g[name] = chunked_scan(g[name])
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
