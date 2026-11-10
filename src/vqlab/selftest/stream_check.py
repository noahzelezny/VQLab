"""`vqlab fit stream-check`: one layer-streamed distill step (fit/stream_train.py)
equals the same step in memory: loss, every gradient, every post-Adam param.

    vqlab fit stream-check --artifact A --targets CACHE [--rows 2 --seq 256 --micro 1]
    vqlab fit stream-check --selftest           (the tiny VQ llama, CPU, no model)

Both page stores are checked: resident (the weights stay loaded) and disk
(every layer paged from the artifact's own shards, verified first). The
selftest runs it twice: VQ codebooks + scales, and LoRA adapters on the
attention (B moved off zero so A gets a gradient too; disk mode pages the
wrapped base under its model name); `--train lora-*` with `--lora-rank`
checks a real artifact's adapters. `check_chunked` checks the head and loss
over position chunks (--loss-chunk) against the whole row in every
strategy, on the tiny llama and the tiny qwen3_5_moe. `check_staged`
checks `--train stage-alpha` (scalar and row factors, moved off one) on a
tiny staged qwen3_5_moe (refinement stages, runtime/vq_stage.py). The
check needs the tiny synthetic model and a whole-model reference step
(pipeline_train.whole_step), neither of which the streaming library may
import (selftest sits above every stage), so it lives here and the command's
module in vqlab.commands points at this file; it is also the distill
selftest's check 5 (distill_checks).
"""
from __future__ import annotations

import argparse
import functools
import gc
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.fit import stream_train, vq_train
from vqlab.fit.distill_train import (
    Batch,
    InMemory,
    Objective,
    TrainConfig,
    adam_step,
    make_adam,
    masters,
    microbatches,
)
from vqlab.fit.pipeline_train import whole_step
from vqlab.fit.targets import Targets
from vqlab.selftest import synthetic_model as sm
from vqlab.util.fs import GIB


@dataclass(frozen=True)
class Parity:
    """Streamed step vs the same step whole."""
    loss: float
    ref_loss: float
    grad_err: float      # max over tensors of max|g - g_ref| / max|g_ref|
    param_diff: float    # max |post-Adam param difference|

    @property
    def exact(self) -> bool:
        return (self.grad_err == 0.0 and self.param_diff == 0.0
                and self.loss == self.ref_loss)


def compare(model: nn.Module, micro: Sequence[Batch], temperature: float, lr: float,
            pages: stream_train.Pages, log: Callable[..., None] = print,
            chunk: int = 0, attn_chunk: int = 0, scan_chunk: int = 0,
            mlp_chunk: int = 0) -> Parity:
    """The in-memory step first (whole_step + one whole-model Adam), then the
    same step streamed through `pages`, its head over position chunks of
    `chunk`, its attention over query chunks of `attn_chunk` and its linear
    attention's scan over segments of `scan_chunk` and its MLP / MoE over
    position chunks of `mlp_chunk` when set; the two compared."""
    with vq_train.train_graph(model, checkpoint_layers=False):
        ref_loss, ref_g = whole_step(model, micro, Objective(temperature))
        mx.eval(ref_g)
        init, dtypes = masters(model)
        ref_p = adam_step(init, ref_g, make_adam(lr, init))
        whole_peak = mx.get_peak_memory()
        if not pages.resident:
            pages.verify()
        gc.collect()
        mx.clear_cache()
        mx.reset_peak_memory()
    with vq_train.train_graph(model, checkpoint_layers=False, attn_chunk=attn_chunk,
                              scan_chunk=scan_chunk, mlp_chunk=mlp_chunk):
        grads: dict[str, mx.array] = {}
        cfg = TrainConfig(groups=vq_train.DEFAULT_GROUPS, lr=lr)
        pager = stream_train.Pager(model, pages, cfg, init, dtypes)
        loss = stream_train.stream_step(pager, micro, Objective(temperature, chunk=chunk),
                                        grads)
        pager.step += 1
    stream_peak = mx.get_peak_memory()
    params = pager.params()
    gerr = grad_err(grads, ref_g)
    perr = param_diff(params, ref_p)
    log(f"{len(ref_g)} trainable tensors; loss {loss:.8f} streamed vs {ref_loss:.8f} "
        f"whole; max rel grad err {gerr:.2e}; max post-Adam param diff {perr:.2e}; "
        f"peak {stream_peak / GIB:.2f} GiB streamed vs {whole_peak / GIB:.2f} GiB "
        f"whole")
    return Parity(loss, ref_loss, gerr, perr)


def grad_err(grads: dict[str, mx.array], ref: dict[str, mx.array]) -> float:
    """max over tensors of max|g - g_ref| / max|g_ref|; the key sets must match."""
    if set(grads) != set(ref):
        raise vq_train.DistillError(f"{len(grads)} grads against {len(ref)} whole")
    return max(float(mx.max(mx.abs(grads[k] - ref[k])).item())
               / max(float(mx.max(mx.abs(ref[k])).item()), 1e-30) for k in ref)


def param_diff(a: dict[str, mx.array], b: dict[str, mx.array]) -> float:
    """max over `b`'s tensors of max |a - b| (post-Adam params)."""
    return max(float(mx.max(mx.abs(a[k] - b[k])).item()) for k in b)


def compare_both(model_of: Callable[[], nn.Module], micro: Sequence[Batch],
                 artifact: Path, root: Path, temperature: float, lr: float,
                 cpu_stream: bool = False, log: Callable[..., None] = print,
                 chunk: int = 0, attn_chunk: int = 0, mlp_chunk: int = 0,
                 scan_chunk: int = 0) -> dict[str, Parity]:
    """`compare` in resident mode and in disk mode (pages under `root`, the
    weights from `artifact`), each on a fresh model from `model_of`."""
    held = stream_train.HeldPages()
    out = {"resident": compare(model_of(), micro, temperature, lr, held, log, chunk,
                               attn_chunk, scan_chunk, mlp_chunk)}
    model = model_of()
    pages = stream_train.DiskPages(model, artifact, root, cpu_stream)
    out["disk"] = compare(model, micro, temperature, lr, pages, log, chunk, attn_chunk,
                          scan_chunk, mlp_chunk)
    return out


def compare_in_memory(model: nn.Module, batch: Batch, temperature: float, chunk: int,
                      log: Callable[..., None] = print, attn_chunk: int = 0,
                      scan_chunk: int = 0, mlp_chunk: int = 0) -> Parity:
    """The in-memory strategy's step with its head over position chunks of
    `chunk` (InMemory._chunked_grads) and its attention over query chunks
    of `attn_chunk` (the graph's `chunked_attention`) against its whole-row
    step in the plain graph (no Adam: the grads and the loss)."""
    init, dtypes = masters(model)
    cfg = TrainConfig(groups=vq_train.DEFAULT_GROUPS, temperature=temperature,
                      loss_chunk=chunk, attn_chunk=attn_chunk, scan_chunk=scan_chunk,
                      mlp_chunk=mlp_chunk)
    strategy = InMemory(model, cfg, init, dtypes)
    tree = tree_unflatten(list(strategy.p.items()))
    with vq_train.train_graph(model, cfg.grad_checkpoint):
        ref_loss, ref = strategy.grad_fn(tree, *batch)
        mx.eval(ref_loss, ref)
    with strategy.graph():
        if cfg.objective.chunked(batch[0].shape[1]):
            loss, grads = strategy._chunked_grads(*batch)
        else:
            loss, got = strategy.grad_fn(tree, *batch)
            grads = dict(tree_flatten(got))
    err = grad_err(grads, dict(tree_flatten(ref)))
    log(f"in memory, chunks: loss {chunk}, attention {attn_chunk}, scan {scan_chunk}, "
        f"MLP {mlp_chunk}: loss "
        f"{float(loss.item()):.8f} vs {float(ref_loss.item()):.8f} whole; max rel grad "
        f"err {err:.2e}")
    return Parity(float(loss.item()), float(ref_loss.item()), err, 0.0)


# the chunked head's check: positions per chunk on the tiny models' 32-token rows
CHUNK_CHECK = 8
# the chunked attention's: query rows per chunk, a divisor of the 32-token
# rows and one that is not (a short last chunk)
ATTN_CHECKS = (8, 5)


def check_attention(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """Full attention over query chunks (`--attn-chunk`) equals the
    whole-row step up to summation order (only the key/value gradients sum
    over chunks) on the tiny models, at a dividing and a non-dividing
    chunk: in memory, resident, disk and LoRA on the 4-layer VQ llama, in
    memory and resident on the tiny qwen3_5_moe (its full-attention layer
    chunked, its linear-attention layer untouched); and with the chunked
    head on top."""
    def fresh() -> nn.Module:
        return sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)[0]
    _, micro = sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)
    base = sm.save_tiny_artifact(fresh(), root / "attn-base")
    moe_micro = hybrid_batch(rows=2, seq=32, n_micro=1)

    def fresh_moe() -> nn.Module:
        return with_lora(sm.tiny_hybrid_moe_lm(), LORA_MOE_CHECK, LORA_RANK, moved=True)
    out: dict[str, Parity] = {}
    for a in ATTN_CHECKS:
        out[f"in-memory-{a}"] = compare_in_memory(fresh(), micro[0], 2.0, 0, log, a)
        for mode, r in compare_both(fresh, micro, base, root / f"attn-pages-{a}", 2.0, 1e-3,
                                    log=log, attn_chunk=a).items():
            out[f"{mode}-{a}"] = r
        out[f"lora-resident-{a}"] = compare(
            with_lora(fresh(), LORA_CHECK, LORA_RANK, moved=True), micro, 2.0, 1e-3,
            stream_train.HeldPages(), log, attn_chunk=a)
        out[f"moe-in-memory-{a}"] = compare_in_memory(fresh_moe(), moe_micro[0], 2.0, 0,
                                                      log, a)
        out[f"moe-resident-{a}"] = compare(fresh_moe(), moe_micro, 2.0, 1e-3,
                                           stream_train.HeldPages(), log, attn_chunk=a)
    out["both-in-memory"] = compare_in_memory(fresh(), micro[0], 2.0, CHUNK_CHECK, log, 8)
    for mode, r in out.items():
        if not (r.exact or attention_rounding_only(r)):
            raise vq_train.DistillError(f"the {mode} chunked-attention step differs from "
                                        f"the whole step: {r}")
    return out


def check_chunked(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """The head and loss over position chunks equal the whole-row step up
    to summation order (`chunk_rounding_only`; bit for bit where no sum is
    split) on the tiny models: in memory, resident, disk and LoRA on the
    4-layer VQ llama (codebooks, scales and the final norm trained, so the
    head's own gradient is checked), and in memory and resident on the
    tiny qwen3_5_moe (linear attention, routed experts) with LoRA."""
    groups = vq_train.DEFAULT_GROUPS | {vq_train.Group.NORMS}

    def fresh() -> nn.Module:
        model = sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)[0]
        vq_train.unfreeze(model, groups)
        return model
    _, micro = sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)
    base = sm.save_tiny_artifact(fresh(), root / "chunk-base")
    out = {"in-memory": compare_in_memory(fresh(), micro[0], 2.0, CHUNK_CHECK, log),
           **compare_both(fresh, micro, base, root / "chunk-pages", 2.0, 1e-3, log=log,
                          chunk=CHUNK_CHECK)}
    lora = compare_both(lambda: with_lora(fresh(), LORA_CHECK, LORA_RANK, moved=True),
                        micro, base, root / "chunk-pages-lora", 2.0, 1e-3, log=log,
                        chunk=CHUNK_CHECK)
    out.update({f"lora-{mode}": r for mode, r in lora.items()})
    moe_micro = hybrid_batch(rows=2, seq=32, n_micro=1)

    def fresh_moe() -> nn.Module:
        return with_lora(sm.tiny_hybrid_moe_lm(), LORA_MOE_CHECK, LORA_RANK, moved=True)
    out["moe-in-memory"] = compare_in_memory(fresh_moe(), moe_micro[0], 2.0, CHUNK_CHECK, log)
    out["moe-resident"] = compare(fresh_moe(), moe_micro, 2.0, 1e-3,
                                  stream_train.HeldPages(), log, CHUNK_CHECK)
    for mode, r in out.items():
        if not (r.exact or chunk_rounding_only(r)):
            raise vq_train.DistillError(f"the {mode} chunked-head step differs from the "
                                        f"whole step: {r}")
    return out


# the head's own gradient (the final norm's, under --train norms) is a sum
# over every position, split across chunks: its order, not its math,
# changes (measured 1.1e-7 relative on the tiny llama). Every other
# gradient is the whole step's bit for bit; LoRA and the MoE arms are exact.
CHUNK_ROUNDING = 1e-6


# chunked attention's key/value gradients are 16-bit sums over the query
# chunks, taken in another order than the whole call's kernel takes them:
# off by under one fp16 ulp (2^-10) relative to the tensor's largest
# gradient (measured 1.6e-4 on the fp16 tiny llama, 9.5e-7 on the qwen3_5_moe;
# an fp32 accumulation across chunks did not close it: the whole call's own
# order is the kernel's). Its forward, and dL/dq, are the whole call's.
ATTN_ROUNDING = 2.0 ** -10


# a chunked MLP's parameter gradients are sums over every position of the
# row, split per chunk (the chunks' sum is taken in fp32, then cast once):
# the fp16 VQ llama's codebook gradient lands under two ulps (2^-9) off
# (measured 9.7e-4 relative at chunk 5); its loss is the whole row's
MLP_ROUNDING = 2.0 ** -9


def rounding_only(r: Parity, tol: float) -> bool:
    """A chunked step off its whole step by summation order: every gradient
    within `tol` of its tensor's largest, the update and the loss too."""
    return (r.grad_err <= tol and r.param_diff <= tol
            and abs(r.loss - r.ref_loss) <= tol * abs(r.ref_loss))


def attention_rounding_only(r: Parity) -> bool:
    """A chunked-attention step off its whole step by 16-bit summation order."""
    return rounding_only(r, ATTN_ROUNDING)


def chunk_rounding_only(r: Parity) -> bool:
    """A chunked step off its whole step by fp32 summation order alone."""
    return rounding_only(r, CHUNK_ROUNDING)


# the segmented scan's check: 160-token rows (two whole recurrence chunks of
# 64 and a padded third) scanned in segments of one chunk
SCAN_CHECK_SEQ, SCAN_CHECK = 160, 64


def check_scan(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """Linear attention's scan over segments (`--scan-chunk`) equals the
    whole scan up to fp32 summation order (`chunk_rounding_only`; its
    forward bit for bit): a segment boundary is a recurrence-chunk boundary
    and the state is carried exactly. The tiny qwen3_5_moe (its
    linear-attention layer) in memory, and resident and disk with LoRA on
    attention and the routed experts; the tiny llama, which has none,
    unchanged."""
    micro = hybrid_batch(rows=2, seq=SCAN_CHECK_SEQ, n_micro=1)
    base = sm.save_tiny_moe_artifact(sm.tiny_hybrid_moe_lm(), {}, root / "scan-base")

    def fresh_moe() -> nn.Module:
        return with_lora(sm.tiny_hybrid_moe_lm(), LORA_MOE_CHECK, LORA_RANK, moved=True)
    out = {"moe-in-memory": compare_in_memory(sm.tiny_hybrid_moe_lm(), micro[0], 2.0, 0, log,
                                              scan_chunk=SCAN_CHECK),
           **{f"moe-lora-{mode}": r for mode, r in compare_both(
               fresh_moe, micro, base, root / "scan-pages", 2.0, 1e-3, log=log,
               scan_chunk=SCAN_CHECK).items()}}
    model, llama = sm.tiny_distill_batch(rows=2, seq=SCAN_CHECK_SEQ, n_micro=1)
    out["llama-in-memory"] = compare_in_memory(model, llama[0], 2.0, 0, log,
                                               scan_chunk=SCAN_CHECK)
    for mode, r in out.items():
        if not (r.exact or chunk_rounding_only(r)):
            raise vq_train.DistillError(f"the {mode} segmented-scan step differs from the "
                                        f"whole step: {r}")
    return out


# the position-chunked MLP's check: query rows per chunk on 32-token rows
MLP_CHECKS = (8, 5)


def check_mlp(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """Each layer's MLP / MoE over position chunks (`--mlp-chunk`) equals
    the whole row up to summation order (routing is per position; the
    parameters' gradients sum over chunks): in memory, resident and disk
    on the VQ llama's dense MLP, in memory and resident with LoRA on the
    routed experts on the tiny qwen3_5_moe (its shared expert included),
    at a dividing and a non-dividing chunk."""
    def fresh() -> nn.Module:
        return sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)[0]
    _, micro = sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)
    base = sm.save_tiny_artifact(fresh(), root / "mlp-base")
    moe_micro = hybrid_batch(rows=2, seq=32, n_micro=1)

    def fresh_moe() -> nn.Module:
        return with_lora(sm.tiny_hybrid_moe_lm(), LORA_MOE_CHECK, LORA_RANK, moved=True)
    out: dict[str, Parity] = {}
    for c in MLP_CHECKS:
        out[f"in-memory-{c}"] = compare_in_memory(fresh(), micro[0], 2.0, 0, log, mlp_chunk=c)
        for mode, r in compare_both(fresh, micro, base, root / f"mlp-pages-{c}", 2.0, 1e-3,
                                    log=log, mlp_chunk=c).items():
            out[f"{mode}-{c}"] = r
        out[f"moe-in-memory-{c}"] = compare_in_memory(fresh_moe(), moe_micro[0], 2.0, 0, log,
                                                      mlp_chunk=c)
        out[f"moe-resident-{c}"] = compare(fresh_moe(), moe_micro, 2.0, 1e-3,
                                           stream_train.HeldPages(), log, mlp_chunk=c)
    for mode, r in out.items():
        if not (r.exact or rounding_only(r, MLP_ROUNDING)):
            raise vq_train.DistillError(f"the {mode} chunked-MLP step differs from the "
                                        f"whole step: {r}")
    return out


# the hybrid MoE's LoRA arm: attention and the routed experts
LORA_MOE_CHECK = frozenset({vq_train.Group.LORA_ATTN, vq_train.Group.LORA_EXPERTS})


def hybrid_batch(rows: int, seq: int, n_micro: int) -> list[Batch]:
    """Microbatches of top-32 targets for the tiny qwen3_5_moe from a
    differently seeded one of its shape."""
    from vqlab.core.source import topk_cache
    teacher = sm.tiny_hybrid_moe_lm(seed=1)
    tokens = np.random.default_rng(5).integers(0, sm.DISTILL_VOCAB, (rows, seq)).astype(np.int32)
    top = topk_cache.teacher_topk(teacher, tokens, top_k=32, batch_size=rows)
    return microbatches((mx.array(tokens), top.indices, top.logprobs, None), n_micro)


# the staged arm's group
STAGE_CHECK = frozenset({vq_train.Group.STAGE_ALPHA})
# the LoRA arm's groups and rank
LORA_CHECK = frozenset({vq_train.Group.LORA_ATTN})
LORA_RANK = 4


def with_lora(model: nn.Module, groups: frozenset[vq_train.Group], rank: int,
              moved: bool = False) -> nn.Module:
    """`model` with the run's adapters (vq_train.add_lora, seed 0) and
    `groups` unfrozen; `moved`: every B set off zero (seeded), so the
    adapters' A get a gradient too."""
    vq_train.add_lora(model, groups, rank, 2.0 * rank, seed=0)
    for i, (_, m) in enumerate(sorted(model.named_modules(), key=lambda t: t[0])):
        if moved and type(m).__name__ in vq_train.LORA_CLASSES:
            m.lora_b = 0.05 * mx.random.normal(m.lora_b.shape, key=mx.random.key(i))
    vq_train.unfreeze(model, groups)
    return model


def with_stage_alpha(model: nn.Module, mode: str, moved: bool = False) -> nn.Module:
    """`model` (staged) with stage-alpha's factors at `mode` (ones, as a run
    starts; `moved`: seeded off one, so every stage's term is scaled), and
    only those trainable."""
    vq_train.init_stage_alphas(model, mode)
    for i, (_, m) in enumerate(vq_train.staged_modules(model) if moved else ()):
        a = m[vq_train.STAGE_ALPHA]
        setattr(m, vq_train.STAGE_ALPHA, a + 0.1 * mx.random.normal(a.shape, key=mx.random.key(i)))
    vq_train.unfreeze(model, STAGE_CHECK)
    return model


def artifact_batch(artifact: Path, targets: Path, rows: int, seq: int, n_micro: int,
                   groups: frozenset[vq_train.Group], lora_rank: int = 0,
                   stage_alpha: str = "scalar") -> tuple[nn.Module, list[Batch]]:
    """A real artifact loaded lazily (nothing read until a layer is paged
    in) and microbatches from a `fit distill targets` cache; with LoRA
    groups, their adapters at `lora_rank` (B at zero, as a run starts);
    with stage-alpha, its factors at `stage_alpha`."""
    from vqlab.family.model_loader import load_artifact
    model, _ = load_artifact(artifact, lazy=True)
    if groups & vq_train.LORA_GROUPS:
        with_lora(model, groups, lora_rank)
    else:
        if vq_train.Group.STAGE_ALPHA in groups:
            vq_train.init_stage_alphas(model, stage_alpha)
        vq_train.unfreeze(model, groups)
    t = Targets.load(targets, rows, prefix=seq)
    return model, microbatches(t.batch(range(len(t))), n_micro)


def check_tiny(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """The streamed step on the tiny 4-layer VQ llama (a stage that is
    neither first nor last is exercised), resident and disk, equals the
    whole step bit for bit, or DistillError."""
    model, micro = sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)
    base = sm.save_tiny_artifact(model, root / "stream-base")

    def fresh() -> nn.Module:
        return sm.tiny_distill_batch(rows=4, seq=32, n_micro=2)[0]

    def fresh_lora() -> nn.Module:
        return with_lora(fresh(), LORA_CHECK, LORA_RANK, moved=True)
    res = compare_both(fresh, micro, base, root / "stream-pages", 2.0, 1e-3, log=log)
    lora = compare_both(fresh_lora, micro, base, root / "stream-pages-lora", 2.0, 1e-3,
                        log=log)
    res.update({f"lora-{mode}": r for mode, r in lora.items()})
    for mode, r in res.items():
        if not r.exact:
            raise vq_train.DistillError(f"the {mode} streamed step differs from the "
                                        f"whole step: {r}")
    return res


def _moved_staged(d: Path, mode: str) -> nn.Module:
    """The staged artifact `d` loaded with its stage factors moved off one."""
    return with_stage_alpha(sm.load_bundled(d), mode, moved=True)


def check_staged(root: Path, log: Callable[..., None] = print) -> dict[str, Parity]:
    """The streamed `stage-alpha` step on a tiny staged qwen3_5_moe
    (sm.tiny_staged_artifact), scalar and row factors, resident and disk,
    equals the whole step bit for bit, or DistillError."""
    staged = sm.tiny_staged_artifact(root / "staged-src")
    micro = hybrid_batch(rows=2, seq=16, n_micro=2)
    res = {}
    for mode in vq_train.STAGE_ALPHA_MODES:
        got = compare_both(functools.partial(_moved_staged, staged, mode), micro, staged,
                           root / f"stage-pages-{mode}", 2.0, 1e-3, log=log)
        res.update({f"{mode}-{store}": r for store, r in got.items()})
    for arm, r in res.items():
        if not r.exact:
            raise vq_train.DistillError(f"the staged {arm} streamed step differs from the "
                                        f"whole step: {r}")
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vqlab fit stream-check",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", type=Path, help="a VQ artifact (loaded lazily)")
    ap.add_argument("--targets", type=Path, help="its `fit distill targets` cache")
    ap.add_argument("--selftest", action="store_true",
                    help="the tiny synthetic VQ llama on the CPU instead (no model)")
    ap.add_argument("--rows", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--micro", type=int, default=1, help="microbatches per step")
    ap.add_argument("--train", default="codebooks,scales", help="trainable groups")
    ap.add_argument("--lora-rank", type=int, default=16,
                    help="the adapters' rank when --train names a lora-* group")
    ap.add_argument("--stage-alpha", choices=vq_train.STAGE_ALPHA_MODES, default="scalar",
                    help="stage-alpha's factors when --train names it")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--cpu-stream-load", action="store_true",
                    help="bind layer reads to the CPU stream (FINDINGS IV.1; per "
                         "family)")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    a = ap.parse_args(argv)
    if a.device == "cpu" or a.selftest:
        mx.set_default_device(mx.cpu)
    if a.selftest:
        with tempfile.TemporaryDirectory(prefix="stream_selftest_") as d:
            check_tiny(Path(d))
            check_chunked(Path(d))
            check_attention(Path(d))
            check_scan(Path(d))
            check_mlp(Path(d))
            check_staged(Path(d))
        print("PASS: the layer-streamed step (resident and disk, VQ, LoRA and staged "
              "stage-alpha) equals "
              "the step in memory bit for bit, and the head over position chunks "
              "(--loss-chunk) and attention over query chunks (--attn-chunk) equal "
              "the whole row up to summation order, as does the segmented scan "
              "(--scan-chunk)")
        return 0
    if not (a.artifact and a.targets):
        ap.error("--artifact and --targets are required without --selftest")
    from vqlab import config
    groups = vq_train.parse_groups(a.train)

    def fresh() -> nn.Module:
        return artifact_batch(a.artifact, a.targets, a.rows, a.seq, a.micro, groups,
                              a.lora_rank, a.stage_alpha)[0]
    micro = artifact_batch(a.artifact, a.targets, a.rows, a.seq, a.micro, groups,
                           a.lora_rank, a.stage_alpha)[1]
    with tempfile.TemporaryDirectory(prefix="stream-check-",
                                     dir=config.scratch()) as root:
        res = compare_both(fresh, micro, a.artifact, Path(root), a.temperature, a.lr,
                           a.cpu_stream_load)
    ok = all(r.exact for r in res.values())
    print("PASS: bit-exact" if ok else "DIFFERS (see the errors above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
