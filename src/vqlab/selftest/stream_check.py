"""`vqlab fit stream-check`: one layer-streamed distill step (fit/stream_train.py)
equals the same step in memory: loss, every gradient, every post-Adam param.

    vqlab fit stream-check --artifact A --targets CACHE [--rows 2 --seq 256 --micro 1]
    vqlab fit stream-check --selftest           (the tiny VQ llama, CPU, no model)

Both page stores are checked: resident (the weights stay loaded) and disk
(every layer paged from the artifact's own shards, verified first). The
selftest runs it twice: VQ codebooks + scales, and LoRA adapters on the
attention (B moved off zero so A gets a gradient too; disk mode pages the
wrapped base under its model name); `--train lora-*` with `--lora-rank`
checks a real artifact's adapters. The
check needs the tiny synthetic model and a whole-model reference step
(pipeline_train.whole_step), neither of which the streaming library may
import (selftest sits above every stage), so it lives here and the command's
module in vqlab.commands points at this file; it is also the distill
selftest's check 5 (distill_checks).
"""
from __future__ import annotations

import argparse
import gc
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from mlx import nn

from vqlab.fit import stream_train, vq_train
from vqlab.fit.distill_train import (
    Batch,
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
            pages: stream_train.Pages, log: Callable[..., None] = print) -> Parity:
    """The in-memory step first (whole_step + one whole-model Adam), then the
    same step streamed through `pages`; the two compared."""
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
        grads: dict[str, mx.array] = {}
        cfg = TrainConfig(groups=vq_train.DEFAULT_GROUPS, lr=lr)
        pager = stream_train.Pager(model, pages, cfg, init, dtypes)
        loss = stream_train.stream_step(pager, micro, Objective(temperature), grads)
        pager.step += 1
    stream_peak = mx.get_peak_memory()
    params = pager.params()
    if set(grads) != set(ref_g):
        raise vq_train.DistillError(f"streamed {len(grads)} grads, whole {len(ref_g)}")
    gerr = max(float(mx.max(mx.abs(grads[k] - ref_g[k])).item())
               / max(float(mx.max(mx.abs(ref_g[k])).item()), 1e-30) for k in ref_g)
    perr = max(float(mx.max(mx.abs(params[k] - ref_p[k])).item()) for k in ref_p)
    log(f"{len(ref_g)} trainable tensors; loss {loss:.8f} streamed vs {ref_loss:.8f} "
        f"whole; max rel grad err {gerr:.2e}; max post-Adam param diff {perr:.2e}; "
        f"peak {stream_peak / GIB:.2f} GiB streamed vs {whole_peak / GIB:.2f} GiB "
        f"whole")
    return Parity(loss, ref_loss, gerr, perr)


def compare_both(model_of: Callable[[], nn.Module], micro: Sequence[Batch],
                 artifact: Path, root: Path, temperature: float, lr: float,
                 cpu_stream: bool = False, log: Callable[..., None] = print
                 ) -> dict[str, Parity]:
    """`compare` in resident mode and in disk mode (pages under `root`, the
    weights from `artifact`), each on a fresh model from `model_of`."""
    held = stream_train.HeldPages()
    out = {"resident": compare(model_of(), micro, temperature, lr, held, log)}
    model = model_of()
    pages = stream_train.DiskPages(model, artifact, root, cpu_stream)
    out["disk"] = compare(model, micro, temperature, lr, pages, log)
    return out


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


def artifact_batch(artifact: Path, targets: Path, rows: int, seq: int, n_micro: int,
                   groups: frozenset[vq_train.Group], lora_rank: int = 0
                   ) -> tuple[nn.Module, list[Batch]]:
    """A real artifact loaded lazily (nothing read until a layer is paged
    in) and microbatches from a `fit distill targets` cache; with LoRA
    groups, their adapters at `lora_rank` (B at zero, as a run starts)."""
    from vqlab.family.model_loader import load_artifact
    model, _ = load_artifact(artifact, lazy=True)
    if groups & vq_train.LORA_GROUPS:
        with_lora(model, groups, lora_rank)
    else:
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
        print("PASS: the layer-streamed step (resident and disk, VQ and LoRA) equals "
              "the step in memory bit for bit")
        return 0
    if not (a.artifact and a.targets):
        ap.error("--artifact and --targets are required without --selftest")
    from vqlab import config
    groups = vq_train.parse_groups(a.train)

    def fresh() -> nn.Module:
        return artifact_batch(a.artifact, a.targets, a.rows, a.seq, a.micro, groups,
                              a.lora_rank)[0]
    micro = artifact_batch(a.artifact, a.targets, a.rows, a.seq, a.micro, groups,
                           a.lora_rank)[1]
    with tempfile.TemporaryDirectory(prefix="stream-check-",
                                     dir=config.scratch()) as root:
        res = compare_both(fresh, micro, a.artifact, Path(root), a.temperature, a.lr,
                           a.cpu_stream_load)
    ok = all(r.exact for r in res.values())
    print("PASS: bit-exact" if ok else "DIFFERS (see the errors above)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
