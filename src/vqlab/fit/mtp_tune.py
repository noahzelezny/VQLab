"""`vqlab fit mtp-tune`: tune a qwen3_5 / qwen3_5_moe MTP head against its
own trunk, on `fit dspark data` rows. --train scales (default) moves a
packed head's affine scales and biases, the parameters mlx-lm's DWQ trains
(the packed weights never move); --train weights moves every weight of an
UNPACKED head's layer (`mtp-pack --bits 0` writes one from the graft);
--train all moves those and the rest of the head too: its input projection
`fc` and its three norms. --pack-bits N writes each snapshot packed at N
bits beside it, the head that would ship and the one to score.

The head drafts t_{p+2} from the trunk's hidden state at p and the token at
p+1; the trunk's distribution at p+1 is what verifies that draft, so it is
the teacher (its top-64), at every completion anchor. --loss kl (default)
is the top-k KL to it (topk_kl). --loss accept trains for what serving
pays: 1 - sum_x min(p'(x), q(x)), where p' is the trunk's distribution AS
SERVED (--top-p, then --top-k, temperature 1: the engine's order) and q the
head's softmax. sum min(p', q') is the exact acceptance probability of the
engine's rejection sampling; the head's own filters are left out of the
loss (they only move its mass onto its top tokens, and a filtered-out token
would get no gradient), so the loss is a lower bound on what is served.

--chain-weight W [W3] (default: none) also trains the head's CHAINED drafts,
the ones a block of two or three would verify: the head run again on its own
output at p and the token at p+2 drafts t_{p+3}, taught by the trunk's
distribution at p+2 with the same loss, added W times; a second weight
trains the third draft the same way from the second's output. The token fed
is the true one, which is the previous draft whenever that draft was
accepted (the only case a later draft is verified in). A chained row is a
branch on the head's cache, as the engine keeps it: it sees the committed
rows up to p, the chained rows before it at its own anchor, and itself; it
sits at the position after them and is never left in the cache (Branch).

Per row: the frozen trunk's no-grad forward (dspark.trunk_pass), then each
head over the row a CHUNK at a time on its own cache, as it serves
(fit/dspark_mtp.py). A chunk holding anchors runs under value_and_grad;
the keys and values earlier chunks cached are constants there, so no
gradient flows through the cached context. Every --head trains in ONE run
on the SAME rows and shares each trunk pass (the shipped 6-bit head beside
a fresh 4-bit pack: the arms differ in the head alone). One Adam step per
--accum-rows rows on the anchor-mean gradient, on fp32 masters; the
module's own bf16 scales are those masters rounded without bias
(distill_train.to_storage), so the forward is the head that ships.

Each head's run dir is --out/<label>: its losses and, every
--snapshot-every steps, a sidecar `mtp-pack` could have written (scored
with `fit dspark eval --mtp-head`, served like any head), with its packed
copy under packed/ when --pack-bits is given. --resume continues from each
head's newest snapshot at its step, so the rows drawn carry on where they
stopped; the optimizer's moments start again (they are not saved: at this
head's size they would be several GB of writes per snapshot).
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any, NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.source.topk_cache import topk_kl
from vqlab.fit import distill_train as dt
from vqlab.fit import dspark, vq_train
from vqlab.fit import dspark_data as data
from vqlab.fit import dspark_drafter as dd
from vqlab.fit.dspark_mtp import CHUNK
from vqlab.mtp import registry

_log = logging.getLogger(__name__)

# DWQ's parameters: every affine linear's scales and biases, experts included
GROUPS = frozenset({vq_train.Group.AFFINE, vq_train.Group.AFFINE_EXPERTS})
# an affine scale's loss is sharp along Adam's sign-like step (distill_train.
# TrainConfig.lr_scale: Qwen3.5-2B, 1e-6 per element cuts the batch KL, 1e-5
# multiplies it), so the default is DWQ's decade
DEFAULT_LR = 1e-6
SCALES, WEIGHTS, ALL = "scales", "weights", "all"       # --train
KL, ACCEPT = "kl", "accept"                             # --loss
# the sampling Chuck's jobs are served with (their calls' meta.sampling): the
# default the acceptance loss shapes the trunk's distribution by
SERVED_TOP_P, SERVED_TOP_K = 0.95, 20


def served_probs(t_lp: mx.array, top_p: float, top_k: int) -> mx.array:
    """Top-k logprobs [..., k] (any order) -> the distribution a sampler
    with these filters draws from, on the same k slots: the smallest set
    reaching `top_p`, cut to the `top_k` most likely, renormalised."""
    lp = t_lp.astype(mx.float32)
    order = mx.argsort(-lp, axis=-1)
    p = mx.take_along_axis(mx.exp(lp), order, axis=-1)
    before = mx.cumsum(p, axis=-1) - p
    keep = (before < top_p) & (mx.arange(p.shape[-1]) < top_k)
    p = mx.where(keep, p, 0.0)
    p = p / mx.sum(p, axis=-1, keepdims=True)
    return mx.take_along_axis(p, mx.argsort(order, axis=-1), axis=-1)


def rejected(z: mx.array, t_idx: mx.array, t_lp: mx.array, top_p: float, top_k: int) -> mx.array:
    """Per anchor, 1 - sum_x min(p'(x), q(x)): the chance the engine's
    rejection sampling turns the head's draft down (module docstring).
    z [A, V] the head's fp32 logits; the trunk's top-k as in topk_kl."""
    q = mx.take_along_axis(mx.softmax(z, axis=-1), t_idx, axis=-1)
    return 1.0 - mx.sum(mx.minimum(mx.stop_gradient(served_probs(t_lp, top_p, top_k)), q), axis=-1)
PACKED_DIR = "packed"                       # a run's --pack-bits copies


class RowLoss(NamedTuple):
    """A row's summed losses over its anchors: the first draft's, and each
    chained draft's (none with no --chain-weight)."""
    first: float
    chained: tuple[float, ...] = ()

    def __add__(self, other: object) -> RowLoss:
        if not isinstance(other, RowLoss):
            return NotImplemented
        both = zip_longest(self.chained, other.chained, fillvalue=0.0)
        return RowLoss(self.first + other.first, tuple(x + y for x, y in both))


class Branch:
    """What the head's layer is handed as its cache for a chunk's chained
    drafts: the committed keys and values, read and never written. Row i of
    the chunk (position `start` + i) may attend the committed rows
    0 .. `start` + i, row i of each chained pass already made, and itself,
    and is rotated to the position after them: for every row at once, what
    appending one row per draft after an anchor, then removing them,
    computes. Each pass through the layer adds its rows for the next."""

    def __init__(self, cache: Any, start: int, rows: int, dtype: mx.Dtype) -> None:
        self.keys, self.values = cache.keys_and_values()
        self.committed, self.start, self.rows, self.dtype = self.keys.shape[2], start, rows, dtype

    @property
    def passes(self) -> int:
        """The chained passes already made."""
        return (self.keys.shape[2] - self.committed) // self.rows

    @property
    def offset(self) -> int:
        return self.start + 1 + self.passes

    @property
    def mask(self) -> mx.array:
        """[rows, committed + (passes + 1) * rows], for the next pass."""
        col = mx.arange(self.keys.shape[2] + self.rows)[None]
        row = mx.arange(self.rows)[:, None]
        own = (col >= self.committed) & ((col - self.committed) % self.rows == row)
        return mx.where((col <= self.start + row) | own, 0.0, -mx.inf).astype(self.dtype)

    def update_and_fetch(self, keys: mx.array,
                         values: mx.array) -> tuple[mx.array, mx.array]:
        self.keys = mx.concatenate([self.keys, keys], axis=2)
        self.values = mx.concatenate([self.values, values], axis=2)
        return self.keys, self.values


class Tuned(nn.Module):
    """A head's tensors as ONE parameter tree, so a gradient and an update
    reach all of them: its layer (`block`), its input projection `fc` (a
    bare array on the head) and its three norms. The modules are the head's
    own; `fc` is copied back onto the head (Arm.sync)."""

    def __init__(self, head) -> None:
        super().__init__()
        self.block = head.block
        self.norm_e, self.norm_h, self.norm_out = head.norm_e, head.norm_h, head.norm_out
        self.fc = head.fc


@dataclass
class Arm:
    """One head being tuned: its fp32 masters, their storage dtypes, its
    optimizer and the recipe its sidecar is saved with."""
    label: str
    head: Any
    tuned: Tuned
    new_cache: Any
    recipe: tuple[int, int, int | None]      # bits, group size, expert bits
    masters: dict[str, mx.array]
    dtypes: dict[str, mx.Dtype]
    opt: Any
    lr: float                                # the rate after warm-up
    pack_bits: int = 0                       # 0: no packed copy of a snapshot
    loss: str = KL
    sampling: tuple[float, int] = (SERVED_TOP_P, SERVED_TOP_K)   # top_p, top_k of --loss accept
    chain: tuple[float, ...] = ()            # the loss weights of drafts 2, 3, ...; (): off

    def anchor_loss(self, trunk: dd.Trunk, hidden: mx.array, t_idx: mx.array,
                    t_lp: mx.array) -> mx.array:
        """The summed --loss of the head's output rows [A, D] against the
        trunk's top-k at the positions that verify them."""
        z = trunk.head(hidden).astype(mx.float32)
        if self.loss == ACCEPT:
            return mx.sum(rejected(z, t_idx, t_lp, *self.sampling))
        return mx.sum(topk_kl(z - mx.logsumexp(z, axis=-1, keepdims=True), t_idx, t_lp))

    @classmethod
    def load(cls, trunk: dd.Trunk, label: str, sidecar: Path, lr: float,
             train: str = SCALES, pack_bits: int = 0) -> Arm:
        from vqlab.mtp.graft import read_sidecar
        from vqlab.mtp.loop import load_mtp_head
        head, spec = load_mtp_head(trunk.text, sidecar)
        _, cfg, bits, gs = read_sidecar(sidecar)
        if train != SCALES and bits:
            raise SystemExit(f"{sidecar}: --train {train} needs an unpacked head "
                             f"(`mtp-pack --bits 0`); this one is packed at {bits} bits")
        tuned = Tuned(head)
        tuned.freeze()
        if train == SCALES:
            vq_train.unfreeze(head.block, GROUPS)
        elif train == WEIGHTS:
            head.block.unfreeze()
        else:
            tuned.unfreeze()
        flat = dict(tree_flatten(tuned.trainable_parameters()))
        masters = {k: v.astype(mx.float32) for k, v in flat.items()}
        mx.eval(masters)
        return cls(label, head, tuned, lambda: spec.make_draft_cache(head.arch),
                   (bits, gs, cfg.get("expert_bits")), masters,
                   {k: v.dtype for k, v in flat.items()}, dt.make_adam(lr, masters),
                   lr, pack_bits)

    def sync(self) -> None:
        """The head's bare `fc` is the parameter tree's (its modules are
        shared, so they need nothing)."""
        self.head.fc = self.tuned.fc

    def store(self, seed: int, step: int) -> None:
        """The masters into the head, each in its storage dtype."""
        self.tuned.update(tree_unflatten(
            [(k, dt.to_storage(v, self.dtypes[k], "stochastic",
                               # keyed by the layer's own path, as before the tree had a
                               # `block.` level: a layer tensor rounds the same in every mode
                               dt.rounding_key(seed, step, k.removeprefix("block."))))
             for k, v in self.masters.items()]))
        self.sync()
        mx.eval(self.tuned.trainable_parameters())

    def save(self, path: Path) -> None:
        """The head as a sidecar at `path`; with pack_bits, also a fresh
        copy of it packed at that width under the run's packed/."""
        bits, gs, expert_bits = self.recipe
        path.parent.mkdir(parents=True, exist_ok=True)
        self.head.save(path, bits, gs, expert_bits)
        if self.pack_bits:
            copy = type(self.head).from_sidecar(self.head.model, self.head.arch, path)
            copy.quantize(bits=self.pack_bits, group_size=registry.PACK_GROUP)
            out = packed(path, self.pack_bits)
            out.parent.mkdir(parents=True, exist_ok=True)
            copy.save(out, self.pack_bits, registry.PACK_GROUP)


def packed(snapshot: Path, bits: int) -> Path:
    """Where a snapshot's --pack-bits copy is kept."""
    return snapshot.parent.parent / PACKED_DIR / f"{snapshot.stem}.q{bits}.safetensors"


def row_grads(arm: Arm, trunk: dd.Trunk, tp: dspark.TrunkPass, ids: np.ndarray,
              a: dspark.Anchors, acc: dict[str, mx.array]) -> RowLoss:
    """The row's summed losses over its anchors, the gradient of
    first + sum(arm.chain * chained) per trainable ADDED into `acc` (fp32;
    one running sum per step, never a second copy): the head over positions
    0 .. the last anchor on one cache, a CHUNK at a time, chunks before the
    completion only filling the cache."""
    head, cache = arm.head, arm.new_cache()
    depth = len(arm.chain)
    # tokens[p] is the token at p+1: what the first draft is fed; draft k+1 is fed p+1+k
    tokens = mx.array(np.append(ids[1:], [0] * depth), dtype=mx.int32)
    n_t = tp.t_idx.shape[0]

    def chunk_loss(h: mx.array, s: int, here: mx.array, rows: mx.array,
                   chained: list[tuple[mx.array, mx.array]]
                   ) -> tuple[mx.array, mx.array, mx.array]:
        arm.sync()          # value_and_grad has just put the traced tensors in the tree
        n = h.shape[1]
        out = head.draft_hidden(h, tokens[None, s:s + n], cache)
        first = arm.anchor_loss(trunk, out[0][here], tp.t_idx[rows], tp.t_lp[rows])
        branch, later = Branch(cache, s, n, out.dtype), [mx.zeros(())] * depth
        for k, (here_k, rows_k) in enumerate(chained, 1):
            out = head.chain_hidden(out, tokens[None, s + k:s + k + n], branch, branch.mask)
            later[k - 1] = arm.anchor_loss(trunk, out[0][here_k], tp.t_idx[rows_k],
                                           tp.t_lp[rows_k])
        total = first + sum(w * x for w, x in zip(arm.chain, later, strict=True))
        return total, first, mx.stack(later) if later else mx.zeros((0,))

    grad = nn.value_and_grad(arm.tuned, chunk_loss)
    total = RowLoss(0.0)
    end = int(a.pos[-1]) + 1
    for s in range(0, end, CHUNK):
        e = min(s + CHUNK, end)
        h = tp.main_h[None, s:e]
        sel = (a.pos >= s) & (a.pos < e)
        if not sel.any():
            head.advance(h, tokens[None, s:e], cache)
            mx.eval(cache.state)
            continue
        # draft k+1 is verified by the trunk's row k further on; the last anchors have none
        valid = [sel & (a.tpos[:, 0] + k < n_t) for k in range(1, depth + 1)]
        chained = [(mx.array(a.pos[v] - s), mx.array(a.tpos[v, 0] + k))
                   for k, v in enumerate(valid, 1) if v.any()]
        here, rows = mx.array(a.pos[sel] - s), mx.array(a.tpos[sel, 0])
        (_, first, later), g = grad(h, s, here, rows, chained)
        for k, v in tree_flatten(g):
            acc[k] = acc[k] + v.astype(mx.float32) if k in acc else v.astype(mx.float32)
        mx.eval(first, later, acc, cache.state)
        total += RowLoss(float(first), tuple(later.tolist()))
    arm.sync()              # the tree holds its own tensors again
    return total


def train(trunk: dd.Trunk, ds: data.Dataset, arms: list[Arm], out: Path, *, max_steps: int,
          accum_rows: int, seed: int, snapshot_every: int, max_request: int,
          warmup_steps: int = 0, start: int = 0) -> None:
    """The loop (module docstring), steps start+1 .. max_steps. Step s's
    rows are distill_train.batch_rows of (seed, s), the rows `fit dspark
    train` would draw; each head's lr (Arm.lr) warms up linearly over
    warmup_steps of THIS call (a resumed run's fresh moments get the same
    ramp)."""
    rows = ds.split(data.TRAIN)
    if not rows:
        raise SystemExit(f"{ds.dir}: no train rows")
    last_layer = (trunk.args.num_hidden_layers - 1,)
    for step in range(start + 1, max_steps + 1):
        loss = {arm.label: RowLoss(0.0) for arm in arms}
        grads: dict[str, dict[str, mx.array]] = {arm.label: {} for arm in arms}
        anchors = 0
        for i in dt.batch_rows(len(rows), accum_rows, seed, step - 1):
            r = rows[int(i)]
            ids, c0 = dspark.clip_request(ds.ids(r), r.completion[0], max_request)
            a = dspark.anchors_of(ids, c0, len(ids), 1)
            tp = dspark.trunk_pass(trunk, ids, c0, last_layer)
            anchors += len(a.pos)
            for arm in arms:
                loss[arm.label] += row_grads(arm, trunk, tp, ids, a, grads[arm.label])
        for arm in arms:
            mean = {k: v / anchors for k, v in grads[arm.label].items()}
            grads[arm.label] = {}
            arm.opt.learning_rate = arm.lr * dt.lr_multiplier(
                step - start, max_steps - start, warmup_steps)
            arm.masters = dt.adam_step(arm.masters, mean, arm.opt)
            arm.store(seed, step)
            run = out / arm.label
            run.mkdir(parents=True, exist_ok=True)
            dt.append_losses(run, [(step, loss[arm.label].first / anchors, None, None)],
                             {"rows": accum_rows, "anchors": anchors,
                              "chained": [x / anchors for x in loss[arm.label].chained]})
            if step == max_steps or step % snapshot_every == 0:
                arm.save(dt.snapshot(run, step))
        _log.info("step %d/%d  anchors %d  %s  peak %.1f GiB", step, max_steps, anchors,
                  "  ".join(f"{k} {v.first / anchors:.4f}" + "".join(
                      f" +{n} {x / anchors:.4f}" for n, x in enumerate(v.chained, 1))
                      for k, v in loss.items()),
                  mx.get_peak_memory() / 2 ** 30)


def labelled(specs: list[str]) -> list[tuple[str, Path]]:
    """`LABEL=PATH` per --head -> [(label, path)], labels distinct."""
    out = []
    for s in specs:
        label, sep, path = s.partition("=")
        if not sep or not label or not path:
            raise SystemExit(f"--head {s!r}: give LABEL=SIDECAR")
        out.append((label, Path(path)))
    if len({label for label, _ in out}) != len(out):
        raise SystemExit("--head: labels must differ")
    return out


def resume_point(out: Path, heads: list[tuple[str, Path]], resume: bool
                 ) -> tuple[list[tuple[str, Path]], int]:
    """(the sidecar each head starts from, the step already done): a fresh
    run's own sidecars at 0 (refused when the run dir holds snapshots);
    with `resume`, every head's newest snapshot, which must be the same
    step for all of them."""
    kept = {label: dt.kept_steps(out / label) for label, _ in heads}
    if not resume:
        if any(kept.values()):
            raise SystemExit(f"{out}: {[k for k, v in kept.items() if v]} already hold "
                             f"snapshots; give a new --out, or --resume")
        return heads, 0
    last = {steps[-1] if steps else 0 for steps in kept.values()}
    if len(last) != 1:
        raise SystemExit(f"{out}: the heads' newest snapshots differ ({kept}); resume them apart")
    start = last.pop()
    return ([(label, dt.snapshot(out / label, start)) for label, _ in heads] if start
            else heads), start


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit mtp-tune", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="the trunk")
    ap.add_argument("--data", required=True, help="a `fit dspark data` dir (its train split)")
    ap.add_argument("--head", nargs="+", required=True, metavar="LABEL=SIDECAR",
                    help="the MTP head sidecars to tune, each to --out/LABEL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, required=True, help="optimizer steps")
    ap.add_argument("--accum-rows", type=int, default=4, help="rows per optimizer step")
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--train", choices=(SCALES, WEIGHTS, ALL), default=SCALES,
                    help="scales: a packed head's affine scales and biases; weights: "
                         "every weight of an unpacked head's layer; all: those, its "
                         "input projection fc and its three norms")
    ap.add_argument("--loss", choices=(KL, ACCEPT), default=KL,
                    help="kl: top-k KL to the trunk; accept: the rejection probability "
                         "against the trunk as served (--top-p, --top-k)")
    ap.add_argument("--top-p", type=float, default=SERVED_TOP_P,
                    help="--loss accept: the nucleus mass the trunk is served with")
    ap.add_argument("--top-k", type=int, default=SERVED_TOP_K,
                    help="--loss accept: the top-k the trunk is served with")
    ap.add_argument("--chain-weight", type=float, nargs="+", default=[], metavar="W",
                    help="also train the chained drafts (the head on its own "
                         "output): the loss weight of the second draft, then of the third")
    ap.add_argument("--pack-bits", type=int, default=0,
                    help="also write each snapshot packed at this many bits (packed/)")
    ap.add_argument("--resume", action="store_true",
                    help="continue each head from its newest snapshot (fresh moments)")
    ap.add_argument("--seed", type=int, default=dspark.DEFAULT_SEED)
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--max-request", type=int, default=dspark.MAX_REQUEST)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = parser().parse_args(argv)
    out = Path(a.out)
    heads = labelled(a.head)
    heads, start = resume_point(out, heads, a.resume)
    trunk = dspark.load_trunk(a.model)
    arms = [dataclasses.replace(Arm.load(trunk, label, path, a.lr, a.train, a.pack_bits),
                                loss=a.loss, sampling=(a.top_p, a.top_k),
                                chain=tuple(a.chain_weight))
            for label, path in heads]
    if start:
        _log.info("resuming at step %d from each head's snapshot; moments start again", start)
    for arm in arms:
        top_p, top_k = arm.sampling
        served = f" (top_p {top_p:g}, top_k {top_k})" if arm.loss == ACCEPT else ""
        _log.info("%s: %d trainable tensors, %.2fM values, loss %s%s", arm.label,
                  len(arm.masters), sum(v.size for v in arm.masters.values()) / 1e6,
                  arm.loss, served)
    train(trunk, data.Dataset(Path(a.data)), arms, out, max_steps=a.max_steps,
          accum_rows=a.accum_rows, seed=a.seed, snapshot_every=a.snapshot_every,
          max_request=a.max_request, warmup_steps=a.warmup_steps, start=start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
