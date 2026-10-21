"""The distillation loop: student logits against a teacher top-k cache.

Adapted from mlx-lm's DWQ loop (mlx_lm/quant/dwq.py): fp32 master copies of
the trainable parameters, cast to each tensor's storage dtype for the
forward; loss = DWQ's tempered top-k KL (topk_cache.topk_kl_tempered); the
canary reports the gate's KL (topk_cache.topk_kl, what `score kl` prints);
Adam with no weight decay, so a parameter that receives no gradient (an
unrouted expert's scales) never moves. The teacher is not resident: its
targets come from the cache.

WHAT IS AND IS NOT EVIDENCE. The training loss and the canary (held-out
self-generated rows, plus any `--canary-cache`) are canaries only; the
verdict is `vqlab kl-ladder` on the exported artifact (E27/E28: a val loss
"aced" on calibration data while the model collapsed out of distribution).
With canary_stop on, a canary rising above its initial value stops the run
and the best canary's parameters are the ones kept.

RESUME. Every `ckpt_every` steps the run dir gets ckpt/step_NNNNNN.safetensors
(fp32 params + optimizer state) and state.json, each written whole (temp +
rename). Re-running the same command resumes from the latest checkpoint;
the data order is a pure function of (seed, step), so a resumed run equals
an uninterrupted one bit for bit.
"""
from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.source import topk_cache
from vqlab.fit import vq_train
from vqlab.util.fs import read_json, write_json_atomic

STATE = "state.json"
CKPT_DIR = "ckpt"
INIT = "init.safetensors"
BEST = "best.safetensors"
FINAL = "final.safetensors"
SNAPSHOT_DIR = "snapshots"     # the tuned params at --snapshot-every steps, kept
FP16_MAX = 65504.0


@dataclass(frozen=True)
class TrainConfig:
    """Everything that decides a run's numbers (a resume must match it)."""
    groups: frozenset[vq_train.Group]
    steps: int = 200
    lr: float = 1e-5
    batch_size: int = 1
    temperature: float = 2.0
    seed: int = 1234
    anchor: float = 0.0          # relative-L2 pull toward the initial values (0: off)
    ckpt_every: int = 50
    eval_every: int = 25
    canary_rows: int = 8         # rows per canary cache
    canary_stop: bool = True
    grad_checkpoint: bool = True
    keep_ckpts: int = 2
    snapshot_every: int = 0      # keep the params every N steps (0: off), for a curve
    prefix: int = 0              # train on each row's first N positions (0: whole rows)

    def as_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["groups"] = sorted(g.value for g in self.groups)
        return d


@dataclass
class State:
    """A run's progress, written beside every checkpoint."""
    step: int = 0
    loss: list = field(default_factory=list)       # [step, tempered top-k KL]
    canary: list = field(default_factory=list)     # [step, [gate KL per cache]]
    best_step: int = 0
    best_canary: float | None = None
    stopped: str | None = None
    done: bool = False


# ---------------------------------------------------------------- params
def flat_trainable(model: nn.Module) -> dict[str, mx.array]:
    return dict(tree_flatten(model.trainable_parameters()))


def apply_params(model: nn.Module, params: dict[str, mx.array], dtypes: dict) -> None:
    """Load fp32 masters into the model, each cast to its storage dtype."""
    model.update(tree_unflatten([(k, v.astype(dtypes[k])) for k, v in params.items()]))


def storage_cast(params: dict[str, mx.array], dtypes: dict) -> dict[str, mx.array]:
    """fp32 masters -> storage dtype, fp16 values clamped to its range first
    (an overflow would store inf)."""
    return {k: (mx.clip(v, -FP16_MAX, FP16_MAX) if dtypes[k] == mx.float16 else v)
            .astype(dtypes[k]) for k, v in params.items()}


def rel_delta(params: dict[str, mx.array], init: dict[str, mx.array]) -> dict[str, float]:
    """Per-tensor ||p - p0|| / ||p0||: the trust-region log (E27/E28 moved
    weights far before collapsing)."""
    out = {}
    for k, v in params.items():
        n0 = float(mx.sqrt(mx.sum(init[k] * init[k])).item()) or 1.0
        out[k] = float(mx.sqrt(mx.sum((v - init[k]) ** 2)).item()) / n0
    return out


# ------------------------------------------------------------------ data
def batch_rows(n_rows: int, batch_size: int, seed: int, step: int) -> np.ndarray:
    """Row ids of batch `step`: epochs of seeded permutations, so the order
    depends on (seed, step) alone and resume needs no data cursor."""
    out = []
    pos = step * batch_size
    while len(out) < batch_size:
        epoch, off = divmod(pos, n_rows)
        perm = np.random.default_rng(seed + epoch).permutation(n_rows)
        take = perm[off:off + batch_size - len(out)]
        out += take.tolist()
        pos += len(take)
    return np.array(out)


@dataclass(frozen=True)
class Targets:
    """A top-k cache loaded for training or a canary."""
    tokens: np.ndarray
    indices: mx.array
    logprobs: mx.array
    meta: dict

    @classmethod
    def load(cls, cache: Path, rows: int | None = None, prefix: int = 0) -> Targets:
        """`rows` caps the row count; `prefix` keeps each row's first `prefix`
        positions only (0: all). A prefix is exact: the teacher's top-k at
        position p saw positions 0..p, which the prefix keeps. A window
        starting later would not (the student would see less context than
        the teacher did)."""
        toks, idx, lp, meta = topk_cache.read(cache)
        n = len(toks) if rows is None else min(rows, len(toks))
        s = toks.shape[1] if not prefix else min(prefix, toks.shape[1])
        return cls(toks[:n, :s], idx[:n, :s], lp[:n, :s], meta)


def canary_kl(model: nn.Module, t: Targets, batch_size: int) -> float:
    """Mean top-k KL (the `score kl` number, topk_cache.topk_kl) over a
    canary cache."""
    tot = n = 0.0
    for s in range(0, len(t.tokens), batch_size):
        lp = topk_cache.forward_logprobs(model, t.tokens[s:s + batch_size])
        kl = topk_cache.topk_kl(lp, t.indices[s:s + batch_size], t.logprobs[s:s + batch_size])
        tot += float(mx.sum(kl).item())
        n += kl.size
    return tot / n


# ----------------------------------------------------------- checkpoints
def save_tensors(path: Path, tensors: dict[str, mx.array]) -> None:
    """Write a safetensors file whole: a reader sees the old one or the new."""
    tmp = path.with_name(f"{path.stem}.partial.safetensors")   # mlx keeps this suffix
    mx.save_safetensors(str(tmp), tensors)
    tmp.replace(path)


def snapshot(run: Path, step: int) -> Path:
    """Where the tuned params of `step` are kept (`snapshot_every`): small
    (only the trainable tensors), never pruned, exportable at any time."""
    return run / SNAPSHOT_DIR / f"step_{step:06d}.safetensors"


def pack_page(params: dict[str, mx.array], opt: optim.Optimizer) -> dict[str, mx.array]:
    """fp32 params and optimizer state as one flat tensor dict (p:/o: keys):
    the checkpoint format, whole-run here and per layer in stream_train."""
    tensors = {f"p:{k}": v for k, v in params.items()}
    tensors.update({f"o:{k}": v for k, v in tree_flatten(opt.state)})
    return tensors


def unpack_page(tensors: dict[str, mx.array]) -> tuple[dict[str, mx.array], dict]:
    """pack_page's inverse -> (fp32 params, optimizer state tree)."""
    params = {k[2:]: v for k, v in tensors.items() if k.startswith("p:")}
    return params, tree_unflatten([(k[2:], v) for k, v in tensors.items()
                                   if k.startswith("o:")])


def save_checkpoint(run: Path, state: State, params: dict, opt: optim.Optimizer,
                    keep: int) -> None:
    ck = run / CKPT_DIR
    ck.mkdir(exist_ok=True)
    save_tensors(ck / f"step_{state.step:06d}.safetensors", pack_page(params, opt))
    write_json_atomic(run / STATE, dataclasses.asdict(state))
    for old in sorted(ck.glob("step_*.safetensors"))[:-keep]:
        old.unlink()


def load_checkpoint(run: Path) -> tuple[State, dict, dict] | None:
    """(state, fp32 params, optimizer state) of the latest checkpoint, or None."""
    cks = sorted((run / CKPT_DIR).glob("step_*.safetensors"))
    if not cks or not (run / STATE).exists():
        return None
    st = State(**read_json(run / STATE))
    t = mx.load(str(cks[-1]))
    step = int(cks[-1].stem.split("_")[1])
    if step != st.step:
        raise SystemExit(f"{run}: state.json is at step {st.step} but the latest "
                         f"checkpoint is step {step}; refusing an ambiguous resume")
    params, opt_state = unpack_page(t)
    return st, params, opt_state


# ------------------------------------------------------------------ loop
def _start(model: nn.Module, run: Path, cfg: TrainConfig, log: Callable[..., None]):
    """Unfreeze the groups and load or create the run's starting point ->
    (state, fp32 params, fp32 initial values, storage dtypes, optimizer)."""
    if not vq_train.unfreeze(model, cfg.groups):
        raise SystemExit("REFUSED: the selected groups match no parameter in this model")
    base = flat_trainable(model)
    dtypes = {k: v.dtype for k, v in base.items()}
    if (run / INIT).exists():
        init = dict(mx.load(str(run / INIT)))
    else:
        init = {k: v.astype(mx.float32) for k, v in base.items()}
        save_tensors(run / INIT, init)
    opt = optim.Adam(learning_rate=cfg.lr)
    resumed = load_checkpoint(run)
    if resumed is None:
        state, params = State(), dict(init)
        opt.init(tree_unflatten(list(params.items())))
    else:
        state, params, opt.state = resumed
        state.done = False
        log(f"resuming at step {state.step}")
    log(f"{len(params)} trainable tensors, "
        f"{sum(v.size for v in params.values()) / 1e6:.2f}M parameters "
        f"({', '.join(sorted(g.value for g in cfg.groups))})")
    return state, params, init, dtypes, opt


def _loss(model: nn.Module, cfg: TrainConfig, init: dict, dtypes: dict):
    """loss(params tree, tokens, teacher indices, teacher logprobs): mean
    top-k KL at T, plus the optional relative-L2 anchor to the initial values."""
    def loss_fn(tree, x, t_idx, t_lp):
        apply_params(model, dict(tree_flatten(tree)), dtypes)
        loss = mx.mean(topk_cache.topk_kl_tempered(model(x), t_idx, t_lp, cfg.temperature))
        if cfg.anchor:
            loss = loss + cfg.anchor * sum(
                mx.sum((v - init[k]) ** 2) / mx.maximum(mx.sum(init[k] ** 2), 1e-12)
                for k, v in tree_flatten(tree))
        return loss
    return loss_fn


def train(model: nn.Module, targets: Targets, run: Path, cfg: TrainConfig,
          canaries: Sequence[Targets], log: Callable[..., None]) -> State:
    """Train `model`'s selected groups against `targets` into `run` (resuming
    from its latest checkpoint), write final.safetensors (fp32, the params
    export reads) and return the final state."""
    run = Path(run)
    state, params, init, dtypes, opt = _start(model, run, cfg, log)
    grad_fn = mx.value_and_grad(_loss(model, cfg, init, dtypes))

    def evaluate() -> list[float]:
        apply_params(model, params, dtypes)
        return [canary_kl(model, c, cfg.batch_size) for c in canaries]

    with vq_train.train_graph(model, cfg.grad_checkpoint):
        if not state.canary and canaries:
            state.canary.append([0, evaluate()])
            state.best_canary = sum(state.canary[0][1])
            save_tensors(run / BEST, params)
            log(f"canary step 0: {_fmt(state.canary[0][1])}")
        t0 = time.time()
        while state.step < cfg.steps and state.stopped is None:
            rows = batch_rows(len(targets.tokens), cfg.batch_size, cfg.seed, state.step)
            tree = tree_unflatten(list(params.items()))
            loss, grads = grad_fn(tree, mx.array(targets.tokens[rows]),
                                  targets.indices[mx.array(rows)],
                                  targets.logprobs[mx.array(rows)])
            params = dict(tree_flatten(opt.apply_gradients(grads, tree)))
            mx.eval(loss, params, opt.state)
            state.step += 1
            state.loss.append([state.step, float(loss.item())])
            last = state.step == cfg.steps
            if state.step % 10 == 0 or last:
                log(f"step {state.step}/{cfg.steps} loss {loss.item():.5f} "
                    f"({(time.time() - t0) / state.step:.2f}s/step, peak "
                    f"{mx.get_peak_memory() / 2**30:.1f}G)")
            if canaries and (state.step % cfg.eval_every == 0 or last):
                _canary_step(state, evaluate(), params, init, run, cfg, log)
            if cfg.snapshot_every and state.step % cfg.snapshot_every == 0:
                (run / SNAPSHOT_DIR).mkdir(exist_ok=True)
                save_tensors(snapshot(run, state.step), params)
            if state.step % cfg.ckpt_every == 0 or last or state.stopped is not None:
                save_checkpoint(run, state, params, opt, cfg.keep_ckpts)
    save_tensors(run / FINAL, dict(mx.load(str(run / BEST))) if state.stopped else params)
    state.done = True
    write_json_atomic(run / STATE, dataclasses.asdict(state))
    log(f"TRAIN-DONE at step {state.step}"
        + (f" (stopped: {state.stopped}; kept step {state.best_step})" if state.stopped else ""))
    return state


def _canary_step(state: State, kls: list[float], params: dict, init: dict, run: Path,
                 cfg: TrainConfig, log: Callable[..., None]) -> None:
    """Record a canary; keep the best params; stop when it rises above step 0."""
    state.canary.append([state.step, kls])
    total = sum(kls)
    if state.best_canary is None or total < state.best_canary:
        state.best_canary, state.best_step = total, state.step
        save_tensors(run / BEST, params)
    drift = rel_delta(params, init)
    log(f"canary step {state.step}: {_fmt(kls)}; max rel delta "
        f"{max(drift.values()):.2e} ({max(drift, key=drift.get)})")
    if cfg.canary_stop and total > sum(state.canary[0][1]):
        state.stopped = f"canary rose above its step-0 value at step {state.step}"


def _fmt(kls: Sequence[float]) -> str:
    return ", ".join(f"{1000 * k:.3f}" for k in kls) + " mnats"
