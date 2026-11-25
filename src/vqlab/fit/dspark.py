"""`vqlab fit dspark data|train|eval`: train a DSpark block drafter for a
qwen3_5_moe trunk on the trunk's own agent calls (lab/docs plan of
2026-11-22; the drafter and its sidecar layout: fit/dspark_drafter.py).

    data   `chuck export calls` JSONL (--calls), or a `fit distill
           generate` answer file and its prompt file (--answers --prompts),
           -> token rows under --out (fit/dspark_data.py): ids, completion
           span, span kinds, run id, model, train/valid split by run id.
           CPU, tokenizer only.
    train  per row: the frozen trunk's no-grad forward over
           the request (clipped to its last --max-request tokens) + the
           completion, capturing the target layers' outputs and its top-64
           at completion positions (nothing written to disk), then the
           drafter's loss over every completion anchor in groups of
           --anchor-group, gradients summed over the row; one Adam step
           per --accum-rows consecutive rows on the gradient of the mean
           loss per anchor over all of them (anchor-weighted, so its scale
           does not depend on N). Every step count (--max-steps,
           --warmup-steps, --ckpt-every, --snapshot-every, the lr schedule)
           is OPTIMIZER steps; --epochs E is ceil(E x rows / N) of them.
           Checkpoints (fp32 params + Adam, distill_train.WholeCheckpointer)
           every --ckpt-every steps, --resume continues from the newest
           (with a new --epochs / --max-steps too when the lr is constant);
           sidecar snapshots in the mtp-dspark-init layout (trained=true,
           the step) every --snapshot-every steps. --stages and
           --target-norm shape the drafter (sidecar `dspark_num_stages`,
           `dspark_target_norm`).
    eval   each snapshot, offline on held-out rows: per-depth greedy
           agreement with the trunk's argmax and mean accepted run length
           beside its ceiling (a drafter that always drafts the argmax),
           overall and by the span kind of the first drafted token. An
           MTP head (--mtp-head) is scored on the same rows at block 1.

Positions: the trunk's logits at position q predict token q+1. An anchor p
is a committed position whose next token t_{p+1} is known (the bonus token),
p in [c0-1, c1-3] for a completion [c0, c1); draft k predicts t_{p+2+k}
against the trunk's distribution at q = p+1+k, valid while q <= c1-2.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.fit import distill_train as dt
from vqlab.fit import dspark_data as data
from vqlab.fit import dspark_drafter as dd
from vqlab.mtp import dspark_sidecar as init
from vqlab.util.fs import read_json, write_json_atomic

_log = logging.getLogger(__name__)

DEFAULT_SEED = 1234                 # lab rule: nothing random unless asked
MAX_REQUEST = 8192                  # plan: the request clipped to its last 8k tokens
# anchors per drafter forward: 64 x K=8 x V=248k fp32 logits ~0.5 GB
ANCHOR_GROUP = 64
RUN_JSON = "dspark_run.json"
LENGTH = ("epochs", "max_steps")   # the config fields that only say how long a run is
RUN_SCHEMA = "vqlab.dspark.run/1"
INIT = "init.safetensors"           # the seeded mtp-dspark-init sidecar the run starts from


# ---------------------------------------------------------------- anchors

class Anchors(NamedTuple):
    """Every anchor of one completion (module docstring), row-local."""
    pos: np.ndarray        # [A] p
    first: np.ndarray      # [A] t_{p+1}
    prev: np.ndarray       # [A, K] id_k = t_{p+1+k} (teacher forcing)
    tpos: np.ndarray       # [A, K] row of the trunk top-k array (q - (c0 - 1))
    valid: np.ndarray      # [A, K] float32


def anchors_of(ids: np.ndarray, c0: int, c1: int, block: int) -> Anchors:
    """The anchors of completion [c0, c1) of `ids`: only completion
    positions are drafted or scored (the request is prefilled)."""
    p = np.arange(c0 - 1, c1 - 2)
    q = p[:, None] + 1 + np.arange(block)[None, :]
    valid = q <= c1 - 2
    return Anchors(p, ids[p + 1], ids[np.minimum(q, len(ids) - 1)],
                   np.minimum(q, c1 - 2) - (c0 - 1), valid.astype(np.float32))


def clip_request(ids: np.ndarray, c0: int, max_request: int) -> tuple[np.ndarray, int]:
    """The row with its request clipped to its last `max_request` tokens
    -> (ids, the completion's start in them)."""
    cut = max(0, c0 - max_request)
    return ids[cut:], c0 - cut


# ---------------------------------------------------------------- trunk

class TrunkPass(NamedTuple):
    """One row's frozen-trunk outputs."""
    main_h: mx.array       # [S, n*D] the target layers' outputs
    t_idx: mx.array        # [c1 - c0, top_k] top-k at positions c0-1 .. c1-2
    t_lp: mx.array


def trunk_pass(trunk: dd.Trunk, ids: np.ndarray, c0: int, targets: tuple[int, ...],
               top_k: int = dd.TOP_K) -> TrunkPass:
    """The no-grad trunk forward over `ids` (mtp/capture.py taps), its
    full-vocab logprobs only at the completion positions, a slice at a time
    (topk_cache.logprob_slices), reduced to the top-k."""
    from vqlab.core.source.topk_cache import logprob_slices, slice_topk
    from vqlab.mtp.capture import capture_input
    with contextlib.ExitStack() as stack:
        gets = [stack.enter_context(capture_input(trunk.core, p))
                for p in trunk.capture_paths(targets)]
        h = trunk.core(mx.array(ids[None], dtype=mx.int32))
        main_h = mx.concatenate([g() for g in gets], axis=-1)[0]
    mx.eval(h, main_h)
    hc = h[:, c0 - 1:len(ids) - 1]
    idx, lp = [], []
    for _, z in logprob_slices(trunk.head(hc)):
        i, t = slice_topk(z, top_k)
        idx.append(i[0])
        lp.append(t[0].astype(mx.float16))
        mx.eval(idx[-1], lp[-1])
    out = TrunkPass(mx.stop_gradient(main_h), mx.concatenate(idx), mx.concatenate(lp))
    mx.eval(out)
    return out


def groups(window: int, tp: TrunkPass, a: Anchors, size: int) -> list[dd.Batch]:
    """The anchors in contiguous groups of `size`, each with the ONE main_h
    slice its windows share (dd.context_mask): from the first anchor's
    window start to the last anchor."""
    out = []
    for g in range(0, len(a.pos), size):
        sl = slice(g, g + size)
        lo, hi = int(a.pos[sl][0]), int(a.pos[sl][-1])
        start = max(0, lo - window + 1)
        tpos = mx.array(a.tpos[sl])
        out.append(dd.Batch(tp.main_h[start:hi + 1], start, mx.array(a.pos[sl], dtype=mx.int32),
                            mx.array(a.first[sl]), mx.array(a.prev[sl]),
                            tp.t_idx[tpos], tp.t_lp[tpos], mx.array(a.valid[sl])))
    return out


# ---------------------------------------------------------------- train

@dataclass(frozen=True)
class TrainConfig:
    """What a run is; run.json holds it and --resume refuses a change (but
    LENGTH's, check_run)."""
    model: str
    data: str
    seed: int = DEFAULT_SEED
    lr: float = 1e-4
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    epochs: int = 1
    accum_rows: int = 1
    max_steps: int | None = None
    max_request: int = MAX_REQUEST
    anchor_group: int = ANCHOR_GROUP
    conf_weight: float = 1.0
    window: int = init.DEFAULT_WINDOW
    target_layers: tuple[int, ...] = init.DEFAULT_TARGET_LAYERS
    stages: int = init.DEFAULT_STAGES
    target_norm: bool = False
    warm_start: str | None = None
    models: tuple[str, ...] = ()
    ckpt_every: int = 50
    snapshot_every: int = 200

    def steps(self, n_rows: int) -> int:
        """Optimizer steps of the run: --max-steps, else enough to draw
        --epochs x n_rows rows at accum_rows per step."""
        if self.max_steps is not None:
            return self.max_steps
        return -(-self.epochs * n_rows // self.accum_rows)


class DrafterState:
    """The run's resumable state for distill_train.WholeCheckpointer: the
    drafter's fp32 params and its Adam state (no codes)."""
    code_log_ahead = 0

    def __init__(self, drafter: dd.Drafter, opt) -> None:
        self.drafter, self.opt = drafter, opt

    def params(self) -> dict[str, mx.array]:
        return dict(tree_flatten(self.drafter.parameters()))

    def opt_state(self) -> dict:
        return self.opt.state

    def codes(self) -> dict[str, mx.array]:
        return {}

    def restore(self, params: dict[str, mx.array], opt_state: dict, _step: int,
                _codes: dict[str, mx.array]) -> None:
        self.drafter.update(tree_unflatten(list(params.items())))
        self.opt.state = opt_state
        mx.eval(self.drafter.parameters(), self.opt.state)


def row_step(drafter: dd.Drafter, trunk: dd.Trunk, batches: list[dd.Batch],
             conf_weight: float, acc: dict[str, mx.array]) -> tuple[float, int]:
    """Add a row's summed loss gradient over its anchor groups into `acc`
    (one flat tree for the whole optimizer step, no per-row copy) ->
    (the row's summed loss, its anchors)."""
    vg = nn.value_and_grad(drafter, lambda b: dd.loss_sum(drafter, trunk, b, conf_weight))
    total = 0.0
    for b in batches:
        loss, g = vg(b)  # type: ignore[misc]
        dt.accumulate(acc, dict(tree_flatten(g)), 1.0)
        total += float(loss.item())
    return total, sum(int(b.anchors.shape[0]) for b in batches)


def row_batches(trunk: dd.Trunk, drafter: dd.Drafter, ds: data.Dataset, r: data.Row,
                cfg: TrainConfig) -> list[dd.Batch]:
    """A train row's anchor groups, from the trunk's no-grad pass over it."""
    ids, c0 = clip_request(ds.ids(r), r.completion[0], cfg.max_request)
    tp = trunk_pass(trunk, ids, c0, drafter.target_layers)
    return groups(drafter.window, tp, anchors_of(ids, c0, len(ids), drafter.block_size),
                  cfg.anchor_group)


def new_drafter(trunk: dd.Trunk, run: Path, cfg: TrainConfig) -> tuple[dd.Drafter, dict]:
    """The run's drafter from its init sidecar, warm-started -> (drafter,
    the init file's dtypes and metadata)."""
    tensors, meta = dd.read_sidecar(run / INIT)
    spec = dd.Spec.of(meta)
    if (spec.n_stages, spec.target_norm) != (cfg.stages, cfg.target_norm):
        raise SystemExit(f"{run / INIT}: {spec.n_stages} stages, target_norm "
                         f"{spec.target_norm}; the run says {cfg.stages}, {cfg.target_norm}")
    drafter = dd.Drafter(trunk, spec)
    dd.load_into(drafter, tensors)
    dd.warm_start(drafter, dd.mtp_attention(Path(cfg.warm_start)) if cfg.warm_start else None)
    mx.eval(drafter.parameters())
    return drafter, {"dtypes": {k: v.dtype for k, v in tensors.items()}, "meta": meta}


def check_run(run: Path, cfg: TrainConfig, resume: bool) -> None:
    """Write run.json on a new run; on --resume refuse a different config
    (a constant-lr run's length may change, and run.json then records it),
    and without it refuse a run that already took steps."""
    f = run / RUN_JSON
    # through JSON once, so tuples compare as the lists run.json holds
    rec = json.loads(json.dumps({"schema": RUN_SCHEMA, **dataclasses.asdict(cfg)}))
    if f.exists():
        if not resume and (dt.State.read(run) or dt.State()).step:
            raise SystemExit(f"{run}: a run is there; give --resume or a new --out")
        # a field added since the run was written holds its default there
        added = {fl.name: fl.default for fl in dataclasses.fields(cfg)
                 if fl.default is not dataclasses.MISSING}
        old = json.loads(json.dumps(added)) | read_json(f)
        diff = sorted(k for k in rec if old.get(k) != rec[k])
        # a constant-lr run may resume at another length: no step's lr depends on it
        if diff and set(diff) <= set(LENGTH) and rec["lr_schedule"] == "constant":
            write_json_atomic(f, rec)
        elif diff:
            raise SystemExit(f"{run}: --resume with a different config ({', '.join(diff)})")
        return
    write_json_atomic(f, rec)


def train(trunk: dd.Trunk, ds: data.Dataset, run: Path, cfg: TrainConfig) -> dt.State:
    """The loop (module docstring). Step s's rows are distill_train.batch_rows
    of (seed, s) at accum_rows per batch, so a resumed run (checkpoints fall
    on optimizer steps) draws exactly the rows it would have."""
    drafter, info = new_drafter(trunk, run, cfg)
    opt = dt.make_adam(cfg.lr, dict(tree_flatten(drafter.parameters())))
    ckpt = dt.WholeCheckpointer(run, DrafterState(drafter, opt))
    state = ckpt.resume()
    dt.trim_log(run, state.step)
    rows = ds.split(data.TRAIN, cfg.models)
    if not rows:
        raise SystemExit(f"{ds.dir}: no train rows (models {list(cfg.models) or 'any'})")
    total = cfg.steps(len(rows))
    for step in range(state.step, total):
        acc: dict[str, mx.array] = {}
        loss_sum, anchors = 0.0, 0
        for i in dt.batch_rows(len(rows), cfg.accum_rows, cfg.seed, step):
            ls, n = row_step(drafter, trunk, row_batches(trunk, drafter, ds, rows[int(i)], cfg),
                             cfg.conf_weight, acc)
            loss_sum, anchors = loss_sum + ls, anchors + n
        loss, grads = loss_sum / anchors, {k: v / anchors for k, v in acc.items()}
        del acc
        opt.learning_rate = cfg.lr * dt.lr_multiplier(step + 1, total, cfg.warmup_steps,
                                                      cfg.lr_schedule)
        params = dt.adam_step(dict(tree_flatten(drafter.parameters())), grads, opt)
        drafter.update(tree_unflatten(list(params.items())))
        dt.append_losses(run, [(step + 1, loss, None, None)],
                         {"rows": cfg.accum_rows, "anchors": anchors})
        state = dataclasses.replace(state, step=step + 1, last_loss=loss,
                                    done=step + 1 == total)
        _log.info("step %d/%d  loss %.4f  rows %d  anchors %d", step + 1, total, loss,
                  cfg.accum_rows, anchors)
        last = step + 1 == total
        if last or (step + 1) % cfg.snapshot_every == 0:
            dd.save_sidecar(dt.snapshot(run, step + 1), params, info["dtypes"],
                            dd.trained_metadata(info["meta"], step + 1, cfg.warm_start))
        if last or (step + 1) % cfg.ckpt_every == 0:
            ckpt.save(state)
    return state


# ---------------------------------------------------------------- eval

def accepted_runs(drafted: np.ndarray, top1: np.ndarray, nxt: np.ndarray,
                  valid: np.ndarray) -> np.ndarray:
    """Greedy accepted run per anchor: depth k is accepted while the draft
    equals the trunk's argmax, and the run also stops after a depth whose
    argmax is not the row's real next token (past it the trunk's targets
    were conditioned on a different prefix). `drafted` = `top1` gives the
    metric's ceiling: the run of a drafter that always drafts the argmax."""
    match = (drafted == top1) & (valid > 0)
    ctx = top1 == nxt
    run = np.zeros(len(drafted), np.int64)
    alive = np.ones(len(drafted), bool)
    for k in range(drafted.shape[1]):
        alive &= match[:, k]
        run += alive
        alive &= ctx[:, k]
    return run


class RowEval(NamedTuple):
    match: np.ndarray      # [A, K] draft == trunk argmax
    valid: np.ndarray      # [A, K]
    runs: np.ndarray       # [A]
    ceiling: np.ndarray    # [A] the runs of a drafter that drafts the trunk's argmax
    kind: np.ndarray       # [A] span kind of the first drafted token


def eval_row(drafter: dd.Scored, trunk: dd.Trunk, ids: np.ndarray, kinds: np.ndarray,
             c0: int, group: int, stride: int = 1) -> RowEval:
    """One held-out row's greedy drafts at every `stride`-th anchor."""
    a = anchors_of(ids, c0, len(ids), drafter.block_size)
    a = Anchors(*(x[::stride] for x in a))
    tp = trunk_pass(trunk, ids, c0, drafter.target_layers)
    if isinstance(drafter, dd.RowDrafter):
        d = np.array(drafter.draft_row(trunk, tp.main_h, ids, a.pos))
    else:
        d = np.concatenate([np.array(drafter.draft(trunk, b))
                            for b in groups(drafter.window, tp, a, group)])
    top1 = np.array(dd.trunk_top1(tp.t_idx[mx.array(a.tpos)], tp.t_lp[mx.array(a.tpos)]))
    q = a.pos[:, None] + 2 + np.arange(d.shape[1])[None, :]
    nxt = ids[np.minimum(q, len(ids) - 1)]
    return RowEval((d == top1) & (a.valid > 0), a.valid, accepted_runs(d, top1, nxt, a.valid),
                   accepted_runs(top1, top1, nxt, a.valid),
                   kinds[np.minimum(a.pos + 2, len(ids) - 1)])


def summarize(evals: list[RowEval]) -> dict:
    """Per-depth agreement, mean accepted run, its ceiling at this block
    size (RowEval.ceiling) and anchors, overall and per span kind of the
    first drafted token."""
    if not evals:
        return {}
    match, valid = (np.concatenate([getattr(e, f) for e in evals]) for f in ("match", "valid"))
    runs, ceiling, kind = (np.concatenate([getattr(e, f) for e in evals])
                           for f in ("runs", "ceiling", "kind"))

    def one(sel: np.ndarray) -> dict:
        v = valid[sel].sum(axis=0)
        return {"anchors": int(sel.sum()), "mean_run": float(runs[sel].mean()),
                "ceiling_run": float(ceiling[sel].mean()),
                "per_depth": [round(float(m / n), 4) if n else None
                              for m, n in zip(match[sel].sum(axis=0), v, strict=True)]}
    out = {"all": one(np.ones(len(runs), bool))}
    for k in np.unique(kind):
        out[data.Span(int(k)).name.lower()] = one(kind == k)
    return out


class EvalSet(NamedTuple):
    """The held-out rows every drafter is scored on, and how."""
    ds: data.Dataset
    rows: list[data.Row]
    max_request: int
    group: int
    stride: int


def score(drafter: dd.Scored, trunk: dd.Trunk, ev: EvalSet) -> dict:
    """summarize(eval_row) of one drafter over the held-out rows."""
    evals = []
    for r in ev.rows:
        full = ev.ds.ids(r)
        ids, c0 = clip_request(full, r.completion[0], ev.max_request)
        kinds = ev.ds.kinds(r)[len(full) - len(ids):]
        evals.append(eval_row(drafter, trunk, ids, kinds, c0, ev.group, ev.stride))
    return summarize(evals)


# ---------------------------------------------------------------- CLI

def load_trunk(model: str):
    from vqlab.family.model_loader import load_artifact
    # FINDINGS IV.1: read on the CPU stream, evaluated inside
    with mx.stream(mx.cpu):  # type: ignore[arg-type]
        m, _ = load_artifact(model, lazy=True)
        mx.eval(m.parameters())
    m.freeze()
    return dd.Trunk.of(m)


def _guard(model: str, drafter_bytes: int, force: bool) -> None:
    """The memory preflight: trunk bytes + `drafter_bytes` + one anchor
    group's fp32 logits and their gradient (x3)."""
    from vqlab.core.artifacts.artifact import Artifact, text_config
    from vqlab.core.box import memory
    art = Artifact.open(model)
    V = text_config(art.config)["vocab_size"]
    logits = 3 * 4 * ANCHOR_GROUP * init.DEFAULT_BLOCK_SIZE * V
    memory.guard(art.size() + drafter_bytes + logits, "fit dspark", force, _log.info)


def train_bytes(model: str, n_targets: int, stages: int = init.DEFAULT_STAGES) -> int:
    """The drafter's fp32 params, ONE accumulated gradient tree (whatever
    --accum-rows is) and two Adam moments (16 B/param;
    ~0.27 B params at the 35B shape)."""
    from vqlab.core.artifacts.artifact import Artifact, text_config
    cfg = text_config(Artifact.open(model).config)
    D, V = cfg["hidden_size"], cfg["vocab_size"]
    # a stage: ~7 D^2 of attention at the 35B shape (gated q 4D, o 2D, k/v D/4) + the SwiGLU
    layers = stages * (7 * D * D + 3 * init.DEFAULT_INTERMEDIATE * D)
    return 16 * (layers + n_targets * D * D + 2 * V * init.DEFAULT_MARKOV_RANK)


def cmd_data(a: argparse.Namespace) -> int:
    if bool(a.calls) == bool(a.answers) or bool(a.answers) != bool(a.prompts):
        raise SystemExit("give --calls, or --answers with --prompts")
    from transformers import AutoTokenizer  # CPU only: no model is loaded

    from vqlab import config
    out = Path(a.out)
    config.require_storage(out.parent)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    holdout = frozenset(Path(a.holdout_runs).read_text().split()) if a.holdout_runs else frozenset()
    models = tuple(a.models or ())
    if a.calls:
        examples = data.call_examples(tok, data.read_calls(map(Path, a.calls)), models)
    else:
        answers, prompts = Path(a.answers), Path(a.prompts)
        holdout |= data.held_out_prompts(prompts)
        examples = data.answer_examples(tok, answers, prompts, models)
    done = data.write(examples, out, holdout, models, a.holdout_frac)
    print(f"{out}: {done.rows} rows, {done.tokens} tokens; skipped {dict(done.skipped or {})}")
    print(json.dumps(read_json(out / data.DATA)["splits"]))
    return 0


def _config(a: argparse.Namespace) -> TrainConfig:
    if a.accum_rows < 1:
        raise SystemExit(f"--accum-rows {a.accum_rows}: give at least 1")
    return TrainConfig(model=a.model, data=a.data, seed=a.seed, lr=a.lr,
                       lr_schedule=a.lr_schedule, warmup_steps=a.warmup_steps, epochs=a.epochs,
                       accum_rows=a.accum_rows,
                       max_steps=a.max_steps, max_request=a.max_request,
                       anchor_group=a.anchor_group, conf_weight=a.conf_weight, window=a.window,
                       target_layers=tuple(int(t) for t in a.target_layers.split(",")),
                       stages=a.stages, target_norm=a.target_norm,
                       warm_start=a.mtp_head, models=tuple(a.models or ()),
                       ckpt_every=a.ckpt_every, snapshot_every=a.snapshot_every)


def cmd_train(a: argparse.Namespace) -> int:
    from vqlab import config
    cfg = _config(a)
    run = Path(a.out)
    config.require_storage(run.parent)
    run.mkdir(parents=True, exist_ok=True)
    check_run(run, cfg, a.resume)
    dd.init_sidecar(Path(cfg.model), run / INIT, cfg.seed, init.DEFAULT_BLOCK_SIZE,
                    cfg.target_layers, cfg.window, stages=cfg.stages,
                    target_norm=cfg.target_norm)
    _guard(cfg.model, train_bytes(cfg.model, len(cfg.target_layers), cfg.stages),
           a.force_memory)
    mx.random.seed(cfg.seed)
    state = train(load_trunk(cfg.model), data.Dataset(Path(cfg.data)), run, cfg)
    print(f"{run}: step {state.step}, loss {state.last_loss}; snapshots "
          f"{dt.kept_steps(run)}")
    return 0


def eval_targets(a: argparse.Namespace) -> list[tuple[str, Path, str]]:
    """(label, path, kind) of every drafter `eval` scores: each run's kept
    snapshots (or --steps), each --sidecar, each --qwen3-dspark head, each
    --mtp-head (the one-token drafter of fit/dspark_mtp.py)."""
    out = []
    for run in map(Path, a.run or ()):
        steps = [int(s) for s in a.steps.split(",")] if a.steps else dt.kept_steps(run)
        out += [(f"{run.name}@{st}", dt.snapshot(run, st), "sidecar") for st in steps]
    out += [(Path(f).name, Path(f), "sidecar") for f in a.sidecar or ()]
    out += [(Path(d).name, Path(d), "qwen3") for d in a.qwen3_dspark or ()]
    out += [(Path(f).name, Path(f), "mtp") for f in a.mtp_head or ()]
    if not out:
        raise SystemExit("give --run, --sidecar, --qwen3-dspark or --mtp-head")
    labels = [label for label, _, _ in out]
    twice = sorted({label for label in labels if labels.count(label) > 1})
    if twice:     # the report is keyed by label: a second one would replace the first
        raise SystemExit(f"two drafters share the label {twice}: score them in separate "
                         f"runs, or name the files apart")
    return out


def load_drafter(trunk: dd.Trunk, path: Path, kind: str) -> dd.Scored:
    if kind == "qwen3":
        from vqlab.fit.dspark_qwen3 import Qwen3DSpark
        return Qwen3DSpark.load(path)
    if kind == "mtp":
        from vqlab.fit.dspark_mtp import MtpDrafter
        return MtpDrafter.load(trunk, path)
    return dd.from_sidecar(trunk, path)


def cmd_eval(a: argparse.Namespace) -> int:
    targets = eval_targets(a)
    # one drafter resident at a time, a sidecar's bf16 bytes held as fp32
    biggest = max(2 * (p if p.is_file() else p / "model.safetensors").stat().st_size
                  for _, p, _ in targets)
    _guard(a.model, biggest, a.force_memory)
    trunk = load_trunk(a.model)
    ds = data.Dataset(Path(a.data))
    ev = EvalSet(ds, ds.split(data.VALID, tuple(a.models or ()))[:a.rows], a.max_request,
                 a.anchor_group, a.stride)
    report: dict = {"model": a.model, "data": a.data, "rows": len(ev.rows),
                    "stride": a.stride, "drafters": {}}
    for label, path, kind in targets:
        report["drafters"][label] = {"path": str(path), "kind": kind,
                                     **score(load_drafter(trunk, path, kind), trunk, ev)}
    write_json_atomic(Path(a.json_out), report)
    print(f"{len(ev.rows)} held-out rows, every {a.stride}. anchor")
    for label, s in report["drafters"].items():
        for kind, v in s.items():
            if isinstance(v, dict):
                print(f"{label:<28} {kind:<12} anchors {v['anchors']:>7}  mean run "
                      f"{v['mean_run']:.3f} of {v['ceiling_run']:.3f}  per depth "
                      f"{v['per_depth']}")
    return 0


def _train_args(t: argparse.ArgumentParser) -> None:
    t.add_argument("--model", required=True, help="the trunk artifact (its embed + lm_head too)")
    t.add_argument("--data", required=True, help="a `fit dspark data` dir")
    t.add_argument("--out", required=True, help="the run dir (configured storage)")
    t.add_argument("--resume", action="store_true", help="continue the run in --out")
    t.add_argument("--seed", type=int, default=DEFAULT_SEED, help="init bytes and row order")
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--lr-schedule", choices=dt.LR_SCHEDULES, default="constant")
    t.add_argument("--warmup-steps", type=int, default=0)
    t.add_argument("--epochs", type=int, default=1, help="passes over the train rows")
    t.add_argument("--accum-rows", type=int, default=1,
                   help="rows per optimizer step (every step count counts optimizer steps)")
    t.add_argument("--max-steps", type=int,
                   help="optimizer steps (default: ceil(--epochs x rows / --accum-rows))")
    t.add_argument("--max-request", type=int, default=MAX_REQUEST,
                   help="request tokens kept (its last ones)")
    t.add_argument("--anchor-group", type=int, default=ANCHOR_GROUP,
                   help="anchors per drafter forward")
    t.add_argument("--conf-weight", type=float, default=1.0, help="confidence BCE weight")
    t.add_argument("--window", type=int, default=init.DEFAULT_WINDOW,
                   help="committed positions per stage window (sidecar `dspark_window`)")
    t.add_argument("--target-layers", default=",".join(map(str, init.DEFAULT_TARGET_LAYERS)),
                   help="trunk layers whose outputs feed main_proj (any count)")
    t.add_argument("--stages", type=int, default=init.DEFAULT_STAGES,
                   help="drafter stages (sidecar `dspark_num_stages`)")
    t.add_argument("--target-norm", action="store_true",
                   help="an RMSNorm gain on each target layer's output before main_proj "
                        "(sidecar `dspark_target_norm`)")
    t.add_argument("--mtp-head", help="warm-start every stage's attention from this MTP head")
    t.add_argument("--models", nargs="*", help="keep rows whose model contains one of these")
    t.add_argument("--ckpt-every", type=int, default=50)
    t.add_argument("--snapshot-every", type=int, default=200)
    t.add_argument("--force-memory", action="store_true")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit dspark", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data", help="chuck calls or generate answers -> token rows")
    d.add_argument("--calls", nargs="+", help="`chuck export calls --out` files")
    d.add_argument("--answers", help="a `fit distill generate --out` file (instead of --calls)")
    d.add_argument("--prompts", help="the --prompts file --answers answered")
    d.add_argument("--tokenizer", required=True, help="the trunk dir (its chat template)")
    d.add_argument("--out", required=True)
    d.add_argument("--models", nargs="*",
                   help="keep calls whose meta.model (answers whose writer) contains one")
    d.add_argument("--holdout-runs", help="a file of run ids always held out")
    d.add_argument("--holdout-frac", type=float, default=data.HOLDOUT_FRAC)
    d.set_defaults(fn=cmd_data)
    t = sub.add_parser("train", help="train the drafter against the live trunk")
    _train_args(t)
    t.set_defaults(fn=cmd_train)
    e = sub.add_parser("eval", help="held-out greedy acceptance of drafters, one table")
    e.add_argument("--model", required=True, help="the trunk")
    e.add_argument("--data", required=True, help="a `fit dspark data` dir (its valid split)")
    e.add_argument("--run", nargs="*", help="train runs: each kept snapshot (or --steps)")
    e.add_argument("--steps", help="comma-separated steps of each --run")
    e.add_argument("--sidecar", nargs="*", help="DSpark sidecars (mtp-dspark-init layout)")
    e.add_argument("--qwen3-dspark", nargs="*",
                   help="published Qwen3DSparkModel dirs (fit/dspark_qwen3.py)")
    e.add_argument("--mtp-head", nargs="*",
                   help="the trunk's MTP head sidecars, each a one-token drafter")
    e.add_argument("--models", nargs="*", help="keep rows whose model contains one of these")
    e.add_argument("--max-request", type=int, default=MAX_REQUEST)
    e.add_argument("--anchor-group", type=int, default=ANCHOR_GROUP)
    e.add_argument("--rows", type=int, help="held-out rows (default: all)")
    e.add_argument("--stride", type=int, default=1, help="every N-th anchor")
    e.add_argument("--json-out", required=True, help="the report")
    e.add_argument("--force-memory", action="store_true")
    e.set_defaults(fn=cmd_eval)
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
