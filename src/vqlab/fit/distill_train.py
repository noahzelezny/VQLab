"""The distillation run: student logits against a teacher top-k cache.

Adapted from mlx-lm's DWQ loop (mlx_lm/quant/dwq.py): fp32 master copies of
the trainable parameters, cast to each tensor's storage dtype for the
forward; loss = `Objective` (DWQ's tempered top-k KL by default, or the
top-k plus a rest-of-vocabulary bucket; under the cache's loss weights when
it has them); the canary reports the gate's KL (topk_cache.topk_kl, what `score kl` prints); Adam
with no weight decay, so a parameter that receives no gradient (an
unrouted expert's scales) never moves. The teacher is not resident: its
targets come from the cache (fit/targets.py).

ONE LOOP. `train` is the only training loop. HOW a step is taken and where
the masters and Adam live is a `Strategy` (`InMemory` here: one graph, one
whole-model Adam; the layer-streamed step is stream_train's); how the run
is persisted is a `Checkpointer` (`WholeCheckpointer` here; stream_train's
pages are another). Data order, canaries, best/final, snapshots, the loss
log and the checkpoint cadence are the loop's, whatever the strategy.

WHAT IS AND IS NOT EVIDENCE. The training loss and the canary (held-out
self-generated rows, plus any `--canary-cache`) are canaries only; the
verdict is `vqlab kl-ladder` on the exported artifact (E27/E28: a val loss
"aced" on calibration data while the model collapsed out of distribution).
The canary is therefore OFF by default (eval_every 0): its held-out rows
come from the training distribution, so it does not track the gate, and it
costs a forward over every canary cache each time. Keep snapshots
(`--snapshot-every`) and score them on the gate instead (`vqlab score
kl-snapshots`: export, kl-ladder, kl-pair against the base). With a canary
on and canary_stop, a canary rising above its initial value stops the run
and the best canary's parameters are kept.

MEMORY. `memory_estimate` sizes a step before anything loads (seeded from
the 35B's measured peaks, then the run's own step-1 peak, kept in
state.json, once it has one). The loop takes a `watchdog` between steps:
on critical pressure it checkpoints the step just finished and raises
core.box.memory.MemoryPressure (the CLI exits 75, a queue backs off and
reruns, the rerun resumes). An MLX allocation failure inside a step
propagates unsaved (a half-taken step is never checkpointed); the CLI
reports it as the same pause, resumed from the last checkpoint.

WRITES. `write_estimate` sizes what a run will write (checkpoints, disk
pages every step, snapshots/best/final) and `check_writes` refuses one over
the budget unless --allow-heavy-writes: drive life, not space. A latent is
written whole only in a checkpoint; init holds none, and a snapshot, best
and final keep it as its codes (`Strategy.kept`). A `no_save` run (a
measurement of peak memory and loss) writes none of them, only its JSON
records (`StateCheckpointer`, `keep`), and nothing resumes or exports from
it (`require_saved`).

RESUME. Every `ckpt_every` steps the checkpointer saves and state.json is
written, each whole (temp + rename). Re-running the same command resumes
from the latest checkpoint; the data order is a pure function of (seed,
step) and a checkpoint keeps the vq-latent codes its next step runs (so
`--reassign-every N` resumes between re-assignments), so a resumed run
equals an uninterrupted one bit for bit on the CPU; on the GPU a step is not
bit-reproducible run to run (fit/CONTEXT.md), so a resumed run is one
valid continuation, not the uninterrupted run's bits. The loss
of every step is appended to loss.jsonl at each checkpoint (state.json
stays small: rewriting a growing list at every checkpoint is quadratic).
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import enum
import functools
import hashlib
import json
import math
import re
import time
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Protocol

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn
from mlx.utils import tree_flatten, tree_unflatten

from vqlab.core.artifacts.artifact import Artifact, layer_of, moe_layout, text_config
from vqlab.core.box import memory
from vqlab.core.source import mem_estimate, topk_cache
from vqlab.family import version_stamp
from vqlab.fit import vq_train
from vqlab.fit.targets import Batch, Bucketed, Targets, meta_file, rows_for, unvalidated
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.runtime import vq_dense, vq_pack, vq_switch
from vqlab.util.fs import GIB, read_json, write_json_atomic, write_text_atomic
from vqlab.util.hashing import sha256_file

STATE = "state.json"
LOSS_LOG = "loss.jsonl"
# a staged run's base-only canary (every refinement stage off), one line per canary
STAGE_CANARY_LOG = "stage_canary.jsonl"
CODE_LOG = "codes.jsonl"       # vq-latent: per step, the codes switched (vq_train.reassign_codes)
CKPT_DIR = "ckpt"
INIT = "init.safetensors"
BEST = "best.safetensors"
FINAL = "final.safetensors"
SNAPSHOT_DIR = "snapshots"     # the tuned params at --snapshot-every steps, kept
RUN_JSON = "run.json"
RUN_SCHEMA = "vqlab.distill.run/1"
PARTIAL_SUFFIX = ".partial.safetensors"    # save_tensors' temp file
FP16_MAX = 65504.0


# TrainConfig fields recorded only away from these defaults, so a run
# recorded before the field existed still resumes
# (bias_correction's default here is what a run recorded before it existed
# did: plain Adam, whose first steps are ~3.2x-5.4x lr)
LATE_FIELDS = {"stream": "", "cpu_stream_load": False, "device": "gpu",
               "affine_lr": 0.0, "codebook_lr": 0.0, "attn_lr": 0.0,
               "bias_correction": False, "latent_init": "teacher", "latent_teacher": "",
               "commit": 0.0, "reassign_every": 1, "latent_lr": 0.0, "page_dir": "",
               "loss": "tempered",
               "latent_dtype": "fp32", "latent_opt": "adam", "latent_rounding": "stochastic",
               "latent_layers": "", "lora_rank": 0, "lora_alpha": 0.0, "lora_lr": 0.0,
               "lora_rank_experts": 0, "loss_chunk": 0,
               "attn_chunk": 0, "scan_chunk": 0,
               "mlp_chunk": 0, "no_save": False, "pipeline_cuts": [], "micro_rows": 0,
               "lr_schedule": "constant", "warmup_steps": 0, "lr_min_frac": 0.1,
               "stage_alpha": "scalar", "stage_dropout": 0.0, "stage_alpha_lr": 0.0}
# vq-latent's optimizers (`--latent-opt`): Adam keeps two moments per latent
# weight; sgd and sign keep none (the 35B's latents alone are ~64 GB in bf16)
LATENT_OPTS = ("adam", "sgd", "sign")
# how an update lands in a bf16 latent (`--latent-rounding`): stochastic
# rounding keeps an update below half a bf16 ulp (~2^-9 relative) alive in
# expectation; nearest drops it
LATENT_ROUNDINGS = ("stochastic", "nearest")
# `--lr-schedule`: the lr multiplier after warmup (lr_multiplier)
LR_SCHEDULES = ("constant", "linear", "cosine")


def lr_multiplier(step: int, steps: int, warmup: int = 0, schedule: str = "constant",
                  min_frac: float = 0.1) -> float:
    """The lr multiplier at (1-based) `step` of a `steps`-step run: linear
    warmup to 1 over `warmup` steps (step / warmup), then 1 (constant), or
    a linear or cosine decay reaching `min_frac` at the last step. A pure
    function of the step and of THIS run's `steps`, so a resumed run
    continues the curve exactly; a run resumes only at its recorded --steps
    (`check_run_record`), so the curve is never reshaped by raising it, and
    a run continued with --init-from is a new run whose curve starts at its
    own step 1."""
    if warmup and step <= warmup:
        return step / warmup
    if schedule == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, steps - warmup))
    shape = 1.0 - progress if schedule == "linear" else 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_frac + (1.0 - min_frac) * shape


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
    eval_every: int = 0          # canary interval (0: no canary, the default)
    canary_rows: int = 8         # rows per canary cache
    canary_stop: bool = True
    grad_checkpoint: bool = True
    keep_ckpts: int = 2
    snapshot_every: int = 0      # keep the params every N steps (0: off), for a curve
    prefix: int = 0              # train on each row's first N positions (0: whole rows)
    stream: str = ""             # "": in memory; "resident" / "disk": layer-streamed
    cpu_stream_load: bool = False    # disk mode: layer reads bound to the CPU stream (IV.1)
    device: str = "gpu"          # "cpu": everything on the CPU (different kernels)
    affine_lr: float = 0.0       # the affine group's own lr (0: lr)
    codebook_lr: float = 0.0     # the codebook groups' own lr (0: lr)
    attn_lr: float = 0.0         # affine-attn's own lr, over affine_lr (0: affine_lr / lr)
    bias_correction: bool = True     # Adam's, as mlx-lm's DWQ: a first step of lr, not ~3.2x lr
    latent_init: str = "teacher"     # vq-latent's start (vq_train.LatentInit)
    latent_teacher: str = ""         # its bf16 teacher dir (default: the targets' teacher)
    commit: float = 0.0              # vq-latent commitment beta (0: pure straight-through)
    reassign_every: int = 1          # vq-latent: re-choose the codes every N steps
    latent_lr: float = 0.0           # vq-latent's own lr (0: lr)
    page_dir: str = ""               # disk mode: where the pages live ("": <run>/pages)
    loss: str = "tempered"           # the objective's KL (Loss)
    latent_dtype: str = "fp32"       # vq-latent storage (vq_train.LATENT_DTYPES)
    latent_opt: str = "adam"         # vq-latent's optimizer (LATENT_OPTS)
    latent_rounding: str = "stochastic"  # a bf16 latent's update rounding (LATENT_ROUNDINGS)
    latent_layers: str = ""          # vq-latent's decoder band "a-b" ("": every layer)
    lora_rank: int = 0               # the LoRA groups' rank (0: no LoRA group)
    lora_rank_experts: int = 0       # lora-experts' own rank (0: lora_rank)
    lora_alpha: float = 0.0          # their update's alpha (scale alpha / lora_rank)
    lora_lr: float = 0.0             # their own lr (0: lr)
    loss_chunk: int = 0              # head + loss over position chunks of N (0: whole rows)
    attn_chunk: int = 0              # full attention over query chunks of N (0: whole rows)
    scan_chunk: int = 0              # linear attention's scan over segments of N (0: whole rows)
    mlp_chunk: int = 0               # each layer's MLP / MoE over position chunks of N (0: whole)
    no_save: bool = False            # a measurement: only the JSON records are written
    pipeline_cuts: tuple[int, ...] = ()  # pipelined: each later stage's first layer
    micro_rows: int = 0              # pipelined: rows per microbatch (0: one row each)
    lr_schedule: str = "constant"    # every group's lr multiplier after warmup (LR_SCHEDULES)
    warmup_steps: int = 0            # linear warmup from 0 over N steps (0: none)
    lr_min_frac: float = 0.1         # linear / cosine: the multiplier at the last step
    stage_alpha: str = "scalar"      # stage-alpha's granularity (vq_train.STAGE_ALPHA_MODES)
    stage_dropout: float = 0.0       # P a refinement stage (and those above) is off a step
    stage_alpha_lr: float = 0.0      # stage-alpha's own lr (0: lr)

    def __post_init__(self) -> None:
        if self.lr_schedule not in LR_SCHEDULES:
            raise DistillError(f"lr_schedule {self.lr_schedule!r}: one of {LR_SCHEDULES}")
        if self.warmup_steps < 0 or not 0.0 <= self.lr_min_frac <= 1.0:
            raise DistillError("warmup_steps must be >= 0 and lr_min_frac in [0, 1]")
        if not 0.0 <= self.stage_dropout < 1.0:
            raise DistillError(f"stage_dropout {self.stage_dropout}: must be in [0, 1)")
        if self.steps and self.warmup_steps >= self.steps:
            raise DistillError(f"warmup_steps {self.warmup_steps} must be below --steps "
                               f"{self.steps}: the run would never reach its lr")

    @property
    def scheduled(self) -> bool:
        """Whether the lr moves during the run (else every step is at lr)."""
        return self.lr_schedule != "constant" or self.warmup_steps > 0

    def lr_mult(self, step: int) -> float:
        """Every group's lr multiplier at (1-based) `step` (lr_multiplier)."""
        return lr_multiplier(step, self.steps, self.warmup_steps, self.lr_schedule,
                             self.lr_min_frac)

    def as_json(self) -> dict:
        """The run record's config (fields added later only when set)."""
        d = dataclasses.asdict(self)
        d["groups"] = sorted(g.value for g in self.groups)
        d["pipeline_cuts"] = list(self.pipeline_cuts)     # as JSON reads it back
        return {k: v for k, v in d.items() if k not in LATE_FIELDS or v != LATE_FIELDS[k]}

    @property
    def objective(self) -> Objective:
        """The loss every strategy's step minimizes."""
        return Objective(self.temperature, Loss(self.loss), self.loss_chunk)

    def adam(self, params: dict[str, mx.array]) -> optim.Adam:
        """This run's Adam, initialized on the `params` it updates
        (`adam_keys`): its moments take each param's dtype."""
        return make_adam(self.lr, {k: params[k] for k in self.adam_keys(params)},
                         self.bias_correction)

    def adam_keys(self, keys: Iterable[str]) -> list[str]:
        """The keys Adam updates: every one, but a latent only under
        `--latent-opt adam` (sgd and sign keep no state)."""
        return [k for k in keys if self.latent_opt == "adam"
                or vq_train.key_group(k) is not vq_train.Group.VQ_LATENT]

    def lr_scale(self, keys: Iterable[str]) -> dict[str, float]:
        """Each of `keys`' lr as a multiple of the run's lr (`adam_step`): the
        affine group's own lr when one is set. An affine scale's loss is
        sharp along Adam's sign-like step (Qwen3.5-2B: a step of 1e-6 per
        element cuts the batch KL 38%, 1e-5 multiplies it by 4.8), so it
        wants an lr a decade or two under the VQ codebooks'. A codebook's
        entries are O(0.3), so it may want one above the scales'. The
        attention scales carry most of a skeleton's gain and most of code's
        swing (F214), so they can take a smaller lr than the MLP's; the last
        matching entry wins, so attn_lr overrides affine_lr for them. A
        vq-latent weight flips a code only once it crosses a Voronoi
        boundary (~scale x half a codeword gap away), so it may want its
        own lr too. LoRA adapters start at B = 0 and are conventionally
        trained near 1e-4, far above a VQ codebook's lr. A stage factor
        starts at 1.0 and must clear the ulp of the 16-bit codebook it is
        refolded into, so it wants one far above the codebooks' too."""
        own = ((self.affine_lr, vq_train.AFFINE_GROUPS),
               (self.lora_lr, vq_train.LORA_GROUPS),
               (self.latent_lr, frozenset({vq_train.Group.VQ_LATENT})),
               (self.codebook_lr, vq_train.CODEBOOK_GROUPS),
               (self.attn_lr, frozenset({vq_train.Group.AFFINE_ATTN})),
               (self.stage_alpha_lr, frozenset({vq_train.Group.STAGE_ALPHA})))
        return {k: lr / self.lr for k in keys for lr, groups in own
                if lr and vq_train.key_group(k) in groups}


@dataclass
class State:
    """A run's progress: the one state.json schema of every strategy."""
    step: int = 0
    last_loss: float | None = None                 # the per-step losses are loss.jsonl
    canary: list = field(default_factory=list)     # [step, [gate KL per cache]]
    best_step: int = 0
    best_canary: float | None = None
    stopped: str | None = None
    done: bool = False
    memory: dict = field(default_factory=dict)     # estimate, forced, step_peak_bytes
    writes: dict = field(default_factory=dict)     # write_estimate + check_writes' limit

    @classmethod
    def read(cls, run: Path) -> State | None:
        """The run's state.json, or None. A state written before the loss
        moved out of it has its losses copied to loss.jsonl first."""
        f = Path(run) / STATE
        if not f.exists():
            return None
        d = read_json(f)
        old = d.pop("loss", None)
        if old and not (Path(run) / LOSS_LOG).exists():
            append_losses(Path(run), [(x[0], x[1], None, None) for x in old])
            d["last_loss"] = old[-1][1]
        return cls(**{k: v for k, v in d.items() if k in {f.name for f in dataclasses.fields(cls)}})

    def write(self, run: Path) -> None:
        write_json_atomic(Path(run) / STATE, dataclasses.asdict(self))


# (step, loss, latent elements moved / total, the bucket's row length or None)
Logged = tuple[int, float, float | None, int | None]


def append_losses(run: Path, losses: Iterable[Logged],
                  extra: Mapping[str, int | float] | None = None) -> None:
    """Append loss.jsonl records; a vq-latent step's carries `latent_moved`,
    the fraction of latent elements its update changed, and a bucketed
    run's `seq_len`, the row length of the bucket the step drew. `extra`'s
    fields go on every record (a caller's own per-step counts)."""
    with (run / LOSS_LOG).open("a") as f:
        for step, loss, moved, seq in losses:
            rec: dict[str, object] = {"step": step, "loss": loss, **(extra or {})}
            if moved is not None:
                rec["latent_moved"] = moved
            if seq is not None:
                rec["seq_len"] = seq
            f.write(json.dumps(rec) + "\n")


def trim_log(run: Path, step: int, name: str = LOSS_LOG) -> None:
    """Drop the per-step log `name`'s records past `step` (written before a
    crash that lost their checkpoint; the resumed run logs them again)."""
    f = run / name
    if f.exists():
        keep = [ln for ln in f.read_text().splitlines() if json.loads(ln)["step"] <= step]
        write_text_atomic(f, "".join(ln + "\n" for ln in keep))


def losses(run: Path) -> list[tuple[int, float]]:
    """Every logged (step, training loss) of a run."""
    f = Path(run) / LOSS_LOG
    if not f.exists():
        return []
    return [(r["step"], r["loss"]) for r in map(json.loads, f.read_text().splitlines())]


# ---------------------------------------------------------------- params
def flat_trainable(model: nn.Module) -> dict[str, mx.array]:
    return dict(tree_flatten(model.trainable_parameters()))


def is_latent(key: str) -> bool:
    """A vq-latent parameter path."""
    return key.rsplit(".", 1)[-1] == vq_train.LATENT


def masters(model: nn.Module) -> tuple[dict[str, mx.array], dict]:
    """The trainable parameters as fp32 masters (a latent is its own master,
    in its `--latent-dtype`: a bf16 copy would double it), and each one's
    storage dtype."""
    flat = flat_trainable(model)
    return ({k: v if is_latent(k) else v.astype(mx.float32) for k, v in flat.items()},
            {k: v.dtype for k, v in flat.items()})


def apply_params(model: nn.Module, params: dict[str, mx.array], dtypes: dict) -> None:
    """Load fp32 masters into the model, each cast to its storage dtype."""
    model.update(tree_unflatten([(k, v.astype(dtypes[k])) for k, v in params.items()]))


def storage_cast(params: dict[str, mx.array], dtypes: dict) -> dict[str, mx.array]:
    """fp32 masters -> storage dtype, fp16 values clamped to its range first
    (an overflow would store inf)."""
    return {k: (mx.clip(v, -FP16_MAX, FP16_MAX) if dtypes[k] == mx.float16 else v)
            .astype(dtypes[k]) for k, v in params.items()}


def rel_delta(params: dict[str, mx.array], init: dict[str, mx.array]) -> dict[str, float]:
    """Per-tensor ||p - p0|| / ||p0|| over the tensors `init` holds (never
    a latent: `initial`): the trust-region log (E27/E28 moved weights far
    before collapsing)."""
    out = {}
    for k, v0 in init.items():
        if k not in params:
            continue
        n0 = float(mx.sqrt(mx.sum(v0 * v0)).item()) or 1.0
        out[k] = float(mx.sqrt(mx.sum((params[k] - v0) ** 2)).item()) / n0
    return out


def make_adam(lr: float, params: dict[str, mx.array],
              bias_correction: bool = True) -> optim.Adam:
    """The run's optimizer (Adam, no weight decay), initialized on `params`.
    Without bias correction mlx's Adam moves every element ~3.2x lr on the
    first step and ~5.4x by the fourth (m and v start at zero)."""
    opt = optim.Adam(learning_rate=lr, bias_correction=bias_correction)
    opt.init(tree_unflatten(list(params.items())))
    return opt


def adam_step(params: dict[str, mx.array], grads: dict[str, mx.array],
              opt: optim.Optimizer, lr_scale: Mapping[str, float] | None = None
              ) -> dict[str, mx.array]:
    """One optimizer update of `params` (its state lives in `opt`), each
    key's update scaled by its `lr_scale` (TrainConfig.lr_scale). Adam's
    moments do not depend on the lr, so this is exactly that key's own
    Adam at lr x scale."""
    tree = tree_unflatten(list(params.items()))
    out = dict(tree_flatten(opt.apply_gradients(tree_unflatten(list(grads.items())), tree)))
    for k, s in (lr_scale or {}).items():
        if k in out:
            out[k] = params[k] + s * (out[k] - params[k])
    mx.eval(out, opt.state)
    return out


def to_storage(x: mx.array, dtype: mx.Dtype, rounding: str, key: mx.array) -> mx.array:
    """An fp32 update result in its param's `dtype`: a bf16 one rounded
    stochastically (`rounding`): the fp32 bits plus 16 random low bits,
    truncated, so P(round up) is the distance to the lower bf16 value in
    ulps and the rounding is unbiased; else (or nearest) a plain cast."""
    if dtype != mx.bfloat16 or x.dtype != mx.float32 or rounding != "stochastic":
        return x.astype(dtype)
    noise = mx.random.randint(0, 1 << 16, x.shape, mx.uint32, key=key)
    bits = (mx.view(x, mx.uint32) + noise) & mx.array(0xFFFF0000, mx.uint32)
    return mx.view(bits, mx.float32).astype(dtype)


def rounding_key(seed: int, step: int, key: str) -> mx.array:
    """The stochastic rounding's PRNG key for parameter `key` at `step`: a
    pure function of them, so a resumed or streamed run rounds the same."""
    return mx.random.key(zlib.crc32(f"{seed}/{step}/{key}".encode()))


def optimizer_step(params: dict[str, mx.array], grads: dict[str, mx.array],
                   opt: optim.Optimizer, cfg: TrainConfig, step: int,
                   moved: list[int] | None = None) -> dict[str, mx.array]:
    """One update of `params` at (1-based) `step`: Adam on cfg.adam_keys at
    each key's lr_scale, a stateless latent (`--latent-opt`) by
    p - lr * g (sgd) or p - lr * sign(g) (sign) at the latent lr; the
    update is taken in fp32 and lands in each param's own dtype
    (`to_storage`), one tensor at a time, so a bf16 latent never has an fp32
    copy beside it for longer than its own update. `moved` ([changed,
    total], added to) tallies the latent elements whose stored value the
    update changed: a bf16 latent under nearest rounding can drop every
    update below half an ulp (`check_latent_lr`)."""
    adam = cfg.adam_keys(params)
    out = dict(params)
    mult = 1.0
    if cfg.scheduled:
        # each group's own lr is a multiple of this one (lr_scale), and the
        # latent lr below takes the same multiplier: all move together. An
        # unscheduled run never assigns, so its optimizer is untouched.
        mult = cfg.lr_mult(step)
        opt.learning_rate = cfg.lr * mult
    if adam:
        out.update(adam_step({k: params[k].astype(mx.float32) for k in adam},
                             {k: grads[k] for k in adam}, opt, cfg.lr_scale(adam)))
    lr, sign = (cfg.latent_lr or cfg.lr) * mult, cfg.latent_opt == "sign"
    for k in set(params) - set(adam):
        g = grads[k].astype(mx.float32)
        out[k] = params[k].astype(mx.float32) - lr * (mx.sign(g) if sign else g)
    for k, v in params.items():
        if out[k].dtype != v.dtype:
            out[k] = to_storage(out[k], v.dtype, cfg.latent_rounding,
                                rounding_key(cfg.seed, step, k))
            mx.eval(out[k])
        if moved is not None and is_latent(k):
            moved[0] += int(mx.sum(out[k] != v).item())
            moved[1] += v.size
    mx.eval(out)
    return out


# below this fraction of a latent's median magnitude, a bf16 update under
# nearest rounding lands under half an ulp and is dropped (bf16 keeps 8
# significant bits: an ulp is 2^-7..2^-8 of the value, half of it 2^-8..2^-9)
BF16_VANISHING_LR = 2.0 ** -9
MEDIAN_SAMPLE = 1 << 16     # latent elements sampled per tensor for the median


def latent_median(latents: Mapping[str, mx.array]) -> float:
    """The median |latent| over a strided sample of every latent (the 35B's
    are ~32 G elements; a sample sets an lr floor as well as all of them)."""
    parts = []
    for v in latents.values():
        flat = v.reshape(-1)
        stride = max(1, flat.size // MEDIAN_SAMPLE)
        parts.append(np.abs(np.array(flat[::stride].astype(mx.float32))))
    return float(np.median(np.concatenate(parts))) if parts else 0.0


def check_latent_lr(cfg: TrainConfig, median: float, log: Callable[..., None]) -> None:
    """Refuse a bf16 latent under nearest rounding with `--latent-opt sign`
    at a latent lr below BF16_VANISHING_LR x the latents' `median`
    magnitude: every update rounds back to the value it left, so the run
    trains nothing. sgd's update is lr x |g|, so it is warned, not refused.
    Stochastic rounding keeps such updates alive in expectation."""
    if (cfg.latent_dtype != "bf16" or cfg.latent_rounding != "nearest"
            or cfg.latent_opt == "adam" or not median):
        return
    lr, floor = cfg.latent_lr or cfg.lr, BF16_VANISHING_LR * median
    if lr >= floor:
        return
    msg = (f"latent lr {lr:g} is below 2^-9 x the median |latent| ({median:.3g}) = "
           f"{floor:.3g}: under bf16 nearest rounding")
    if cfg.latent_opt == "sign":
        raise DistillError(f"{msg} every sign update rounds away; raise --latent-lr, "
                           f"use --latent-rounding stochastic or --latent-dtype fp32")
    log(f"WARNING: {msg} an sgd update moves a latent only where lr x |g| reaches "
        f"half an ulp; watch latent_moved in loss.jsonl")


# ------------------------------------------------------------------ loss
class Loss(enum.StrEnum):
    """Which KL the objective takes per position (topk_cache)."""
    TEMPERED = "tempered"    # DWQ's: both sides renormalized over the top-k, at T
    REST = "rest"            # the top-k plus a rest-of-vocabulary bucket, at T = 1


@dataclass(frozen=True)
class Objective:
    """The objective of every strategy: a per-position KL against the
    teacher's top-k (`loss`), averaged under the batch's loss weights
    (topk_cache.masked_mean; none: the plain mean). `chunk` > 0 takes the
    head and the loss over position chunks of that many positions
    (`chunked`, `chunked_head_loss`) when a row is longer."""
    temperature: float = 2.0
    loss: Loss = Loss.TEMPERED
    chunk: int = 0

    def per_position(self, logits: mx.array, t_idx: mx.array, t_lp: mx.array) -> mx.array:
        if self.loss is Loss.REST:
            return topk_cache.topk_kl_rest(logits, t_idx, t_lp)
        return topk_cache.topk_kl_tempered(logits, t_idx, t_lp, self.temperature)

    def __call__(self, logits: mx.array, t_idx: mx.array, t_lp: mx.array,
                 weights: mx.array | None = None) -> mx.array:
        return topk_cache.masked_mean(self.per_position(logits, t_idx, t_lp), weights)

    def chunked(self, seq: int) -> bool:
        """Whether a row of `seq` positions takes the chunked path."""
        return 0 < self.chunk < seq


# f(primals, x) -> output, as vq_train.traced_forward and the vjps take it
Fn = Callable[[list[mx.array], mx.array], mx.array]


def chunked_head_loss(head: Fn, head_prim: list[mx.array], h: mx.array, t_idx: mx.array,
                      t_lp: mx.array, weights: mx.array | None, objective: Objective
                      ) -> tuple[mx.array, list[mx.array], mx.array]:
    """The objective of head(head_prim, h) taken `objective.chunk` positions
    at a time -> (loss, gradients of head_prim, dL/dh). Each chunk's term
    is its weighted per-position sum over the WHOLE batch's weight (what
    masked_mean divides by), so the terms sum to the whole-row loss: exact
    up to the order the sums are taken in. Only one chunk's logits and
    their gradient are alive at a time."""
    total = (mx.maximum(mx.sum(weights), 1e-12) if weights is not None
             else h.shape[0] * h.shape[1])

    def term(v: list[mx.array], hc: mx.array, ti: mx.array, tl: mx.array,
             wc: mx.array | None) -> mx.array:
        per = objective.per_position(head(v, hc), ti, tl)
        return (mx.sum(per) if wc is None else mx.sum(per * wc)) / total
    vg = mx.value_and_grad(term, argnums=(0, 1))
    loss, acc, dh = mx.array(0.0), [mx.zeros_like(v) for v in head_prim], []
    for p in range(0, h.shape[1], objective.chunk):
        cut = slice(p, p + objective.chunk)
        lv, (g, dhc) = vg(head_prim, h[:, cut], t_idx[:, cut], t_lp[:, cut],
                          None if weights is None else weights[:, cut])
        acc = [a + b for a, b in zip(acc, g, strict=True)]
        loss = loss + lv
        dh.append(dhc)
        mx.eval(loss, acc, dhc)
    return loss, acc, mx.concatenate(dh, axis=1)


def split_head_grads(body: Fn, head: Fn, prim: list[mx.array], head_prim: list[mx.array],
                     x: mx.array, t_idx: mx.array, t_lp: mx.array,
                     weights: mx.array | None, objective: Objective
                     ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
    """A step's loss with its head taken over position chunks -> (loss,
    gradients of `prim` through body(prim, x), gradients of `head_prim`).
    The body's output is computed under the gradient transform its vjp
    recomputes it in (traced_forward), the chunked head gives dL/dh, and
    the body is pulled back at it: one more forward of the body than the
    whole graph, the price of never holding [B, S, vocab]."""
    h = vq_train.traced_forward(body, prim, x)
    mx.eval(h)
    loss, g_head, dh = chunked_head_loss(head, head_prim, h, t_idx, t_lp, weights, objective)
    g = mx.grad(lambda v, x: mx.sum(body(v, x) * dh))(prim, x) if prim else []
    return loss, g, g_head


def anchor_penalty(params: dict[str, mx.array], init: dict[str, mx.array]) -> mx.array:
    """Sum over `init`'s tensors (never a latent) of ||p - p0||^2 / ||p0||^2
    (scaled by --anchor)."""
    return sum(mx.sum((params[k] - v0) ** 2) / mx.maximum(mx.sum(v0 ** 2), 1e-12)
               for k, v0 in init.items())


# ------------------------------------------------------------------ data
def batch_rows(n_rows: int, batch_size: int, seed: int, step: int,
               index: np.ndarray | None = None) -> np.ndarray:
    """Row ids of batch `step`: epochs of seeded permutations, so the order
    depends on (seed, step) alone and resume needs no data cursor. With
    `index` (a row subset, `--skip-seen-from`: its len is `n_rows`) the
    permutation runs over the subset and the ids returned are its real rows."""
    out = []
    pos = step * batch_size
    while len(out) < batch_size:
        epoch, off = divmod(pos, n_rows)
        perm = np.random.default_rng(seed + epoch).permutation(n_rows)
        take = perm[off:off + batch_size - len(out)]
        out += take.tolist()
        pos += len(take)
    return np.array(out) if index is None else np.asarray(index)[out]


def index_sha256(index: Sequence[Sequence[int]]) -> str:
    """The sha256 of a row subset (one ascending list of real row ids per
    bucket), as run.json records it."""
    return hashlib.sha256(json.dumps([list(map(int, b)) for b in index]).encode()).hexdigest()


# a bucket's row permutations are seeded seed + BUCKET_SEED_STRIDE x (its
# index + 1): a prime past any epoch count, so no bucket's permutation shares
# a seed with another's or with the step order's (seed + epoch)
BUCKET_SEED_STRIDE = 1_000_003


@dataclass(frozen=True)
class BucketSchedule:
    """Which bucket of a length-bucketed set (targets.Bucketed) each step
    draws its batch from, and how many rows: a pure function of (seed,
    step), so a resume needs no cursor.

    ROWS. `batch_size` is rows at the SHORTEST bucket; bucket b takes
    max(1, batch_size x shortest // size_b), so every step holds about the
    same PADDED tokens (until the floor of one row). That is all it holds:
    a long bucket's step averages fewer conversations, so its gradient
    noise is larger, and the memory of a long row is more than linear in
    its length (attention_excess_bytes). `schedule_warnings` names the
    shapes where this bites. ORDER. An epoch is
    ceil(n_b / rows_b) steps of each bucket, shuffled under seed + epoch:
    each bucket gets steps in proportion to its padded token mass
    n_b x size_b (up to the ceiling), so every row is drawn about once an
    epoch whatever its length. Within a bucket, rows follow `batch_rows`
    over the bucket's own seeded permutations."""
    sizes: tuple[int, ...]       # row lengths, ascending
    n_rows: tuple[int, ...]      # rows per bucket
    rows: tuple[int, ...]        # rows per step per bucket
    steps: tuple[int, ...]       # steps per epoch per bucket
    # a row subset (--skip-seen-from): each bucket's real row ids, n_rows of them
    index: tuple[tuple[int, ...], ...] | None = None

    @classmethod
    def plan(cls, sizes: Sequence[int], n_rows: Sequence[int], batch_size: int,
             index: Sequence[Sequence[int]] | None = None) -> BucketSchedule:
        """The schedule over every row, or over `index` (each bucket's
        subset: its n_rows are the subset's counts, its ids real rows)."""
        sub = None if index is None else tuple(tuple(map(int, b)) for b in index)
        n = tuple(n_rows) if sub is None else tuple(map(len, sub))
        rows = tuple(rows_for(batch_size, sizes))
        return cls(tuple(sizes), n, rows,
                   tuple(-(-k // r) for k, r in zip(n, rows, strict=True)), sub)

    @property
    def longest(self) -> int:
        """The longest bucket that has steps (a subset can empty a bucket)."""
        return max(b for b, k in enumerate(self.steps) if k)

    def order(self, seed: int, epoch: int) -> np.ndarray:
        """Epoch `epoch`'s bucket index per step. Step 0 of the run is on
        the LONGEST bucket with steps (epoch 0's first such step is moved to
        the front), so the measured step peak a resume prices its step at
        is the dearest one, taken before any other."""
        labels = np.repeat(np.arange(len(self.sizes)), self.steps)
        order = np.random.default_rng(seed + epoch).permutation(labels)
        if epoch == 0:
            i = int(np.argmax(order == self.longest))
            order = np.concatenate([order[i:i + 1], order[:i], order[i + 1:]])
        return order

    def at(self, seed: int, step: int) -> tuple[int, np.ndarray]:
        """Step `step`'s (bucket index, row ids in that bucket)."""
        epoch, off = divmod(step, sum(self.steps))
        order = self.order(seed, epoch)
        b = int(order[off])
        k = epoch * self.steps[b] + int(np.count_nonzero(order[:off] == b))
        return b, batch_rows(self.n_rows[b], self.rows[b],
                             seed + BUCKET_SEED_STRIDE * (b + 1), k,
                             None if self.index is None else np.array(self.index[b], int))

    def as_json(self) -> dict:
        """The run record's `data`: enough to replay every step's batch
        (a subset's ids are its run's `skip_seen`, named here by sha256)."""
        sub = {} if self.index is None else {"index_sha256": index_sha256(self.index)}
        return {**sub, "order": "length buckets", "sizes": list(self.sizes),
                "n_rows": list(self.n_rows), "rows_per_step": list(self.rows),
                "steps_per_epoch": list(self.steps),
                # every conversation drawn about once an epoch, whatever its length
                "weighting": "conversation-uniform",
                "rule": "rows = max(1, batch_size x shortest // size); an epoch is "
                        "ceil(n / rows) steps of each bucket shuffled under seed + epoch; "
                        "rows within a bucket by its own seeded permutations"}


MIN_LONG_ROWS = 4         # rows a step of the longest bucket should still average
MAX_BUCKET_RATIO = 2.0    # adjacent buckets' length ratio past which padding grows


def schedule_warnings(sched: BucketSchedule) -> list[str]:
    """What a bucket set does badly: a longest bucket whose step averages
    under MIN_LONG_ROWS conversations (its gradient is that much noisier
    than a short bucket's), and adjacent buckets more than
    MAX_BUCKET_RATIO apart (a row just past the smaller pads to nearly
    twice its length)."""
    out = []
    if sched.rows[-1] < MIN_LONG_ROWS:
        out.append(f"the {sched.sizes[-1]}-token bucket takes {sched.rows[-1]} row(s) a step "
                   f"against {sched.rows[0]} at {sched.sizes[0]}: its steps are noisier "
                   f"(raise --batch-size, or add buckets)")
    out += [f"buckets {a} and {b} are {b / a:.1f}x apart: rows just over {a} pad to {b}"
            for a, b in zip(sched.sizes[:-1], sched.sizes[1:], strict=True)
            if b / a > MAX_BUCKET_RATIO]
    return out


def schedule(targets: Targets | Bucketed, batch_size: int,
             subset: Sequence[np.ndarray] | None = None) -> BucketSchedule | None:
    """A bucketed set's schedule, over `subset`'s rows if given (None: one
    cache, drawn by `batch_rows`)."""
    if not isinstance(targets, Bucketed):
        return None
    return BucketSchedule.plan(targets.sizes, [len(t) for t in targets.caches], batch_size,
                               subset)


def step_shapes(targets: Targets | Bucketed, sched: BucketSchedule | None,
                batch_size: int) -> list[tuple[int, int]]:
    """Every (row length, rows) a step of this run can take: the memory
    preflight prices each and guards the dearest (a bucketed run's longest
    bucket, whose rows can be fewer but never shorter)."""
    if sched is None:
        return [(targets.seq_len, batch_size)]
    return [(s, r) for s, r, k in zip(sched.sizes, sched.rows, sched.steps, strict=True) if k]


def dearest_shape(shapes: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """The step shape of `shapes` (`step_shapes`) a run records its step
    peak at and a named run must have measured: the longest row's
    (`_take_step` records the first step at the targets' seq_len; its rows
    are the fewest, and attention grows faster than linearly, so the
    shape with the most padded tokens is NOT the dearest)."""
    return max(shapes, key=lambda s: s[0])


def capped_by_dearest(estimates: Sequence[int], shapes: Sequence[tuple[int, int]],
                      dearest: tuple[int, int]) -> list[int]:
    """A streamed run's per-shape step estimates (aligned with `shapes`),
    each capped by the `dearest` shape's when that one is MEASURED: one row
    is in flight at a time and no row is longer than the dearest's, so a
    shorter bucket's step cannot outgrow it, while its seeds overprice
    (Qwen3.8-27B VQ-3.9 at 8192: 92.3 GiB seeded against 42.9 measured,
    which refused a 16384 run whose measured 62.8 GiB fit)."""
    top = estimates[list(shapes).index(dearest)]
    return [min(e, top) for e in estimates]


def step_batch(targets: Targets | Bucketed, sched: BucketSchedule | None,
               batch_size: int, seed: int, step: int,
               subset: Sequence[np.ndarray] | None = None) -> tuple[Batch, int]:
    """Step `step`'s batch and its row length: one cache's rows by
    `batch_rows` (as before buckets; over `subset[0]` if given), else one
    bucket's by `sched` (which carries a bucketed subset itself)."""
    if sched is None:
        index = None if subset is None else np.asarray(subset[0])
        n = len(targets) if index is None else len(index)
        return (targets.batch(batch_rows(n, batch_size, seed, step, index)), targets.seq_len)
    b, rows = sched.at(seed, step)
    return targets.caches[b].batch(rows), sched.sizes[b]


def microbatches(batch: Batch, n: int) -> list[Batch]:
    """`batch` split into `n` microbatches of consecutive rows (the last may
    be short); each is weighted by `shares` when accumulated."""
    rows = batch[0].shape[0]
    size = max(1, -(-rows // n))
    return [tuple(None if t is None else t[s:s + size] for t in batch)
            for s in range(0, rows, size)]


def shares(micro: Sequence[Batch]) -> list[float]:
    """Each microbatch's weight in the batch loss: its share of the loss
    weights when the batch has them (each microbatch's loss is already a
    weighted mean, so these make the sum the batch's weighted mean), else
    its share of the rows."""
    if micro and micro[0][3] is not None:
        w = [float(mx.sum(m[3]).item()) for m in micro]
    else:
        w = [float(m[0].shape[0]) for m in micro]
    total = sum(w)
    return [x / total if total else 0.0 for x in w]


def accumulate(acc: dict[str, mx.array], g: dict[str, mx.array], w: float) -> None:
    """acc += w * g, key by key (a microbatch's share of the batch gradient)."""
    for k, v in g.items():
        acc[k] = acc[k] + w * v if k in acc else w * v
    mx.eval(list(acc.values()))


# ---------------------------------------------------------------- canary
def mean_kl(kls: Iterable[tuple[mx.array, mx.array | None]]) -> float:
    """The mean over every position of per-batch (KL, loss weights or None)
    arrays, each evaluated as it comes (one batch's logits alive at a
    time); weight-0 positions do not count."""
    tot = n = 0.0
    for kl, w in kls:
        tot += float(mx.sum(kl if w is None else kl * w).item())
        n += kl.size if w is None else float(mx.sum(w).item())
    return tot / n


@dataclass(frozen=True)
class Canaries:
    """A run's canaries as the loop evaluates them: each a cache or a
    length-bucketed set. The strategy scores caches (`Strategy.evaluate`),
    so a bucketed canary's buckets are scored one by one and POOLED by
    their positions (`Targets.positions`: one mean over every position of
    the set, as score kl pools it); best and canary-stop gate on that."""
    groups: tuple[Targets | Bucketed, ...]
    strategy: Strategy
    batch_size: int

    @property
    def caches(self) -> list[Targets]:
        return [c for g in self.groups
                for c in (g.caches if isinstance(g, Bucketed) else (g,))]

    def evaluate(self) -> list[list[float]]:
        """[KL per canary] plus, when any is bucketed, [KL per cache]."""
        means = iter(self.strategy.evaluate(self.caches, self.batch_size))
        pooled, parts = [], []
        for g in self.groups:
            caches = g.caches if isinstance(g, Bucketed) else (g,)
            kls = [next(means) for _ in caches]
            n = [c.positions() for c in caches]
            pooled.append(sum(k * w for k, w in zip(kls, n, strict=True)) / sum(n))
            parts += kls
        return [pooled, parts] if len(parts) > len(pooled) else [pooled]


def canary_batch(sched: BucketSchedule | Mapping | None, batch_size: int) -> int:
    """Rows a canary forward takes: the run's batch, or a bucketed run's
    longest bucket's rows (no canary forward holds more rows of that
    length than a training step does). `sched` is the schedule, or its
    `as_json` as a run record keeps it (`data`)."""
    if sched is None:
        return batch_size
    return (sched.rows if isinstance(sched, BucketSchedule) else sched["rows_per_step"])[-1]


def canary_bytes(artifact_bytes: int, rows: int, seq: int, vocab: int, cfg: dict,
                 held: int = 0) -> int:
    """A canary forward's peak: the same top-k forward score kl prices
    (mem_estimate.topk_forward_bytes: the weights, the rows' logits and MLP
    activations, `cfg` a config.json dict;
    outside the gradient transform sdpa runs fused, no T^2 scores), plus
    the training state `held` beside it (masters, Adam, latents)."""
    return mem_estimate.topk_forward_bytes(artifact_bytes, rows, seq, vocab, cfg) + held


def canary_kl(model: Callable[[mx.array], mx.array], t: Targets, batch_size: int
              ) -> float:
    """Mean top-k KL (the `score kl` number, topk_cache.topk_kl) over a
    canary cache; `model` is any tokens -> logits forward (the model, or a
    pipeline's last stage receiving its hidden state)."""
    def kls() -> Iterable[mx.array]:
        for s in range(0, len(t), batch_size):
            x, idx, lp, w = t.batch(range(s, min(s + batch_size, len(t))))
            yield topk_cache.topk_scores(model(x), idx, lp)[0], w
    return mean_kl(kls())


# ------------------------------------------------------------- files
def save_tensors(path: Path, tensors: dict[str, mx.array],
                 metadata: dict[str, str] | None = None) -> None:
    """Write a safetensors file whole: a reader sees the old one or the new.
    `metadata` is the file's string `__metadata__` (a sidecar's config keys)."""
    tmp = path.with_name(f"{path.stem}{PARTIAL_SUFFIX}")   # mlx keeps this suffix
    mx.save_safetensors(str(tmp), tensors, metadata=metadata or {})
    tmp.replace(path)


def prune_partials(run: Path) -> list[Path]:
    """Remove every half-written tensor file under `run` (a crash inside
    save_tensors) -> the files removed."""
    gone = sorted(Path(run).rglob(f"*{PARTIAL_SUFFIX}"))
    for f in gone:
        f.unlink()
    return gone


def snapshot(run: Path, step: int) -> Path:
    """Where the tuned params of `step` are kept (`snapshot_every`): small
    (only the trainable tensors), never pruned, exportable at any time."""
    return run / SNAPSHOT_DIR / f"step_{step:06d}.safetensors"


_SNAPSHOT = re.compile(r"step_(\d+)\.safetensors")   # snapshot()'s file name


def kept_steps(run: Path) -> list[int]:
    """The steps `run` kept snapshots of, in order (a pipelined run's stages
    keep the same steps: its first stage's)."""
    d = stage_runs(run)[0] / SNAPSHOT_DIR
    found = (_SNAPSHOT.fullmatch(f.name) for f in d.iterdir()) if d.is_dir() else ()
    return sorted(int(m.group(1)) for m in found if m)


CODES_PREFIX = "c:"     # a checkpoint's bound vq-latent codes, beside p: and o:


def pack_page(params: dict[str, mx.array], opt_state: dict,
              codes: Mapping[str, mx.array] | None = None) -> dict[str, mx.array]:
    """fp32 params, an optimizer state tree and the vq-latent codes the next
    step runs (module path -> codes) as one flat tensor dict (p:/o:/c:
    keys): the checkpoint format, whole-run here and per layer in
    stream_train. The codes are state: under --reassign-every N > 1 a
    resume between re-assignments must run the codes it stopped on."""
    tensors = {f"p:{k}": v for k, v in params.items()}
    tensors.update({f"o:{k}": v for k, v in tree_flatten(opt_state)})
    tensors.update({f"{CODES_PREFIX}{k}": v for k, v in (codes or {}).items()})
    return tensors


def unpack_page(tensors: dict[str, mx.array]) -> tuple[dict[str, mx.array], dict]:
    """pack_page's inverse -> (fp32 params, optimizer state tree)."""
    params = {k[2:]: v for k, v in tensors.items() if k.startswith("p:")}
    return params, tree_unflatten([(k[2:], v) for k, v in tensors.items()
                                   if k.startswith("o:")])


def unpack_codes(tensors: Mapping[str, mx.array]) -> dict[str, mx.array]:
    """A packed page's codes (module path -> codes; empty when it has none:
    no latents, or a checkpoint written before codes were kept)."""
    return {k[len(CODES_PREFIX):]: v for k, v in tensors.items()
            if k.startswith(CODES_PREFIX)}


def moved_fraction(moved: Sequence[int]) -> float | None:
    """[changed, total] latent elements -> the fraction (None: no latents)."""
    return moved[0] / moved[1] if moved[1] else None


# ------------------------------------------------------------ strategies
class Strategy(Protocol):
    """How one optimizer step is taken, and where the fp32 masters and the
    optimizer state live between steps. `params` is the resumable state
    (latents whole), `kept` what a snapshot, best and final keep (a latent
    as its exportable codes, vq_train.latents_as_codes)."""

    def graph(self) -> contextlib.AbstractContextManager[None]: ...

    def step(self, batch: Batch) -> float: ...

    def latent_moved(self) -> float | None: ...

    def params(self) -> dict[str, mx.array]: ...

    def kept(self) -> dict[str, mx.array]: ...

    def evaluate(self, canaries: Sequence[Targets], batch_size: int) -> list[float]: ...


class Resumable(Protocol):
    """A strategy whose whole state is one params dict, one optimizer state
    tree and the vq-latent codes its next step runs (what
    `WholeCheckpointer` saves)."""

    # steps past its own the CODE_LOG holds records for once a step commits:
    # 1 when the codes kept for the next step were chosen (and logged under
    # it) inside this one, 0 when the next step chooses them itself
    code_log_ahead: int

    def params(self) -> dict[str, mx.array]: ...

    def opt_state(self) -> dict: ...

    def codes(self) -> dict[str, mx.array]: ...

    def restore(self, params: dict[str, mx.array], opt_state: dict, step: int,
                codes: dict[str, mx.array]) -> None: ...


class Checkpointer(Protocol):
    """How a run's strategy state is persisted and read back."""

    every_step: bool    # it must save after every step (the strategy's state is paged)
    # steps past a committed one its CODE_LOG holds records for: a resume
    # runs the kept codes and never re-chooses them, so a record of codes
    # chosen ahead (logged under the next step) must survive the trim
    code_log_ahead: int
    # whether the checkpoint `resume` read held the codes its next step runs;
    # False for a latent run's checkpoint written before codes were kept
    # (pre-eda896c): its next step re-chooses and re-logs them
    kept_codes: bool

    def resume(self) -> State: ...

    def save(self, state: State) -> None: ...

    def params_at(self, step: int) -> dict[str, mx.array] | None: ...


class InMemory:
    """The whole model's step in one graph: value_and_grad of the loss (with
    the optional anchor) and one whole-model Adam."""

    code_log_ahead = 0      # it re-assigns at the start of the step that runs the codes

    def __init__(self, model: nn.Module, cfg: TrainConfig, init: dict[str, mx.array],
                 dtypes: dict, run: Path | None = None) -> None:
        self.model, self.cfg, self.dtypes = model, cfg, dtypes
        self.run, self.assigned, self.init = run, False, init
        self.latent = vq_train.Group.VQ_LATENT in cfg.groups
        # init never holds a latent (`initial`): it starts as the model's own
        self.p = {**init, **vq_train.latent_params(model)}
        self.step_no = 0
        self.moved = [0, 0]     # the last step's latent elements changed / total
        self.opt = cfg.adam(self.p)

        objective = cfg.objective

        def loss_fn(tree, x, t_idx, t_lp, w):
            p = dict(tree_flatten(tree))
            apply_params(model, p, dtypes)
            loss = objective(model(x), t_idx, t_lp, w)
            return loss + cfg.anchor * anchor_penalty(p, init) if cfg.anchor else loss
        self.grad_fn = mx.value_and_grad(loss_fn)

    def graph(self) -> contextlib.AbstractContextManager[None]:
        return vq_train.train_graph(self.model, self.cfg.grad_checkpoint,
                                    self.cfg.attn_chunk, self.cfg.scan_chunk,
                                    self.cfg.mlp_chunk)

    def _reassign(self) -> None:
        """vq-latent: the codes re-chosen from the params about to step (on
        a run's first step, a resume's when its checkpoint kept no codes,
        then every reassign_every steps), logged to CODE_LOG when the
        strategy has a run."""
        if self.assigned and self.step_no % max(1, self.cfg.reassign_every):
            return
        self.assigned = True
        apply_params(self.model, self.p, self.dtypes)
        t0 = time.time()
        rec = vq_train.reassign_codes(self.model)
        rec["reassign_s"] = round(time.time() - t0, 3)
        if self.run is not None:
            rec["step"] = self.step_no + 1
            with (self.run / CODE_LOG).open("a") as f:
                f.write(json.dumps(rec) + "\n")

    def step(self, batch: Batch) -> float:
        if self.latent:
            self._reassign()
        self.step_no += 1
        self.moved = [0, 0]
        if self.cfg.objective.chunked(batch[0].shape[1]):
            loss, grads = self._chunked_grads(*batch)
        else:
            loss, tree = self.grad_fn(tree_unflatten(list(self.p.items())), *batch)
            grads = dict(tree_flatten(tree))
        self.p = optimizer_step(self.p, grads, self.opt, self.cfg, self.step_no, self.moved)
        return float(loss.item())

    def _chunked_grads(self, x: mx.array, t_idx: mx.array, t_lp: mx.array,
                       w: mx.array | None) -> tuple[mx.array, dict[str, mx.array]]:
        """The step's loss and gradients with the head over position chunks:
        the whole model as one pipeline stage (pipeline_train.chunked_head_grads),
        the anchor, a function of the params alone, added."""
        # local: pipeline_train imports this module (its step reuses the loop's
        # Objective, accumulate and Adam), so a top-level import would be a cycle
        from vqlab.fit.pipeline_train import Stage, chunked_head_grads
        model = self.model
        n, path = len(vq_train.decoder_stack(model).layers), vq_train.decoder_path(model)
        loss, grads, _ = chunked_head_grads(model, Stage(0, n, n, path), self.p, self.dtypes,
                                            x, t_idx, t_lp, w, self.cfg.objective)
        if self.cfg.anchor:
            la, ga = mx.value_and_grad(
                lambda p: self.cfg.anchor * anchor_penalty(p, self.init))(self.p)
            loss = loss + la
            grads = {k: v + ga[k] if k in ga else v for k, v in grads.items()}
        return loss, grads

    def latent_moved(self) -> float | None:
        return moved_fraction(self.moved)

    def params(self) -> dict[str, mx.array]:
        return self.p

    def kept(self) -> dict[str, mx.array]:
        if not self.latent:
            return self.p
        apply_params(self.model, self.p, self.dtypes)
        return vq_train.latents_as_codes(self.model, self.p)

    def opt_state(self) -> dict:
        return self.opt.state

    def codes(self) -> dict[str, mx.array]:
        """The codes each latent module's next step runs (none before the
        first re-assignment: the run's first step chooses them)."""
        if not self.assigned:
            return {}
        return {name: vq_train.bound_codes(m)
                for name, m in vq_train.latent_modules(self.model)}

    def restore(self, params: dict[str, mx.array], opt_state: dict, step: int,
                codes: dict[str, mx.array]) -> None:
        """A checkpoint's state; its codes rebound, so the next re-assignment
        comes on the step it would have uninterrupted."""
        self.p, self.opt.state, self.step_no = dict(params), opt_state, step
        if codes:
            modules = dict(vq_train.latent_modules(self.model))
            for name, c in codes.items():
                vq_train.bind_codes(modules[name], c)
            self.assigned = True

    def evaluate(self, canaries: Sequence[Targets], batch_size: int) -> list[float]:
        apply_params(self.model, self.p, self.dtypes)
        return [canary_kl(self.model, c, batch_size) for c in canaries]


class WholeCheckpointer:
    """ckpt/step_NNNNNN.safetensors (fp32 params, optimizer state and
    vq-latent codes, the newest `keep`) then state.json, which commits it.
    Opened without a strategy it only reads (`params_at`, for export)."""
    every_step = False

    def __init__(self, run: Path, strategy: Resumable | None = None, keep: int = 2) -> None:
        self.run, self.strategy, self.keep = Path(run), strategy, keep
        self.kept_codes = True

    @property
    def code_log_ahead(self) -> int:
        """The strategy's: a resident streamed run chooses the next step's
        codes at page-out, as disk mode does; the in-memory run does not."""
        return self.strategy.code_log_ahead if self.strategy else 0

    def _file(self, step: int) -> Path:
        return self.run / CKPT_DIR / f"step_{step:06d}.safetensors"

    def _files(self) -> dict[int, Path]:
        return {int(f.stem.split("_")[1]): f
                for f in (self.run / CKPT_DIR).glob("step_*.safetensors")
                if not f.name.endswith(PARTIAL_SUFFIX)}

    def resume(self) -> State:
        """state.json's step, from its checkpoint; a checkpoint newer than
        the commit (a crash between the two writes) is an orphan and is
        removed. A committed step whose checkpoint is gone is refused."""
        state = State.read(self.run) or State()
        for step, f in self._files().items():
            if step > state.step:
                f.unlink()
        if not state.step:
            return State()
        f = self._file(state.step)
        if not f.exists():
            raise DistillError(f"{self.run}: state.json commits step {state.step} but its "
                               f"checkpoint {f.name} is gone; the run cannot resume, "
                               f"give a new --out")
        tensors = dict(mx.load(str(f)))
        params, opt_state = unpack_page(tensors)
        codes = unpack_codes(tensors)
        self.kept_codes = bool(codes) or not any(map(is_latent, params))
        self.strategy.restore(params, opt_state, state.step, codes)
        return state

    def save(self, state: State) -> None:
        self._file(state.step).parent.mkdir(exist_ok=True)
        save_tensors(self._file(state.step),
                     pack_page(self.strategy.params(), self.strategy.opt_state(),
                               self.strategy.codes()))
        state.write(self.run)
        for _, old in sorted(self._files().items())[:-self.keep]:
            old.unlink()

    def params_at(self, step: int) -> dict[str, mx.array] | None:
        """A retained checkpoint's params, if state.json committed it."""
        state = State.read(self.run)
        f = self._file(step)
        if state is None or step > state.step or not f.exists():
            return None
        return unpack_page(dict(mx.load(str(f))))[0]


def initial(model: nn.Module, run: Path, start: Mapping[str, mx.array] | None = None,
            save: bool = True, owns: Callable[[str], bool] | None = None
            ) -> tuple[dict[str, mx.array], dict]:
    """The run's fp32 initial values (init.safetensors, written on the first
    call) and the storage dtypes of the model's trainable parameters. A
    latent is in neither the file nor the dict: its start is recomputed
    from its source every process (vq_train.latent_source), and holding or
    writing it would cost its whole size again (the 35B's: ~64 GB bf16).
    `start` (`--init-from`, distill_export.start_from: another run's fp32
    params on the same base) replaces the model's values for the keys it
    holds; every other trainable starts from the base. Every strategy takes
    its masters from these values, so the run's step 0 is the source's
    tuned model, and the file keeps them for a resume (not `save`: a
    --no-save run has no resume to keep them for). `owns` keeps only the
    keys it accepts (a pipeline stage's: the others are never read)."""
    params, dtypes = masters(model)
    if (run / INIT).exists():
        return {k: v for k, v in mx.load(str(run / INIT)).items() if not is_latent(k)}, dtypes
    params = {k: v for k, v in {**params, **(start or {})}.items()
              if not is_latent(k) and (owns is None or owns(k))}
    if save:
        save_tensors(run / INIT, params)
    return params, dtypes


class StateCheckpointer:
    """A --no-save run's checkpointer: `save` commits state.json alone (the
    step, the loss log's commit point, the measured step peak) and no
    tensor, so nothing resumes or exports from it (`check_run_record`,
    `require_saved`)."""
    every_step = False
    code_log_ahead = 0
    kept_codes = True

    def __init__(self, run: Path) -> None:
        self.run = Path(run)

    def resume(self) -> State:
        return State()

    def save(self, state: State) -> None:
        state.write(self.run)

    def params_at(self, step: int) -> dict[str, mx.array] | None:
        del step                # no step is kept
        return None


NO_SAVE_REFUSAL = ("was a --no-save run (a measurement): it kept no params, so nothing "
                   "resumes, exports or scores from it")


def keep(cfg: TrainConfig, path: Path, tensors: Callable[[], dict[str, mx.array]]) -> None:
    """Write a kept-params file (best, a snapshot, final) unless the run is
    --no-save; `tensors` is called only when it is written."""
    if not cfg.no_save:
        path.parent.mkdir(exist_ok=True)
        save_tensors(path, tensors())


def require_saved(run: Path) -> None:
    """Refuse a --no-save run (its run.json records it) as a source of
    tuned params: export, kl-snapshots and --init-from find none there."""
    f = Path(run) / RUN_JSON
    if f.exists() and read_json(f).get("config", {}).get("no_save"):
        raise DistillError(f"{run} {NO_SAVE_REFUSAL}")


Build = Callable[[dict[str, mx.array], dict], tuple[Strategy, Checkpointer]]


def in_memory(model: nn.Module, cfg: TrainConfig, run: Path) -> Build:
    """The default Build: InMemory saved by a WholeCheckpointer."""
    def build(init: dict[str, mx.array], dtypes: dict) -> tuple[Strategy, Checkpointer]:
        s = InMemory(model, cfg, init, dtypes, run)
        return s, WholeCheckpointer(run, s, cfg.keep_ckpts)
    return build


# ------------------------------------------------------------------ loop
def _trim_logs(run: Path, state: State, ckpt: Checkpointer, log: Callable[..., None]) -> None:
    """The logs cut back to the committed step `state.step`: the loss log at
    it, the code log past it by the records the checkpoint's codes were
    chosen (and logged) ahead for; a checkpoint that kept no codes (pre-
    eda896c) has its next step re-choose and re-log them, so none survive."""
    trim_log(run, state.step)
    if not ckpt.kept_codes:
        log(f"legacy checkpoint at step {state.step}: it kept no vq-latent codes, so step "
            f"{state.step + 1} re-chooses them and its code log record is rewritten")
    trim_log(run, state.step + (ckpt.code_log_ahead if ckpt.kept_codes else 0), CODE_LOG)


def _join_memory_record(state: State, record: dict) -> None:
    """`record` into state.memory. Its `thermal_pauses` list is the one the
    step watchdog appends to as the run goes, so the earlier runs' pauses go
    at its head and state.memory shares it."""
    if "thermal_pauses" in record:
        record["thermal_pauses"][:0] = state.memory.get("thermal_pauses", [])
    state.memory.update(record)


def stage_states(model: nn.Module, cfg: TrainConfig, step: int) -> dict[str, int] | None:
    """The refinement stages each staged module serves at `step` under the
    run's stage dropout (vq_train.stage_dropout_states), None without it."""
    if not cfg.stage_dropout:
        return None
    mods = [(path, m.n_stages) for path, m in vq_train.staged_modules(model)]
    return vq_train.stage_dropout_states(mods, cfg.stage_dropout, cfg.seed, step)


def _take_step(model: nn.Module, strategy: Strategy, targets: Targets | Bucketed,
               sched: BucketSchedule | None, cfg: TrainConfig, state: State,
               subset: Sequence[np.ndarray] | None = None) -> tuple[float, int]:
    """Step `state.step` of the data order -> (its loss, its row length),
    with `model`'s refinement stages at the step's dropout states.
    The first step at the longest row length records the peak a resume
    prices its step at (a shorter bucket's would under-price it), the MLX
    peak reset just before it so the load, the parity gate and a canary do
    not count."""
    batch, seq = step_batch(targets, sched, cfg.batch_size, cfg.seed, state.step, subset)
    longest = targets.seq_len if sched is None else sched.sizes[sched.longest]
    record = "step_peak_bytes" not in state.memory and seq == longest
    if record:
        # the step's own peak: not the load's, the parity gate's or a canary's
        mx.reset_peak_memory()
    with vq_train.stages_on(model, stage_states(model, cfg, state.step)):
        loss = strategy.step(batch)
    if record:
        state.memory["step_peak_bytes"] = int(mx.get_peak_memory())
        state.memory["step_shape"] = [seq, int(batch[0].shape[0])]     # what it measured
    return loss, seq


def train(model: nn.Module, targets: Targets | Bucketed, run: Path, cfg: TrainConfig,
          canaries: Sequence[Targets | Bucketed], log: Callable[..., None],
          build: Build | None = None, watchdog: Callable[[], None] | None = None,
          memory_record: dict | None = None, write_record: dict | None = None,
          start: Mapping[str, mx.array] | None = None,
          owns: Callable[[str], bool] | None = None,
          subset: Sequence[np.ndarray] | None = None) -> State:
    """Train `model`'s trainable (already unfrozen) parameters against
    `targets` (one cache, or a length-bucketed set drawn by its
    `BucketSchedule`) into `run`, resuming from its latest checkpoint, with the
    strategy and checkpointer `build` makes (default `in_memory`; under
    cfg.no_save a `StateCheckpointer`, and no params file is written); write
    final.safetensors (fp32, the params export reads) and return the final
    state. `watchdog()` runs before every step and raises
    memory.MemoryPressure to pause the run (checkpointed first);
    `memory_record` (the preflight's estimate, and the watchdog's
    `thermal_pauses` list, kept across resumes) joins state.memory and
    `write_record` (check_writes') state.writes; `start` the values the run
    begins from in place of the base's (`initial`, `--init-from`). Such a
    run's Adam starts fresh: a snapshot, best and final keep no moments, and
    the ones a retained checkpoint keeps describe the source's data and lr,
    not this run's; bias-corrected Adam needs no warm state. `owns` limits
    the run to the params it accepts (`initial`: a pipeline stage's);
    `subset` to those rows of each bucket (distill_seen: `--skip-seen-from`)."""
    run = Path(run)
    for f in prune_partials(run):
        log(f"removed a half-written {f.relative_to(run)}")
    init, dtypes = initial(model, run, start, save=not cfg.no_save, owns=owns)
    strategy, ckpt = (build or in_memory(model, cfg, run))(init, dtypes)
    ckpt = StateCheckpointer(run) if cfg.no_save else ckpt
    state = ckpt.resume()
    _trim_logs(run, state, ckpt, log)
    if state.step:
        state.done = False
        log(f"resuming at step {state.step}")
    _join_memory_record(state, memory_record or {})
    state.writes.update(write_record or {})
    n_params = sum(v.size for v in init.values())
    log(f"{len(init)} trainable tensors, {n_params / 1e6:.2f}M "
        f"parameters ({', '.join(sorted(g.value for g in cfg.groups))})")
    pending: list[Logged] = []
    sched = schedule(targets, cfg.batch_size, subset)
    # a bucketed run's canaries batch as its longest bucket does, so no
    # canary forward holds more than a training step's rows of that length
    canary = Canaries(tuple(canaries) if cfg.eval_every else (), strategy,
                      canary_batch(sched, cfg.batch_size))
    with strategy.graph():
        if not state.canary and canary.groups:
            _first_canary(model, state, canary, strategy, run, cfg, log)
        t0, first = time.time(), state.step
        while state.step < cfg.steps and state.stopped is None:
            if watchdog is not None:
                _pause_check(watchdog, state, ckpt, pending, run)
            loss, seq = _take_step(model, strategy, targets, sched, cfg, state, subset)
            state.step += 1
            state.last_loss = loss
            moved = strategy.latent_moved()
            pending.append((state.step, loss, moved, None if sched is None else seq))
            last = state.step == cfg.steps
            if state.step % 10 == 0 or last:
                log(f"step {state.step}/{cfg.steps} loss {loss:.5f} "
                    f"lr {cfg.lr * cfg.lr_mult(state.step):.3g} "
                    + (f"latent moved {moved:.2%} " if moved is not None else "")
                    + f"({(time.time() - t0) / (state.step - first):.2f}s/step wall, peak "
                    f"{mx.get_peak_memory() / 2**30:.1f}G)")
            if canary.groups and (state.step % cfg.eval_every == 0 or last):
                _canary_step(state, canary.evaluate(), strategy, init, run, cfg, log)
                _base_canary(model, canary, run, state.step, cfg, log)
            if cfg.snapshot_every and state.step % cfg.snapshot_every == 0:
                keep(cfg, snapshot(run, state.step), strategy.kept)
            if (ckpt.every_step or state.step % cfg.ckpt_every == 0 or last
                    or state.stopped is not None):
                append_losses(run, pending)
                pending.clear()
                ckpt.save(state)
    keep(cfg, run / FINAL, (lambda: dict(mx.load(str(run / BEST)))) if state.stopped
         else strategy.kept)
    state.done = True
    state.write(run)
    log(f"TRAIN-DONE at step {state.step}"
        + (f" (stopped: {state.stopped}; kept step {state.best_step})" if state.stopped else ""))
    return state


def _pause_check(watchdog: Callable[[], None], state: State, ckpt: Checkpointer,
                 pending: list[Logged], run: Path) -> None:
    """Run the watchdog between steps; on MemoryPressure checkpoint the
    step just finished (a whole step), then let it propagate."""
    try:
        watchdog()
    except memory.MemoryPressure:
        if state.step:
            append_losses(run, pending)
            pending.clear()
            ckpt.save(state)
        raise


# Seeds for memory_estimate, measured on Qwen3.6-35B-A3B VQ (its text
# shards ~17.9 GiB) on 2026-10-21: in memory 31 GB at 1024 tokens and
# 99 GB at 4096; --stream resident 45 GiB at 4096. Each mode's peak is
# fixed x the artifact's bytes (the weights it holds) plus an activation
# term per 1024 tokens that scales with the model's SHAPE (hidden size x
# decoder layers, against the 35B's 2048 x 40), never with its bytes: an
# 8-bit 35B has twice the VQ one's bytes and the same activations (F215:
# a bytes-scaled slope estimated 88.5 GiB for a measured 52.8). The slope
# is the VQ graph's (its decode temporaries included), so an affine base
# is overstated (8-bit 35B resident at 4096: 62.9 estimated, 52.8
# measured). A run's own measured step peak replaces the seed once it has one.
# The streamed seeds are a THREE-POINT EXACT FIT on one artifact, not a law
# (2026-10-25, a 128 GB box, VQ-3.4 35B, 14.49 GiB of shards, --stream resident, no
# chunk flags): 27.25 GiB at 4096 tokens, 41.30 at 8192, 58.37 at 12288,
# fit 16.20 + 2.330e-3 T + 8.97e-8 T^2 GiB; three points fix three
# coefficients, so nothing here tests the form. Other artifacts, families
# and code are priced by extrapolation until they measure their own.
# The constant is 1.118 x the weights, the slope 2.386 GiB per 1k, and the
# T^2 term the attention scores (attention_excess_bytes: STREAMED_SCORE_COPIES);
# the 2026-10-21 seeds priced these rows at 41.53 / 75.28 / 115.02.
ESTIMATE_REF_SHAPE = 2048 * 40          # hidden_size x num_hidden_layers of the 35B
ESTIMATE_COEFFS = {           # mode: (fixed x weights, GiB per 1024 tokens at the ref shape)
    "": (0.44, 21.1),          # through (1024, 28.9 GiB) and (4096, 92.2 GiB)
    # the fit's 2.386 GiB per 1k less the two terms extra_bytes bills itself
    # streamed: the head's logits (vocabulary, not shape: 0.947 at the 35B's
    # 248320) and the kept boundary hiddens (0.156 at the ref shape)
    "resident": (1.118, 1.283),
    "disk": (0.1, 1.283),      # a layer's weights at a time, the resident body slope
}
# The head's logits scale with the vocabulary and the boundaries with the
# shape, so a dense 2B (Qwen3.5-2B VQ-4.6, 1.69 GiB, hidden 2048 x 24 layers,
# the 35B's vocabulary) is priced at 11.1 / 21.7 GiB at 4096 / 8192 tokens
# against 10.33 / 20.71 measured on a 128 GB box (the body-only shape scaling
# priced it at 9.54 / 18.74, under); the 8-bit 35B stays over-priced.
# A dense model's streamed body slope is its own, fitted on the 2B's two
# measured points (VQ-4.6, resident, 10.33 / 20.71 GiB at 4096 / 8192): with
# the weights, head, boundaries and scores billed as above, the body needs
# 1.47 / 1.56 GiB per 1k at the ref shape; 1.6 prices both at or above the
# measurement before the margin. The 27B dense is UNMEASURED: for it the
# margin and the step watchdog are the remaining protection.
DENSE_BODY_PER_1K = 1.6
# the streamed seeds are one artifact's exact fit: their estimate carries the
# same margin as a run's own measured peak (MEASURED_MARGIN)
MARGINED_SEEDS = frozenset({"resident", "disk"})
# fp32 [heads, T, T] copies a streamed step's attention holds at its peak,
# from the fit's T^2 term: 8.97e-8 GiB per T^2 over the 35B's 16 heads is
# 6.02 B a head, ~1.5 copies (MLX's sdpa backward holds fewer than the
# three of mem_estimate.ATTN_SCORE_COPIES)
STREAMED_SCORE_COPIES = 1.505
# ...and per query chunk under --attn-chunk (vq_train.bounded_chunks: one
# chunk's scores alive, forward and backward). Measured on the GPU on a
# 35B-shaped bf16 attention layer (16 heads, head_dim 256), 2026-11-01:
# +2.0 GiB from chunk 512 to 1024 at 32768 tokens (2.0 copies), +0.42 GiB
# at 8192 (1.7); the larger taken. Before bounded_chunks a per-chunk
# mx.checkpoint held every chunk's scores at once and saved nothing (a 128 GB box:
# 41.37 GiB chunked, 41.31 whole at 8192 on the VQ-3.4 35B resident)
CHUNKED_SCORE_COPIES = 2.0
MEASURED_MARGIN = 1.10         # on a run's own measured peak (canaries, fragmentation)
# a vq-latent weight's resident bytes, by part. Calibrated on Qwen3.5-2B
# d4-K256 (0.92 G latent weights): fp32 + Adam in memory peaked at 24.2 GiB
# against 5.8 GiB without latents (2026-10-23), ~20 B/weight while the
# initial values still held a copy and every module a second code array.
LATENT_CODE_BYTES = 0.5   # the uint16 code per d4 subvector the forward runs
LATENT_SIZES = {"fp32": 4, "bf16": 2}
# `--loss rest`'s full-vocabulary fp32 arrays alive at once per position
# (topk_kl_rest: the fp32 logits, the masked copy, logsumexp's exp, and the
# gradient of the logits), none of them in the tempered loss the seeds
# were measured with
REST_LOGIT_COPIES = 4


def latent_bytes_per_weight(dtype: str = "fp32", opt: str = "adam", stream: str = "",
                            mlp_chunk: bool = False) -> float:
    """What one vq-latent weight holds resident during a step: the latent
    (its own master), its codes, Adam's two moments (in its dtype; none for
    sgd/sign), and in memory the whole model's gradient (streamed: one
    layer's, inside the activation term) plus, under Adam, the fp32 tree
    adam_step evaluates at once: its fp32 output beside the latent, and for
    a bf16 latent the fp32 view its update is taken in (a stateless update
    goes a tensor at a time). Under `--mlp-chunk` (`mlp_chunk`) an MLP's
    latent also has chunked_mlp's fp32 running gradient sum beside its
    gradient (billed for every latent: the conservative side). The output
    term is from optimizer_step's code, not a measurement: re-measuring
    fp32 + Adam on the 2B is owed."""
    s = LATENT_SIZES[dtype]
    held = s + LATENT_CODE_BYTES + (2 * s if opt == "adam" else 0)
    if not stream:
        held += s                                   # the gradient
        if opt == "adam":
            held += 4 + (4 if s < 4 else 0)         # fp32 output (+ fp32 view)
    if mlp_chunk:
        held += 4                                   # chunked_mlp's fp32 running sum
    return held


def _text_shape(cfg: dict) -> tuple[int, int]:
    """(hidden size, decoder layers) of a config.json dict (a VLM's
    text_config)."""
    t = text_config(cfg)
    return t["hidden_size"], t["num_hidden_layers"]


def activation_scale(cfg: dict) -> float:
    """A model's activation bytes per token relative to the estimate's
    reference shape: hidden size x decoder layers (a VLM's text_config)."""
    hidden, layers = _text_shape(cfg)
    return hidden * layers / ESTIMATE_REF_SHAPE


def boundary_bytes(cfg: dict, batch_size: int, seq: int) -> int:
    """What a streamed step keeps beside its one-row activation term: every
    row's boundary hidden at every layer (stream_train._forward_sweep keeps
    them for the reverse sweep), bf16."""
    hidden, layers = _text_shape(cfg)
    return batch_size * layers * seq * hidden * 2


def rest_loss_bytes(tokens: int, vocab: int) -> int:
    """`--loss rest`'s full-vocabulary fp32 arrays over `tokens` positions
    alive in one forward (REST_LOGIT_COPIES)."""
    return mem_estimate.logits_bytes(tokens, vocab, copies=REST_LOGIT_COPIES)


# fp32 copies of an adapted linear's input alive per token: the forward's
# upcast for the fp32 adapter (LoRALinear._update; a routed expert's, once
# per routed pair, gathered on the sorted path) and its gradient
LORA_UPCAST_COPIES = 2


def extra_bytes(cfg: TrainConfig, model_cfg: dict, seq: int, vocab: int,
                lora_width: int = 0) -> int:
    """The step bytes the seeded coefficients do not cover for run `cfg` at
    `seq` positions a row on a model of config `model_cfg` and `vocab`:
    --loss rest's vocabulary arrays (over one row streamed, the batch in
    memory), a streamed run's kept boundary hiddens, and the LoRA adapters'
    fp32 input upcasts over one layer (`lora_width`: TrainedSizes'
    upcast_width; the step holds one layer's graph at a time), and the
    materialized attention's growth past the seeds' calibration
    (`attention_excess_bytes`). Under a chunked head (`--loss-chunk`) the
    rest loss covers one chunk and the head logits the seeds bill for the
    whole row are taken back (`head_saving_bytes`), so the term can be
    negative: a correction to the seeded slope, which a run's measured step
    peak replaces."""
    rows = 1 if cfg.stream else cfg.batch_size
    head_positions = min(seq, cfg.loss_chunk) if cfg.objective.chunked(seq) else seq
    out = (rest_loss_bytes(rows * head_positions, vocab) if Loss(cfg.loss) is Loss.REST
           else 0)
    out += rows * seq * lora_width * mem_estimate.FP32_BYTES * LORA_UPCAST_COPIES
    out += attention_excess_bytes(cfg, model_cfg, seq) - head_saving_bytes(cfg, seq, vocab)
    out -= scan_saving_bytes(cfg, model_cfg, seq) + mlp_saving_bytes(cfg, model_cfg, seq)
    if cfg.stream:      # the streamed seeds' body slope bills neither (ESTIMATE_COEFFS)
        out += head_logit_bytes(seq, vocab) + boundary_bytes(model_cfg, cfg.batch_size, seq)
    return out + skipzero_expansion_bytes(model_cfg)


# bytes of one stored VQ scale (fp16 or bf16)
VQ_SCALE_BYTES = 2


def vq_row_bytes(entry: dict) -> int:
    """One output row of a vq_modules entry as stored: its codes (packed
    uint32 words at pack_bits, else one uint8 / uint16 per subvector) and
    its scales."""
    nsub = entry["in"] // entry["dim"]
    bits = entry.get("pack_bits") or 0
    codes = (vq_pack.words_per_row(nsub, bits) * 4 if bits
             else nsub * (1 if entry["k"] <= 256 else 2))
    return codes + entry["in"] // entry["group"] * VQ_SCALE_BYTES


def skipzero_expansion_bytes(model_cfg: dict) -> int:
    """What a skip-zero base's train forward expands that its compact
    weights (art.size(), the fixed coefficient's input) do not hold: every
    expert's rows of every skip-zero stack in the dearest decoder layer, in
    the plain layout (vq_train.skipzero_rows; all experts routed, as a long
    row routes them). Each stack's expansion lives only inside its own
    forward or backward chunk, so this is an over-price by the layer's other
    stacks. 0 for a base without `vq_skipzero`, so no plain base's guard
    moves. The fp16 weight `_switch_forward` decodes from those rows is NOT
    priced here: it is the same on a plain base, inside the seeded slope
    fitted on the 35B (activation_scale), and re-pricing it by experts x out
    x in would move every measured plain base's guard."""
    sz = (model_cfg.get("vq_skipzero") or {}).get("modules") or {}
    entries = model_cfg.get("vq_modules") or {}
    per_layer: dict[int, int] = {}
    for name, m in sz.items():
        layer = layer_of(name)
        per_layer[layer] = per_layer.get(layer, 0) + \
            m["experts"] * m["out"] * vq_row_bytes(entries[name])
    return max(per_layer.values(), default=0)


def head_logit_bytes(seq: int, vocab: int) -> int:
    """One row's head logits and their gradient (HEAD_LOGIT_COPIES, bf16):
    a streamed step's per-token cost that follows the vocabulary, not the
    model's shape."""
    return mem_estimate.logits_bytes(seq, vocab, mem_estimate.BF16_BYTES,
                                     mem_estimate.HEAD_LOGIT_COPIES)


def scan_saving_bytes(cfg: TrainConfig, model_cfg: dict, seq: int) -> int:
    """What a segmented linear-attention scan (`--scan-chunk`) does not hold
    of what the seeds bill: mem_estimate.scan_bytes_per_token over every
    position but one segment's, for the linear-attention layers a step
    holds at once (one streamed or checkpointed; 0 without --scan-chunk,
    a shorter row, or no linear attention)."""
    if not 0 < cfg.scan_chunk < seq:
        return 0
    segment = vq_train.scan_segment(cfg.scan_chunk)     # the length the scan runs
    rows = 1 if cfg.stream else cfg.batch_size
    linear = (text_config(model_cfg)["num_hidden_layers"]
              - mem_estimate.full_attention_layers(model_cfg))
    live = min(linear, 1 if cfg.stream or cfg.grad_checkpoint else linear)
    return live * rows * max(0, seq - segment) * mem_estimate.scan_bytes_per_token(model_cfg)


def mlp_saving_bytes(cfg: TrainConfig, model_cfg: dict, seq: int) -> int:
    """What a position-chunked MLP / MoE (`--mlp-chunk`) does not hold of
    what the seeds bill: mem_estimate.mlp_bytes_per_token over every
    position but one chunk's, for the layers a step holds at once (one
    streamed or checkpointed; 0 without --mlp-chunk or a shorter row)."""
    if not 0 < cfg.mlp_chunk < seq:
        return 0
    rows = 1 if cfg.stream else cfg.batch_size
    layers = text_config(model_cfg)["num_hidden_layers"]
    live = 1 if cfg.stream or cfg.grad_checkpoint else layers
    return live * rows * (seq - cfg.mlp_chunk) * mem_estimate.mlp_bytes_per_token(model_cfg)


def head_saving_bytes(cfg: TrainConfig, seq: int, vocab: int,
                      dtype_bytes: int = mem_estimate.BF16_BYTES) -> int:
    """What a chunked head does not hold of what the seeds bill: the head's
    logits and their gradient (mem_estimate.HEAD_LOGIT_COPIES arrays of
    `dtype_bytes` a value, the model's activation dtype; bf16 for every
    family the seeds were measured on) over every position but one chunk's
    (0 unchunked)."""
    if not cfg.objective.chunked(seq):
        return 0
    rows = 1 if cfg.stream else cfg.batch_size
    return mem_estimate.logits_bytes(rows * (seq - cfg.loss_chunk), vocab, dtype_bytes,
                                     mem_estimate.HEAD_LOGIT_COPIES)


# the row lengths the in-memory seeded slope was fitted through
# (ESTIMATE_COEFFS): 1024 and 4096. A linear fit through two lengths already
# holds a quadratic term's chord between them, so only the part beyond it is
# extra (the streamed seeds carry their quadratic term explicitly)
SEED_FIT_SEQS = {"": (1024, 4096)}


def attention_excess_bytes(cfg: TrainConfig, model_cfg: dict, seq: int) -> int:
    """The materialized attention scores (mem_estimate.attention_scores_bytes)
    the linear seeds miss at `seq`. Streamed, the seed is linear and this is
    the measured T^2 term: one row's scores at STREAMED_SCORE_COPIES, or
    under `--attn-chunk` one query chunk's (chunk x seq) at
    CHUNKED_SCORE_COPIES. In memory, a quadratic b x seq^2 over its chord
    through SEED_FIT_SEQS is b (seq - s1)(seq - s2), counted past s2 only.
    Live at once: one row streamed (one layer at a time), the batch in
    memory over one layer under gradient checkpointing, else every
    full-attention layer. At 18432 tokens on the 35B (16 heads, streamed)
    that is ~33 GB a row whole, ~3.6 GB at --attn-chunk 1024. In memory
    under `--attn-chunk` one query chunk's scores are alive, so the term
    is that against the same chord: negative once a chunk is under the
    fitted length, a correction to the slope."""
    chunked = 0 < cfg.attn_chunk < seq
    if cfg.stream:
        if chunked:
            return mem_estimate.attention_scores_bytes(model_cfg, 1, seq,
                                                       copies=CHUNKED_SCORE_COPIES,
                                                       queries=cfg.attn_chunk)
        return mem_estimate.attention_scores_bytes(model_cfg, 1, seq,
                                                   copies=STREAMED_SCORE_COPIES)
    s1, s2 = SEED_FIT_SEQS[cfg.stream]
    if seq <= s2 and not chunked:
        return 0
    live = 1 if cfg.grad_checkpoint else mem_estimate.full_attention_layers(model_cfg)
    b = mem_estimate.attention_scores_bytes(model_cfg, cfg.batch_size, 1, live)
    real = b * seq * (cfg.attn_chunk if chunked else seq)
    return real - b * ((s1 + s2) * seq - s1 * s2)


# TrainConfig fields that decide a step's memory: two runs of one artifact
# agreeing on these (and on the step's row length and rows) peak alike. The
# anchor counts as on or off (its penalty holds param-sized arrays, whatever
# its weight); a bf16 latent's stochastic rounding draws a latent-sized noise
# array. Not here: the lrs, temperature, seed, steps, the write cadence, the
# canary and parity settings (the peak is reset after the gate and a canary,
# and the canaries are priced apart), lora_alpha, and batch_size: a step's
# memory follows the rows it takes, which the step shape (row length, rows)
# already compares, not the batch that set them (a batch of 16 over buckets
# to 18432 and a batch of 8 both take one row at 18432 tokens).
MEMORY_FIELDS = ("groups", "stream", "loss", "grad_checkpoint", "prefix",
                 "device", "cpu_stream_load", "latent_dtype", "latent_opt", "latent_layers",
                 "latent_rounding", "anchor", "lora_rank", "lora_rank_experts", "loss_chunk",
                 "attn_chunk", "scan_chunk", "mlp_chunk", "pipeline_cuts", "micro_rows")


def memory_signature(config: Mapping) -> dict:
    """A run record's config (as_json: late fields only when set) reduced to
    MEMORY_FIELDS, every absent field at its default, the anchor as on/off."""
    defaults = {f.name: f.default for f in dataclasses.fields(TrainConfig)
                if f.default is not dataclasses.MISSING}
    sig = {k: config.get(k, defaults.get(k)) for k in MEMORY_FIELDS}
    sig["anchor"] = bool(sig["anchor"])
    return sig


class SiblingPeak(NamedTuple):
    """A step peak another run measured, the run that measured it and the
    vqlab commit it ran (run.json `code`)."""
    peak: int
    run: Path
    commit: str | None


def peak_mismatch(other: Path, artifact: Path, cfg: TrainConfig,
                  shape: tuple[int, int]) -> str | None:
    """Why the step peak run `other` measured cannot price a step of `cfg`
    at `shape` on `artifact`, or None when it can: a recorded
    step_peak_bytes, the same mlx / mlx-lm / knurlogic versions (another mlx
    allocates another step), the same memory signature, the same step shape
    (row length, rows) and the same artifact bytes (run.json's
    artifact_fingerprint, wherever the artifact lives). The vqlab commit is
    the callers' to judge: a search accepts no drift, a named run any."""
    if not (other / RUN_JSON).exists() or not (other / STATE).exists():
        return f"no {RUN_JSON} and {STATE} in it"
    rec = read_json(other / RUN_JSON)
    mem = read_json(other / STATE).get("memory", {})
    checks = (
        (bool(mem.get("step_peak_bytes")), "it recorded no step_peak_bytes"),
        (rec.get("versions") == version_stamp.versions(),
         f"versions {rec.get('versions')}, here {version_stamp.versions()}"),
        (memory_signature(rec.get("config", {})) == memory_signature(cfg.as_json()),
         "another memory signature (MEMORY_FIELDS)"),
        (mem.get("step_shape") == list(shape),
         f"step shape {mem.get('step_shape')}, here {list(shape)}"),
        (bool(rec.get("artifact_fingerprint"))
         and provenance.fingerprint_matches(artifact, rec["artifact_fingerprint"]),
         "another artifact (its bytes)"))
    return next((why for ok, why in checks if not ok), None)


def _peak_of(other: Path) -> SiblingPeak:
    return SiblingPeak(int(read_json(other / STATE)["memory"]["step_peak_bytes"]), other,
                       read_json(other / RUN_JSON).get("code", {}).get("commit"))


def sibling_peak(run: Path, artifact: Path, cfg: TrainConfig, shape: tuple[int, int],
                 beside: Sequence[Path] = ()) -> SiblingPeak | None:
    """The largest step peak another run beside `run` (or beside any of
    `beside`: a queue preflight's real --out) measured that can price this
    step (`peak_mismatch`) under the same vqlab commit (a search vouches for
    nothing, so no code drift is accepted): the per-artifact measurement a
    new run's guard prices with in place of the seeds; None when no such run
    exists."""
    commit = provenance.code_state().get("commit")
    parents = dict.fromkeys(Path(r).parent for r in (run, *beside))
    others = (f.parent for parent in parents for f in parent.glob(f"*/{RUN_JSON}")
              if f.parent != Path(run) and peak_mismatch(f.parent, artifact, cfg, shape) is None)
    found = [peak for peak in map(_peak_of, others) if peak.commit == commit]
    return max(found) if found else None


def named_peak(other: Path, artifact: Path, cfg: TrainConfig,
               shape: tuple[int, int]) -> SiblingPeak:
    """The step peak run `other` measured (--price-from), for a step of `cfg`
    at `shape` on `artifact`. Named by the operator, so it may come from any
    vqlab commit (the operator vouches the step's code is unchanged; the
    guard logs the commit that measured it); every `peak_mismatch` field must
    agree, else DistillError names the first that does not."""
    why = peak_mismatch(other, artifact, cfg, shape)
    if why:
        raise DistillError(f"--price-from {other} cannot price this step: {why}")
    return _peak_of(other)


class TrainedSizes(NamedTuple):
    """What a LoRA / full-linear run trains, priced before loading
    (`fit distill train`'s `_trained_sizes`)."""
    lora: int            # LoRA adapter params, all layers
    lora_layer: int      # ...the largest decoder layer's
    full: int            # full-linear weights, all layers
    full_layer: int      # ...the largest layer's
    upcast_width: int    # the largest layer's adapted input widths (x top-k for experts)

    def held(self, stream: str) -> tuple[int, int]:
        """(LoRA params, full-linear weights) a step holds: one layer's
        under disk streaming, else all."""
        return ((self.lora_layer, self.full_layer) if stream == "disk"
                else (self.lora, self.full))


def trained_bytes(lora_params: int, full_weights: int, full_storage_bytes: int = 2) -> int:
    """The Adam-trained state of LoRA adapters (fp32, new tensors) and of
    full-linear weights (artifact tensors of `full_storage_bytes` each),
    counts as held at once (the largest layer's, disk-streamed)."""
    return (mem_estimate.adam_param_bytes(lora_params, mem_estimate.FP32_BYTES, False)
            + mem_estimate.adam_param_bytes(full_weights, full_storage_bytes, True))


def memory_estimate(artifact_bytes: int, tokens: int, stream: str = "",
                    measured_peak: int | None = None, latent_bytes: int = 0,
                    shape: float = 1.0, extra: int = 0, trained: int = 0,
                    dense: bool = False) -> int:
    """Bytes one training step of a `artifact_bytes` model will peak at with
    `tokens` positions alive per forward (in memory: batch x seq; streamed:
    one row), in mode `stream`, its activations `shape` x the reference's
    (`activation_scale`), plus `latent_bytes` of vq-latent state
    (latent_bytes_per_weight x the latent weights held at once), `trained`
    of LoRA / full-linear state (`trained_bytes`) and `extra` the seeds do
    not cover (`extra_bytes`); a run's measured step peak, when given,
    replaces the seeded model. `dense` (no MoE layout) takes the dense
    streamed body slope (DENSE_BODY_PER_1K)."""
    if measured_peak:
        return int(measured_peak * MEASURED_MARGIN)
    fixed, per_1k = ESTIMATE_COEFFS[stream]
    if dense and stream in MARGINED_SEEDS:
        per_1k = DENSE_BODY_PER_1K
    seeded = (int(artifact_bytes * fixed + per_1k * GIB * shape * tokens / 1024)
              + latent_bytes + trained + extra)
    return int(seeded * MEASURED_MARGIN) if stream in MARGINED_SEEDS else seeded


class StageCosts(NamedTuple):
    """The in-memory step's seeded estimate (`memory_estimate`, mode "")
    apportioned for a pipeline split (pipeline_train.choose_cuts prices a
    stage by these): each decoder layer its weights x the fixed
    coefficient plus its share of the activation and trained-state terms;
    the head (the top-level tensors' weights x the coefficient, plus the
    `extra` terms: the head's logits and loss) on the last stage; and the
    boundary every stage holds besides, the received hiddens of a whole
    batch and one microbatch's cotangent."""
    layers: list[int]
    head: int
    boundary: int

    def stage(self, lo: int, hi: int, last: bool) -> int:
        """Bytes the stage of layers [lo, hi) holds at its step's peak."""
        return sum(self.layers[lo:hi]) + (self.head if last else 0) + self.boundary


def pipeline_boundary_bytes(hidden: int, rows: int, seq: int, micro_rows: int) -> int:
    """What a pipeline stage holds at its cut besides its layers: a whole
    batch's received hiddens (a later stage keeps them across the GPipe
    wait) and one microbatch's cotangent, bf16."""
    return (rows + min(rows, max(1, micro_rows))) * seq * hidden * mem_estimate.BF16_BYTES


def stage_costs(layer_weights: Mapping[int, int], tokens: int, shape: float, extra: int,
                trained: int, boundary: int) -> StageCosts:
    """`layer_weights` (text weight bytes per decoder layer, -1 the top
    level: core.artifacts.artifact.text_layer_bytes) priced as the in-memory
    step at `tokens` positions -> StageCosts. Activations and the trained
    state are spread evenly over the layers (the seeds measure only their
    sum); a run's measured step peak replaces this once a stage has one."""
    fixed, per_1k = ESTIMATE_COEFFS[""]
    n = max(layer_weights) + 1
    body = (per_1k * GIB * shape * tokens / 1024 + trained) / n
    return StageCosts([int(layer_weights.get(i, 0) * fixed + body) for i in range(n)],
                      int(layer_weights.get(-1, 0) * fixed) + extra, boundary)


# ---------------------------------------------------------------- writes
# A run's default write budget (`--max-write-gb`): drive life, not space.
# Disk-paged vq-latent on the 35B rewrote ~400 GB of latents and moments a
# step (~400 TB a run); a run over this is refused unless --allow-heavy-writes.
MAX_WRITE_GB = 50.0


# Disk mode holds a latent-free run's masters and Adam moments in memory
# between checkpoints (stream_train.DiskPages.hold) when they total at most
# this: the 35B's rank-16 LoRA holds ~0.3 GB; a whole-linear run on it would
# hold ~400 GB and pages every step instead.
HOLD_MAX_BYTES = 8 * GIB


def pages_held(params: int, latent_weights: int) -> bool:
    """Whether disk mode holds its pages in memory and writes them only at a
    checkpoint: no latents (their codes must follow every step) and fp32
    masters plus two Adam moments, 3 x `params` bytes, within HOLD_MAX_BYTES."""
    return not latent_weights and 3 * params <= HOLD_MAX_BYTES


@dataclass(frozen=True)
class RunSizes:
    """The bytes a run's files are made of (`write_estimate`)."""
    params: int          # the non-latent trainables as fp32 masters
    latent_weights: int  # every latent weight (the band's, with --latent-layers)
    code_bytes: int      # those latents' codes in the artifact's stored form
    code_count: int      # their subvector count (a checkpoint's c: tensors, uint16)


def write_estimate(cfg: TrainConfig, sizes: RunSizes) -> dict:
    """Bytes the run will write: init (once), every checkpoint (disk mode:
    every layer's page every step unless `pages_held`, the pages being
    the checkpoint), every
    snapshot, best (at most once per canary) and final, latents kept as
    their codes in all but a checkpoint. `per_step_bytes` is the most one
    step writes; `total_bytes` the run. Exports are not counted (their own
    command). A --no-save run writes only its JSON records: 0 heavy bytes."""
    if cfg.no_save:
        return {"no_save": True, "checkpoint_bytes": 0, "checkpoints": 0, "kept_bytes": 0,
                "kept_files": 0, "per_step_bytes": 0, "total_bytes": 0}
    latents = sizes.latent_weights * LATENT_SIZES[cfg.latent_dtype]
    adam = 2 * sizes.params + (2 * latents if cfg.latent_opt == "adam" else 0)
    ckpt = sizes.params + latents + adam + 2 * sizes.code_count   # c: codes, uint16
    kept = sizes.params + sizes.code_bytes
    if cfg.stream == "disk" and not pages_held(sizes.params, sizes.latent_weights):
        n_ckpt = cfg.steps
    else:
        n_ckpt = cfg.steps // cfg.ckpt_every + (1 if cfg.steps % cfg.ckpt_every else 0)
    n_snap = cfg.steps // cfg.snapshot_every if cfg.snapshot_every else 0
    n_best = cfg.steps // cfg.eval_every + 1 if cfg.eval_every else 0
    total = sizes.params + n_ckpt * ckpt + (n_snap + n_best + 1) * kept
    return {"checkpoint_bytes": ckpt, "checkpoints": n_ckpt, "kept_bytes": kept,
            "kept_files": n_snap + n_best + 1,
            "per_step_bytes": ckpt + kept,      # a step that checkpoints and snapshots
            "total_bytes": total}


TRAIN_WRITE_ADVICE = ("Raise --ckpt-every / --snapshot-every, keep the latents in memory "
                      "(not --stream disk), use --latent-opt sign and --latent-dtype bf16")


def _train_write_detail(est: dict) -> str:
    return (f"{est['checkpoints']} checkpoint(s) of {est['checkpoint_bytes'] / 1e9:,.1f} GB, "
            f"{est['kept_files']} kept file(s) of {est['kept_bytes'] / 1e9:,.2f} GB; up to "
            f"{est['per_step_bytes'] / 1e9:,.1f} GB in one step")


def check_writes(est: dict, max_gb: float, allow: bool, detail: str | None = None,
                 advice: str = TRAIN_WRITE_ADVICE) -> dict:
    """The write guard (`--max-write-gb`, `--allow-heavy-writes`): refuse a
    job estimated to write over `max_gb` GB in total (`est["total_bytes"]`)
    unless `allow`; -> the record the job keeps (the estimate, the limit and
    whether it was overridden). `detail` says what the bytes are (default:
    a training run's write_estimate) and `advice` how to write fewer; a
    training run and kl-snapshots' exports share it."""
    rec = {**est, "max_write_gb": max_gb, "allow_heavy_writes": allow}
    if est["total_bytes"] > max_gb * 1e9 and not allow:
        raise DistillError(
            f"this would write ~{est['total_bytes'] / 1e9:,.0f} GB "
            f"({_train_write_detail(est) if detail is None else detail}), over the "
            f"{max_gb:g} GB budget. {advice}, or pass --allow-heavy-writes (recorded)")
    return rec


def _canary_step(state: State, evaluated: list[list[float]], strategy: Strategy, init: dict,
                 run: Path, cfg: TrainConfig, log: Callable[..., None]) -> None:
    """Record a canary (`Canaries.evaluate`: the KLs, then per-bucket ones
    when a canary is bucketed); keep the best params; stop when it rises
    above step 0. Best and stop gate on the pooled KLs."""
    kls = evaluated[0]
    state.canary.append([state.step, *evaluated])
    total = sum(kls)
    if state.best_canary is None or total < state.best_canary:
        state.best_canary, state.best_step = total, state.step
        keep(cfg, run / BEST, strategy.kept)
    drift = rel_delta(strategy.params(), init)
    log(f"canary step {state.step}: {_fmt(kls)}; max rel delta "
        f"{max(drift.values()):.2e} ({max(drift, key=drift.get)})")
    if cfg.canary_stop and total > sum(state.canary[0][1]):
        state.stopped = f"canary rose above its step-0 value at step {state.step}"


def _first_canary(model: nn.Module, state: State, canary: Canaries, strategy: Strategy,
                  run: Path, cfg: TrainConfig, log: Callable[..., None]) -> None:
    """The step-0 canary: the run's first entry, its best so far (kept), and
    a staged model's base-only one (`_base_canary`)."""
    state.canary.append([0, *canary.evaluate()])
    state.best_canary = sum(state.canary[0][1])
    keep(cfg, run / BEST, strategy.kept)
    log(f"canary step 0: {_fmt(state.canary[0][1])}")
    _base_canary(model, canary, run, 0, cfg, log)


def _base_canary(model: nn.Module, canary: Canaries, run: Path, step: int,
                 cfg: TrainConfig, log: Callable[..., None]) -> None:
    """On a staged model, the canaries again with every refinement stage off
    (the base alone; the loop's canary is all stages on), logged and
    appended to STAGE_CANARY_LOG: the two ends of the states stage dropout
    trains for. Nothing on an unstaged model. The loop runs it at step 0,
    and later only when the run trains more than stage-alpha: the stages'
    factors alone cannot move the base."""
    if (step and not cfg.groups - {vq_train.Group.STAGE_ALPHA}) \
            or not vq_train.staged_modules(model):
        return
    with vq_train.stages_on(model, 0):
        kls = canary.evaluate()[0]
    log(f"canary step {step} base only (stages off): {_fmt(kls)}")
    with (run / STAGE_CANARY_LOG).open("a") as f:
        f.write(json.dumps({"step": step, "stages_on": 0, "kl": kls}) + "\n")


def _fmt(kls: Sequence[float]) -> str:
    return ", ".join(f"{1000 * k:.3f}" for k in kls) + " mnats"


STAGES_DIR = "stages"     # a pipelined run: one sub-run per stage (stage_runs)


def stage_runs(run: Path) -> list[Path]:
    """The runs holding `run`'s params: its stage sub-runs (stages/<lo>-<hi>,
    each rank's own params, checkpoints and snapshots), else `run` itself."""
    subs = sorted((Path(run) / STAGES_DIR).glob("*-*"),
                  key=lambda d: int(d.name.split("-")[0]))
    return subs or [Path(run)]


def init_files(run: Path) -> list[Path]:
    """The init.safetensors holding `run`'s initial values: its stage
    sub-runs' (each its own params), else its own."""
    return [sub / INIT for sub in stage_runs(run)]


def initial_params(run: Path) -> dict[str, mx.array]:
    """The fp32 values `run` started from (`initial`): a pipelined run's
    stages unioned, as export and the build record read them."""
    return {k: v for f in init_files(run) for k, v in mx.load(str(f)).items()}


def run_state(run: Path) -> State:
    """The State of `run` (an empty one when none is written): a pipelined
    run's is its first stage's, since every stage logs the same steps,
    canaries and stop (the last stage relays them)."""
    return State.read(stage_runs(run)[0]) or State()


def tuned_params(run: Path, step: int, ckpt: Checkpointer | None = None
                 ) -> dict[str, mx.array]:
    """The params `fit distill export` writes: the final ones (step 0, a
    finished run), else step `step`'s snapshot, else the checkpointer's
    record of that step; raises DistillError when none holds it. A
    pipelined run's are the union of its stage sub-runs' (each holds only
    its own layers' params, keyed by their full paths)."""
    subs = stage_runs(run)
    if subs != [Path(run)]:
        return {k: v for sub in subs
                for k, v in tuned_params(sub, step, WholeCheckpointer(sub)).items()}
    run = Path(run)
    require_saved(run)
    if not step:
        state = State.read(run)
        if state is None or not state.done:
            raise DistillError(f"{run} has not finished training "
                               f"(step {state.step if state else 0})")
        return dict(mx.load(str(run / FINAL)))
    if snapshot(run, step).exists():
        return dict(mx.load(str(snapshot(run, step))))
    got = ckpt.params_at(step) if ckpt is not None else None
    if got is None:
        raise DistillError(f"{run} kept no params at step {step} (--snapshot-every, or a "
                           f"retained checkpoint)")
    return got


# ------------------------------------------------------------ run record
def run_record(artifact: Path, targets: Path, canary_caches: list[Path], cfg: TrainConfig,
               dtypes: dict, n_layers: int | None = None,
               init_from: dict | None = None, data: dict | None = None,
               skip_seen: dict | None = None) -> dict:
    """What a run IS (a resume must match it exactly, export reads it):
    inputs by identity, the settings, the vqlab commit and mlx / mlx-lm
    versions that ran it (restamped on resume), and each trainable tensor's storage
    dtype (`dtypes`: the unfrozen model's, from `masters`). Disk mode also
    records the decoder's `n_layers`: a step's page set is whole only with
    one page per layer. `init_from` (distill_export.start_from's record:
    the source run, its step, a hash of the values) joins the identity of
    a run started from another run's params; `data` (a bucketed run's
    BucketSchedule.as_json) the step-by-step data order, `skip_seen`
    (distill_seen.skip_seen's record) the row subset it draws from. A bucketed
    targets set is named by its buckets.json, which carries every bucket
    meta's sha256. Targets from an unvalidated scorer add
    `unvalidated_targets: true` (cmd_train refuses them without the flag)."""
    extra = {"n_layers": n_layers} if cfg.stream == "disk" else {}
    if init_from is not None:
        extra["init_from"] = init_from
    if data is not None:
        extra["data"] = data
    if skip_seen is not None:
        extra["skip_seen"] = skip_seen
    if unvalidated(targets):          # trained past the refusal: --allow-unvalidated-targets
        extra["unvalidated_targets"] = True
    return {**extra, "schema": RUN_SCHEMA, "artifact": str(artifact.resolve()),
            "artifact_fingerprint": provenance.shard_fingerprint(artifact),
            "targets": str(targets.resolve()),
            "targets_meta_sha256": sha256_file(meta_file(targets)),
            "canary_caches": [str(c.resolve()) for c in canary_caches],
            "config": cfg.as_json(), "trainable": sorted(dtypes),
            "dtypes": {k: str(v).rsplit(".", 1)[-1] for k, v in dtypes.items()},
            "code": provenance.code_state(), "versions": version_stamp.versions()}


# run.json keys a resume does not compare as values. The fingerprint is
# checked in its stamp's own format and NEVER restamped: a v1 stamp names the
# bytes only as v1 saw them, and restamping it v2 from today's bytes would
# certify, at v2 strength, bytes the run never trained on. So a v1 run stays
# a v1 run for its lifetime (export / apply_tuned say so). Code and versions
# say what last ran the run (an upgrade mid-run is kept in `restamped`, not
# refused).
RESTAMPED = ("code", "versions")


def check_run_record(run: Path, rec: dict) -> bool:
    """True when `run` already holds this run (a resume); False when it holds
    none. A run.json recording anything else is refused, naming the keys."""
    f = Path(run) / RUN_JSON
    if not f.exists():
        return False
    old = read_json(f)
    if old.get("config", {}).get("no_save") or rec["config"].get("no_save"):
        raise DistillError(f"{run} already holds a run record, and a --no-save run keeps "
                           f"no params to resume from; give each measurement a new --out")
    # init_from / skip_seen either way: a resume without the flag is another run
    diff = sorted(k for k in {*rec, "init_from", "skip_seen"}
                  if k not in (*RESTAMPED, "artifact_fingerprint")
                  and old.get(k) != rec.get(k))
    stamp = old.get("artifact_fingerprint", "")
    if not provenance.fingerprint_matches(rec["artifact"], stamp):
        diff.append("artifact_fingerprint")
    if diff:
        hint = (" (a stage-alpha run recorded before --stage-alpha-lr trained at --lr: "
                "resume it with --stage-alpha-lr 0)"
                if "config" in diff and rec["config"].get("stage_alpha_lr")
                and "stage_alpha_lr" not in old.get("config", {}) else "")
        raise DistillError(f"{run} holds a different run ({', '.join(diff)} differ); give "
                           f"a new --out, or re-run with the settings it records{hint}")
    restamp = {k: rec[k] for k in RESTAMPED if k in rec and old.get(k) != rec[k]}
    if restamp:
        # another commit / mlx resuming: brought to the current stamp, the
        # old values kept
        write_json_atomic(f, {**old, **restamp, "restamped": [
            *old.get("restamped", []), {k: old.get(k) for k in restamp}]})
    return True


def check_exportable(artifact: Path, params: dict, paths: Iterable[str]) -> None:
    """Every named parameter must be a tensor of the artifact, same shape
    and dtype, and BIT-EQUAL to what the model loaded: a value the loader's
    sanitize() transformed (a norm offset, a renamed key) would export
    tuned numbers into the wrong place. A probe's parameters (vq-offsets,
    per-expert codebooks) are no artifact tensors (export materializes them
    into plain weights), nor is a vq-latent (export turns it into the
    module's codes, `distill_export.latent_codes`), nor a LoRA adapter
    (export merges it, `distill_export.merge_lora`): none is checked."""
    paths = [p for p in paths if not vq_train.is_unstored(p)]
    art = Artifact.open(artifact)
    missing = [p for p in paths if p not in art.index]
    if missing:
        raise DistillError(f"{len(missing)} trainable parameters are not artifact tensors "
                           f"(renamed by the loader?), e.g. {missing[:3]}; export could not "
                           f"place them")
    for shard in sorted({art.index[p] for p in paths}):
        with mx.stream(mx.cpu):
            # by the LINK path: a hub snapshot's realpath is an extension-less
            # blob whose format mx.load cannot infer
            stored = mx.load(str(art.dir / shard))
            for p in (p for p in paths if art.index[p] == shard):
                s, v = stored[p], params[p]
                if s.shape != v.shape or s.dtype != v.dtype or not mx.array_equal(s, v).item():
                    raise DistillError(f"{p} as loaded differs from the artifact's bytes (the "
                                       f"loader transforms it); it cannot be trained and "
                                       f"exported")
        del stored


# The training graph models the decode+GEMM arm of every VQ module, which no
# step's N ever leaves. The runtime's fused kernels round differently
# (vq_dense: never bit-identical), ~1 bf16 ulp per projection, which 64
# layers of Qwen3.8-27B amplified to 2.8e-2 of max |logit| at 16 tokens.
# The gates and arms are the student's own runtime's (vq_train.module_tokens,
# module_arm): a bundle bakes its own defaults, a pin sets flags. Above its
# gate a dense VQLinear runs decode-gemm, the graph's arm; a VQSwitchLinear
# by default runs gemmseg2 (or a requantized gather under VQ_PREFILL_EXPAND),
# which the graph does not model, so a MoE parity there compares the graph
# with gemmseg2 and the record says so.
PARITY_ARM_MIXED = "mixed"


def experts_per_token(config: dict) -> int:
    """The experts a token routes to under an artifact's config.json (0: dense)."""
    layout = moe_layout(config)
    return layout.top_k if layout else 0


def priced_fused_tokens(config: dict) -> int:
    """The fused-gate tokens a price assumes before any model loads: this
    repo's runtime at its widest (the legacy MoE cutoff whatever the
    flags), so a bundle of an older vintage is not under-priced."""
    gates = vq_train.fused_gates((vars(vq_dense), vars(vq_switch)), flags=False)
    return gates.tokens(experts_per_token(config))


def parity_tokens(cfg: TrainConfig | None, n_tokens: int, row: int,
                  fused: int = 0) -> int:
    """The tokens the parity gate compares: `n_tokens` (0: none), raised past
    `fused` (the tokens the runtime's fused gates still take,
    vq_train.FusedGates.tokens) so the runtime runs the arm the graph
    models, and past the run's widest attention / scan / MLP chunk so the
    chunked path is exercised, never past the row."""
    if n_tokens <= 0:
        return 0
    widest = max(cfg.attn_chunk, cfg.scan_chunk, cfg.mlp_chunk) if cfg else 0
    return min(row, max(n_tokens, fused + 1 if fused else 0,
                        widest + 1 if widest else 0))


def parity_bytes(artifact_bytes: int, tokens: int, vocab: int, shape: float = 1.0,
                 dense: bool = False) -> int:
    """The parity gate's peak (`vq_train.parity`): the weights, one layer's
    training graph over `tokens` positions at a time (the streamed slope:
    `traced_stage_logits` cuts each layer before the next), the runtime's
    and the graph's logits in the model dtype, and one position slice of
    fp32 comparison arrays (PARITY_SLICE_COPIES). Before 2026-10-25 the
    graph side held every layer's graph at once, unpriced: 2048 tokens of
    the 35B swapped a 128 GB box past 80 GB."""
    if tokens <= 0:
        return 0
    return (memory_estimate(artifact_bytes, tokens, "resident", shape=shape, dense=dense)
            + mem_estimate.logits_bytes(tokens, vocab, mem_estimate.BF16_BYTES, 2)
            + mem_estimate.logits_bytes(min(tokens, topk_cache.POSITION_SLICE), vocab,
                                        copies=PARITY_SLICE_COPIES))


# fp32 [slice, vocab] arrays compare_logits holds at once: the two logits'
# casts, the runtime's logprobs, the graph's
PARITY_SLICE_COPIES = 4


def parity_gate(model: nn.Module, tokens: np.ndarray, n_tokens: int, tol: float,
                top_k: int, log: Callable[..., None], cfg: TrainConfig | None = None,
                measure: Callable[..., dict] | None = None,
                routed: int = 0, agree: Callable[[int], int] | None = None) -> dict:
    """vq_train.parity on the first n_tokens of the first row, its KL over
    the targets' `top_k`; refuse above tol (the max |diff| relative to max
    |logit|; the KL in mnats is recorded beside it, not gated). n_tokens 0
    records a skip, for a CPU run where the runtime's Metal kernels cannot
    execute. n_tokens is raised past the student's own runtime's fused gates
    (the widest vq_train.module_tokens over its VQ modules, each read from
    the code defining its class), and
    under `cfg`'s attention, scan or MLP chunking (the graph runs chunked)
    past the larger chunk, as far as the row goes (`parity_tokens`), so
    the paths a step runs are what is compared; the chunked head
    (loss_chunk) changes the loss's arithmetic, not the logits, so it does
    not enter (check_chunked covers it). `measure` takes vq_train.parity's
    place, with its arguments after the model (a pipelined run's,
    pipeline_train.parity, chained through its stages), and `agree` makes
    every rank's token count one (the max over the ranks) before it runs.
    `routed` is a MoE student's routed experts per token
    (`experts_per_token`). The record's "arms" counts the VQ modules by the
    arm their own runtime runs at those tokens (vq_train.module_arm) and
    "arm" names it when it is one arm (`mixed` otherwise): a row too short
    to clear the fused gates compares a fused arm, and a MoE student above
    its gate compares gemmseg2 (or expand-*), not the graph's decode-gemm.
    The tolerance gates whichever arm ran; a number off the graph's arm is
    logged as such, so it is not read as graph-against-graph."""
    if n_tokens <= 0:
        log("parity check SKIPPED (--parity-tokens 0): the runtime forward was not compared")
        return {"skipped": True}
    attn, scan, mlp = (cfg.attn_chunk, cfg.scan_chunk, cfg.mlp_chunk) if cfg else (0, 0, 0)
    vq = [m for _, m in model.named_modules() if vq_train.is_vq_module(m)]
    fused = max((vq_train.module_tokens(m, routed) for m in vq), default=0)
    n = parity_tokens(cfg, n_tokens, tokens.shape[1], fused)
    if agree is not None:
        n = agree(n)
    if n > n_tokens:
        log(f"parity on {n} tokens, not {n_tokens}: past the runtime's fused gates "
            f"({fused} tokens) and the widest chunk (attention {attn}, scan {scan}, "
            f"MLP {mlp}), up to the row's {tokens.shape[1]}")
    arms = dict(collections.Counter(vq_train.module_arm(m, n, routed) for m in vq))
    arm = next(iter(arms)) if len(arms) == 1 else (
        PARITY_ARM_MIXED if arms else vq_train.ARM_GRAPH)
    if set(arms) - {vq_train.ARM_GRAPH}:
        log(f"parity is NOT graph against graph on every module: at {n} tokens the runtime "
            f"runs {arms} (the graph models {vq_train.ARM_GRAPH}); --parity-tol {tol} gates "
            f"the logits against those arms")
    mx.reset_peak_memory()
    rep = (measure or functools.partial(vq_train.parity, model))(tokens[:1, :n], top_k,
                                                                  attn, scan, mlp)
    # its own peak, apart from the step's (_take_step resets before it measures)
    rep.update(tol=tol, arm=arm, arms=arms, peak_bytes=int(mx.get_peak_memory()))
    mx.reset_peak_memory()
    log(f"parity: max |diff| {rep['max_abs_diff']:.4g} ({rep['max_rel_diff']:.2e} of max "
        f"|logit|), top-{top_k} KL {rep['topk_kl_mnats']:.4g} mnats, argmax agreement "
        f"{rep['argmax_agreement']:.4f}")
    if rep["max_rel_diff"] > tol:
        raise DistillError(f"the training graph's logits differ from the runtime's by "
                           f"{rep['max_rel_diff']:.2e} (> --parity-tol {tol}); tuned params "
                           f"would be tuned for a different interpreter")
    return rep
