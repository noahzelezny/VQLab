"""vqlab fit refine -- graduated refinement stages on a frozen VQ base (the accordion).

THE IDEA (lab plan 2026-11-06, graduated refinement). Keep a shipped VQ base
(the 397B VQ-2.2) whole and add STAGES that quantize what it leaves of the
bf16 teacher, so a runtime moves between rungs by loading or dropping stages
per layer, never reloading the base:

    W_k = base + sum_{j<=k} s_j * C[codes_j]

Every stage codes d-dim subvectors into ONE universal codebook C (default
d8-K256 aligned with a d8 base's codes, d4-K16 otherwise: both 1 bit/weight;
`stage_geometry`), fit by k-means to seeded N(0, 1) samples and stored
once for every module and every stage. A stage's per-(row, 64-group) scale
is either

  derived  s_j = alpha_j * base_scale: the base's own per-group scales times
           one float per (module, stage), so a stage adds 0 bytes per weight
           beyond its codes;
  stored   one fp16 scale per (row, group) per stage, +16/group bits/weight
           (S1's arm, the comparison).

Fitting is
  greedy   stage k fit on what stages < k left (S1, lab/scripts/s1_stage.py);
  joint    Drop-by-Drop's nested objective, sum_k w_k ||r - P_k||^2 over the
           prefix reconstructions P_1..P_K, minimised by coordinate descent
           from the greedy start: each stage's codes and scale re-picked
           given every other stage. The terms a stage touches collapse to its
           distance from the weighted mean of its prefix targets, so one
           nearest-code search per stage is exact GIVEN its scale, and the
           least-squares scale exact given its codes: the two alternate, a
           descent, not an exact joint minimisation. The best iterate under the
           nested objective is kept, so it never ends above greedy's. It is a
           TRADE: a stage-1 code moved to help stage 2 costs stage 1, so joint
           can lose at 1 stage while winning at the deepest; the table says.

The distance is weight-space MSE (`Metric.MSE`). An activation-weighted
metric (Drop-by-Drop's WMSE with calibration inputs) would replace the code
search and the scale fit in `_pick_codes` / `_fit_scale`; it needs Grams this
tool does not read, so it is not offered.

The input is a real-weight sample (npz + its json): per module key
`<name>.teacher`, `.w22` (the base, decoded), `.w35` (the comparator rung,
decoded), `.live` (rows live in both rungs; only those are compared),
`.scales22` (the base's per-group scales), and the json's `geo22` / `geo35`
geometry (k, dim, group, pack_bits, experts, out, in) per module.

WEIGHT ERROR IS NOT KL (law I.6): relative weight error does not rank output
damage across geometries. This tool prices stages and screens methods; only a
materialized arm on the paired KL gate (kl-ladder / kl-pair) decides.

    vqlab fit refine --sample s1_real.npz [--json s1_real.json] --out refine.json \\
        [--stages 2] [--sweeps 6] [--seed 1234]
    vqlab fit refine write ...    the stages for a real artifact (refine_write.py)
    vqlab fit refine mask ...     a pin of a subset of written stages (refine_mask.py)
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from itertools import pairwise
from pathlib import Path

import numpy as np

from vqlab.core.artifacts.codepack import SCALE_BITS, stored_bpw
from vqlab.fit.kmeans import assign, kmeanspp_init, lloyd
from vqlab.util.fs import read_json, write_json

log = logging.getLogger(__name__)

STAGE_K = 16            # universal codebook entries: log2(16)/4 = 1 bit/weight at d4
STAGE_DIM = 4
# On a d8 base the stage codebook is d8-K256 (also 1 bit/weight), its
# subvectors aligned with the base's codes: on the real sample it closed the
# gap to the 3.5 at matched bytes to +7.6% vs +11-12% for d4-K16 (2026-11-09).
ALIGNED_D8 = (256, 8)
CODEBOOK_SAMPLES = 200_000   # N(0, 1) draws the universal codebook is fit on (S1's count)
CODEBOOK_ITERS = 20          # Lloyd iterations (S1's count)
ALPHA_ITERS = 4         # derived scale: code pick <-> least-squares alpha rounds
SWEEPS = 6              # joint coordinate-descent sweeps over all stages
ALPHA_BYTES = 4         # one fp32 alpha per (module, stage) under derived scales
EPS = 1e-12             # S1's guard on a zero-RMS group


class RefineError(ValueError):
    """A sample this tool refuses (shapes or geometry that do not line up)."""


class Scales(Enum):
    DERIVED = "derived"
    STORED = "stored"


class Method(Enum):
    GREEDY = "greedy"
    JOINT = "joint"


class Metric(Enum):
    """Distance the codes and scales are fit under (only weight-space MSE today)."""
    MSE = "mse"


@dataclass(frozen=True)
class Geometry:
    """One rung's VQ geometry for a module, as the sample json records it."""
    k: int
    dim: int
    group: int
    pack_bits: int          # 0 = codes stored byte-aligned (no pack_bits in the json)
    experts: int
    out: int
    inp: int

    @classmethod
    def from_json(cls, g: dict) -> Geometry:
        return cls(int(g["k"]), int(g["dim"]), int(g["group"]), int(g.get("pack_bits", 0)),
                   int(g["experts"]), int(g["out"]), int(g["in"]))

    def bits_per_weight(self) -> float:
        """Stored bits per weight, codebook amortized (codepack.stored_bpw;
        no pack_bits = byte-aligned codes)."""
        return stored_bpw(self.dim, self.k, self.group, self.pack_bits,
                          self.experts * self.out * self.inp)


@dataclass
class Module:
    """One module's live rows, flattened over its sampled experts to [rows, in]."""
    name: str
    teacher: np.ndarray
    base: np.ndarray
    comparator: np.ndarray
    base_scales: np.ndarray       # [rows, in // group]
    geo_base: Geometry
    geo_cmp: Geometry


@dataclass
class StageFit:
    """The fitted stages of one arm: each stage's reconstruction, its
    per-(row, group) scale, and (derived scales) its alpha."""
    contribs: list[np.ndarray] = field(default_factory=list)
    scales: list[np.ndarray] = field(default_factory=list)
    alphas: list[float] = field(default_factory=list)

    def copy(self) -> StageFit:
        return StageFit([c.copy() for c in self.contribs], [s.copy() for s in self.scales],
                        list(self.alphas))

    def prefix(self, k: int) -> np.ndarray:
        """Sum of the first k stages' reconstructions."""
        return np.sum(self.contribs[:k], axis=0)


# ------------------------------------------------------------------ input
def load_sample(npz: Path, meta: Path) -> list[Module]:
    """Read the real-weight sample; refuse any module whose arrays or
    geometry do not line up (a wrong pairing would print a plausible table)."""
    info = read_json(meta)["modules"]
    with np.load(npz) as z:
        return [_module(name, {s: z[f"{name}.{s}"] for s in
                               ("teacher", "w22", "w35", "live", "scales22")},
                        info[name]) for name in info]


def _module(name: str, a: dict[str, np.ndarray], info: dict) -> Module:
    geo_b, geo_c = Geometry.from_json(info["geo22"]), Geometry.from_json(info["geo35"])
    t = a["teacher"]
    for key in ("w22", "w35"):
        if a[key].shape != t.shape:
            raise RefineError(f"{name}: {key} {a[key].shape} != teacher {t.shape}")
    if t.ndim != 3 or a["live"].shape != t.shape[:2]:
        raise RefineError(f"{name}: live {a['live'].shape} does not index teacher {t.shape}")
    rows_in = t.shape[2]
    if rows_in % geo_b.group:
        raise RefineError(f"{name}: in={rows_in} / group={geo_b.group}")
    if a["scales22"].shape != (*t.shape[:2], rows_in // geo_b.group):
        raise RefineError(f"{name}: scales22 {a['scales22'].shape} is not one per "
                          f"{geo_b.group}-group of {t.shape}")
    live = a["live"].astype(bool)
    f32 = {k: a[k][live].astype(np.float32) for k in ("teacher", "w22", "w35", "scales22")}
    return Module(name, f32["teacher"], f32["w22"], f32["w35"], f32["scales22"],
                  geo_b, geo_c)


def stage_geometry(base_dim: int, k: int | None = None, dim: int | None = None
                   ) -> tuple[int, int]:
    """(k, dim) of the stage codebook for a base of subvector width
    `base_dim`: the given pair, else d8-K256 aligned with a d8 base, d4-K16
    otherwise. Both default pairs cost 1 bit/weight."""
    if (k is None) != (dim is None):
        raise RefineError("give both the stage codebook's k and dim, or neither")
    if k is not None and dim is not None:
        return k, dim
    return ALIGNED_D8 if base_dim == 8 else (STAGE_K, STAGE_DIM)


def universal_codebook(seed: int, k: int = STAGE_K, dim: int = STAGE_DIM) -> np.ndarray:
    """The one stage codebook: k-means++ then Lloyd on seeded N(0, 1) draws (numpy only)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((CODEBOOK_SAMPLES, dim)).astype(np.float32)
    return lloyd(x, kmeanspp_init(x, k, rng), CODEBOOK_ITERS, rng, prefer_mx=False)


# ---------------------------------------------------------------- stages
def _groups(x: np.ndarray, group: int) -> np.ndarray:
    return x.reshape(x.shape[0], -1, group)


def code_ids(target: np.ndarray, s: np.ndarray, cb: np.ndarray, group: int) -> np.ndarray:
    """Index of the nearest codebook point to target/s per subvector,
    [rows, in / dim]. A zero-scale group is coded as if its scale were 1
    (its decoded contribution is 0 either way)."""
    tg = _groups(target, group)
    safe = np.where(s != 0, s, 1.0)
    return assign((tg / safe).reshape(-1, cb.shape[1]), cb, prefer_mx=False
                  ).reshape(target.shape[0], -1)


def _pick_codes(target: np.ndarray, s: np.ndarray, cb: np.ndarray, group: int
                ) -> tuple[np.ndarray, np.ndarray]:
    """Nearest codebook point to target/s per subvector: (the chosen points
    per group, s * them in target's shape). A zero-scale group gets 0."""
    tg = _groups(target, group)
    c = cb[code_ids(target, s, cb, group)].reshape(tg.shape)
    return c, (c * s).reshape(target.shape)


def _stored_rms(target: np.ndarray, group: int) -> np.ndarray:
    """S1's stored scale: per-(row, group) RMS of the target, rounded to fp16."""
    tg = _groups(target, group)
    s = np.sqrt((tg ** 2).mean(-1, keepdims=True)) + EPS
    return s.astype(np.float16).astype(np.float32)


def _fit_scale(target: np.ndarray, c: np.ndarray, base_s: np.ndarray | None,
               group: int) -> tuple[np.ndarray, float | None]:
    """Least-squares scale for fixed codes c: one alpha over base_s (derived)
    or one fp16 value per group (stored). Returns (per-group s, alpha)."""
    tg = _groups(target, group)
    if base_s is not None:
        num, den = alpha_terms(target, c, base_s, group)
        alpha = num / den if den > 0 else 0.0
        return alpha * base_s, alpha
    den = (c * c).sum(-1, keepdims=True)
    s = np.where(den > 0, (tg * c).sum(-1, keepdims=True) / np.where(den > 0, den, 1.0), 0.0)
    return s.astype(np.float16).astype(np.float32), None


def alpha_terms(target: np.ndarray, c: np.ndarray, base_s: np.ndarray, group: int
                ) -> tuple[float, float]:
    """(numerator, denominator) of the derived scale's least-squares alpha
    for fixed code points c [rows, groups, group]: sums over rows, so a
    module fit in row chunks adds its chunks' terms."""
    tg, u = _groups(target, group), c * base_s
    return float((tg * u).sum()), float((u * u).sum())


def rms_terms(target: np.ndarray, base_s: np.ndarray, group: int) -> tuple[float, int]:
    """(sum of squares, count) of target / base_s over groups with a live
    scale: the derived scale's starting alpha is sqrt(sum / count)."""
    tg = _groups(target, group)
    live = np.broadcast_to(base_s > 0, tg.shape)
    q = np.divide(tg, base_s, where=live, out=np.zeros_like(tg))[live]
    return float((q.astype(np.float64) ** 2).sum()), int(q.size)


def _fit_stage(target: np.ndarray, cb: np.ndarray, base_s: np.ndarray | None,
               group: int) -> tuple[np.ndarray, np.ndarray, float | None]:
    """One greedy stage on `target`. Stored: S1's stage step (fp16 RMS
    scale, nearest code; S1's codebook came from another k-means init).
    Derived: alpha from the normalized RMS, then rounds of code pick and
    least-squares alpha."""
    if base_s is None:
        s = _stored_rms(target, group)
        return _pick_codes(target, s, cb, group)[1], s, None
    sq, n = rms_terms(target, base_s, group)
    alpha: float | None = math.sqrt(sq / n) if n else 0.0
    s = (alpha or 0.0) * base_s
    for _ in range(ALPHA_ITERS):
        c, _ = _pick_codes(target, s, cb, group)
        s, alpha = _fit_scale(target, c, base_s, group)
    return _pick_codes(target, s, cb, group)[1], s, alpha


def nested_objective(residual: np.ndarray, fit: StageFit, weights: Sequence[float]) -> float:
    """sum_k w_k ||r - P_k||^2: Drop-by-Drop's nested loss in weight space."""
    p, total = np.zeros_like(residual), 0.0
    for w, c in zip(weights, fit.contribs, strict=True):
        p += c
        total += w * float(((residual - p).astype(np.float64) ** 2).sum())
    return total


def fit_stages(residual: np.ndarray, base_scales: np.ndarray, cb: np.ndarray, *,
               stages: int, scales: Scales, method: Method, group: int,
               sweeps: int = SWEEPS, weights: Sequence[float] | None = None,
               metric: Metric = Metric.MSE) -> StageFit:
    """Fit `stages` refinement stages to `residual` (= teacher - base)."""
    if metric is not Metric.MSE:
        raise RefineError(f"metric {metric} is not implemented")
    if residual.shape[1] != base_scales.shape[1] * group:
        raise RefineError(f"residual {residual.shape} vs scales {base_scales.shape}")
    if group % cb.shape[1]:
        raise RefineError(f"group {group} is not a whole number of d{cb.shape[1]} subvectors")
    base_s = base_scales[..., None] if scales is Scales.DERIVED else None
    fit, left = StageFit(), residual
    for _ in range(stages):
        rec, s, alpha = _fit_stage(left, cb, base_s, group)
        fit.contribs.append(rec)
        fit.scales.append(s)
        if alpha is not None:
            fit.alphas.append(alpha)
        left = left - rec
    if method is Method.JOINT:
        fit = _joint(residual, fit, cb, base_s, group, sweeps,
                     list(weights) if weights else [1.0] * stages)
    return fit


def _joint(residual: np.ndarray, fit: StageFit, cb: np.ndarray, base_s: np.ndarray | None,
           group: int, sweeps: int, weights: list[float]) -> StageFit:
    """Coordinate descent on the nested objective from the greedy fit.

    For stage m only the prefixes k >= m depend on it, and
    sum_{k>=m} w_k ||t_k - x||^2 = W ||tbar - x||^2 + const, with t_k the
    prefix-k target without stage m and tbar their w-weighted mean. So the
    stage's codes are the nearest to tbar/s and its scale the least squares
    on tbar. Codes are exact given the scale and the scale exact given the
    codes; alternating them is a descent, not an exact block minimisation."""
    if len(weights) != len(fit.contribs):
        raise RefineError(f"{len(weights)} weights for {len(fit.contribs)} stages")
    best, best_obj = fit, nested_objective(residual, fit, weights)
    cur = fit.copy()
    n = len(cur.contribs)
    for _ in range(sweeps):
        for m in range(n):
            prefixes = np.cumsum(np.stack(cur.contribs), axis=0)
            w = np.asarray(weights[m:], np.float32)
            mean_p = np.tensordot(w, prefixes[m:], axes=1) / w.sum()
            tbar = residual - mean_p + cur.contribs[m]
            c, _ = _pick_codes(tbar, cur.scales[m], cb, group)
            s, alpha = _fit_scale(tbar, c, base_s, group)
            cur.contribs[m] = (c * s).reshape(tbar.shape)
            cur.scales[m] = s
            if alpha is not None:
                cur.alphas[m] = alpha
        obj = nested_objective(residual, cur, weights)
        if obj < best_obj:
            best, best_obj = cur.copy(), obj
    return best


# ----------------------------------------------------------------- report
def stage_bits(scales: Scales, group: int, k: int = STAGE_K, dim: int = STAGE_DIM
               ) -> tuple[float, float]:
    """(code bits, scale bits) per weight of one stage. Derived scales cost 0
    per weight: their alpha is ALPHA_BYTES per module, counted in `fixed_bytes`."""
    return math.log2(k) / dim, (SCALE_BITS / group if scales is Scales.STORED else 0.0)


def rel_err(teacher: np.ndarray, w: np.ndarray) -> float:
    """||teacher - w|| / ||teacher|| in float64."""
    t = teacher.astype(np.float64)
    return float(np.linalg.norm(t - w) / np.linalg.norm(t))


def bits_to_reach(points: Sequence[tuple[float, float]], err: float) -> tuple[float, bool]:
    """Bits at which the (bits, err) curve reaches `err`, log-linear in error
    between neighbouring points; past the last point, the last segment is
    extrapolated from the last segment that still falls (flag True; nan when
    none does). An error the base already meets costs 0 bits."""
    if err >= points[0][1]:
        return points[0][0], False
    for (b0, e0), (b1, e1) in pairwise(points):
        if e1 <= err <= e0:
            if e0 == e1:
                return b0, False
            return b0 + (b1 - b0) * math.log(e0 / err) / math.log(e0 / e1), False
    falling = [(p, q) for p, q in pairwise(points) if p[1] > q[1]]
    if not falling:
        return math.nan, True
    (b0, e0), (b1, e1) = falling[-1]
    return b1 + (b1 - b0) * math.log(e1 / err) / math.log(e0 / e1), True


def err_at_bits(points: Sequence[tuple[float, float]], bits: float) -> tuple[float, bool]:
    """Error of the curve at `bits` (log-linear; extrapolated past the ends, flag True)."""
    for (b0, e0), (b1, e1) in pairwise(points):
        if b0 <= bits <= b1:
            return e0 * (e1 / e0) ** ((bits - b0) / (b1 - b0)), False
    (b0, e0), (b1, e1) = points[-2:] if bits > points[-1][0] else points[:2]
    return e0 * (e1 / e0) ** ((bits - b0) / (b1 - b0)), True


@dataclass
class ArmRow:
    """One module x arm: the curve, the comparator, and the gap at matched bytes."""
    module: str
    arm: str
    bits: list[float]
    err: list[float]
    alphas: list[float]
    fixed_bytes: int
    bits_cmp: float
    err_cmp: float
    err_at_cmp_bits: float
    gap_at_cmp_bits: float
    bits_to_cmp_err: float
    err_at_cmp_bits_extrapolated: bool
    bits_to_cmp_err_extrapolated: bool


def run_arm(mod: Module, cb: np.ndarray, *, stages: int, scales: Scales, method: Method,
            sweeps: int = SWEEPS, weights: Sequence[float] | None = None) -> ArmRow:
    """Fit one arm on one module and measure it against the comparator rung."""
    g = mod.geo_base.group
    fit = fit_stages(mod.teacher - mod.base, mod.base_scales, cb, stages=stages,
                     scales=scales, method=method, group=g, sweeps=sweeps, weights=weights)
    b0 = mod.geo_base.bits_per_weight()
    per_stage = sum(stage_bits(scales, g, cb.shape[0], cb.shape[1]))
    bits = [b0 + k * per_stage for k in range(stages + 1)]
    err = [rel_err(mod.teacher, mod.base + (fit.prefix(k) if k else 0.0))
           for k in range(stages + 1)]
    b_cmp, e_cmp = mod.geo_cmp.bits_per_weight(), rel_err(mod.teacher, mod.comparator)
    pts = list(zip(bits, err, strict=True))
    e_at, x1 = err_at_bits(pts, b_cmp)
    b_to, x2 = bits_to_reach(pts, e_cmp)
    return ArmRow(mod.name, f"{method.value}/{scales.value}", bits, err, fit.alphas,
                  ALPHA_BYTES * len(fit.alphas), b_cmp, e_cmp, e_at, e_at / e_cmp - 1.0,
                  b_to, x1, x2)


def format_table(rows: Sequence[ArmRow]) -> str:
    """The per-module table: bits and error at 0..K stages, the comparator,
    error at the comparator's bits (gap) and the bits to reach its error."""
    n = len(rows[0].bits)
    head = (f"{'module':16} {'arm':16} " + " ".join(f"{'b+' + str(k):>6}" for k in range(n))
            + " " + " ".join(f"{'e+' + str(k):>6}" for k in range(n))
            + f" {'b3.5':>6} {'e3.5':>6} {'e@b3.5':>7} {'gap':>7} {'b->e3.5':>8}")
    out = [head, "-" * len(head)]
    for r in rows:
        m1, m2 = ("*" if f else " " for f in (r.err_at_cmp_bits_extrapolated,
                                              r.bits_to_cmp_err_extrapolated))
        out.append(f"{r.module:16} {r.arm:16} " + " ".join(f"{b:6.3f}" for b in r.bits)
                   + " " + " ".join(f"{e:6.4f}" for e in r.err)
                   + f" {r.bits_cmp:6.3f} {r.err_cmp:6.4f} {r.err_at_cmp_bits:7.4f}{m1}"
                   f"{r.gap_at_cmp_bits:+7.1%} {r.bits_to_cmp_err:8.3f}{m2}")
    out.append("* = past the measured stages (extrapolated). Weight error is not KL (I.6).")
    return "\n".join(out)


ARMS = [(m, s) for m in (Method.GREEDY, Method.JOINT) for s in (Scales.DERIVED, Scales.STORED)]


def add_codebook_args(ap: argparse.ArgumentParser) -> None:
    """--seed / --stage-k / --stage-dim: the universal codebook, shared by
    the report and `write`."""
    ap.add_argument("--seed", type=int, default=1234, help="universal codebook seed")
    ap.add_argument("--stage-k", type=int, help="stage codebook entries (with --stage-dim; "
                    "default d8-K256 on a d8 base, d4-K16 otherwise)")
    ap.add_argument("--stage-dim", type=int, help="stage codebook subvector width")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(argv) if argv is not None else sys.argv[1:]
    if argv[:1] == ["write"]:
        from vqlab.fit import refine_write
        return refine_write.main(argv[1:])
    if argv[:1] == ["mask"]:
        from vqlab.fit import refine_mask
        return refine_mask.main(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", required=True, type=Path, help="the real-weight sample .npz")
    ap.add_argument("--json", type=Path, help="its geometry json (default: beside --sample)")
    ap.add_argument("--out", required=True, type=Path, help="JSON report")
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--sweeps", type=int, default=SWEEPS, help="joint descent sweeps")
    ap.add_argument("--weights", help="nested weights per stage, comma list (default 1); "
                    "they shape the JOINT arms only, greedy has no objective to weight")
    ap.add_argument("--modules", help="comma list of module keys (default: all)")
    add_codebook_args(ap)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.seed < 0:
        raise SystemExit("refine is seeded only: the codebook is the shared format")
    weights = [float(w) for w in a.weights.split(",")] if a.weights else None
    if weights is not None and len(weights) != a.stages:
        raise SystemExit(f"--weights gives {len(weights)} values for {a.stages} stages")
    try:
        mods = load_sample(a.sample, a.json or a.sample.with_suffix(".json"))
        geos = {m.name: stage_geometry(m.geo_base.dim, a.stage_k, a.stage_dim) for m in mods}
    except RefineError as e:
        raise SystemExit(f"refused: {e}") from e
    if a.modules:
        keep = set(a.modules.split(","))
        unknown = keep - {m.name for m in mods}
        if unknown:
            raise SystemExit(f"refused: --modules not in the sample: {sorted(unknown)}")
        mods = [m for m in mods if m.name in keep]
    books = {g: universal_codebook(a.seed, *g) for g in sorted(set(geos.values()))}
    rows = []
    for mod in mods:
        for method, scales in ARMS:
            rows.append(run_arm(mod, books[geos[mod.name]], stages=a.stages, scales=scales,
                                method=method, sweeps=a.sweeps, weights=weights))
            log.info("%s %s done", mod.name, rows[-1].arm)
    write_json(a.out, {"seed": a.seed, "stages": a.stages, "sweeps": a.sweeps,
                       "weights": weights, "weights_apply_to": "joint arms",
                       "metric": Metric.MSE.value,
                       "codebooks": [{"k": k, "dim": d, "bytes": k * d * SCALE_BITS // 8,
                                      "modules": sorted(n for n, g in geos.items()
                                                        if g == (k, d) and n in
                                                        {m.name for m in mods}),
                                      "entries": cb.tolist()}
                                     for (k, d), cb in books.items()],
                       "note": "relative WEIGHT error to the teacher; not KL (law I.6)",
                       "rows": [asdict(r) for r in rows]}, indent=1)
    log.info("%s", format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
