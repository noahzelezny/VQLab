"""vqlab fit lowrank-probe -- how much of a VQ artifact's weight residual
does a low-rank correction remove? Measured before anyone writes a kernel.

WHY. A VQ codebook captures LOCAL error (each d-subvector of each group);
structured whole-matrix error (outlier channels, directions shared across
rows) is low rank and is exactly what a per-group code cannot see. The
LittleBit papers (arXiv 2506.13771, 2603.00042) correct it with
W ~ W_vq + U V^T: at rank r that costs r*(m+n) numbers. By
`correction_bytes`, r=32 on a 17408x5120 matrix adds 0.129 bpw in fp16, or
0.0121 bpw binarized (sign bits 0.0081 of it, the rest fp16 scales). This
probe says how much residual that buys per module, so the decision to build
the correction rests on a measurement.

WHAT. For each module: R = W_teacher - W_vq, where W_vq is the artifact's
EXACT float32 decode (`refine_write.ModuleData`: scale * codebook[codes],
packed codes unpacked, skip-zero dead rows left out), the kernel-truth
convention -- not the fp16 product the served kernels compute, whose
rounding is a separate, smaller error. An expert stack is probed expert by
expert (each expert's live rows are its own matrix, with its own
correction) and reported as the stack's aggregate: residual norms summed in
square over its experts, bytes summed. Then for each rank the relative
residual ||R - C_r|| / ||W|| left by
  * fp:     the truncated SVD of R, exact (`top_svd`: eigh of the short-side
            Gram, at most 5120 wide on the 27B), so the fp column is the
            optimum at that rank (Eckart-Young);
  * binary: LittleBit's form diag(h) sign(U) diag(mid) sign(V)^T diag(g)
            (`Binary`), initialized Dual-SVID style (`dual_svid`: signs of
            the SVD factors, scales from a rank-1 fit of their magnitudes)
            and its scales refit by alternating least squares
            (`refit_scales`); `--rotate N` first runs N rounds of ITQ
            (orthogonal Procrustes) on the stacked factors, LittleBit-2's
            latent rotation, which leaves U V^T unchanged and moves the
            factors toward their signs.
An expert with fewer live rows than a rank is not refused: its fp column
there is exact (rank-deficient residual, removed to rounding), while the
binary form stays an approximation, and bytes are billed at the full rank.

With `--grams` (a pooled `vqlab fit reselect calibrate` bank: one [in, in]
input Gram per module, an expert stack's pooled over its routed rows) every
residual is ALSO reported in the activation-weighted norm ||E L|| / ||W L||
(G = L L^T), plus the G-optimal fp correction. That norm is a SECOND PROXY,
not output damage: F218 lowered a pooled-Gram weight objective on the 397B
and KL rose 4.2% (docs/FINDINGS.md II; law I.6). Neither column ranks
anything on its own; a build that ships a correction is gated by KL like
any other.

Everything runs in numpy on the CPU, one module at a time, so it can run
beside a GPU job.

    vqlab fit lowrank-probe --artifact ART --teacher TEACHER \\
        [--layers L0,L1,...] [--projs gate_proj,up_proj,down_proj] \\
        [--ranks 8,16,32,64,128] [--rotate 0] [--grams BANK] [--out result.json]
"""
from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from vqlab.core.artifacts.artifact import Artifact, layer_of, text_config
from vqlab.core.box.device import default_device
from vqlab.fit import refine, reselect
from vqlab.fit.refine_write import ModuleData, chunks
from vqlab.util.fs import read_json, write_json
from vqlab.util.ranges import parse_ranges

log = logging.getLogger(__name__)

FP16_BYTES = 2
# alternating least-squares rounds for the binary scales
SCALE_ROUNDS = 6
# default --layers: this many evenly spaced decoder layers, first and last included
DEFAULT_LAYER_COUNT = 5
# the residual columns a probe sums in square: fp, binary, then (with a
# Gram) the same weighted and the G-optimal fp correction
COLUMNS = ("fp", "binary", "wfp", "wbinary", "wgopt")


class Factors(NamedTuple):
    """A truncated SVD R ~ u diag(s) vt."""
    u: np.ndarray    # [m, k]
    s: np.ndarray    # [k]
    vt: np.ndarray   # [k, n]


class Binary(NamedTuple):
    """diag(h) su diag(mid) sv^T diag(g): signs in {-1, +1}, fp scales."""
    h: np.ndarray    # [m]
    su: np.ndarray   # [m, r]
    mid: np.ndarray  # [r]
    sv: np.ndarray   # [n, r]
    g: np.ndarray    # [n]

    def dense(self) -> np.ndarray:
        return (self.h[:, None] * self.su * self.mid) @ (self.sv * self.g[:, None]).T


class RankRow(NamedTuple):
    """One rank's result for one module (weighted fields None without a Gram)."""
    rank: int
    bytes_fp16: int
    bytes_binary: int
    bpw_fp16: float
    bpw_binary: float
    rel_fp: float
    rel_binary: float
    wrel_fp: float | None
    wrel_binary: float | None
    wrel_fp_gopt: float | None


def correction_bytes(m: int, n: int, rank: int) -> tuple[int, int]:
    """(fp16, binary) bytes a rank-`rank` correction of an m x n matrix adds:
    fp16 U and V; or packed sign bits plus fp16 h, g and mid."""
    return (FP16_BYTES * rank * (m + n),
            -(-rank * (m + n) // 8) + FP16_BYTES * (m + n + rank))


def top_svd(a: np.ndarray, k: int) -> Factors:
    """The exact top-`k` SVD of `a` from the eigendecomposition (float64) of
    its short-side Gram. Components past min(m, n) are padded with exact
    zeros; components past the numerical rank of `a` (singular values at
    rounding level, ~1e-7 relative) are kept as computed, so their product
    is rounding noise, not structure."""
    a64 = np.asarray(a, dtype=np.float64)
    m, n = a64.shape
    wide = m <= n
    lam, vec = np.linalg.eigh(a64 @ a64.T if wide else a64.T @ a64)
    order = np.argsort(lam)[::-1][:min(k, m, n)]
    s = np.sqrt(np.maximum(lam[order], 0.0))
    vec = vec[:, order]
    inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)
    other = (vec.T @ a64 if wide else a64 @ vec) * (inv[:, None] if wide else inv)
    u, vt = (vec, other) if wide else (other, vec.T)
    pad = k - len(s)
    if pad:
        u = np.pad(u, ((0, 0), (0, pad)))
        vt = np.pad(vt, ((0, pad), (0, 0)))
        s = np.pad(s, (0, pad))
    dt = np.asarray(a).dtype
    return Factors(u.astype(dt), s.astype(dt), vt.astype(dt))


def itq_rotation(x: np.ndarray, iters: int) -> np.ndarray:
    """An orthogonal [r, r] Q moving x Q toward sign(x Q) (ITQ, Gong &
    Lazebnik): alternate B = sign(x Q) and the Procrustes solution of
    min ||B - x Q||. iters=0 is the identity."""
    q = np.eye(x.shape[1], dtype=x.dtype)
    for _ in range(iters):
        u, _, vt = np.linalg.svd(x.T @ np.sign(x @ q))
        q = u @ vt
    return q


def _signs(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0, 1.0, -1.0).astype(x.dtype)


def latent_factors(f: Factors, rank: int, rotate: int = 0
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Dual-SVID's latent factors U' = u sqrt(s), V' = v sqrt(s) at `rank`,
    rotated together by `itq_rotation` when `rotate` (U' V'^T unchanged)."""
    root = np.sqrt(f.s[:rank])
    up, vp = f.u[:, :rank] * root, f.vt[:rank].T * root
    q = itq_rotation(np.concatenate([up, vp]), rotate)
    return up @ q, vp @ q


def dual_svid(f: Factors, rank: int, rotate: int = 0) -> Binary:
    """LittleBit's Dual-SVID init: signs of the latent factors, h and mid
    from a rank-1 fit of |U'|, g and mid from |V'|."""
    up, vp = latent_factors(f, rank, rotate)
    a1, b1 = top_svd(np.abs(up), 1), top_svd(np.abs(vp), 1)
    h = np.abs(a1.u[:, 0]) * np.sqrt(a1.s[0])
    g = np.abs(b1.u[:, 0]) * np.sqrt(b1.s[0])
    mid = np.abs(a1.vt[0]) * np.sqrt(a1.s[0]) * np.abs(b1.vt[0]) * np.sqrt(b1.s[0])
    return Binary(h, _signs(up), mid, _signs(vp), g)


def _ls_scale(r: np.ndarray, core: np.ndarray, axis: str) -> np.ndarray:
    """The least-squares per-row ("i") or per-column ("j") scale of `core`
    onto `r`."""
    spec = f"ij,ij->{axis}"
    return np.einsum(spec, r, core) / np.maximum(np.einsum(spec, core, core), 1e-30)


def refit_scales(r: np.ndarray, b: Binary) -> Binary:
    """`b`'s scales refit to `r` by SCALE_ROUNDS rounds of exact least
    squares: h, g per row / column, mid an r x r normal system; signs kept."""
    h, mid, g = b.h, b.mid, b.g
    for _ in range(SCALE_ROUNDS):
        core = (b.su * mid) @ (b.sv * g[:, None]).T             # R ~ diag(h) core
        h = _ls_scale(r, core, "i")
        core = (h[:, None] * b.su * mid) @ b.sv.T               # R ~ core diag(g)
        g = _ls_scale(r, core, "j")
        hu, gv = h[:, None] * b.su, g[:, None] * b.sv
        gram = (hu.T @ hu) * (gv.T @ gv)
        mid = np.linalg.lstsq(gram, np.sum(hu * (r @ gv), axis=0), rcond=None)[0]
    return Binary(h, b.su, mid, b.sv, g)


def binarize(r: np.ndarray, f: Factors, rank: int, rotate: int = 0) -> Binary:
    """LittleBit's binary rank-`rank` correction of `r` from its SVD `f`."""
    return refit_scales(r, dual_svid(f, rank, rotate))


def gram_factor(gram: np.ndarray, n: int) -> np.ndarray:
    """L with G = L L^T (eigh, negative eigenvalues of a PSD-by-construction
    Gram's rounding clipped to 0), so tr(E G E^T) = ||E L||^2. Refuses a
    Gram that is not [n, n]."""
    g = np.asarray(gram, dtype=np.float64)
    if g.shape != (n, n):
        raise SystemExit(f"a Gram of shape {g.shape} does not fit a module with {n} inputs "
                         "(a bank calibrated on another model?)")
    lam, vec = np.linalg.eigh((g + g.T) / 2)
    return (vec * np.sqrt(np.maximum(lam, 0.0))).astype(np.float32)


def _sq(x: np.ndarray) -> float:
    return float(np.sum(np.square(x, dtype=np.float64)))


def residual_sq(w: np.ndarray, w_vq: np.ndarray, ranks: Sequence[int], rotate: int = 0,
                lf: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """One [m, n] matrix's squared norms: w, r (and wl, rl with a Gram
    factor `lf`), and per rank in `ranks` order each COLUMNS residual's.
    Squares, so an expert stack's sum over its experts is the stack's."""
    w = np.asarray(w, dtype=np.float32)
    r = w - np.asarray(w_vq, dtype=np.float32)
    f = top_svd(r, max(ranks))
    out = {"w": np.array(_sq(w)), "r": np.array(_sq(r))}
    cols: dict[str, list[float]] = {c: [] for c in COLUMNS}
    rl = gopt = None
    if lf is not None:
        rl = r @ lf
        out["wl"], out["rl"] = np.array(_sq(w @ lf)), np.array(_sq(rl))
        gopt = top_svd(rl, max(ranks))
    for k in ranks:
        fp = (f.u[:, :k] * f.s[:k]) @ f.vt[:k]
        bi = binarize(r, f, k, rotate).dense()
        cols["fp"].append(_sq(r - fp))
        cols["binary"].append(_sq(r - bi))
        if lf is not None:
            cols["wfp"].append(_sq((r - fp) @ lf))
            cols["wbinary"].append(_sq((r - bi) @ lf))
            cols["wgopt"].append(_sq(rl - (gopt.u[:, :k] * gopt.s[:k]) @ gopt.vt[:k]))
    return {**out, **{c: np.array(v) for c, v in cols.items() if v}}


def _rel(num: float, den: float) -> float:
    return float(np.sqrt(num / den)) if den > 0 else 0.0


def summarize(sq: dict[str, np.ndarray], ranks: Sequence[int],
              shapes: Sequence[tuple[int, int]]) -> tuple[dict, list[RankRow]]:
    """Summed squares over the matrices of `shapes` -> (baseline, one
    RankRow per rank). baseline: ||R||/||W|| and, with a Gram, the same in
    the weighted norm. Bytes are summed over the matrices, bpw over their
    weights."""
    weights = sum(m * n for m, n in shapes)
    base = {"rel": _rel(sq["r"], sq["w"])}
    weighted = "wl" in sq
    if weighted:
        base["wrel"] = _rel(sq["rl"], sq["wl"])
    rows = []
    for i, k in enumerate(ranks):
        per = [correction_bytes(m, n, k) for m, n in shapes]
        b_fp, b_bin = sum(p[0] for p in per), sum(p[1] for p in per)
        wcol = ([_rel(sq[c][i], sq["wl"]) for c in ("wfp", "wbinary", "wgopt")]
                if weighted else [None, None, None])
        rows.append(RankRow(k, b_fp, b_bin, 8 * b_fp / weights, 8 * b_bin / weights,
                            _rel(sq["fp"][i], sq["w"]), _rel(sq["binary"][i], sq["w"]),
                            *wcol))
    return base, rows


def probe_matrix(w: np.ndarray, w_vq: np.ndarray, ranks: Sequence[int], rotate: int = 0,
                 gram: np.ndarray | None = None) -> tuple[dict, list[RankRow]]:
    """The probe on one [m, n] matrix (`summarize` of its `residual_sq`)."""
    lf = None if gram is None else gram_factor(gram, np.shape(w)[1])
    return summarize(residual_sq(w, w_vq, ranks, rotate, lf), ranks, [np.shape(w)])


# ------------------------------------------------------------- artifact I/O
def default_layers(num_layers: int, count: int = DEFAULT_LAYER_COUNT) -> list[int]:
    """`count` evenly spaced layers of a `num_layers` stack, first and last
    included (all of them when the stack is no deeper than `count`)."""
    if num_layers <= count:
        return list(range(num_layers))
    return sorted({round(i * (num_layers - 1) / (count - 1)) for i in range(count)})


def probed_modules(names: Sequence[str], layers: Sequence[int], projs: Sequence[str]
                   ) -> list[str]:
    """The names of `layers` x `projs` (`artifact.layer_of` the layer, the
    last name part the projection), in layer then projection order; a pair
    the artifact lacks is skipped."""
    ordered = sorted(names)
    return [n for li in layers for p in projs
            for n in ordered if layer_of(n) == li and n.rsplit(".", 1)[-1] == p]


def check_ranks(ranks: Sequence[int], module: str, out_d: int, in_d: int) -> None:
    """Refuse a rank above min(out, in): no correction of that rank exists."""
    if max(ranks) > min(out_d, in_d):
        raise SystemExit(f"--ranks {max(ranks)} exceeds min(out, in) = {min(out_d, in_d)} "
                         f"of {module} [{out_d}, {in_d}]")


def module_data(aix: reselect.TensorIndex, tix: reselect.TensorIndex, tcfg: dict,
                teacher: Path, module: str, entry: dict) -> ModuleData:
    """refine_write's reader of `module`, refusing for this command a
    teacher that lacks it."""
    try:
        return ModuleData(aix, tix, tcfg, module, entry)
    except SystemExit as e:
        raise SystemExit(f"lowrank-probe: teacher {teacher}: {e}") from e
    except refine.RefineError as e:
        raise SystemExit(f"lowrank-probe: teacher {teacher} does not match the artifact "
                         f"({e}); pass the bf16 teacher this artifact was fit from") from e


def probe_module(data: ModuleData, ranks: Sequence[int], rotate: int,
                 gram: np.ndarray | None) -> dict | None:
    """One module's probe as a JSON-ready record: the stack's aggregate and,
    for an expert stack, one record per expert with live rows; None (and a
    log line) for a module with no live rows."""
    if not data.base.live.any():
        log.info("skipping %s: no live rows", data.name)
        return None
    lf = None if gram is None else gram_factor(gram, data.inp)
    total: dict[str, np.ndarray] = {}
    shapes, experts = [], []
    for c in chunks(data.base.live, 1):
        if c.r1 == c.r0:
            continue
        t, b, _ = data.rows(c)
        sq = residual_sq(t, b, ranks, rotate, lf)
        total = {k: total.get(k, 0) + v for k, v in sq.items()}
        shapes.append(t.shape)
        base, rows = summarize(sq, ranks, [t.shape])
        experts.append({"expert": c.e0, "rows": int(t.shape[0]), **base,
                        "ranks": [r._asdict() for r in rows]})
    base, rows = summarize(total, ranks, shapes)
    E, OUT = data.base.live.shape
    rec = {"module": data.name, "shape": [OUT, data.inp], **base,
           "ranks": [r._asdict() for r in rows]}
    if E > 1:
        rec |= {"experts": E, "experts_probed": len(experts), "per_expert": experts}
    return rec


# --------------------------------------------------------------- reporting
def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:7.3f}%"


def _mean(vals: Sequence[float | None]) -> float | None:
    return None if None in vals else float(np.mean(vals))


def report(records: Sequence[dict]) -> str:
    """Per-module tables (an expert stack's aggregate plus the spread of
    its experts' fp residual at the largest rank) and a summary (mean over
    modules per rank)."""
    head = (f"{'rank':>5} {'+MB fp16':>9} {'+MB bin':>8} {'bpw fp16':>9} {'bpw bin':>8} "
            f"{'rel fp':>9} {'rel bin':>9} {'wrel fp':>9} {'wrel bin':>9} {'wrel Gopt':>9}")

    def line(r: dict) -> str:
        return (f"{r['rank']:>5} {r['bytes_fp16'] / 2**20:9.2f} {r['bytes_binary'] / 2**20:8.3f} "
                f"{r['bpw_fp16']:9.4f} {r['bpw_binary']:8.5f} {_pct(r['rel_fp']):>9} "
                f"{_pct(r['rel_binary']):>9} {_pct(r['wrel_fp']):>9} "
                f"{_pct(r['wrel_binary']):>9} {_pct(r['wrel_fp_gopt']):>9}")
    out = []
    for rec in records:
        w = f"  weighted {_pct(rec['wrel'])}" if "wrel" in rec else ""
        out += [f"\n{rec['module']} {rec['shape']}  baseline ||R||/||W|| "
                f"{_pct(rec['rel'])}{w}", head, *map(line, rec["ranks"])]
        if "per_expert" in rec:
            last = [e["ranks"][-1]["rel_fp"] for e in rec["per_expert"]]
            out.append(f"{rec['experts_probed']}/{rec['experts']} experts probed; rel fp at "
                       f"rank {rec['ranks'][-1]['rank']} per expert: min {_pct(min(last))} "
                       f"median {_pct(float(np.median(last)))} max {_pct(max(last))}")
    if records:
        out += [f"\nSUMMARY (per-module MEAN over {len(records)} modules: bytes, bpw "
                "and residuals alike; total added bytes = mean x module count)", head]
        for i, r0 in enumerate(records[0]["ranks"]):
            mean = dict(r0)
            for key in RankRow._fields[1:]:
                mean[key] = _mean([rec["ranks"][i][key] for rec in records])
            out.append(line(mean))
        base = f"baseline mean ||R||/||W|| {_pct(_mean([rec['rel'] for rec in records]))}"
        wrel = _mean([rec.get("wrel") for rec in records])
        out.append(base + ("" if wrel is None else f"  weighted {_pct(wrel)}"))
    return "\n".join(out)


def _ranks(s: str) -> list[int]:
    """--ranks: a non-empty comma list of positive ints, sorted, deduplicated."""
    try:
        ranks = sorted({int(x) for x in s.split(",") if x.strip()})
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--ranks {s!r}: {e}") from e
    if not ranks or ranks[0] <= 0:
        raise argparse.ArgumentTypeError(
            f"--ranks {s!r}: give positive ranks, e.g. 8,16,32")
    return ranks


def _layers(s: str) -> list[int]:
    """--layers: ints and inclusive lo-hi ranges (util.ranges), sorted, once each."""
    try:
        return parse_ranges(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--layers {s!r}: {e}") from e


def _rotate(s: str) -> int:
    n = int(s)
    if n < 0:
        raise argparse.ArgumentTypeError(f"--rotate {n}: give 0 (off) or more ITQ rounds")
    return n


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--artifact", required=True, type=Path, help="the VQ artifact")
    ap.add_argument("--teacher", required=True, type=Path,
                    help="the bf16 teacher it was fit from")
    ap.add_argument("--layers", default=None, type=_layers,
                    help="decoder layers (ones the artifact lacks are skipped); default "
                         f"{DEFAULT_LAYER_COUNT} evenly spaced over num_hidden_layers")
    ap.add_argument("--projs", default="gate_proj,up_proj,down_proj",
                    type=lambda s: [p for p in s.split(",") if p])
    ap.add_argument("--ranks", default="8,16,32,64,128", type=_ranks)
    ap.add_argument("--rotate", type=_rotate, default=0,
                    help="ITQ rounds of latent rotation before binarizing "
                         "(LittleBit-2); 0 off")
    ap.add_argument("--grams", type=Path, default=None,
                    help="a pooled `reselect calibrate` bank: also report "
                         "activation-weighted residuals (a second proxy, not output damage)")
    ap.add_argument("--out", type=Path, default=None, help="JSON result path")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                        datefmt="%H:%M:%S")
    with default_device("cpu"):       # numpy and the CPU stream only, beside a GPU job
        return run(a)


def run(a: argparse.Namespace) -> int:
    """The probe over main's parsed arguments: report printed, JSON written."""
    art = Artifact.open(a.artifact)
    if art.config.get("vq_stages"):
        raise SystemExit(f"REFUSED: {a.artifact} carries vq_stages; the probe reads the "
                         "base decode only, so probe its unstaged base")
    entries = art.vq_entries
    if a.layers is None:
        a.layers = default_layers(int(text_config(art.config)["num_hidden_layers"]))
    modules = probed_modules(list(entries), a.layers, a.projs)
    if not modules:
        raise SystemExit(f"{a.artifact}: no VQ module matches layers {a.layers} "
                         f"x {a.projs}")
    for n in modules:
        check_ranks(a.ranks, n, int(entries[n]["out"]), int(entries[n]["in"]))
    aix = reselect.TensorIndex(str(a.artifact))
    tix = reselect.TensorIndex(str(a.teacher))
    tcfg_path = a.teacher / "config.json"
    tcfg = read_json(tcfg_path) if tcfg_path.exists() else {}
    records = []
    for n in modules:
        log.info("probing %s", n)
        gram = None if a.grams is None else reselect.load_gram(a.grams, n)
        data = module_data(aix, tix, tcfg, a.teacher, n, entries[n])
        if (rec := probe_module(data, a.ranks, a.rotate, gram)) is not None:
            records.append(rec)
    print(report(records))
    if a.out is not None:
        write_json(a.out, {"artifact": str(a.artifact), "teacher": str(a.teacher),
                           "ranks": a.ranks, "rotate": a.rotate,
                           "grams": None if a.grams is None else str(a.grams),
                           "svd": "exact (eigh of the short-side Gram, float64)",
                           "modules": records}, indent=1)
        log.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
