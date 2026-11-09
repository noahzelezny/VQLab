"""vqlab fit refine write -- refinement stages for a REAL artifact, as a sidecar.

    vqlab fit refine write --artifact BASE --target TEACHER --out NEW
        (--layers 30-59 | --modules a,b) [--stages 2] [--stage-k K --stage-dim D]
        [--seed 1234] [--expert-chunk 16]

Fits `--stages` greedy refinement stages with DERIVED scales (the S2 winner,
lab plan 2026-11-06: base per-group scale x one alpha per module and stage,
0 bytes per weight beyond the codes) on each named expert stack of BASE,
against the teacher's weight, and writes a NEW artifact dir that links every
base shard unchanged and adds:

  model-refine-stages-NNNNN.safetensors  one per module, per stage k:
        <module>.stage{k}.codes     packed at log2(k) bits over the base's
                                    rows ([E, OUT, W], or the compact live
                                    rows [NLIVE, W] of a skip-zero base)
        <module>.stage{k}.codebook  alpha_k * C, folded, k x dim, in the base
                                    codebook's dtype (what the runtime serves)
  config.json `vq_stages`           the universal codebooks (k, dim, seed) and
                                    per module its stages and codebook
  model.py                          the base's model.py + the staged loader
                                    (core/artifacts/staged_bundle.compose)

The universal codebook C is not stored: it is the seeded k-means fit
`refine.universal_codebook(seed, k, dim)` and only its folded copies are
served. Codebook per module (refine.stage_geometry): d8-K256 aligned with a
d8 base, d4-K16 otherwise, unless --stage-k/--stage-dim name one for all.

The math is refine.py's (`code_ids`, `alpha_terms`, `rms_terms`): the same
greedy stage as `refine._fit_stage` with its alpha's sums taken over expert
chunks; what a stage leaves for the next is computed with the folded,
rounded codebook the runtime decodes. Memory is one module's teacher tensor
in its stored dtype (a fused gate_up holds both halves) plus one chunk's
fp32 working set. Resumable per module: each finished module is a part file
in <out>.parts, refused on resume if it was fitted with other stages, seed,
codebook or chunking; the assembled shards are hard links to the parts.

Joint fitting is not offered here: S2 measured it ~1% at 2 stages and
0.1-0.2% at 1 on a frozen base. Weight error is reported, not KL (I.6);
score the result with `vqlab kl-ladder`.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts import staged_bundle
from vqlab.core.artifacts.artifact import Artifact, write_index, write_rewritten
from vqlab.core.artifacts.codepack import pack_codes
from vqlab.fit import refine, reselect
from vqlab.records import provenance
from vqlab.runtime import vq_pack
from vqlab.util.fs import building, read_json, write_json
from vqlab.util.log import make_log

_log = make_log(stamp=True)

EXPERT_CHUNK = 16       # experts per fp32 working set: 16 x 1024 x 4096 x 4 B = 256 MiB
STAGES_SHARD = "model-refine-stages-{:05d}.safetensors"   # model*: the glob mlx_lm loads


def codebook_tag(k: int, dim: int) -> str:
    return f"d{dim}k{k}"


@dataclass(frozen=True)
class Chunk:
    """Experts [e0, e1) and their live rows [r0, r1) in the base's row order."""
    e0: int
    e1: int
    r0: int
    r1: int


def chunks(live: np.ndarray, step: int) -> list[Chunk]:
    """Expert chunks of `step` over the live mask [E, OUT] (rows expert-major)."""
    ends = np.concatenate([[0], np.cumsum(live.sum(1))])
    return [Chunk(e, min(e + step, live.shape[0]), int(ends[e]),
                  int(ends[min(e + step, live.shape[0])]))
            for e in range(0, live.shape[0], step)]


def decode_rows(cb: np.ndarray, ids: np.ndarray, s: np.ndarray, group: int) -> np.ndarray:
    """Code rows [r, in / dim] through codebook cb, times per-group scales
    s [r, groups, 1] -> [r, in] fp32. The base decode and every stage's."""
    return (cb[ids].reshape(len(ids), -1, group) * s).reshape(len(ids), -1)


def fold(alpha: float, cb: np.ndarray, dtype: mx.Dtype) -> mx.array:
    """A stage's served codebook: alpha * C in fp32, rounded to `dtype` (the
    base codebook's)."""
    with mx.stream(mx.cpu):
        return (mx.array(cb, dtype=mx.float32) * alpha).astype(dtype)


class ModuleData:
    """One module's teacher and base, read once, served per chunk as fp32 rows."""

    def __init__(self, aix: reselect._Index, tix: reselect._Index, tcfg: dict,
                 name: str, geo: dict) -> None:
        self.name, self.group = name, int(geo.get("group", 64))
        E, OUT, IN = int(geo["experts"]), int(geo["out"]), int(geo["in"])
        self.inp = IN
        self.base = reselect.base_rows(aix, name, E, OUT)
        book = aix.get(name + ".codebook")
        self.dtype = book.dtype
        self.codebook = np.array(book.astype(mx.float32))
        self.teacher = reselect.target_tensor(tix, tcfg, name)
        if tuple(self.teacher.shape) != (E, OUT, IN):
            raise refine.RefineError(f"{name}: teacher {self.teacher.shape} != "
                                     f"{(E, OUT, IN)} of the base")
        w = self.base.codes.shape[-1]
        self.codes = self.base.codes.reshape(-1, w)
        self.scales = self.base.scales.reshape(-1, IN // self.group)

    def rows(self, c: Chunk) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(teacher, decoded base, base scales [r, groups, 1]) of chunk c, fp32."""
        with mx.stream(mx.cpu):
            t = self.teacher[c.e0:c.e1].astype(mx.float32)
            codes, sc = self.codes[c.r0:c.r1], self.scales[c.r0:c.r1].astype(mx.float32)
            mx.eval(t, codes, sc)
        t = np.array(t)[self.base.live[c.e0:c.e1]]
        k, dim = self.codebook.shape
        ids = (reselect.unpack_rows(np.array(codes), self.inp // dim, vq_pack.bits_for_k(k))
               if codes.dtype == mx.uint32 else np.array(codes).astype(np.int64))
        s = np.array(sc)[..., None]
        return t, decode_rows(self.codebook, ids, s, self.group), s


@dataclass
class Stage:
    """One fitted stage: code ids [R, in / dim], alpha, and the folded,
    rounded codebook the runtime serves (as fp32 values)."""
    ids: np.ndarray
    alpha: float
    book: np.ndarray


def _lefts(data: ModuleData, plan: list[Chunk], stages: list[Stage]
           ) -> Iterator[tuple[Chunk, np.ndarray, np.ndarray]]:
    """Per chunk: (chunk, what the fitted stages leave of teacher - base, scales)."""
    for c in plan:
        if c.r1 == c.r0:
            continue
        t, b, s = data.rows(c)
        left = t - b
        for st in stages:
            left -= decode_rows(st.book, st.ids[c.r0:c.r1], s, data.group)
        yield c, left, s


def fit_module(data: ModuleData, cb: np.ndarray, n_stages: int, step: int) -> list[Stage]:
    """Greedy derived-scale stages over the module's live rows, chunked:
    refine._fit_stage with each alpha's sums taken over the chunks."""
    plan = chunks(data.base.live, step)
    rows, g = int(data.base.live.sum()), data.group
    stages: list[Stage] = []
    for _ in range(n_stages):
        ids = np.zeros((rows, data.inp // cb.shape[1]), np.uint16)
        sq = n = 0
        for _c, left, s in _lefts(data, plan, stages):
            a, b = refine.rms_terms(left, s, g)
            sq, n = sq + a, n + b
        alpha = math.sqrt(sq / n) if n else 0.0
        for _ in range(refine.ALPHA_ITERS):
            num = den = 0.0
            for _c, left, s in _lefts(data, plan, stages):
                pts = cb[refine.code_ids(left, alpha * s, cb, g)].reshape(len(left), -1, g)
                a, b = refine.alpha_terms(left, pts, s, g)
                num, den = num + a, den + b
            alpha = num / den if den > 0 else 0.0
        for c, left, s in _lefts(data, plan, stages):
            ids[c.r0:c.r1] = refine.code_ids(left, alpha * s, cb, g)
        stages.append(Stage(ids, alpha, np.array(fold(alpha, cb, data.dtype)
                                                  .astype(mx.float32))))
    return stages


def rel_errors(data: ModuleData, stages: list[Stage], step: int) -> list[float]:
    """Relative weight error to the teacher over live rows at 0..K stages,
    with the codebooks the runtime serves."""
    err = np.zeros(len(stages) + 1)
    norm = 0.0
    for c in chunks(data.base.live, step):
        if c.r1 == c.r0:
            continue
        t, b, s = data.rows(c)
        norm += float((t.astype(np.float64) ** 2).sum())
        left = t - b
        err[0] += float((left.astype(np.float64) ** 2).sum())
        for k, st in enumerate(stages):
            left -= decode_rows(st.book, st.ids[c.r0:c.r1], s, data.group)
            err[k + 1] += float((left.astype(np.float64) ** 2).sum())
    return [math.sqrt(e / norm) if norm else 0.0 for e in err]


def stage_tensors(data: ModuleData, stages: list[Stage], k: int
                  ) -> tuple[dict[str, mx.array], int]:
    """The part file's tensors (codes packed over the base's row layout,
    folded codebooks in the base codebook's dtype) and the codes' pack_bits."""
    out: dict[str, mx.array] = {}
    bits = vq_pack.bits_for_k(k)
    lead = tuple(data.base.scales.shape[:-1])     # [E, OUT] or [NLIVE]
    for s, st in enumerate(stages):
        packed, bits = pack_codes(f"{data.name}.stage{s}", st.ids[:, None, :], k, always=True)
        out[f"{data.name}.stage{s}.codes"] = packed.reshape(*lead, -1)
        out[f"{data.name}.stage{s}.codebook"] = mx.array(st.book).astype(data.dtype)
    return out, bits


def select_modules(vqm: dict, modules: str | None, layers: str | None) -> list[str]:
    """--modules (comma list) or --layers A-B (every VQ expert stack in them)."""
    if modules:
        names = modules.split(",")
        unknown = [n for n in names if n not in vqm]
        if unknown:
            raise SystemExit(f"REFUSED: not VQ modules of the base: {unknown[:3]}")
        return names
    lo, _, hi = (layers or "").partition("-")
    if not lo.isdigit() or not (hi or lo).isdigit():
        raise SystemExit("REFUSED: name --modules a,b or --layers A-B")
    want = range(int(lo), int(hi or lo) + 1)
    pat = re.compile(r"layers\.(\d+)\.mlp\.switch_mlp\.")
    names = sorted(n for n in vqm if (m := pat.search(n)) and int(m.group(1)) in want)
    if not names:
        raise SystemExit(f"REFUSED: no VQ expert stack in layers {layers}")
    return names


@dataclass
class ModuleReport:
    """A module's part record; the first four fields are its fit's identity."""
    stages: int
    codebook: str
    seed: int
    expert_chunk: int
    pack_bits: int
    live_rows: int
    alphas: list[float]
    rel_err: list[float]

    def identity(self) -> tuple:
        return self.stages, self.codebook, self.seed, self.expert_chunk


def _link(src: Path, dst: Path) -> None:
    """dst as a hard link to src (a copy across volumes); never over an
    existing name, which could be a symlink into the base artifact."""
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"{dst} exists; refusing to write a stage shard over it")
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def assemble(a: argparse.Namespace, names: list[str], parts: Path,
             report: dict[str, ModuleReport], books: dict[tuple[int, int], np.ndarray]
             ) -> None:
    """Write the NEW dir: base shards linked, one stage shard per module
    (linked from its part), index, config, model.py, build record."""
    src = Artifact(a.artifact)
    wm = dict(src.index)
    with building(a.out, _log, what="refine write") as d:
        write_rewritten(src, d, set(), lambda t: t)
        for i, n in enumerate(names):
            shard = STAGES_SHARD.format(i)
            _link(parts / reselect._fname(n), d / shard)
            keys = list(mx.load(str(d / shard)))
            clash = [k for k in keys if k in wm]
            if clash:
                raise SystemExit(f"REFUSED: the base already has {clash[0]}")
            wm.update(dict.fromkeys(keys, shard))
        write_index(d, wm)
        cfg = read_json(Path(a.artifact) / "config.json")
        cfg["vq_stages"] = {
            "format": "vq_stages", "version": 1, "scales": "derived", "method": "greedy",
            "codebooks": {codebook_tag(k, dim): {
                "k": k, "dim": dim, "seed": a.seed, "samples": refine.CODEBOOK_SAMPLES,
                "iters": refine.CODEBOOK_ITERS} for k, dim in books},
            "modules": {n: {"stages": r.stages, "codebook": r.codebook,
                            "pack_bits": r.pack_bits, "live_rows": r.live_rows}
                        for n, r in report.items()}}
        write_json(d / "config.json", cfg, indent=1)
        try:
            text = staged_bundle.compose((Path(a.artifact) / "model.py").read_text(), cfg)
        except staged_bundle.StagedBundleError as e:
            raise SystemExit(f"REFUSED: the base's {e}") from e
        (d / "model.py").write_text(text)
        provenance.write_build_record(
            d, tool="fit-refine-write", script=__file__, ap=_parser(), args=a,
            method={"recipe": "greedy refinement stages, derived scales (S2)",
                    "codebooks": [codebook_tag(*g) for g in books], "stages": a.stages,
                    "note": "relative WEIGHT error per module; not KL (I.6)"},
            inputs=[("base", a.artifact), ("teacher", a.target)],
            modules={n: asdict(r) for n, r in report.items()})


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit refine write",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", required=True, help="base VQ MoE artifact (never edited)")
    ap.add_argument("--target", required=True, help="teacher weights (mlx or HF dir)")
    ap.add_argument("--out", required=True, help="new artifact dir (must not exist)")
    ap.add_argument("--modules", help="comma list of VQ expert stacks")
    ap.add_argument("--layers", help="A-B: every VQ expert stack in layers A..B")
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--expert-chunk", type=int, default=EXPERT_CHUNK,
                    help="experts per fp32 working set")
    refine.add_codebook_args(ap)
    ap.add_argument("--allow-any-out", action="store_true", help=argparse.SUPPRESS)
    return ap


def _resumed(rep: Path, want: tuple, name: str) -> ModuleReport:
    """A part's record, refused unless it was fitted the way this run fits."""
    r = ModuleReport(**read_json(rep))
    if r.identity() != want:
        raise SystemExit(f"REFUSED: {name}'s part in {rep.parent} was fitted with "
                         f"(stages, codebook, seed, expert_chunk) = {r.identity()}, this run "
                         f"asks {want}; use another --out or remove that part")
    return r


def main(argv: Sequence[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    if a.seed < 0:
        raise SystemExit("refine is seeded only: the codebook is the shared format")
    if a.stages < 1:
        raise SystemExit("REFUSED: --stages must be >= 1")
    if Path(a.out).exists():
        raise SystemExit(f"REFUSED: {a.out} exists; write always makes a NEW dir")
    if not a.allow_any_out:
        reselect._require_storage(a.out)
    cfg = read_json(Path(a.artifact) / "config.json")
    if cfg.get("vq_stages"):
        raise SystemExit("REFUSED: the base already carries vq_stages; stages are fitted "
                         "on an unstaged base (composing stage sets is not supported)")
    vqm = cfg.get("vq_modules") or {}
    names = select_modules(vqm, a.modules, a.layers)
    aix, tix = reselect._Index(a.artifact), reselect._Index(a.target)
    tcfg = read_json(Path(a.target) / "config.json")
    try:
        geos = {n: refine.stage_geometry(int(vqm[n]["dim"]), a.stage_k, a.stage_dim)
                for n in names}
    except refine.RefineError as e:
        raise SystemExit(f"REFUSED: {e}") from e
    books = {g: refine.universal_codebook(a.seed, *g) for g in sorted(set(geos.values()))}
    parts = Path(a.out.rstrip("/") + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    report: dict[str, ModuleReport] = {}
    for i, n in enumerate(names):
        k, dim = geos[n]
        want = (a.stages, codebook_tag(k, dim), a.seed, a.expert_chunk)
        part, rep = parts / reselect._fname(n), parts / (reselect._fname(n) + ".json")
        if part.exists() and rep.exists():
            report[n] = _resumed(rep, want, n)
            _log(f"[{i + 1}/{len(names)}] {n}: resumed from its part")
            continue
        data = ModuleData(aix, tix, tcfg, n, vqm[n])
        if data.group % dim:
            raise SystemExit(f"REFUSED: {n}: group {data.group} is not whole d{dim} subvectors")
        stages = fit_module(data, books[geos[n]], a.stages, a.expert_chunk)
        errs = rel_errors(data, stages, a.expert_chunk)
        tensors, bits = stage_tensors(data, stages, k)
        mx.save_safetensors(str(part), tensors, metadata={"format": "mlx"})
        report[n] = ModuleReport(*want, bits, int(data.base.live.sum()),
                                 [st.alpha for st in stages], errs)
        write_json(rep, asdict(report[n]))
        del data, tensors, stages
        mx.clear_cache()
        _log(f"[{i + 1}/{len(names)}] {n}: rel err "
             + " -> ".join(f"{e:.4f}" for e in errs))
    assemble(a, names, parts, report, books)
    _log(f"REFINE-WRITE-DONE: {len(names)} modules -> {a.out}; the parts in {parts} "
         "are hard links of its stage shards (remove the dir to drop the second name)")
    return 0
