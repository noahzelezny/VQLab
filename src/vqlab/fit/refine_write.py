"""vqlab fit refine write -- refinement stages for a REAL artifact, as a sidecar.

    vqlab fit refine write --artifact BASE --target TEACHER --out NEW
        (--layers 30-59 | --modules a,b) [--stages 2] [--stage-k K --stage-dim D]
        [--seed 1234] [--expert-chunk 16]

Fits `--stages` greedy refinement stages with DERIVED scales (the S2 winner:
base per-group scale x one alpha per module and stage,
0 bytes per weight beyond the codes) on each named expert stack of BASE,
against the teacher's weight, and writes a NEW artifact dir that links every
base shard unchanged and adds:

  two shards per UNIT (module, stage s), NNNNN the unit's number:
  model-refine-stages-NNNNN.safetensors   exactly its codes:
        <module>.stage{s}.codes     packed at log2(k) bits over the base's
                                    rows ([E, OUT, W], or the compact live
                                    rows [NLIVE, W] of a skip-zero base)
  model-refine-books-NNNNN.safetensors    exactly its small tensors:
        <module>.stage{s}.codebook  alpha_s * C, folded, k x dim, in the base
                                    codebook's dtype (what the runtime serves)
        <module>.stage{s}.row_alpha [E, OUT] fp32, only when the module's
                                    entry has `row_alpha` (a stage-alpha row
                                    export, fit/distill_export.py)
  config.json `vq_stages`           the universal codebooks (k, dim, seed) and
                                    per module its stages (served as stages
                                    0..n-1), codebook, pack_bits, live_rows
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
in its stored dtype (a fused gate_up holds both halves), its base codes and
scales, each fitted stage's code ids (uint16, live rows x in / dim: 2 B per
subvector per stage, kept until the module's parts are written) plus one
chunk's fp32 working set. Resumable per module: each finished module is
its unit parts in <out>.parts (two files per unit, each written whole and
renamed in) and then its record, written last; a resume is refused if the
record was fitted on other base bytes or teacher bytes (their shard
fingerprints), or with other stages, seed, codebook or chunking, and a
module without a record is refitted from scratch. The assembled shards are
hard links to the unit parts. Codes apart from the small tensors is what
lets `fit refine mask` (refine_mask.py) keep any prefix of a module's
stages as symlinks alone, and a stage-alpha export rewrite only the small
book shards (kilobytes), never the codes (1 bit per weight per stage).

Joint fitting is not offered here: S2 measured it ~1% at 2 stages and
0.1-0.2% at 1 on a frozen base. Weight error is reported, not KL (I.6);
score the result with `vqlab kl-ladder`.
"""
from __future__ import annotations

import argparse
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

from vqlab import config
from vqlab.core.artifacts import staged_bundle
from vqlab.core.artifacts.artifact import (
    VQ_CODEBOOK,
    VQ_CODES,
    Artifact,
    layer_of,
    place,
    read_header,
    stage_key,
    stage_module,
    write_index,
    write_rewritten,
)
from vqlab.core.artifacts.codepack import pack_codes, refuse_trellis
from vqlab.core.source.topk_cache import save_safetensors_atomic
from vqlab.fit import refine, reselect
from vqlab.records import provenance
from vqlab.util.fs import building, read_json, write_json, write_json_atomic
from vqlab.util.log import make_log
from vqlab.util.ranges import parse_ranges

_log = make_log(stamp=True)

EXPERT_CHUNK = 16       # experts per fp32 working set: 16 x 1024 x 4096 x 4 B = 256 MiB
# a unit's two shards (model*: the glob mlx_lm loads), numbered by unit
STAGES_SHARD = "model-refine-stages-{:05d}.safetensors"   # its codes
BOOKS_SHARD = "model-refine-books-{:05d}.safetensors"     # its codebook (+ row alpha)
# ...as `fit refine mask --copy-legacy` writes them from an earlier layout
COPIED_SHARDS = ("model-refine-copied-codes-{:05d}.safetensors",
                 "model-refine-copied-book-{:05d}.safetensors")
# a stage unit holds the VQ leaves codes + codebook, never vq_scales (its scale is derived)
CODES, CODEBOOK = VQ_CODES, VQ_CODEBOOK
CODE_TENSORS = (CODES,)
BOOK_TENSORS = (CODEBOOK,)
UNIT_TENSORS = (*CODE_TENSORS, *BOOK_TENSORS)
ROW_ALPHA = "row_alpha"   # a unit's optional book tensor, and its module entry's flag
_STAGE_KEY = re.compile(r"\.stage\d+\.(" + "|".join((*UNIT_TENSORS, ROW_ALPHA)) + ")$")


def codebook_tag(k: int, dim: int) -> str:
    """A universal codebook's name in config `vq_stages.codebooks`."""
    return f"d{dim}k{k}"


def is_stage_key(key: str) -> bool:
    """Whether tensor name `key` is a refinement stage's (no VQ module of
    its own: vq_stage.py serves it beside its base module)."""
    return bool(_STAGE_KEY.search(key))


def unit_shards(module: str, s: int, row_alpha: bool = False) -> tuple[list[str], list[str]]:
    """Unit (module, stage s)'s two shards' tensors: (its codes shard's,
    its book shard's, with the row alpha when the module's `vq_stages`
    entry has `row_alpha`)."""
    return ([stage_key(module, s, t) for t in CODE_TENSORS],
            [stage_key(module, s, t) for t in (*BOOK_TENSORS, *((ROW_ALPHA,) * row_alpha))])


def unit_keys(module: str, s: int, row_alpha: bool = False) -> list[str]:
    """Every tensor of unit (module, stage s), over both its shards."""
    codes, book = unit_shards(module, s, row_alpha)
    return codes + book


def unit_parts(module: str, s: int) -> tuple[str, str]:
    """Unit (module, stage s)'s two file names (codes, book) in a write's
    parts dir."""
    return (reselect.module_file(stage_key(module, s, CODES)),
            reselect.module_file(stage_key(module, s, CODEBOOK)))


def legacy_part(module: str, s: int) -> str:
    """Unit (module, stage s)'s single part file of the earlier layout (both
    tensors in one file), which a resume refuses."""
    return reselect.module_file(stage_module(module, s))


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
    """One module's teacher and base, read once, served per chunk as fp32 rows.
    A dense module (experts 1, or none) is a one-expert stack."""

    def __init__(self, aix: reselect.TensorIndex, tix: reselect.TensorIndex, tcfg: dict,
                 name: str, geo: dict) -> None:
        refuse_trellis(name, geo, "fit refine")
        self.name, self.group = name, int(geo.get("group", 64))
        E, OUT, IN = int(geo.get("experts") or 1), int(geo["out"]), int(geo["in"])
        self.inp = IN
        self.base = reselect.base_rows(aix, name, E, OUT)
        book = aix.get(name + ".codebook")
        self.dtype = book.dtype
        teacher = reselect.target_tensor(tix, tcfg, name, switch=E > 1)
        # every op created on the CPU stream: binding is set at creation (FINDINGS IV)
        with mx.stream(mx.cpu):
            self.codebook = np.array(book.astype(mx.float32))
            self.teacher = teacher[None] if teacher.ndim == 2 else teacher
            w = self.base.codes.shape[-1]
            self.codes = self.base.codes.reshape(-1, w)
            self.scales = self.base.scales.reshape(-1, IN // self.group)
        if tuple(self.teacher.shape) != (E, OUT, IN):
            raise refine.RefineError(f"{name}: teacher {self.teacher.shape} != "
                                     f"{(E, OUT, IN)} of the base")

    def rows(self, c: Chunk) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(teacher, decoded base, base scales [r, groups, 1]) of chunk c, fp32."""
        with mx.stream(mx.cpu):
            t = self.teacher[c.e0:c.e1].astype(mx.float32)
            codes, sc = self.codes[c.r0:c.r1], self.scales[c.r0:c.r1].astype(mx.float32)
            mx.eval(t, codes, sc)
        t = np.array(t)[self.base.live[c.e0:c.e1]]
        k, dim = self.codebook.shape
        ids = reselect.code_rows(np.array(codes), self.inp // dim, k)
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
        sq, n = 0.0, 0
        for _c, left, s in _lefts(data, plan, stages):
            part_sq, part_n = refine.rms_terms(left, s, g)
            sq, n = sq + part_sq, n + part_n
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


def unit_tensors(data: ModuleData, st: Stage, s: int, k: int
                 ) -> tuple[dict[str, mx.array], dict[str, mx.array], int]:
    """Unit (module, stage s)'s two shards' tensors (codes packed over the
    base's row layout; the folded codebook in the base codebook's dtype)
    and the codes' pack_bits."""
    lead = tuple(data.base.scales.shape[:-1])     # [E, OUT] or [NLIVE]
    packed, bits = pack_codes(stage_key(data.name, s, CODES), st.ids[:, None, :], k, always=True)
    ([codes], [book]) = unit_shards(data.name, s)
    return ({codes: packed.reshape(*lead, -1)},
            {book: mx.array(st.book).astype(data.dtype)}, bits)


def in_layers(names: Sequence[str], layers: str) -> list[str]:
    """The names in `names` whose layer is in `layers` ("A-B", "A-B,C"), sorted."""
    try:
        want = set(parse_ranges(layers))
    except ValueError:
        raise SystemExit(f"REFUSED: --layers {layers!r} is not A-B[,C...]") from None
    return sorted(n for n in names if layer_of(n) in want)


def select_modules(vqm: dict, modules: str | None, layers: str | None) -> list[str]:
    """--modules (comma list) or --layers A-B (every VQ expert stack in them)."""
    if modules:
        names = modules.split(",")
        unknown = [n for n in names if n not in vqm]
        if unknown:
            raise SystemExit(f"REFUSED: not VQ modules of the base: {unknown[:3]}")
        return names
    if not layers:
        raise SystemExit("REFUSED: name --modules a,b or --layers A-B")
    names = in_layers([n for n in vqm if ".switch_mlp." in n], layers)
    if not names:
        raise SystemExit(f"REFUSED: no VQ expert stack in layers {layers}")
    return names


@dataclass
class ModuleReport:
    """A module's part record. Its fit's identity (`identity`) is stages,
    codebook, seed and expert_chunk plus base and teacher (a record written
    before those two were in it has them empty, so it never matches)."""
    stages: int
    codebook: str
    seed: int
    expert_chunk: int
    pack_bits: int
    live_rows: int
    alphas: list[float]
    rel_err: list[float]
    base: str = ""          # the base's shard fingerprint (provenance)
    teacher: str = ""       # the teacher's

    def identity(self) -> tuple[int, str, int, int, str, str]:
        return (self.stages, self.codebook, self.seed, self.expert_chunk, self.base,
                self.teacher)


def stages_config(codebooks: dict[str, dict], modules: dict[str, dict]) -> dict:
    """Config `vq_stages`: the universal codebooks by tag and, per module,
    {stages, codebook, pack_bits, live_rows}. The one place it is spelled."""
    return {"format": "vq_stages", "version": 1, "scales": "derived", "method": "greedy",
            "codebooks": codebooks, "modules": modules}


def codebook_entry(k: int, dim: int, seed: int) -> dict:
    """A universal codebook's config entry: everything that rebuilds it."""
    return {"k": k, "dim": dim, "seed": seed, "samples": refine.CODEBOOK_SAMPLES,
            "iters": refine.CODEBOOK_ITERS}


@dataclass(frozen=True)
class Unit:
    """Unit (module, stage s) and its two files (codes, book)."""
    module: str
    s: int
    codes: Path
    book: Path


def link_units(d: Path, units: Sequence[Unit], wm: dict[str, str],
               hard: bool, row_alpha: frozenset[str] = frozenset()) -> None:
    """Place each unit's two files as the next stage and book shards of `d`
    -- hard links (write: the dir owns its shards) or symlinks to the
    files' real paths (mask: a pin) -- and add their tensors to the weight
    map `wm` (`row_alpha`: the modules whose units carry a row alpha).
    Refuses a file holding anything but exactly its shard's tensors
    (mlx_lm loads every model*.safetensors, so an extra tensor would load)
    and a name the map already has. Nothing is ever rewritten."""
    for i, u in enumerate(units):
        want = unit_shards(u.module, u.s, u.module in row_alpha)
        for f, names, pattern in zip((u.codes, u.book), want, (STAGES_SHARD, BOOKS_SHARD),
                                     strict=True):
            keys = sorted(read_header(f))
            if keys != sorted(names):
                raise SystemExit(f"REFUSED: {f} holds {keys}, not exactly {sorted(names)} "
                                 f"of unit ({u.module}, stage {u.s})")
            clash = [k for k in keys if k in wm]
            if clash:
                raise SystemExit(f"REFUSED: the base already has {clash[0]}")
            shard = pattern.format(i)
            place(f if hard else Path(f).resolve(), d / shard, hard=hard)
            wm.update(dict.fromkeys(keys, shard))


def write_staged_files(d: Path, base_model_py: str, cfg: dict) -> None:
    """config.json and model.py of a staged dir: `base_model_py` (an
    unstaged MoE bundle) with the stage loader composed on when cfg has
    `vq_stages`."""
    write_json(d / "config.json", cfg, indent=1)
    try:
        text = staged_bundle.compose(base_model_py, cfg)
    except staged_bundle.StagedBundleError as e:
        raise SystemExit(f"REFUSED: the base's {e}") from e
    (d / "model.py").write_text(text)


def assemble(a: argparse.Namespace, names: list[str], parts: Path,
             report: dict[str, ModuleReport], books: dict[tuple[int, int], np.ndarray]
             ) -> None:
    """Write the NEW dir: base shards linked, a stage and a book shard per unit
    (hard-linked from its part), index, config, model.py, build record."""
    src = Artifact(a.artifact)
    wm = dict(src.index)
    with building(a.out, _log, what="refine write") as d:
        write_rewritten(src, d, set(), lambda t: t)
        link_units(d, [Unit(n, s, *(parts / f for f in unit_parts(n, s)))
                       for n in names for s in range(report[n].stages)], wm, hard=True)
        write_index(d, wm)
        cfg = read_json(Path(a.artifact) / "config.json")
        cfg["vq_stages"] = stages_config(
            {codebook_tag(k, dim): codebook_entry(k, dim, a.seed) for k, dim in books},
            {n: {"stages": r.stages, "codebook": r.codebook, "pack_bits": r.pack_bits,
                 "live_rows": r.live_rows} for n, r in report.items()})
        write_staged_files(d, (Path(a.artifact) / "model.py").read_text(), cfg)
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
    return ap


def _resumed(rep: Path, want: tuple, name: str) -> ModuleReport:
    """A part's record, refused unless it was fitted the way this run fits."""
    r = ModuleReport(**read_json(rep))
    if r.identity() != want:
        raise SystemExit(f"REFUSED: {name}'s part in {rep.parent} was fitted with "
                         f"(stages, codebook, seed, expert_chunk, base, teacher) = "
                         f"{r.identity()}, this run asks {want}; use another --out or "
                         "remove that part")
    return r


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """The command line, as `write` takes it."""
    return _parser().parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    a = parse_args(argv)
    config.require_storage(a.out)
    return write(a)


def write(a: argparse.Namespace) -> int:
    """`main` past its storage check (`a`: _parser()'s namespace): the
    selftest's tiny models write here under any dir."""
    if a.seed < 0:
        raise SystemExit("refine is seeded only: the codebook is the shared format")
    if a.stages < 1:
        raise SystemExit("REFUSED: --stages must be >= 1")
    if Path(a.out).exists():
        raise SystemExit(f"REFUSED: {a.out} exists; write always makes a NEW dir")
    base = Artifact(a.artifact)
    if base.config.get("vq_stages"):
        raise SystemExit("REFUSED: the base already carries vq_stages; stages are fitted "
                         "on an unstaged base (composing stage sets is not supported)")
    vqm = base.map("vq_modules")
    names = select_modules(vqm, a.modules, a.layers)
    prints = (provenance.shard_fingerprint(a.artifact), provenance.shard_fingerprint(a.target))
    aix, tix = reselect.TensorIndex(a.artifact), reselect.TensorIndex(a.target)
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
        want = (a.stages, codebook_tag(k, dim), a.seed, a.expert_chunk, *prints)
        rep = parts / (reselect.module_file(n) + ".json")
        old = [f for f in (reselect.module_file(n), *(legacy_part(n, s) for s in range(a.stages)))
               if (parts / f).exists()]
        if old:
            raise SystemExit(f"REFUSED: {parts} holds {old[0]} (an earlier layout, before "
                             "a unit's codes and book had their own shards); use another --out")
        files = [parts / f for s in range(a.stages) for f in unit_parts(n, s)]
        if rep.exists() and all(f.exists() for f in files):
            report[n] = _resumed(rep, want, n)
            _log(f"[{i + 1}/{len(names)}] {n}: resumed from its part")
            continue
        rep.unlink(missing_ok=True)          # its parts are rewritten: no stale record
        data = ModuleData(aix, tix, tcfg, n, vqm[n])
        if data.group % dim:
            raise SystemExit(f"REFUSED: {n}: group {data.group} is not whole d{dim} subvectors")
        stages = fit_module(data, books[geos[n]], a.stages, a.expert_chunk)
        errs = rel_errors(data, stages, a.expert_chunk)
        bits = 0
        for s, st in enumerate(stages):
            *shards, bits = unit_tensors(data, st, s, k)
            for f, tensors in zip(unit_parts(n, s), shards, strict=True):
                save_safetensors_atomic(parts / f, tensors, metadata={"format": "mlx"})
        report[n] = ModuleReport(*want[:4], bits, int(data.base.live.sum()),
                                 [st.alpha for st in stages], errs, *prints)
        write_json_atomic(rep, asdict(report[n]))
        del data, shards, stages
        mx.clear_cache()
        _log(f"[{i + 1}/{len(names)}] {n}: rel err "
             + " -> ".join(f"{e:.4f}" for e in errs))
    assemble(a, names, parts, report, books)
    _log(f"REFINE-WRITE-DONE: {len(names)} modules -> {a.out}; the unit parts in {parts} "
         "are hard links of its stage shards (remove the dir to drop the second name)")
    return 0
