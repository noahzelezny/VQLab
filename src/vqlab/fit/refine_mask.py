"""vqlab fit refine mask -- a pin holding a chosen subset of refinement stages.

    vqlab fit refine mask --source STAGED [--source STAGED2 ...] --out PIN
        (--plan plan.json | --layers A-B --stages N [--from I] [...])

A staged artifact (`fit refine write`) carries units (module, stage): two
shards per unit, its codes and its book. `mask` writes a NEW dir of symlinks -- the base shards, and
the stage shards of the units it keeps -- with an index, a config whose
`vq_stages` names only those units, and the staged model.py for them. No
tensor is fitted, rewritten or copied, and no source is edited, so any
subset of the stages already paid for is one directory of links away.

UNITS. `--layers A-B --stages N` keeps stages 1..N of every staged module
in layers A..B; repeat the pair for more ranges. A plan file is a JSON list
of {"layers": "A-B" | "modules": [...], "stages": N | [1, .., N],
"source": I}. Stages are counted from 1 and a module keeps a PREFIX: stage
k was fitted on what stages < k left, so it is refused without them.

COMPOSITION. With several `--source`s (each unit names one by index,
`--from I` / "source": I, default 0), units of different writes go into one
pin, e.g. stage 1 of layers 0-29 from one write and stages 1-2 of layers
30-59 from another. Refused unless every source has the SAME base (the
same real shard behind every base tensor, the same config apart from
`vq_stages`, the same base model.py), the same stage scheme, and the same
codebook (k, dim, seed, samples, iters) under each tag a kept unit uses. A
module's units come from ONE source: its stages were fitted together, so
stage 2 of one write never sits on stage 1 of another.

A source written in an earlier layout (a shard holding a module's whole
stage set, or a unit's codes and codebook in one shard) is refused for a
unit whose shards hold more than its own two; `--copy-legacy` writes those
units' tensors into the pin instead, after printing the bytes it will write.

The pin's stage bytes and total bytes are read from the shards' headers
(Artifact.stored_bytes). Smoke the pin (`vqlab pin` / `vqlab smoke`) before
scoring it, as any pin.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import mlx.core as mx

from vqlab import config
from vqlab.core.artifacts import staged_bundle
from vqlab.core.artifacts.artifact import Artifact, read_header, write_index, write_rewritten
from vqlab.fit import refine_write as RW
from vqlab.records import provenance
from vqlab.util.fs import building, read_json
from vqlab.util.log import make_log

_log = make_log(stamp=True)

SCHEME_KEYS = ("format", "version", "scales", "method")   # vq_stages fields every source shares


@dataclass(frozen=True)
class Want:
    """One plan entry: stages 1..n of modules (named, or in layers) of a source."""
    source: int
    n: int
    layers: str | None = None
    modules: tuple[str, ...] = ()


@dataclass(frozen=True)
class Source:
    """A staged artifact as mask reads it."""
    path: Path
    art: Artifact
    cfg: dict
    stages: dict            # its config `vq_stages`

    @classmethod
    def open(cls, path: str) -> Source:
        art = Artifact(path)
        cfg = read_json(Path(path) / "config.json")
        if not cfg.get("vq_stages"):
            raise SystemExit(f"REFUSED: {path} carries no vq_stages (not a staged artifact)")
        return cls(Path(path), art, cfg, cfg["vq_stages"])

    def row_alpha(self, module: str) -> bool:
        """Whether `module`'s units carry a row alpha (a stage-alpha row export)."""
        return bool(self.stages["modules"][module].get(RW.ROW_ALPHA))

    def unit_keys(self, module: str, s: int) -> list[str]:
        return RW.unit_keys(module, s, self.row_alpha(module))

    def stage_keys(self) -> set[str]:
        return {k for n, m in self.stages["modules"].items()
                for s in range(int(m["stages"])) for k in self.unit_keys(n, s)}

    def base(self) -> tuple[dict[str, str], dict, str]:
        """What must agree across sources: every base tensor's real file,
        the config without `vq_stages`, the unstaged model.py."""
        stage = self.stage_keys()
        files = {k: self.art.shard_path(v) for k, v in self.art.index.items() if k not in stage}
        cfg = {k: v for k, v in self.cfg.items() if k != "vq_stages"}
        return files, cfg, self.base_model_py()

    def base_model_py(self) -> str:
        text, current = staged_bundle.split((self.path / "model.py").read_text())
        if not current:
            raise SystemExit(f"REFUSED: {self.path}/model.py does not end with the current "
                             "vq_stage.py; rebundle it first")
        return text

    def unit_files(self, n: str, s: int) -> tuple[Path, Path]:
        """Unit (n, s)'s (codes, book) shards: its codes' and its codebook's."""
        codes, book = RW.unit_shards(n, s)
        return (Path(self.art.shard_path(self.art.index[codes[0]])),
                Path(self.art.shard_path(self.art.index[book[0]])))

    def legacy(self, n: str, s: int) -> bool:
        """Whether unit (n, s)'s shards hold more than its own two shards'
        tensors (a write of an earlier layout)."""
        return any(sorted(read_header(f)) != sorted(want) for f, want in
                   zip(self.unit_files(n, s), RW.unit_shards(n, s, self.row_alpha(n)),
                       strict=True))


def _stage_count(v: int | list[int], where: str) -> int:
    """`stages` as a count: N, or the list [1, .., N] (a prefix, else refused)."""
    if isinstance(v, int):
        n = v
    elif sorted(v) == list(range(1, len(v) + 1)):
        n = len(v)
    else:
        missing = sorted(set(range(1, max(v) + 1)) - set(v))
        raise SystemExit(f"REFUSED: {where}: stages {v} without stage(s) {missing}; "
                         "stage k is fitted on what stages < k left")
    if n < 1:
        raise SystemExit(f"REFUSED: {where}: stages must be >= 1")
    return n


def read_plan(path: Path) -> list[Want]:
    """A plan file: a JSON list of {layers | modules, stages, source?}."""
    plan = read_json(path)
    if not isinstance(plan, list):
        raise SystemExit(f"REFUSED: {path} is not a JSON list of units")
    out = []
    for i, e in enumerate(plan):
        where = f"{path.name}[{i}]"
        if ("layers" in e) == ("modules" in e) or "stages" not in e:
            raise SystemExit(f"REFUSED: {where}: give `stages` and one of `layers` / `modules`")
        out.append(Want(int(e.get("source", 0)), _stage_count(e["stages"], where),
                        e.get("layers"), tuple(e.get("modules", ()))))
    return out


def flag_wants(layers: list[str], stages: list[int], froms: list[int] | None) -> list[Want]:
    """--layers / --stages (/ --from) pairs, in order."""
    if len(layers) != len(stages) or (froms and len(froms) != len(layers)):
        raise SystemExit("REFUSED: give one --stages (and, if any, one --from) per --layers")
    return [Want(f, _stage_count(n, f"--layers {lr}"), lr)
            for lr, n, f in zip(layers, stages, froms or [0] * len(layers), strict=True)]


def check_sources(sources: Sequence[Source]) -> None:
    """Refuse sources that do not share a base and a stage scheme."""
    files, cfg, model_py = sources[0].base()
    for s in sources[1:]:
        f, c, m = s.base()
        for what, a, b in (("base tensors (their real shards)", files, f),
                           ("config (apart from vq_stages)", cfg, c),
                           ("unstaged model.py", model_py, m)):
            if a != b:
                raise SystemExit(f"REFUSED: {s.path} and {sources[0].path} differ in "
                                 f"their {what}: not stages of one base")
        for k in SCHEME_KEYS:
            if s.stages.get(k) != sources[0].stages.get(k):
                raise SystemExit(f"REFUSED: {s.path}'s vq_stages {k} is "
                                 f"{s.stages.get(k)!r}, {sources[0].path}'s "
                                 f"{sources[0].stages.get(k)!r}")


def resolve(sources: Sequence[Source], wants: Sequence[Want]) -> dict[str, tuple[int, int]]:
    """module -> (source index, stages kept), refusing a module named twice,
    one a source has not staged, or more stages than its source fitted."""
    keep: dict[str, tuple[int, int]] = {}
    for w in wants:
        if not 0 <= w.source < len(sources):
            raise SystemExit(f"REFUSED: source {w.source}: there are {len(sources)} --source")
        staged = sources[w.source].stages["modules"]
        names = list(w.modules) if w.modules else RW.in_layers(list(staged), w.layers or "")
        unknown = [n for n in names if n not in staged]
        if unknown or not names:
            raise SystemExit(f"REFUSED: {sources[w.source].path} has no stages for "
                             f"{unknown[:3] or (w.layers or list(w.modules))}")
        for n in names:
            if n in keep:
                raise SystemExit(f"REFUSED: {n} is named twice; a module's stages come "
                                 "from one source, fitted together")
            if w.n > int(staged[n]["stages"]):
                raise SystemExit(f"REFUSED: {n}: {w.n} stages asked, "
                                 f"{sources[w.source].path} fitted {staged[n]['stages']}")
            keep[n] = (w.source, w.n)
    return keep


def codebooks(sources: Sequence[Source], keep: dict[str, tuple[int, int]]) -> dict[str, dict]:
    """The codebook entries the kept units use, refused when two sources
    name one tag with different codebooks."""
    out: dict[str, dict] = {}
    for n, (i, _k) in keep.items():
        tag = sources[i].stages["modules"][n]["codebook"]
        entry = sources[i].stages["codebooks"][tag]
        if out.setdefault(tag, entry) != entry:
            raise SystemExit(f"REFUSED: codebook {tag} differs across the sources "
                             f"({out[tag]} vs {entry}): not one universal codebook")
    return out


def _legacy(sources: Sequence[Source], keep: dict[str, tuple[int, int]]
            ) -> list[tuple[str, int]]:
    """Kept units whose source shards hold more than the unit's own (a
    write of an earlier layout)."""
    return [(n, s) for n, (i, k) in keep.items() for s in range(k) if sources[i].legacy(n, s)]


def write_pin(out: str, sources: Sequence[Source], keep: dict[str, tuple[int, int]],
              copy_legacy: bool, ap: argparse.ArgumentParser, args: argparse.Namespace
              ) -> tuple[int, int]:
    """Write the pin; returns (stage bytes, total bytes) as stored."""
    src = sources[0]
    stage = src.stage_keys()
    legacy = set(_legacy(sources, keep))
    if legacy and not copy_legacy:
        raise SystemExit(f"REFUSED: {len(legacy)} kept unit(s), e.g. {min(legacy)}, share a "
                         "shard with other tensors (a write of an earlier layout); "
                         "--copy-legacy writes them into the pin")
    if legacy:
        n_bytes = sum(sources[keep[n][0]].art.stored_bytes(
                          sources[keep[n][0]].unit_keys(n, s)) for n, s in legacy)
        _log(f"--copy-legacy: writing {len(legacy)} unit(s), {n_bytes / 2**30:.3f} GiB")
    with building(out, _log, what="refine mask") as d:
        write_rewritten(src.art, d, set(), lambda t: t,
                        drop=frozenset(src.art.index[k] for k in stage))
        wm = {k: v for k, v in src.art.index.items() if k not in stage}
        base_keys = set(wm)
        linked = [RW.Unit(n, s, *sources[i].unit_files(n, s))
                  for n, (i, k) in sorted(keep.items()) for s in range(k) if (n, s) not in legacy]
        trained = frozenset(n for n, (i, _k) in keep.items() if sources[i].row_alpha(n))
        RW.link_units(d, linked, wm, hard=False, row_alpha=trained)
        for j, (n, s) in enumerate(sorted(legacy)):
            src_n = sources[keep[n][0]]
            held: dict[str, mx.array] = {}
            for f in set(src_n.unit_files(n, s)):
                held.update(cast(dict[str, mx.array], mx.load(str(f))))
            for what, keys in zip(("codes", "book"), RW.unit_shards(n, s, src_n.row_alpha(n)),
                                  strict=True):
                shard = f"model-refine-copied-{what}-{j:05d}.safetensors"
                mx.save_safetensors(str(d / shard), {k: held[k] for k in keys},
                                    metadata={"format": "mlx"})
                wm.update(dict.fromkeys(keys, shard))
        write_index(d, wm)
        cfg = {k: v for k, v in src.cfg.items() if k != "vq_stages"}
        if keep:
            cfg["vq_stages"] = {**{k: src.stages[k] for k in SCHEME_KEYS if k in src.stages},
                                "codebooks": codebooks(sources, keep),
                                "modules": {n: {**sources[i].stages["modules"][n], "stages": k}
                                            for n, (i, k) in sorted(keep.items())}}
        RW.write_staged_files(d, src.base_model_py(), cfg)
        art = Artifact(d)
        stage_bytes = art.stored_bytes(k for k in art.index if k not in base_keys)
        total = art.stored_bytes(art.index)
        provenance.write_build_record(
            d, tool="fit-refine-mask", script=__file__, ap=ap, args=args,
            method={"recipe": "a subset of refinement-stage units, linked",
                    "stage_bytes": stage_bytes, "total_bytes": total,
                    "copied_legacy_units": len(legacy)},
            inputs=[("source", str(s.path)) for s in sources],
            modules={n: {"source": i, "stages": k} for n, (i, k) in sorted(keep.items())})
    return stage_bytes, total


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab fit refine mask",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", action="append", required=True,
                    help="a staged artifact (repeat to compose; never edited)")
    ap.add_argument("--out", required=True, help="new pin dir (must not exist)")
    ap.add_argument("--plan", type=Path, help="JSON list of {layers|modules, stages, source}")
    ap.add_argument("--layers", action="append", default=[], help="A-B (repeatable)")
    ap.add_argument("--stages", action="append", type=int, default=[],
                    help="keep stages 1..N of the --layers before it (repeatable)")
    ap.add_argument("--from", dest="froms", action="append", type=int,
                    help="the --source index of each --layers (default 0)")
    ap.add_argument("--copy-legacy", action="store_true",
                    help="write units that share a shard with others into the pin")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _parser()
    a = ap.parse_args(argv)
    if bool(a.plan) == bool(a.layers):
        raise SystemExit("REFUSED: give --plan or --layers/--stages, not both or neither")
    if Path(a.out).exists():
        raise SystemExit(f"REFUSED: {a.out} exists; mask always makes a NEW dir")
    config.require_storage(a.out)
    wants = read_plan(a.plan) if a.plan else flag_wants(a.layers, a.stages, a.froms)
    sources = [Source.open(p) for p in a.source]
    check_sources(sources)
    keep = resolve(sources, wants)
    stage_bytes, total = write_pin(a.out, sources, keep, a.copy_legacy, ap, a)
    units = sum(k for _i, k in keep.values())
    _log(f"REFINE-MASK-DONE: {units} units over {len(keep)} modules -> {a.out}; "
         f"stage bytes {stage_bytes / 2**30:.3f} GiB, total {total / 2**30:.3f} GiB")
    return 0
