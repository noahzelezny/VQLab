"""Model families as plugins: one file per family (structural feedback #2).

Onboarding DeepSeek-V4-Flash touched six places: family/registry.py (source
layout), core/source/expert_src.py (FP4 reader), score/stream_score.py (scorer),
gate/check_release.py (tokenizer registration), the MTP head scripts and a
fitter guard. A plugin module here declares a family's pieces in one place:

    SPEC = FamilyPlugin(
        name="deepseek_v4",                 # FAMILY key (fit-moe --family, verify)
        model_types=("deepseek_v4",),       # checkpoint model_type(s) it serves
        fit={...},                          # the FAMILY entry: source layout, projections
        scorer={"fn": score, "family": "deepseek_v4", "validated": False, ...},
        tokenizer_register=fn,              # make AutoTokenizer load (optional)
        reference="org/repo: inference/model.py",   # the OFFICIAL inference code
        parity=(Parity(...), ...),          # reference behaviours + their tests
        fused=((a, b, fused), ...),         # projections the runtime fuses
        act_stats=fn,                       # how often PARITY's clamps fire
        carry=("vision_encoder.",),         # source tensors the sanitize drops
        stored=fn,                          # undo a load-time layout before saving
    )

and the shared tables read it: family.registry.FAMILY, stream_score.SCORERS,
check-release's tokenizer probe. Every module in this package is a plugin;
nothing else needs editing for a new family. Families that predate this
package still live in those tables directly and move here one at a time.
"""
from __future__ import annotations

import dataclasses
import importlib
import pathlib
from typing import Callable, Optional


class StageNeedsTokens(Exception):
    """A family's stage forward (FamilyPlugin.stage_forward) was handed a
    hidden without the batch's token ids, and a layer in its range reads them."""


@dataclasses.dataclass(frozen=True)
class Parity:
    """One behaviour of the family's REFERENCE inference code that VQLab's
    runtime must reproduce (F195: DeepSeek's reference clamps the shared
    expert's SwiGLU; mlx-lm did not, and every KL number used the wrong one).

    test: "tests/<file>.py::<function>" that checks it, or "" = UNTESTED
    (say so; never point at a test that does not check the behaviour).
    required: `vqlab parity` exits non-zero while a required item is untested.
    probe: the act-stats counter that measures how often it fires, if any."""
    name: str
    reference: str              # what the reference does (file:line where useful)
    runtime: str                # where/how VQLab / mlx-lm matches it (or doesn't)
    test: str = ""
    required: bool = True
    probe: str = ""


@dataclasses.dataclass(frozen=True)
class FamilyPlugin:
    name: str
    model_types: tuple = ()
    fit: Optional[dict] = None
    scorer: Optional[dict] = None
    tokenizer_register: Optional[Callable[[str], None]] = None
    notes: str = ""
    reference: str = ""
    parity: tuple = ()
    # (a, b, fused) module-name suffixes: the runtime's sanitize fuses two
    # projections that share their input; checkpoints store them apart.
    fused: tuple = ()
    # act_stats(model_dir, tokens, corpora, args) -> iterable of result dicts
    act_stats: Optional[Callable] = None
    # module-name suffixes the body keeps full precision: a router error
    # changes which experts run, not just how precisely they run
    keep_fp: tuple = ("mlp.gate",)
    # source-key prefixes the runtime's sanitize drops and an artifact still
    # needs (a tower loaded apart from the trunk): stream-convert copies them
    carry: tuple = ()
    # carried_as(name, array, config) -> (name, array): a carried tensor as the
    # runtime's module names and lays it out. A loader skips its own renaming
    # for files marked format=mlx, so an artifact holds the module's names
    carried_as: Callable | None = None
    # stored(name, array, config) -> the array as an artifact stores it, for a
    # runtime whose sanitize lays a tensor out for its kernel on every load
    stored: Callable | None = None
    # stage_forward(model, lo, hi, head, x, tokens) -> layers [lo, hi) of the
    # decoder (embedding first when lo == 0, final norm and head after when
    # `head`) on tokens / hidden `x`: for an arch the trainer's generic
    # slice-and-re-enter stage (fit.pipeline_train.stage_forward) does not hold for
    stage_forward: Callable | None = None


_CACHE: dict = {}


def plugins() -> dict:
    """{name: FamilyPlugin} for every module in this package."""
    if not _CACHE:
        for f in sorted(pathlib.Path(__file__).parent.glob("*.py")):
            if f.name.startswith("_"):
                continue
            mod = importlib.import_module(f"vqlab.family.{f.stem}")
            spec = getattr(mod, "SPEC", None)
            if isinstance(spec, FamilyPlugin):
                _CACHE[spec.name] = spec
    return _CACHE


def fit_families() -> dict:
    return {p.name: p.fit for p in plugins().values() if p.fit}


def scorers() -> dict:
    """{model_type: scorer entry} (stream_score.SCORERS shape)."""
    out = {}
    for p in plugins().values():
        if p.scorer:
            for mt in p.model_types or (p.name,):
                out[mt] = p.scorer
    return out


def tokenizer_hook(model_type: str) -> Optional[Callable[[str], None]]:
    for p in plugins().values():
        if model_type in (p.model_types or (p.name,)) and p.tokenizer_register:
            return p.tokenizer_register
    return None


def stage_forward(model_type: str | None) -> Callable | None:
    """The family's own stage forward (FamilyPlugin.stage_forward), else None."""
    p = get(model_type) if model_type else None
    return p.stage_forward if p else None


def get(name: str) -> Optional[FamilyPlugin]:
    """The plugin serving a family name or model_type, else None."""
    for p in plugins().values():
        if name == p.name or name in p.model_types:
            return p
    return None


def fused_projections(name: str) -> tuple:
    """(a, b, fused) suffix triples the family's runtime fuses; () if none."""
    p = get(name)
    return tuple(p.fused) if p else ()


def keep_fp(name: str) -> tuple:
    """Module-name suffixes the family keeps full precision; the router alone
    for a family with no plugin."""
    p = get(name)
    return tuple(p.keep_fp) if p else FamilyPlugin.keep_fp


def alias_fused(skel: dict, triples) -> dict:
    """Give each fused module the quantization of its two halves, in place.

    skel maps module path -> {"bits", "group_size", ...}. For every (a, b,
    fused) triple whose halves BOTH appear under one prefix, skel[prefix +
    fused] = skel[prefix + a]. Affine groups run along the INPUT dimension,
    so quantizing the fused matrix at the halves' common width is the same
    as quantizing each half; differing widths raise ValueError."""
    for k in list(skel):
        for x, y, fused in triples:
            if k.endswith("." + x):
                pre = k[: -len(x)]
                if pre + y not in skel:
                    continue
                a_, b_ = skel[k], skel[pre + y]
                if (a_.get("bits"), a_.get("group_size")) != (b_.get("bits"), b_.get("group_size")):
                    raise ValueError(f"{k} and {pre + y} have different widths; cannot fuse into {fused}")
                skel[pre + fused] = a_
    return skel


def variant_for(model_type: str):
    """The scorer's current numerics variant for model_type (None when the
    family declares none). Stamped into every cache and result by
    family.version_stamp.build."""
    fn = (scorers().get(model_type) or {}).get("variant")
    return fn() if callable(fn) else None


# Whether the streamed scorer of each family that predates the plugins
# (stream_score.SCORERS's own entries) has passed rule 5 (`vqlab score
# validate-scorer`). The ONE home of that bit: SCORERS reads it, and so do
# layers below score (plan's recipe compiler) that must not import score.
# The evidence for each value is the comment on its SCORERS entry.
CORE_SCORER_VALIDATED = {"qwen4_exp": True, "glm5_next": True,
                         "qwen3_5_moe": True, "qwen3_5": True}


def scored_type(arch: dict) -> tuple[str | None, bool | None]:
    """(the model_type key a streamed scorer matched on, scorer_validated of
    it) for a profile's `arch` block: its model_type, else its
    text_model_type (a VLM wrapper); (None, None) when neither has one."""
    for key in (arch.get("model_type"), arch.get("text_model_type")):
        ok = scorer_validated(key)
        if ok is not None:
            return key, ok
    return None, None


def scorer_validated(model_type: str | None) -> bool | None:
    """Whether stream_score's scorer for model_type has passed rule 5; None
    when there is no streamed scorer for it. A plugin's own scorer entry
    carries its bit; the core families' is CORE_SCORER_VALIDATED."""
    if not model_type:
        return None
    entry = scorers().get(model_type)
    if entry is not None:
        return bool(entry.get("validated"))
    return CORE_SCORER_VALIDATED.get(model_type)
