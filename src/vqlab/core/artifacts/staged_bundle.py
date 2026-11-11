"""The staged model.py: a MoE bundle (vq_switch.py + its loader shim) followed
by runtime/vq_stage.py and the one line that installs it, for an artifact
whose config carries `vq_stages` (`vqlab fit refine write`).

One home for that text: the MoE bundler (bundle/add_model_file.py, which
`bundle moe`, `pin --runtime`, `fit moe` and `build pack` all run) composes
it, so a rebundle keeps a staged artifact staged; `fit refine write`
composes it onto the base's shipped model.py; `gate check-bundle` checks it
with `split`.
"""
from __future__ import annotations

from vqlab import _layout
from vqlab.runtime.vq_stage import STAGED_SWITCH

GLUE = "\nModel = staged_model(Model, _cfg, VQSwitchLinear, _reach_vq, _attach_vq)\n"
SEPARATOR = "\n\n\n"
NEEDS = ("class VQSwitchLinear", "def _reach_vq", "def _attach_vq", "_cfg =")


def refuse_staged(model, what: str) -> None:
    """SystemExit when `model` holds a staged expert stack: `what` (a tool
    that finds its modules by the class name VQSwitchLinear) would leave
    every staged stack, and so its refinement stages, out unseen."""
    staged = [n for n, m in model.named_modules() if type(m).__name__ == STAGED_SWITCH]
    if staged:
        raise SystemExit(f"REFUSED: {what} reads plain VQSwitchLinear stacks; {staged[0]} "
                         f"(and {len(staged) - 1} more) carries refinement stages "
                         "(config vq_stages); run it on the unstaged base")


class StagedBundleError(ValueError):
    """A model.py the staged text cannot be appended to."""


def stage_suffix() -> str:
    """What a staged bundle ends with: the CURRENT runtime/vq_stage.py and GLUE."""
    return SEPARATOR + _layout.runtime_file("vq_stage.py").read_text() + GLUE


def compose(model_py: str, cfg: dict) -> str:
    """`model_py` with the stage suffix appended when cfg has `vq_stages`;
    unchanged otherwise. Refuses a bundle that is not a VQ MoE bundle or
    that is already staged, and any result that does not compile."""
    if not cfg.get("vq_stages"):
        return model_py
    missing = [n for n in NEEDS if n not in model_py]
    if missing:
        raise StagedBundleError(f"model.py has no {missing[0]!r}: not a VQ MoE bundle "
                                "the staged loader can extend")
    if "def staged_model(" in model_py:
        raise StagedBundleError("model.py already carries the staged loader")
    text = model_py.rstrip("\n") + stage_suffix()
    compile(text, "model.py", "exec")
    return text


def split(model_py: str) -> tuple[str, bool]:
    """(the bundle without its stage suffix, whether it ended with the
    CURRENT one). A bundle with no suffix comes back whole, False."""
    suffix = stage_suffix()
    if model_py.endswith(suffix):
        return model_py[: -len(suffix)] + "\n", True
    return model_py, False
