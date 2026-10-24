"""HumanEval+ test programs: what a completion is run against.

Two dataset layouts carry the Plus tests, and one carries only the base:

  release   EvalPlus's HumanEvalPlus.jsonl(.gz): `base_input`, `plus_input`
            and `atol`, with `test` the ORIGINAL HumanEval asserts. The
            expected outputs are not stored: they come from running each
            `canonical_solution` over base + plus inputs in code_sandbox,
            cached in a file beside the dataset (EXPECTED_SUFFIX; under
            config scratch when that directory is not writable), keyed by a
            hash of the solution, inputs and HARNESS so an edited row or
            harness is recomputed.
  embedded  the Hub's evalplus/humanevalplus: `test` already defines the
            inputs, the precomputed results and EvalPlus's `assertion`.
  base      anything else (e.g. plain HumanEval): only `test`'s asserts run.

The comparison follows EvalPlus's (evalplus/eval/__init__.py): an exact `==`
first; failing that, when `atol` is nonzero (or the expected value is a
float / list of floats, where atol 0 becomes 1e-6) `np.testing.assert_allclose`;
`find_zero` (HumanEval/32) is checked as |poly(xs, out)| <= atol. EvalPlus's
per-test time limits scaled from the canonical solution's runtime are not
reproduced: the whole program shares code_sandbox's one timeout.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from enum import StrEnum
from pathlib import Path

from vqlab import config
from vqlab.score import code_sandbox
from vqlab.util.fs import read_json, write_json_atomic

log = logging.getLogger(__name__)

EXPECTED_SUFFIX = ".expected.json"


class Mode(StrEnum):
    """Which tests a row's program runs."""
    RELEASE = "release"
    EMBEDDED = "embedded"
    BASE = "base"


def mode_of(row: dict) -> Mode:
    if "plus_input" in row and "base_input" in row:
        return Mode.RELEASE
    if "def assertion(" in row["test"] and "inputs = " in row["test"]:
        return Mode.EMBEDDED
    return Mode.BASE


def metric_name(modes: set[Mode]) -> str:
    """What a set of rows' score measures: humaneval_plus only when every
    row ran the Plus tests."""
    if not modes:
        return "humaneval"
    return "humaneval_base" if Mode.BASE in modes else "humaneval_plus"


# Literal names a repr of the inputs/results may use, then EvalPlus's checks.
HARNESS = """
import math as _math
import numpy as _np
nan, inf = float("nan"), float("inf")


def _is_floats(x):
    if isinstance(x, float):
        return True
    if isinstance(x, (list, tuple)):
        return all(isinstance(i, float) for i in x)
    if isinstance(x, _np.ndarray):
        return x.dtype in (_np.float64, _np.float32)
    return False


def _poly(xs, x):
    return sum(c * _math.pow(x, i) for i, c in enumerate(xs))


def _assertion(out, exp, atol, inp, entry_point):
    if entry_point == "find_zero":
        assert abs(_poly(*inp, out)) <= atol
        return
    exact = out == exp
    if atol == 0 and _is_floats(exp):
        atol = 1e-6
    if not exact and atol != 0:
        _np.testing.assert_allclose(out, exp, atol=atol)
    else:
        assert exact
"""


def _inputs(row: dict) -> list:
    return [*row["base_input"], *row["plus_input"]]


def _key(row: dict) -> str:
    doc = json.dumps([row["prompt"], row["canonical_solution"], _inputs(row), HARNESS])
    return hashlib.sha256(doc.encode()).hexdigest()


def cache_path(path: Path) -> Path:
    """Where `path`'s expected outputs are cached: beside it, or under
    config scratch (named by a hash of the dataset's real path) when its
    directory is read-only."""
    name = path.name + EXPECTED_SUFFIX
    if os.access(path.parent, os.W_OK):
        return path.with_name(name)
    tag = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    return config.scratch() / "humaneval-plus" / f"{tag}-{name}"


def _expected_program(row: dict) -> str:
    """The canonical solution over every input, printing the outputs' repr."""
    return (f"{row['prompt']}{row['canonical_solution']}\n{HARNESS}\nimport copy\n"
            f"_out = [{row['entry_point']}(*copy.deepcopy(i)) for i in {_inputs(row)!r}]\n"
            "print(repr(_out))\n")


def expected_outputs(path: Path, rows: list[dict]) -> dict[str, str]:
    """task_id -> the repr of its canonical outputs, for every release row,
    from the cache beside `path` (computed in the sandbox where missing or stale)."""
    cache_file = cache_path(path)
    cache = read_json(cache_file) if cache_file.exists() else {}
    fresh = False
    for row in rows:
        hit = cache.get(row["task_id"])
        if hit and hit["key"] == _key(row):
            continue
        res = code_sandbox.run_program(_expected_program(row))
        if not res.passed:
            raise RuntimeError(f"{row['task_id']}: the canonical solution failed in the "
                               f"sandbox: {res.stderr_tail or 'timed out'}")
        cache[row["task_id"]] = {"key": _key(row), "results": res.stdout.strip()}
        fresh = True
    if fresh:
        write_json_atomic(cache_file, cache)
        log.info("HumanEval+ expected outputs -> %s", cache_file)
    return {r["task_id"]: cache[r["task_id"]]["results"] for r in rows}


def tests_for(row: dict, expected: str | None) -> str:
    """What follows prompt + completion: a row's tests, ending in a call
    that raises on the first wrong output."""
    mode, entry = mode_of(row), row["entry_point"]
    if mode is Mode.RELEASE:
        return (f"{HARNESS}\nimport copy\n_inputs = {_inputs(row)!r}\n_results = {expected}\n"
                f"for _inp, _exp in zip(_inputs, _results, strict=True):\n"
                f"    _assertion({entry}(*copy.deepcopy(_inp)), _exp, {row.get('atol') or 0}, "
                f"_inp, {entry!r})\n")
    return f"{row['test']}\n\ncheck({entry})\n"
