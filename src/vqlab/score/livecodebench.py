"""LiveCodeBench code generation: rows, prompts and grading for gen-evals.

Reads LiveCodeBench's `code_generation_lite` JSONL (test.jsonl ... test6.jsonl
of the release): question_title, question_content, platform (atcoder |
leetcode), question_id, contest_date, starter_code, difficulty,
public_test_cases (a JSON list of {input, output, testtype}),
private_test_cases and metadata (JSON; a leetcode row names its func_name).

Private tests ship upstream as base64 of zlib of a pickle of a JSON string.
They are decoded with an Unpickler whose find_class refuses EVERY global, so
nothing but primitive str / list / dict can come out of dataset bytes
(`pickle.loads` would run whatever callable a crafted row names); plain JSON
is tried first, as some rows store it directly.

Prompts are LiveCodeBench's own generic-model format (lcb_runner/prompts/
code_generation.py): a stdin problem asks for a whole program reading stdin
and writing stdout; a functional (leetcode) problem gives its starter code
and the answer is the `Solution` class. Grading follows lcb_runner/
evaluation/testing_util.py: every public then private test in turn, stopping
at the first failure, each a separate run in code_sandbox under
TEST_TIMEOUT_S and the sandbox's memory ceiling. stdin output is compared
line by line after stripping, a line that differs as text compared token by
token as decimals; a functional test calls Solution().<func_name>(*args)
on the JSON-parsed input lines and compares the result, as JSON, to the
parsed expected output.
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import pickle
import zlib
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from vqlab.score import code_sandbox

# lcb_runner/evaluation/compute_code_generation_metrics.py: codegen_metrics(timeout=6).
# Wall time of the whole sandbox run: the interpreter's start and PREAMBLE
# (~0.07 s measured) count against it, where upstream times the call alone.
TEST_TIMEOUT_S = 6.0

SYSTEM_MESSAGE = ("You are an expert Python programmer. You will be given a question "
                  "(problem specification) and will generate a correct Python program that "
                  "matches the specification and passes all tests.")
FORMAT_STARTER = ("You will use the following starter code to write the solution to the "
                  "problem and enclose your code within delimiters.")
FORMAT_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout "
                "(do not directly test on the sample inputs). Enclose your code within "
                "delimiters as follows. Ensure that when the python program runs, it reads "
                "the inputs, runs the algorithm and writes output to STDOUT.")

# testing_util.py's import_string, verbatim (the names a solution may use
# unimported: `stdin.readline()` bare passes upstream, so it passes here)
PREAMBLE = ("from string import *\nfrom re import *\nfrom datetime import *\n"
            "from collections import *\nfrom heapq import *\nfrom bisect import *\n"
            "from copy import *\nfrom math import *\nfrom random import *\n"
            "from statistics import *\nfrom itertools import *\nfrom functools import *\n"
            "from operator import *\nfrom io import *\nfrom sys import *\n"
            "from json import *\nfrom builtins import *\nfrom typing import *\n"
            "import string, re, datetime, collections, heapq, bisect, copy, math, random, "
            "statistics, itertools, functools, operator, io, sys, json\n"
            "sys.setrecursionlimit(50000)\n")
RESULT_MARK = "\x00lcb-result\x00"   # the functional harness's output line prefix


class TestType(StrEnum):
    """How a test feeds its problem."""
    STDIN = "stdin"
    FUNCTIONAL = "functional"


class RefusedPickle(pickle.UnpicklingError):
    """A private-test pickle that named a global: refused, never loaded."""


class _PrimitivesOnly(pickle.Unpickler):
    """Unpickles str / list / dict / numbers only: every global is refused,
    so no callable can be reached (REDUCE, BUILD and the copyreg extension
    codes all go through find_class)."""

    def find_class(self, module: str, name: str):
        raise RefusedPickle(f"private tests name a global {module}.{name}; refused")


def _checked_tests(obj: object) -> list[dict]:
    if not isinstance(obj, list) or not all(
            isinstance(t, dict) and isinstance(t.get("input"), str)
            and isinstance(t.get("output"), str) and t.get("testtype") in set(TestType)
            for t in obj):
        raise ValueError("test cases are not a list of {input, output, testtype}")
    return obj


def decode_tests(field: str) -> list[dict]:
    """A test-case field: JSON directly, else base64(zlib(pickle(JSON str)))
    unpickled with every global refused."""
    if not field:
        return []
    try:
        return _checked_tests(json.loads(field))
    except json.JSONDecodeError:
        pass
    try:
        raw = zlib.decompress(base64.b64decode(field, validate=True))
    except (binascii.Error, zlib.error) as e:
        raise ValueError(f"test cases are neither JSON nor base64/zlib: {e}") from e
    obj = _PrimitivesOnly(io.BytesIO(raw)).load()
    return _checked_tests(json.loads(obj) if isinstance(obj, str) else obj)


@dataclass(frozen=True)
class Problem:
    """One row, as grading needs it (private tests still encoded: they are
    decoded when graded, so a filtered-out row never costs the decode)."""
    id: str
    content: str
    platform: str
    difficulty: str
    contest_date: str
    starter_code: str
    func_name: str | None
    public: str
    private: str


def problem_of(row: dict) -> Problem:
    meta = json.loads(row.get("metadata") or "{}")
    return Problem(str(row["question_id"]), row["question_content"], row["platform"],
                   row["difficulty"], row["contest_date"], row.get("starter_code") or "",
                   meta.get("func_name"), row["public_test_cases"],
                   row.get("private_test_cases") or "")


def messages(p: Problem) -> list[dict]:
    """LiveCodeBench's generic prompt: system message, question, format."""
    if p.starter_code:
        fmt = f"### Format: {FORMAT_STARTER}\n```python\n{p.starter_code}\n```\n\n"
    else:
        fmt = f"### Format: {FORMAT_STDIN}\n```python\n# YOUR CODE HERE\n```\n\n"
    return [{"role": "system", "content": SYSTEM_MESSAGE},
            {"role": "user", "content": f"### Question:\n{p.content}\n\n{fmt}"
                                        "### Answer: (use the provided format with backticks)\n\n"}]


def tests_of(p: Problem) -> list[dict]:
    """Every public then private test."""
    return [*decode_tests(p.public), *decode_tests(p.private)]


def _decimals(line: str) -> list[Decimal] | None:
    try:
        return [Decimal(t) for t in line.split()]
    except InvalidOperation:
        return None


def stdout_matches(got: str, want: str) -> bool:
    """testing_util.grade_stdio: equal line counts, each line equal once
    stripped or, failing that, equal token by token as decimals."""
    g = [x.strip() for x in got.strip().split("\n")]
    w = [x.strip() for x in want.strip().split("\n")]
    if len(g) != len(w):
        return False
    for a, b in zip(g, w, strict=True):
        if a == b:
            continue
        da, db = _decimals(a), _decimals(b)
        if da is None or db is None or da != db:
            return False
    return True


def functional_program(code: str, func_name: str, test_input: str) -> str:
    """The solution, then a call of func_name on the test's input lines (one
    JSON value each): a method of Solution() when the code defines that
    class, else a module-level function (testing_util.compile_code); the
    result printed as JSON after RESULT_MARK."""
    args = [json.loads(line) for line in test_input.split("\n")]
    return (f"{PREAMBLE}\n{code}\n\n"
            f"_fn = (getattr(Solution(), {func_name!r}) if 'Solution' in globals()\n"
            f"       else {func_name})\n"
            f"print({RESULT_MARK!r} + json.dumps(_fn(*{args!r})))\n")


def functional_result(stdout: str) -> object:
    """The harness's last result line, parsed (ValueError when there is none)."""
    lines = [ln for ln in stdout.split("\n") if ln.startswith(RESULT_MARK)]
    if not lines:
        raise ValueError("no result line")
    return json.loads(lines[-1][len(RESULT_MARK):])


def run_test(code: str, test: dict, func_name: str | None) -> tuple[bool, code_sandbox.RunResult]:
    """One test in the sandbox -> (passed, how the run ended)."""
    if test["testtype"] == TestType.FUNCTIONAL:
        if not func_name:
            raise ValueError("a functional test without metadata.func_name")
        res = code_sandbox.run_program(functional_program(code, func_name, test["input"]),
                                       timeout_s=TEST_TIMEOUT_S)
        try:
            ok = res.passed and functional_result(res.stdout) == json.loads(test["output"])
        except ValueError:
            ok = False
        return ok, res
    res = code_sandbox.run_program(f"{PREAMBLE}\n{code}\n", timeout_s=TEST_TIMEOUT_S,
                                   stdin=test["input"])
    return res.passed and stdout_matches(res.stdout, test["output"]), res


def grade(p: Problem, code: str) -> dict:
    """Pass only when every test passes; stops at the first failure."""
    tests = tests_of(p)
    for i, test in enumerate(tests):
        ok, res = run_test(code, test, p.func_name)
        if not ok:
            return {"pass": False, "tests": len(tests), "tests_passed": i,
                    "timed_out": res.timed_out, "memory_killed": res.memory_killed,
                    "stderr": res.stderr_tail}
    return {"pass": bool(tests), "tests": len(tests), "tests_passed": len(tests),
            "timed_out": False, "memory_killed": False, "stderr": ""}
