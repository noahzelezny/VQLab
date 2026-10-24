"""score/humaneval_plus.py: the Plus tests run, expected outputs cached,
EvalPlus's float comparison, and the metric named for what ran (tiny fake
datasets in each layout; programs run in the real sandbox, macOS only)."""
import json
import sys

import pytest

from vqlab.score import code_sandbox
from vqlab.score import gen_evals as G
from vqlab.score import humaneval_plus as H

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS")

RELEASE = [
    {"task_id": "T/0", "prompt": "def double(x):\n", "canonical_solution": "    return 2 * x\n",
     "entry_point": "double", "test": "def check(candidate):\n    assert candidate(1) == 2\n",
     "base_input": [[1]], "plus_input": [[0], [-3]], "atol": 0},
    {"task_id": "T/1", "prompt": "def third(x):\n", "canonical_solution": "    return x / 3\n",
     "entry_point": "third", "test": "def check(candidate):\n    assert candidate(3) == 1\n",
     "base_input": [[3.0]], "plus_input": [[1.0]], "atol": 0},
]
EMBEDDED = {"task_id": "E/0", "prompt": "def inc(x):\n", "entry_point": "inc", "test": (
    "def assertion(out, exp, atol):\n    assert out == exp\n\n"
    "def check(candidate):\n    inputs = [[1], [5]]\n    results = [2, 6]\n"
    "    for inp, exp in zip(inputs, results):\n        assertion(candidate(*inp), exp, 0)\n")}
BASE = {"task_id": "B/0", "prompt": "def inc(x):\n", "entry_point": "inc",
        "test": "def check(candidate):\n    assert candidate(1) == 2\n"}


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _passes(item, body):
    return G.grade_humaneval(item, f"```python\n{body}```")["pass"]


def test_plus_inputs_catch_what_the_base_test_misses(tmp_path):
    items = G.humaneval_items(_write(tmp_path / "he.jsonl", RELEASE))
    assert [i.gold["mode"] for i in items] == ["release", "release"]
    assert _passes(items[0], "    return x + x\n")
    assert not _passes(items[0], "    return x + 1\n")   # right on base_input [1] only


def test_float_outputs_compare_with_tolerance(tmp_path):
    item = G.humaneval_items(_write(tmp_path / "he.jsonl", RELEASE))[1]
    assert _passes(item, "    return x / 3 + 1e-9\n")     # not ==, within 1e-6
    assert not _passes(item, "    return round(x / 3, 2)\n")


def test_expected_outputs_are_cached_and_rekeyed(tmp_path, monkeypatch):
    path = _write(tmp_path / "he.jsonl", RELEASE)
    G.humaneval_items(path)
    cache = path.with_name(path.name + H.EXPECTED_SUFFIX)
    assert json.loads(cache.read_text())["T/0"]["results"] == "[2, 0, -6]"
    runs = []
    real = code_sandbox.run_program
    monkeypatch.setattr(code_sandbox, "run_program", lambda s, *a: runs.append(s) or real(s))
    G.humaneval_items(path)
    assert runs == []                                    # served from the cache
    _write(path, [{**RELEASE[0], "plus_input": [[4]]}, RELEASE[1]])
    G.humaneval_items(path)
    assert len(runs) == 1                                # the edited row only


def test_a_harness_change_rekeys_the_cache(monkeypatch):
    before = H._key(RELEASE[0])
    monkeypatch.setattr(H, "HARNESS", H.HARNESS + "\n# changed\n")
    assert H._key(RELEASE[0]) != before


def test_cache_falls_back_to_scratch_when_the_dataset_dir_is_read_only(tmp_path,
                                                                     monkeypatch):
    data = tmp_path / "ro"
    data.mkdir()
    path = data / "he.jsonl"
    assert H.cache_path(path) == data / ("he.jsonl" + H.EXPECTED_SUFFIX)
    monkeypatch.setattr(H.config, "scratch", lambda: tmp_path / "scratch")
    data.chmod(0o555)
    try:
        got = H.cache_path(path)
    finally:
        data.chmod(0o755)
    assert got.parent == tmp_path / "scratch" / "humaneval-plus"
    assert got.name.endswith("he.jsonl" + H.EXPECTED_SUFFIX)


def test_embedded_and_base_layouts_and_the_metric(tmp_path):
    emb, base = G.humaneval_items(_write(tmp_path / "e.jsonl", [EMBEDDED, BASE]))
    assert (emb.gold["mode"], base.gold["mode"]) == ("embedded", "base")
    assert _passes(emb, "    return x + 1\n") and not _passes(emb, "    return 2\n")
    assert _passes(base, "    return 2\n")             # the base test cannot tell
    assert H.metric_name({H.Mode.RELEASE, H.Mode.EMBEDDED}) == "humaneval_plus"
    assert H.metric_name({H.Mode.RELEASE, H.Mode.BASE}) == "humaneval_base"
