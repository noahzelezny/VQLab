"""score/livecodebench.py: private-test decoding (a pickle naming a global
is refused, never run), the prompts, stdout comparison, and a toy stdin and
functional problem graded in the sandbox: solved, failed and timed out."""
import base64
import json
import os
import pickle
import sys
import zlib

import pytest

from vqlab.score import livecodebench as L

needs_sandbox = pytest.mark.skipif(sys.platform != "darwin", reason="sandbox-exec is macOS")


def upstream(tests: list[dict]) -> str:
    """LiveCodeBench's private_test_cases encoding."""
    return base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests)))).decode()


def stdin_row(**over) -> dict:
    return {"question_title": "sum", "question_content": "Print a+b.", "platform": "atcoder",
            "question_id": "abc000_a", "contest_date": "2024-09-01T00:00:00",
            "starter_code": "", "difficulty": "easy", "metadata": "{}",
            "public_test_cases": json.dumps([{"input": "1 2\n", "output": "3\n",
                                              "testtype": "stdin"}]),
            "private_test_cases": upstream([{"input": "10 20\n", "output": "30",
                                             "testtype": "stdin"}]),
            **over}


def functional_row(**over) -> dict:
    return {"question_title": "twice", "question_content": "Return 2*x.",
            "platform": "leetcode", "question_id": "9001", "contest_date": "2025-01-05T00:00:00",
            "starter_code": "class Solution:\n    def twice(self, xs: List[int]) -> List[int]:\n",
            "difficulty": "hard", "metadata": json.dumps({"func_name": "twice"}),
            "public_test_cases": json.dumps([{"input": "[1, 2]", "output": "[2, 4]",
                                              "testtype": "functional"}]),
            "private_test_cases": upstream([{"input": "[]", "output": "[]",
                                             "testtype": "functional"}]),
            **over}


class Boom:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_private_tests_decode_in_both_layouts():
    tests = [{"input": "1\n", "output": "1\n", "testtype": "stdin"}]
    assert L.decode_tests(upstream(tests)) == tests
    assert L.decode_tests(json.dumps(tests)) == tests
    assert L.decode_tests("") == []


def test_a_pickle_naming_a_global_is_refused(monkeypatch):
    bad = base64.b64encode(zlib.compress(pickle.dumps(Boom()))).decode()
    monkeypatch.setattr(os, "system", lambda cmd: pytest.fail("ran the pickle's callable"))
    with pytest.raises(L.RefusedPickle, match=r"(posix|os)\.system"):
        L.decode_tests(bad)


def test_decoded_tests_must_be_test_cases():
    with pytest.raises(ValueError, match="not a list"):
        L.decode_tests(base64.b64encode(zlib.compress(pickle.dumps({"a": 1}))).decode())


def test_prompts_follow_the_problem_kind():
    stdin = L.messages(L.problem_of(stdin_row()))
    assert stdin[0]["role"] == "system"
    assert "Read the inputs from stdin" in stdin[1]["content"]
    assert "# YOUR CODE HERE" in stdin[1]["content"]
    fn = L.messages(L.problem_of(functional_row()))[1]["content"]
    assert "starter code" in fn and "def twice(self" in fn


@pytest.mark.parametrize(("got", "want", "ok"), [
    ("3\n", "3", True), ("  3  \n\n", "3\n", True), ("1.0 2\n", "1 2.00", True),
    ("3\n4", "3", False), ("x", "y", False), ("1 2", "1 3", False)])
def test_stdout_matches(got, want, ok):
    assert L.stdout_matches(got, want) is ok


@needs_sandbox
def test_a_stdin_problem_solved_and_failed():
    p = L.problem_of(stdin_row())
    good = L.grade(p, "a, b = map(int, input().split())\nprint(a + b)\n")
    assert good["pass"] and good["tests_passed"] == good["tests"] == 2, good
    # sys.stdin's buffer, the fd, and `stdin` bare (upstream's `from sys import *`)
    for read in ("sys.stdin.buffer.read()", "open(0).read()", "stdin.read()"):
        assert L.grade(p, f"a, b = map(int, {read}.split())\nprint(a + b)\n")["pass"], read
    bad = L.grade(p, "print(3)\n")   # passes the public test, fails the private one
    assert not bad["pass"] and bad["tests_passed"] == 1


@needs_sandbox
def test_a_functional_problem_solved_and_failed():
    p = L.problem_of(functional_row())
    good = ("class Solution:\n    def twice(self, xs: List[int]) -> List[int]:\n"
            "        print('noise')\n        return [2 * x for x in xs]\n")
    assert L.grade(p, good)["pass"]
    wrong = "class Solution:\n    def twice(self, xs):\n        return xs\n"
    assert not L.grade(p, wrong)["pass"]
    raises = "class Solution:\n    def twice(self, xs):\n        raise ValueError\n"
    assert not L.grade(p, raises)["pass"]
    bare = "def twice(xs):\n    return [2 * x for x in xs]\n"   # no Solution class
    assert L.grade(p, bare)["pass"]


@needs_sandbox
def test_a_hung_solution_times_out(monkeypatch):
    monkeypatch.setattr(L, "TEST_TIMEOUT_S", 0.5)
    r = L.grade(L.problem_of(stdin_row()), "while True:\n    pass\n")
    assert not r["pass"] and r["timed_out"] and r["tests_passed"] == 0
