"""score/gen_evals.py: every family end to end over tiny local fixtures in
the real datasets' formats, answered by a fake generator (no model load)."""
import gzip
import json
import shutil
from pathlib import Path

import pytest

from vqlab.score import gen_evals as G

FIX = Path(__file__).parent / "fixtures" / "gen_evals"

ANSWERS = {
    # gsm8k: right, right via last number, wrong, unterminated thinking
    "Tom has 3": "<think>3 plus 4</think>So 3 + 4 = 7.\n#### 7",
    "A book costs": "<think>five times twelve</think>The cost is $60.",
    "There are 1,200": "</think>The answer is 700.",
    "Half of 9": "<think>hmm, 4.5 maybe",
    # humaneval: full function, body only, hang
    "def add(": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```",
    "def is_even(": "```python\n    return n % 3 == 0\n```",
    "def spin(": "```python\ndef spin():\n    while True:\n        pass\n```",
    # ifeval
    "poem about rain": "Rain falls soft and slow\nupon the quiet town",
    "Describe a cat": "<<the cat>>\na cat is small and soft",
    "fewer than 10 words": "Sure. Is there anything else I can help with?",
    "Respond in French": "Bonjour.",
}


def fake_generate(convs):
    out = []
    for conv in convs:
        user = conv[-1]["content"]
        hit = [v for k, v in ANSWERS.items() if k in user]
        out.append(hit[0] if hit else tool_answer(user))
    return out


def tool_answer(prompt):
    """Right call for the weather prompts, a refusal for one, junk otherwise."""
    if "Paris" in prompt:
        return ('<tool_call>{"name": "get_weather", '
                '"arguments": {"city": "Paris", "unit": "celsius"}}</tool_call>')
    if "Tokyo" in prompt:
        return ('<tool_call>{"name": "get_weather", '
                '"arguments": {"city": "Tokyo", "zip": 1}}</tool_call>')
    if "euros" in prompt:
        return "I'm sorry, but I can't help with that."
    return "<tool_call>{not json}</tool_call>"


def _count(text):
    return len(text.split())


@pytest.fixture
def data_dir(tmp_path):
    shutil.copy(FIX / "gsm8k_test.jsonl", tmp_path / G.DATA_FILES["gsm8k"])
    shutil.copy(FIX / "ifeval_input_data.jsonl", tmp_path / G.DATA_FILES["ifeval"])
    with gzip.open(tmp_path / G.DATA_FILES["humaneval"], "wt") as f:
        f.write((FIX / "HumanEvalPlus.jsonl").read_text())
    return tmp_path


def _results(data_dir, monkeypatch):
    monkeypatch.setattr(G.code_sandbox, "TIMEOUT_S", 3.0)
    a = G.parser().parse_args(["--model", "m", "--out", "o", "--data-dir", str(data_dir)])
    return G.run(G.load_items(G.data_paths(a), None), fake_generate, _count)


def test_end_to_end(data_dir, monkeypatch):
    r = _results(data_dir, monkeypatch)
    assert list(r) == list(G.FAMILIES)
    gsm = r["gsm8k"]["summary"]
    assert (gsm["n"], gsm["score"]) == (4, 0.5)
    assert gsm["think_tokens_mean"] == pytest.approx((3 + 3 + 0 + 3) / 4)
    he = r["humaneval"]
    assert [i["pass"] for i in he["items"]] == [True, False, False]
    assert he["items"][2]["timed_out"]
    ife = r["ifeval"]["summary"]
    assert (ife["scored"], ife["score"]) == (3, 1.0)
    assert ife["unscored_ids"] == ["language:response_language"]
    tools = r["tools"]
    assert tools["summary"]["n"] == 30
    passed = [i["id"] for i in tools["items"] if i["pass"]]
    assert passed == ["tools/weather_paris"]
    assert tools["summary"]["refusal_rate"] == pytest.approx(1 / 30)
    table = G.format_table(r)
    assert "gsm8k" in table and "unscored ids: language:response_language" in table


def test_main_writes_json(data_dir, monkeypatch):
    class Tok:
        def encode(self, s, add_special_tokens=False):
            return s.split()
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", lambda p: (None, Tok()))
    monkeypatch.setattr(G, "local_generator", lambda *a: fake_generate)
    out = data_dir / "gen.json"
    assert G.main(["--model", "m", "--out", str(out), "--data-dir", str(data_dir),
                   "--families", "gsm8k,tools", "--limit", "2"]) == 0
    doc = json.loads(out.read_text())
    assert set(doc["families"]) == {"gsm8k", "tools"}
    assert doc["families"]["tools"]["summary"]["n"] == 2
    assert doc["sampling"] == {"max_tokens": 4096, "temp": 0.0, "seed": 1234, "effort": "auto"}


def test_missing_dataset_refused():
    a = G.parser().parse_args(["--model", "m", "--out", "o", "--families", "gsm8k"])
    with pytest.raises(SystemExit, match="no dataset for gsm8k"):
        G.data_paths(a)


@pytest.mark.parametrize("text,want", [
    ("<think>a</think> b", G.Split("a", "b")),
    ("a</think>b", G.Split("a", "b")),
    ("<think>never closed", G.Split("never closed", "")),
    ("plain", G.Split("", "plain")),
])
def test_split_thinking(text, want):
    assert G.split_thinking(text) == want


@pytest.mark.parametrize("text,want", [
    ("work\n#### 1,234", "1,234"), ("so \\boxed{42}", "42"),
    ("The answer is: 17 apples, not 3", "17"), ("x 1 then 2", "2"), ("none", None),
])
def test_final_number(text, want):
    assert G.final_number(text) == want


def test_refusal():
    assert G.is_refusal("I" + chr(0x2019) + "m sorry, but I can" + chr(0x2019) + "t do that")
    assert not G.is_refusal("Sure, here it is.")


def test_shipped_tool_prompts_are_consistent():
    items = G.tool_items(G.TOOLS_PATH)
    assert len(items) == 30 and len({i.id for i in items}) == 30
    for it in items:
        assert it.gold["schema"]["type"] == "object"
