"""score/gen_evals.py: every family end to end over tiny local fixtures in
the real datasets' formats, answered by a fake generator (no model load);
--tuned's in-place snapshot generates, on tiny CPU models, what its export does."""
import gzip
import json
import shutil
import sys
from pathlib import Path

import pytest

from vqlab.score import gen_evals as G

FIX = Path(__file__).parent / "fixtures" / "gen_evals"

ANSWERS = {
    # gsm8k: right, no marked answer (strict: a fail), wrong, unterminated thinking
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
    return G.run(G.load_items(G.data_paths(a), None), [fake_generate], _count)


@pytest.mark.skipif(sys.platform != "darwin", reason="code evals need sandbox-exec")
def test_end_to_end(data_dir, monkeypatch):
    r = _results(data_dir, monkeypatch)
    assert list(r) == list(G.DEFAULT_FAMILIES)
    gsm = r["gsm8k"]["summary"]
    assert (gsm["n"], gsm["score"], gsm["truncated_thinking"]) == (4, 0.25, 1)
    assert gsm["think_tokens_mean"] == pytest.approx((3 + 3 + 0 + 3) / 4)
    he = r["humaneval"]
    assert [i["pass"] for i in he["items"]] == [True, False, False]
    assert he["items"][2]["timed_out"]
    assert he["summary"]["metric"] == "humaneval_plus"
    ife = r["ifeval"]["summary"]
    assert (ife["scored"], ife["score"]) == (3, 1.0)
    assert ife["unscored_ids"] == ["language:response_language"]
    assert ife["official_equivalent"] is False   # response_language is unscored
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
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda p: Tok())
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", lambda p: (None, None))
    monkeypatch.setattr(G, "local_generator", lambda *a: fake_generate)
    monkeypatch.setattr(G, "guard_memory", lambda a, items, tok: {"estimate_gib": 1.0})
    monkeypatch.setattr("vqlab.family.version_stamp.build", lambda **kw: {"mlx": "x"})
    out = data_dir / "gen.json"
    assert G.main(["--model", "m", "--out", str(out), "--data-dir", str(data_dir),
                   "--families", "gsm8k,tools", "--limit", "2"]) == 0
    doc = json.loads(out.read_text())
    assert set(doc["families"]) == {"gsm8k", "tools"}
    assert doc["families"]["tools"]["summary"]["n"] == 2
    assert doc["sampling"] == {"max_tokens": 4096, "temp": 0.0, "seed": 1234, "effort": "auto",
                               "top_p": 0.0, "top_k": 0, "min_p": 0.0, "preset": None}
    assert "sampling_temp_default" not in doc["args"]
    assert doc["args"]["model"] == "m" and doc["args"]["max_tokens"] == 4096
    assert doc["memory"] == {"estimate_gib": 1.0, "thermal_pauses": []}
    assert doc["numerics"] == {"mlx": "x"} and "commit" in doc["code"]
    assert doc["measured"]["path"] == "m" and "served" not in doc
    gsm = doc["datasets"]["gsm8k"]
    assert gsm["sha256"] == G.sha256_file(gsm["path"])


def test_a_served_run_records_what_the_server_serves(monkeypatch):
    import argparse
    monkeypatch.setattr("vqlab.family.version_stamp.build", lambda **kw: {})
    monkeypatch.setattr("vqlab.core.box.knurlogic_client.models",
                        lambda url: [{"id": "other"}, {"id": "m", "owned_by": "k"}])
    a = argparse.Namespace(model="m", endpoint="http://srv", served_name=None)
    got = G.reproduction(a, {}, None)["served"]
    assert got == {"endpoint": "http://srv", "name": "m", "entry": {"id": "m", "owned_by": "k"}}


def test_an_unreachable_server_is_recorded_not_raised(monkeypatch):
    def down(url):
        raise OSError("connection refused")
    monkeypatch.setattr("vqlab.core.box.knurlogic_client.models", down)
    got = G.served_identity("http://srv", "m")
    assert got == {"endpoint": "http://srv", "name": "m", "error": "OSError: connection refused"}


def test_main_refuses_before_loading_when_memory_does_not_fit(data_dir, monkeypatch):
    def too_large(a, items, tok):
        raise G.memory.TooLargeForMachine("gen-evals generation needs ~999 GiB")

    def never(p):
        raise AssertionError("the build loaded before the memory guard refused")
    monkeypatch.setattr(G, "guard_memory", too_large)
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda p: None)
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", never)
    with pytest.raises(SystemExit, match="REFUSED: gen-evals generation needs"):
        G.main(["--model", "m", "--out", str(data_dir / "o.json"), "--data-dir",
                str(data_dir), "--families", "gsm8k", "--limit", "1"])


def test_main_exits_paused_under_memory_pressure(data_dir, monkeypatch):
    def pressure(a, items, tok):
        raise G.memory.MemoryPressure("memory pressure is critical")
    monkeypatch.setattr(G, "guard_memory", pressure)
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda p: None)
    with pytest.raises(SystemExit) as e:
        G.main(["--model", "m", "--out", str(data_dir / "o.json"), "--data-dir",
                str(data_dir), "--families", "gsm8k", "--limit", "1"])
    assert e.value.code == G.memory.PAUSED_EXIT


def test_guard_memory_prices_the_longest_prompt_at_the_batch(monkeypatch):
    class Tok:
        def apply_chat_template(self, messages, **kw):
            return list(range(sum(len(m["content"]) for m in messages)))

    class Art:
        @property
        def config(self):
            return {"num_hidden_layers": 1}

        def size(self):
            return 100
    seen = {}

    def estimate(weights, cfg, batch, longest, max_tokens):
        seen.update(weights=weights, batch=batch, longest=longest, max_tokens=max_tokens)
        return 7
    monkeypatch.setattr("vqlab.core.artifacts.artifact.Artifact.open", lambda p: Art())
    monkeypatch.setattr(G.selfgen, "memory_estimate", estimate)
    monkeypatch.setattr(G.memory, "guard", lambda need, what, force, log: {"need": need,
                                                                          "force": force})
    items = {"gsm8k": [G.Item("gsm8k", "a", [{"role": "user", "content": "x" * 5}]),
                       G.Item("gsm8k", "b", [{"role": "user", "content": "x" * 9}])]}
    a = G.parser().parse_args(["--model", "m", "--out", "o", "--batch-size", "16",
                               "--max-tokens", "32", "--force-memory"])
    assert G.guard_memory(a, items, Tok()) == {"need": 7, "force": True}
    assert seen == {"weights": 100, "batch": 2, "longest": 9, "max_tokens": 32}


def test_missing_dataset_refused():
    a = G.parser().parse_args(["--model", "m", "--out", "o", "--families", "gsm8k"])
    with pytest.raises(SystemExit, match="no dataset for gsm8k"):
        G.data_paths(a)


@pytest.mark.parametrize("text,want", [
    ("<think>a</think> b", G.Split("a", "b")),
    ("a</think>b", G.Split("a", "b")),
    ("<think>never closed", G.Split("never closed", "", truncated=True)),
    ("plain", G.Split("", "plain")),
])
def test_split_thinking(text, want):
    assert G.split_thinking(text) == want


@pytest.mark.parametrize("text,want", [
    ("work\n#### 1,234", "1,234"), ("so \\boxed{42}", "42"),
    ("The answer is: 17 apples, not 3", "17"), ("x 1 then 2", None), ("none", None),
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


class _Tok:
    """Ids are characters: decode joins them back."""
    def decode(self, ids):
        return "".join(ids)


def test_answering_restores_the_think_opener_and_order():
    tok = _Tok()

    def answer(rows, out):   # a fake selfgen writer, answering in reverse order
        with out.open("w") as f:
            for r in reversed(rows):
                cut = r["id"].endswith("0")
                prompt = list("user: hi\n<think>\n") if cut else list("p")
                text = "cut off mid-thought" if cut else "plain"
                f.write(json.dumps({"id": r["id"], "tokens": prompt + list(text),
                                    "prompt_tokens": len(prompt), "answer": text}) + "\n")
    texts = G.answering(tok, answer)([[{"role": "user", "content": "a"}]] * 2)
    assert texts == ["<think>cut off mid-thought", "plain"]
    assert G.split_thinking(texts[0]).truncated
    assert not G.opens_thinking(tok, list("<think>x</think>\n"))


def test_humaneval_programs_stop_on_memory_pressure(monkeypatch):
    def critical(what):
        raise G.memory.MemoryPressure(f"memory pressure is critical during {what}")
    monkeypatch.setattr(G.memory, "watchdog", critical)
    monkeypatch.setattr(G.code_sandbox, "run_program", lambda src: pytest.fail("ran"))
    item = G.Item("humaneval", "h0", [], {"prompt": "", "entry_point": "f", "tests": "",
                                          "mode": "base"})
    with pytest.raises(G.memory.MemoryPressure):
        G.run_family("humaneval", [item], [lambda msgs: ["```python\npass\n```"]], len)


def test_humaneval_refused_without_a_sandbox(data_dir, monkeypatch):
    monkeypatch.setattr(G.code_sandbox.sys, "platform", "linux")
    with pytest.raises(SystemExit, match="humaneval: code evals need macOS"):
        G.main(["--model", "m", "--out", str(data_dir / "o.json"), "--data-dir",
                str(data_dir), "--families", "humaneval"])


def test_a_truncated_ifeval_reply_fails_every_instruction():
    """Thinking that never closed leaves no answer: the item and each of its
    instructions fail, and the summary still builds."""
    item = G.Item("ifeval", "ifeval/1", [], {
        "ids": ["punctuation:no_comma", "length_constraints:number_words"],
        "kwargs": [{}, {"relation": "at least", "num_words": 3}]})
    g = G.grade_split("ifeval", item, G.Split("never closed", "", truncated=True))
    assert g["pass"] is False
    assert g["instructions"] == {"punctuation:no_comma": False,
                                 "length_constraints:number_words": False}
    row = {"id": item.id, **g, "think_tokens": 2, "refusal": False, "truncated_thinking": True}
    summ = G.summarize("ifeval", [row], [item])
    assert (summ["score"], summ["instruction_score"], summ["truncated_thinking"]) == (0.0, 0.0, 1)
    assert g["unscored"] == [] and summ["unscored_ids"] == []


def test_a_truncated_ifeval_reply_leaves_uncovered_ids_unscored():
    """An id no checker covers stays unscored on a truncated reply too; the
    item still fails (the all-fail rule) and the summary names the id."""
    assert "made:up" not in G.ifeval_checks.CHECKERS
    item = G.Item("ifeval", "ifeval/2", [], {"ids": ["punctuation:no_comma", "made:up"],
                                             "kwargs": [{}, {}]})
    g = G.grade_split("ifeval", item, G.Split("never closed", "", truncated=True))
    assert g["pass"] is False and g["unscored"] == ["made:up"]
    assert g["instructions"] == {"punctuation:no_comma": False, "made:up": None}
    row = {"id": item.id, **g, "think_tokens": 2, "refusal": False, "truncated_thinking": True}
    summ = G.summarize("ifeval", [row], [item])
    assert (summ["score"], summ["instruction_score"]) == (0.0, 0.0)
    assert summ["unscored_ids"] == ["made:up"]


# ------------------------------------------------------------- --tuned
class _Ids:
    """A tokenizer for the tiny models: each message's content is one id, and
    six end tokens, so answers end at different lengths and the batch refills."""
    eos_token_ids = frozenset(range(6))

    @staticmethod
    def decode(_ids):
        return ""

    @staticmethod
    def apply_chat_template(messages, add_generation_prompt, tokenize):
        return [int(m["content"]) for m in messages]


def _quantize(model):
    """`model`'s decoder linears affine 4-bit, group 32."""
    from mlx import nn
    nn.quantize(model, group_size=32, bits=4,
                class_predicate=lambda p, m: ".layers." in p and isinstance(m, nn.Linear))
    return model


def _tuned_run(root, make, groups, quantize):
    """A finished 2-step `fit distill train` run of `groups` on a tiny base
    built by `make` (affine 4-bit when `quantize`) -> (base dir, run dir, a
    factory of fresh base models loaded from the base's bytes)."""
    import numpy as np

    from vqlab.fit import distill_train as T
    from vqlab.fit import vq_train
    from vqlab.fit.targets import Targets
    from vqlab.selftest import synthetic_model as sm
    from vqlab.util.fs import read_json, write_json

    def built():
        return _quantize(make()) if quantize else make()
    base = root / "base"
    save = sm.save_tiny_artifact if make is sm.tiny_lm else (
        lambda m, d: sm.save_tiny_moe_artifact(m, {}, d))
    save(built(), base)
    if quantize:
        cfg = read_json(base / "config.json")
        write_json(base / "config.json", {**cfg, "quantization": {"group_size": 32, "bits": 4}})

    def fresh():
        m = built()
        m.load_weights(str(base / "model.safetensors"))
        return m
    rows = np.random.default_rng(7).integers(0, sm.DISTILL_VOCAB, (4, 16)).astype(np.int32)
    tg = Targets.load(sm.tiny_targets(make(seed=1), rows, root / "targets"))
    lora = bool(groups & vq_train.LORA_GROUPS)
    cfg = T.TrainConfig(groups=groups, steps=2, lr=3e-2, grad_checkpoint=False,
                        **({"lora_rank": 4, "lora_alpha": 8.0, "lora_lr": 5e-2} if lora else {}))
    model = fresh()
    if lora:
        vq_train.add_lora(model, groups, 4, 8.0, seed=0)
    vq_train.unfreeze(model, groups)
    run = root / "run"
    run.mkdir()
    T.train(model, tg, run, cfg, [], lambda *_: None)
    write_json(run / T.RUN_JSON, T.run_record(base, root / "targets", [], cfg,
                                              T.masters(model)[1]))
    return base, run, fresh


def _greedy(model, out):
    """Greedy answers of `model` to nine prompts through selfgen's
    generation path (continuous batching at 3; the caller sets recycling)."""
    from vqlab.fit import selfgen
    prompts = [[7 + i, 9, 11 + 2 * i][: 1 + i % 3] for i in range(9)]
    todo = [{"id": f"p{i}", "messages": [{"content": str(t)} for t in p]}
            for i, p in enumerate(prompts)]
    selfgen.generate_local(model, _Ids, selfgen.fresh_jobs(_Ids, todo), out,
                           selfgen.Sampling(10, 0.0, 1234), 3, lambda *_: None)
    return {r["id"]: r["tokens"] for r in map(json.loads, out.read_text().splitlines())}


def _tiny(arch):
    from vqlab.selftest import synthetic_model as sm
    return {"llama": sm.tiny_lm, "qwen3_5_moe": sm.tiny_hybrid_moe_lm}[arch]


@pytest.mark.usefixtures("cpu")
@pytest.mark.parametrize(("arch", "groups", "quantize"), [
    ("llama", ("lora-attn", "lora-mlp"), False),
    ("llama", ("affine",), True),
    ("qwen3_5_moe", ("lora-attn", "lora-experts"), False),
])
def test_tuned_generation_equals_the_merged_export(tmp_path, monkeypatch, arch, groups,
                                                   quantize):
    """--tuned's in-place snapshot (adapters unmerged, or re-valued affine
    scales) answers greedily what `fit distill export`'s artifact does,
    through the generation path's KV caches, continuous batching and
    recycling (the qwen3_5_moe's linear-attention caches and expert adapters
    included), and not what the untuned base answers."""
    import mlx.core as mx

    from vqlab.fit import distill, selfgen
    from vqlab.fit import vq_train as V
    monkeypatch.setenv("VQLAB_SCRATCH", str(tmp_path))
    monkeypatch.setattr(selfgen, "RECYCLE_AFTER_STEPS", 4)
    base, run, fresh = _tuned_run(tmp_path, _tiny(arch), frozenset(map(V.Group, groups)),
                                  quantize)
    out = tmp_path / "export"
    assert distill.main(["export", "--run", str(run), "--out", str(out)]) == 0
    # an affine export keeps its format; a LoRA one is merged into plain weights
    merged = _quantize(_tiny(arch)()) if quantize else _tiny(arch)()
    merged.load_weights([(k, v) for f in sorted(out.glob("model*.safetensors"))
                         for k, v in mx.load(str(f)).items()])
    tuned = fresh()
    a = G.parser().parse_args(["--model", str(base), "--out", "o", "--tuned", str(run)])
    got = G.apply_tuned(tuned, a)
    assert got["spec"] == str(run) and got["step"] == 0 and got["groups"] == sorted(groups)
    assert got["path"] == "in-place" and got.get("lora") == ("unmerged" if not quantize else None)
    want = _greedy(merged, tmp_path / "merged.jsonl")
    assert _greedy(tuned, tmp_path / "tuned.jsonl") == want
    assert _greedy(fresh(), tmp_path / "base.jsonl") != want


def test_tuned_is_refused_before_loading(data_dir, tmp_path, monkeypatch):
    """A run applies only to the bytes it trained on, needs its run record,
    and never goes to a served model; each refuses before anything loads."""
    from vqlab.fit import distill_train as T
    from vqlab.records import provenance
    from vqlab.selftest import synthetic_model as sm
    from vqlab.util.fs import write_json
    base = sm.save_tiny_artifact(sm.tiny_lm(), tmp_path / "base")
    other = sm.save_tiny_artifact(sm.tiny_lm(seed=3), tmp_path / "other")
    run = tmp_path / "run"
    run.mkdir()
    write_json(run / T.RUN_JSON, {"artifact": str(base), "config": {"groups": ["scales"]},
                                  "artifact_fingerprint": provenance.shard_fingerprint(base)})

    def never(p):
        raise AssertionError("loaded before the --tuned refusal")
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", never)
    rest = ["--out", str(tmp_path / "o.json"), "--data-dir", str(data_dir),
            "--families", "gsm8k", "--limit", "1", "--tuned"]
    with pytest.raises(SystemExit, match="does not hold the bytes"):
        G.main(["--model", str(other), *rest, f"{run}:2"])
    with pytest.raises(SystemExit, match="holds no run record"):
        G.main(["--model", str(base), *rest, str(tmp_path)])
    with pytest.raises(SystemExit, match="cannot take them"):
        G.main(["--model", str(base), "--endpoint", "http://srv", *rest, str(run)])


def test_main_records_the_tuned_run_and_prices_it(data_dir, monkeypatch):
    """The results carry --tuned's spec and the run's identity, and the
    memory guard adds the snapshot's tensors (distill_export.tuned_bytes)."""
    from vqlab.fit import distill_export

    class Tok:
        def encode(self, s, add_special_tokens=False):
            return s.split()

    class Art:
        @property
        def config(self):
            return {}

        def size(self):
            return 10
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda p: Tok())
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", lambda p: ("model", None))
    monkeypatch.setattr("vqlab.family.version_stamp.build", lambda **kw: {})
    monkeypatch.setattr("vqlab.core.artifacts.artifact.Artifact.open", lambda p: Art())
    monkeypatch.setattr(distill_export, "check_tuned_spec", lambda d, spec, e: {})
    monkeypatch.setattr(distill_export, "apply_tuned",
                        lambda m, d, r, s: {"run": str(r), "step": s, "groups": ["scales"]})
    monkeypatch.setattr(distill_export, "tuned_bytes", lambda d, spec: 23 if spec else 0)
    monkeypatch.setattr(G, "local_generator", lambda *a: fake_generate)
    monkeypatch.setattr(G.selfgen, "chat_prompt", lambda tok, m: [1])
    monkeypatch.setattr(G.selfgen, "memory_estimate", lambda *a: 100)
    seen = []
    monkeypatch.setattr(G.memory, "guard", lambda need, *a: seen.append(need) or {})
    out = data_dir / "gen.json"
    assert G.main(["--model", "m", "--out", str(out), "--data-dir", str(data_dir),
                   "--families", "tools", "--limit", "1", "--tuned", "/runs/a:4"]) == 0
    doc = json.loads(out.read_text())
    assert doc["tuned"] == {"spec": "/runs/a:4", "run": "/runs/a", "step": 4,
                            "groups": ["scales"], "path": "in-place"}
    assert seen == [123]


# ---------------------------------------------------------- livecodebench
def _lcb_file(tmp_path):
    from test_livecodebench import functional_row, stdin_row
    rows = [stdin_row(), functional_row(),
            stdin_row(question_id="old_hard", difficulty="hard",
                      contest_date="2023-01-01T00:00:00")]
    path = tmp_path / "test6.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


LCB_ANSWERS = {   # by sample: the stdin problem solved once in two, the functional cut off
    "Print a+b.": ["<think>add</think>```python\na, b = map(int, input().split())\n"
                   "print(a + b)\n```", "</think>```python\nprint(3)\n```"],
    "Return 2*x.": ["<think>never closes", "<think>still thinking"],
}


def _lcb_generator(k):
    def gen(convs):
        return [next(v[k] for q, v in LCB_ANSWERS.items() if q in c[-1]["content"])
                for c in convs]
    return gen


def test_lcb_selection_by_difficulty_and_date(tmp_path):
    a = G.parser().parse_args(["--model", "m", "--out", "o",
                               "--livecodebench", str(_lcb_file(tmp_path))])
    assert G.families_of(a) == [*G.DEFAULT_FAMILIES, "livecodebench"]
    paths = {"livecodebench": Path(a.livecodebench)}

    def ids(diff, after):
        got = G.load_items(paths, None, lambda it: G.lcb_selected(it, diff, after))
        return [it.id for it in got["livecodebench"]]
    assert ids(None, None) == ["livecodebench/abc000_a", "livecodebench/9001",
                               "livecodebench/old_hard"]
    assert ids("hard", None) == ["livecodebench/9001", "livecodebench/old_hard"]
    assert ids("hard", "2024-01-01") == ["livecodebench/9001"]
    assert ids(None, "2024-09-01") == ["livecodebench/abc000_a", "livecodebench/9001"]


def test_sample_seeds_are_distinct_and_sample_zero_is_the_run():
    how = G.selfgen.Sampling(64, 0.6, 1234)
    assert [h.seed for h in G.sample_samplings(how, 3)] == [1234, 1235, 1236]
    assert [h.seed for h in G.sample_samplings(G.selfgen.Sampling(64, 0.6, -1), 2)] == [-1, -1]


def test_samples_at_temperature_zero_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="temperature 0"):
        G.evaluate(["--model", "m", "--out", "o", "--families", "livecodebench",
                    "--livecodebench", str(_lcb_file(tmp_path)), "--samples", "2"])


@pytest.mark.skipif(sys.platform != "darwin", reason="code evals need sandbox-exec")
def test_lcb_end_to_end_with_samples(tmp_path, monkeypatch):
    class Tok:
        def encode(self, s, add_special_tokens=False):
            return s.split()
    seeds = []

    def local(model, tok, how, batch, check):
        seeds.append(how.seed)
        return _lcb_generator(len(seeds) - 1)
    monkeypatch.setattr("mlx_lm.utils.load_tokenizer", lambda p: Tok())
    monkeypatch.setattr("vqlab.family.model_loader.load_artifact", lambda p: (None, None))
    monkeypatch.setattr(G, "local_generator", local)
    monkeypatch.setattr(G, "guard_memory", lambda a, items, tok: {"estimate_gib": 1.0})
    monkeypatch.setattr("vqlab.family.version_stamp.build", lambda **kw: {"mlx": "x"})
    out = tmp_path / "gen.json"
    assert G.main(["--model", "m", "--out", str(out), "--families", "livecodebench",
                   "--livecodebench", str(_lcb_file(tmp_path)), "--lcb-after", "2024-01-01",
                   "--samples", "2", "--seed", "7", "--temp", "0.6"]) == 0
    doc = json.loads(out.read_text())
    assert seeds == [7, 8] and doc["sample_seeds"] == [7, 8] and doc["samples"] == 2
    s = doc["families"]["livecodebench"]["summary"]
    assert s["solve_fraction"] == {"livecodebench/abc000_a": 0.5, "livecodebench/9001": 0.0}
    assert s["pass_at_1"] == 0.25 and s["truncated_thinking"] == 2 and s["n"] == 4
    rows = doc["families"]["livecodebench"]["items"]
    assert [(r["id"], r["sample"]) for r in rows][:2] == [("livecodebench/abc000_a", 0),
                                                          ("livecodebench/9001", 0)]
    assert doc["datasets"]["livecodebench"]["sha256"]
