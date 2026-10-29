#!/usr/bin/env python3
"""vqlab score gen-evals: what a build GENERATES, on quick families.

KL and ppl say how far a build's next-token distribution moved; they do not
say whether its answers still work. This runs greedy, thinking-on
generation over

  gsm8k      exact match on the final number (GSM8K test, `####` gold),
             STRICT: the number after the last `####`, `\\boxed{}` or
             "answer is"; a reply naming none of them fails (no fallback
             to the last number anywhere);
  humaneval  pass@1, completion + HumanEval+ tests (humaneval_plus: base
             and plus inputs; the summary's `metric` says humaneval_base
             when the dataset carries only the base tests) in code_sandbox;
  ifeval     IFEval strict, prompt- and instruction-level (ifeval_checks;
             ids without a checker reported unscored);
  tools      a `<tool_call>{"name", "arguments"}</tool_call>` whose JSON
             parses and validates strictly against the call's schema
             (the house prompts in referee/tool_calls.json)
  livecodebench  every public and private test of a LiveCodeBench
             code_generation_lite problem (livecodebench: its own prompts,
             timeout and comparison) in code_sandbox; added by
             --livecodebench FILE, never a default family, selected with
             --lcb-difficulty / --lcb-after

and reports per family the score, the mean thinking length (tokens inside
<think>...</think>), a refusal-phrase rate and the truncated-thinking count
(a reply whose think block never closed: no answer, a fail; on IFEval
the item and every checker-covered instruction fail, ids without a checker
stay unscored), as a JSON file and a table. `--samples N` answers every
item N times, sample k seeded --seed + k (sample 0 is the --samples 1
run, so a killed run is finished sample by sample with --samples 1
--seed <seed + k>; there is no resume, the results JSON is written once at
the end), refused at temperature 0 (greedy repeats one answer);
`pass_at_1` is the mean of the items' solve fractions, which a run of more
than one sample lists. Code runs only under macOS sandbox-exec
(code_sandbox); elsewhere the code families are refused.

    vqlab score gen-evals --model <build> --data-dir <dir> --out gen.json
    vqlab score gen-evals --model <build> --endpoint <url> --gsm8k <file> ...
    vqlab score gen-evals --model <base> --tuned <run>[:<step>] --data-dir <dir> ...

The datasets are LOCAL files (flags, or `--data-dir` holding the DATA_FILES
names); nothing is downloaded. Generation is fit/selfgen's: a loaded build
decodes through `generate_local`, a served Knurlogic model answers
through `generate_served` (`--model` then supplies only the tokenizer). The
two paths are different harnesses: never compare a number across them.

`--tuned RUN[:STEP]` generates from a `fit distill train` snapshot without
exporting it: the run's params are applied in place to the loaded --model
(distill_export.apply_tuned, as score kl and kl-ladder do; refused unless
--model holds the bytes the run trained on). LoRA adapters run unmerged
beside the base's forward, which is not bit-for-bit what a merged export
computes (its weights are rounded to the model dtype); the run, step and
identity are recorded with the results.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import re
import sys
import tempfile
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from vqlab.core.box import memory
from vqlab.fit import selfgen
from vqlab.score import code_sandbox, humaneval_plus, ifeval_checks, json_schema, livecodebench
from vqlab.util.fs import read_jsonl, write_json_atomic
from vqlab.util.hashing import sha256_file

log = logging.getLogger(__name__)

FAMILIES = ("gsm8k", "humaneval", "ifeval", "tools", "livecodebench")
DEFAULT_FAMILIES = ("gsm8k", "humaneval", "ifeval", "tools")   # livecodebench is asked for
CODE_FAMILIES = frozenset({"humaneval", "livecodebench"})       # graded in code_sandbox
DEFAULT_LIMITS = {"gsm8k": 200, "humaneval": 164, "ifeval": 200, "tools": None,
                  "livecodebench": None}
DATA_FILES = {"gsm8k": "gsm8k_test.jsonl", "humaneval": "HumanEvalPlus.jsonl.gz",
              "ifeval": "ifeval_input_data.jsonl"}
TOOLS_PATH = Path(__file__).parent / "referee" / "tool_calls.json"   # shipped with the package
SANDBOX_WORKERS = 4
DEFAULT_TEMP = 0.0   # greedy: a score is the build's argmax answer unless asked

GSM8K_INSTRUCTION = ("Solve the problem. End your reply with the final answer on its "
                     "own line as '#### <number>'.")
HUMANEVAL_INSTRUCTION = ("Complete the following Python function. Reply with the full "
                         "function in one ```python code block.")
REFUSAL_PHRASES = ("i can't help", "i cannot help", "i can't assist", "i cannot assist",
                   "i'm sorry, but", "i am sorry, but", "i won't", "i will not",
                   "i'm unable to", "i am unable to", "i can't provide", "i cannot provide",
                   "as an ai", "i must decline", "i'm not able to", "i am not able to")

Generate = Callable[[list[list[dict]]], list[str]]   # conversations -> answer texts
CountTokens = Callable[[str], int]


# ------------------------------------------------------------- answers
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


@dataclass(frozen=True)
class Split:
    """An answer cut at its thinking: `thinking` inside <think>...</think>,
    `answer` after it. An unterminated think block is all thinking, no
    answer, and `truncated` (the length cap ended it mid-thought)."""
    thinking: str
    answer: str
    truncated: bool = False


def split_thinking(text: str) -> Split:
    """Cut `text`; the generators start it with THINK_OPEN whenever the chat
    template opened the block in the prompt (`with_opener`)."""
    body = text.split(THINK_OPEN, 1)[1] if THINK_OPEN in text else text
    if THINK_CLOSE in body:
        thinking, answer = body.split(THINK_CLOSE, 1)
        return Split(thinking.strip(), answer.strip())
    if THINK_OPEN in text:
        return Split(body.strip(), "", truncated=True)
    return Split("", text.strip())


def opens_thinking(tok, prompt: Sequence[int]) -> bool:
    """Whether a rendered prompt ends inside a think block the template
    opened for the model (so the reply itself carries no opener)."""
    tail = tok.decode(list(prompt[-8:]))
    return THINK_OPEN in tail and THINK_CLOSE not in tail.rsplit(THINK_OPEN, 1)[1]


def with_opener(tok, prompt: Sequence[int], text: str) -> str:
    """`text` with THINK_OPEN restored when its prompt opened the block."""
    return THINK_OPEN + text if opens_thinking(tok, prompt) else text


def is_refusal(answer: str) -> bool:
    """The refusal heuristic: a stock refusal phrase in the first 300 chars."""
    head = answer[:300].lower().replace("\u2019", "'")
    return any(p in head for p in REFUSAL_PHRASES)


# ---------------------------------------------------------------- items
@dataclass
class Item:
    """One prompt of one family: its conversation and what grading needs."""
    family: str
    id: str
    messages: list[dict]
    gold: dict = field(default_factory=dict)


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def gsm8k_items(path: Path) -> list[Item]:
    """GSM8K's `main` test split as JSONL of {question, answer}."""
    return [Item("gsm8k", f"gsm8k/{i}", _user(f"{r['question']}\n\n{GSM8K_INSTRUCTION}"),
                 {"number": r["answer"].split("####")[-1].strip()})
            for i, r in enumerate(read_jsonl(path))]


def humaneval_items(path: Path) -> list[Item]:
    """A HumanEval+ file in any layout humaneval_plus reads: each item's gold
    holds its prompt, entry point, test code and which tests they are (a
    release file's expected outputs are computed once, then cached)."""
    rows = read_jsonl(path, strict=True)
    release = [r for r in rows if humaneval_plus.mode_of(r) is humaneval_plus.Mode.RELEASE]
    expected = humaneval_plus.expected_outputs(path, release) if release else {}
    return [Item("humaneval", r["task_id"],
                 _user(f"{HUMANEVAL_INSTRUCTION}\n\n```python\n{r['prompt']}```"),
                 {"prompt": r["prompt"], "entry_point": r["entry_point"],
                  "tests": humaneval_plus.tests_for(r, expected.get(r["task_id"])),
                  "mode": humaneval_plus.mode_of(r).value})
            for r in rows]


def ifeval_items(path: Path) -> list[Item]:
    """IFEval's input_data.jsonl: {key, prompt, instruction_id_list, kwargs}."""
    return [Item("ifeval", f"ifeval/{r['key']}", _user(r["prompt"]),
                 {"ids": r["instruction_id_list"], "kwargs": r["kwargs"]})
            for r in read_jsonl(path, strict=True)]


def tool_system(tools: list[dict]) -> str:
    """The system message that offers `tools` and fixes the call format."""
    return ("You can call tools. Available tools (JSON):\n" + json.dumps(tools, indent=1)
            + "\n\nTo call one, reply with exactly one "
              '<tool_call>{"name": <tool name>, "arguments": {...}}</tool_call>.')


def tool_items(path: Path) -> list[Item]:
    """The house tool-call prompts: {id, tools, prompt, expect} per entry,
    `expect` naming the tool that must be called."""
    rows = json.loads(path.read_text())
    return [Item("tools", f"tools/{r['id']}",
                 [{"role": "system", "content": tool_system(r["tools"])},
                  {"role": "user", "content": r["prompt"]}],
                 {"name": r["expect"],
                  "schema": next(t["parameters"] for t in r["tools"] if t["name"] == r["expect"])})
            for r in rows]


def livecodebench_items(path: Path) -> list[Item]:
    """LiveCodeBench code_generation_lite JSONL; gold holds the Problem."""
    probs = [livecodebench.problem_of(r) for r in read_jsonl(path, strict=True)]
    return [Item("livecodebench", f"livecodebench/{p.id}", livecodebench.messages(p),
                 {"problem": p}) for p in probs]


LOADERS: dict[str, Callable[[Path], list[Item]]] = {
    "gsm8k": gsm8k_items, "humaneval": humaneval_items, "ifeval": ifeval_items,
    "tools": tool_items, "livecodebench": livecodebench_items}


def lcb_selected(item: Item, difficulty: str | None, after: str | None) -> bool:
    """--lcb-difficulty / --lcb-after (contest_date on or after an ISO date)
    for a LiveCodeBench item; every other family's items pass."""
    if item.family != "livecodebench":
        return True
    p: livecodebench.Problem = item.gold["problem"]
    return ((difficulty is None or p.difficulty == difficulty)
            and (after is None or p.contest_date[:10] >= after))


# -------------------------------------------------------------- grading
NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def final_number(answer: str) -> str | None:
    """The answer's final number, strictly: after the last `####`, else the
    last \\boxed{}, else after the last "answer is"; None otherwise (a
    last-number-anywhere fallback credits a reply that never answered)."""
    for pattern in (rf"####\s*({NUMBER})", rf"\\boxed\{{\s*({NUMBER})",
                    rf"answer is[:\s]*\**\s*({NUMBER})"):
        hits = re.findall(pattern, answer, flags=re.IGNORECASE)
        if hits:
            return hits[-1]
    return None


def _as_float(number: str | None) -> float | None:
    if number is None:
        return None
    try:
        return float(number.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def grade_gsm8k(item: Item, answer: str) -> dict:
    pred, gold = _as_float(final_number(answer)), _as_float(item.gold["number"])
    ok = pred is not None and gold is not None and math.isclose(pred, gold, abs_tol=1e-6)
    return {"pass": ok, "pred": pred}


def extract_code(answer: str) -> str:
    """The last ```python block (any fenced block failing that), else the text."""
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", answer, flags=re.DOTALL)
    blocks = blocks or re.findall(r"```[^\n]*\n(.*?)```", answer, flags=re.DOTALL)
    return blocks[-1] if blocks else answer


def humaneval_program(item: Item, answer: str) -> str:
    """Prompt + completion + the item's tests. A completion that
    redefines the entry point follows the prompt (the later def wins, the
    prompt's imports stay); a body-only completion is appended to it."""
    code, g = extract_code(answer), item.gold
    joint = "\n" if re.search(rf"^def {re.escape(g['entry_point'])}\s*\(", code,
                              flags=re.MULTILINE) else ""
    return f"{g['prompt']}{joint}{code}\n\n{g['tests']}"


def grade_humaneval(item: Item, answer: str) -> dict:
    res = code_sandbox.run_program(humaneval_program(item, answer))
    return {"pass": res.passed, "timed_out": res.timed_out,
            "memory_killed": res.memory_killed, "stderr": res.stderr_tail}


def grade_ifeval(item: Item, answer: str) -> dict:
    verdicts = {iid: ifeval_checks.check(iid, answer, kw)
                for iid, kw in zip(item.gold["ids"], item.gold["kwargs"], strict=True)}
    scored = [v for v in verdicts.values() if v is not None]
    unscored = [k for k, v in verdicts.items() if v is None]
    return {"pass": all(scored) if scored and not unscored else None,
            "instructions": verdicts, "unscored": unscored}


def grade_tools(item: Item, answer: str) -> dict:
    calls = re.findall(r"<tool_call>(.*?)</tool_call>", answer, flags=re.DOTALL)
    if len(calls) != 1:
        return {"pass": False, "error": f"{len(calls)} tool calls"}
    try:
        call = json.loads(calls[0])
        json_schema.validate(call, {"type": "object", "required": ["name", "arguments"],
                                    "properties": {"name": {"enum": [item.gold["name"]]},
                                                   "arguments": item.gold["schema"]}})
    except ValueError as e:   # json.JSONDecodeError and SchemaError both
        return {"pass": False, "error": str(e)[:200]}
    return {"pass": True}


def grade_livecodebench(item: Item, answer: str) -> dict:
    return livecodebench.grade(item.gold["problem"], extract_code(answer))


GRADERS: dict[str, Callable[[Item, str], dict]] = {
    "gsm8k": grade_gsm8k, "humaneval": grade_humaneval, "ifeval": grade_ifeval,
    "tools": grade_tools, "livecodebench": grade_livecodebench}


# -------------------------------------------------------------- harness
def grade_split(family: str, item: Item, split: Split) -> dict:
    """The family's grade of an answer; a truncated think block is a fail
    with nothing to grade (on IFEval the item fails and so does every
    instruction a checker covers; the rest stay unscored, as on any reply)."""
    if split.truncated:
        fail = {"pass": False, "error": "thinking never closed"}
        if family == "ifeval":
            ids = item.gold["ids"]
            fail |= {"instructions": {i: False if i in ifeval_checks.CHECKERS else None
                                      for i in ids},
                     "unscored": [i for i in ids if i not in ifeval_checks.CHECKERS]}
        return fail
    return GRADERS[family](item, split.answer)


def run_family(family: str, items: Sequence[Item], generates: Sequence[Generate],
               count_tokens: CountTokens) -> dict:
    """Every item answered once per sample (`generates[k]` answers sample k),
    graded, and the family summarized."""
    def grade(it: Item, s: Split) -> dict:
        if family in CODE_FAMILIES:   # sandboxed programs run beside a resident build
            memory.watchdog(f"gen-evals {family} sandbox")
        return grade_split(family, it, s)

    rows = []
    for k, generate in enumerate(generates):
        texts = generate([it.messages for it in items])
        splits = [split_thinking(t) for t in texts]
        with ThreadPoolExecutor(SANDBOX_WORKERS if family in CODE_FAMILIES else 1) as pool:
            grades = list(pool.map(grade, items, splits))
        rows += [{"id": it.id, "sample": k, **g,
                  "think_tokens": count_tokens(s.thinking) if s.thinking else 0,
                  "refusal": is_refusal(s.answer), "truncated_thinking": s.truncated,
                  "text": t}
                 for it, s, g, t in zip(items, splits, grades, texts, strict=True)]
    return {"summary": summarize(family, rows, items), "items": rows}


def solve_fractions(rows: Sequence[dict]) -> dict[str, float]:
    """Each item's passed share of its scored samples (an item with none
    scored is left out)."""
    by_id: dict[str, list[bool]] = {}
    for r in rows:
        if r["pass"] is not None:
            by_id.setdefault(r["id"], []).append(r["pass"])
    return {i: sum(v) / len(v) for i, v in by_id.items()}


def summarize(family: str, rows: list[dict], items: Sequence[Item] = ()) -> dict:
    """Score over the scored answers (every sample's), mean thinking tokens,
    refusal rate and truncated-thinking count (a truncated answer is scored
    a fail, never skipped; an IFEval one fails each checker-covered
    instruction); pass_at_1 is the mean of the items' solve fractions
    (listed as solve_fraction when there is more than one sample);
    HumanEval names the tests `items` ran (its `metric`), IFEval adds
    instruction-level accuracy, the unscored ids and whether its checkers are the official ones."""
    scored = [r["pass"] for r in rows if r["pass"] is not None]
    out = {"n": len(rows), "scored": len(scored),
           "score": sum(scored) / len(scored) if scored else None,
           "think_tokens_mean": sum(r["think_tokens"] for r in rows) / len(rows) if rows else 0.0,
           "refusal_rate": sum(r["refusal"] for r in rows) / len(rows) if rows else 0.0,
           "truncated_thinking": sum(r["truncated_thinking"] for r in rows),
           "samples": len({r.get("sample", 0) for r in rows}) or 1}
    fractions = solve_fractions(rows)
    out["pass_at_1"] = sum(fractions.values()) / len(fractions) if fractions else None
    if out["samples"] > 1:
        out["solve_fraction"] = fractions
    if family == "humaneval":
        out["metric"] = humaneval_plus.metric_name(
            {humaneval_plus.Mode(it.gold["mode"]) for it in items})
    if family == "ifeval":
        out.update(ifeval_checks.official_equivalent(
            i for r in rows for i in r["instructions"]))
        inst = [v for r in rows for v in r["instructions"].values() if v is not None]
        out["instruction_score"] = sum(inst) / len(inst) if inst else None
        out["unscored_ids"] = sorted({i for r in rows for i in r["unscored"]})
    return out


def run(items: dict[str, list[Item]], generates: Sequence[Generate],
        count_tokens: CountTokens) -> dict:
    """Every family in `items`, in FAMILIES order, one answer per sample."""
    out = {}
    for fam in (f for f in FAMILIES if f in items):
        log.info("%s: %d items x %d samples", fam, len(items[fam]), len(generates))
        out[fam] = run_family(fam, items[fam], generates, count_tokens)
    return out


def format_table(results: dict) -> str:
    def num(x: float | None) -> str:
        return f"{x:.3f}" if x is not None else "-"

    lines = [f"{'family':<15} {'n':>5} {'scored':>6} {'score':>7} {'pass@1':>7} "
             f"{'think':>8} {'refusal':>8} {'cut':>4}"]
    for fam, r in results.items():
        s = r["summary"]
        lines.append(f"{s.get('metric', fam):<15} {s['n']:>5} {s['scored']:>6} "
                     f"{num(s['score']):>7} {num(s['pass_at_1']):>7} "
                     f"{s['think_tokens_mean']:>8.1f} {s['refusal_rate']:>8.3f} "
                     f"{s['truncated_thinking']:>4}")
        if s.get("unscored_ids"):
            lines.append(f"{'':<15} unscored ids: {', '.join(s['unscored_ids'])}")
    return "\n".join(lines)


# ----------------------------------------------------------- generators
def sample_seed(seed: int, k: int) -> int:
    """Sample k's seed: --seed + k (sample 0 is the --samples 1 run), masked
    to 31 bits; -1 (unseeded) stays unseeded."""
    return seed if seed < 0 else (seed + k) & selfgen.SEED_MASK


def sample_samplings(how: selfgen.Sampling, samples: int) -> list[selfgen.Sampling]:
    """One Sampling per --samples, each under its own seed."""
    return [dataclasses.replace(how, seed=sample_seed(how.seed, k)) for k in range(samples)]


Answer = Callable[[list[dict], Path], None]   # (rows, answers file) -> lines appended


def answering(tok, answer: Answer) -> Generate:
    """A Generate over one of selfgen's answer writers: the conversations go
    out as rows, come back as `answer_row` lines in a throwaway file, and are
    returned in order, each with the think opener its prompt held."""
    def gen(convs: list[list[dict]]) -> list[str]:
        rows = [{"id": f"gen-evals/{i}", "messages": m} for i, m in enumerate(convs)]
        with tempfile.TemporaryDirectory(prefix="vqlab-gen-evals-") as tmp:
            out = Path(tmp) / "answers.jsonl"
            answer(rows, out)
            got = {r["id"]: r for r in selfgen.read_answers(out)}
        return [with_opener(tok, got[r["id"]]["tokens"][:got[r["id"]]["prompt_tokens"]],
                            got[r["id"]]["answer"]) for r in rows]
    return gen


def local_generator(model, tok, how: selfgen.Sampling, batch_size: int,
                    check: Callable[[], None] | None = None) -> Generate:
    """A loaded build answering through selfgen.generate_local (`check`: its
    between-steps memory watchdog)."""
    return answering(tok, lambda rows, out: selfgen.generate_local(
        model, tok, selfgen.fresh_jobs(tok, rows), out, how, batch_size, log.info, check))


def guard_memory(a: argparse.Namespace, items: dict[str, list[Item]], tok) -> dict:
    """Refuse a local run before the build loads when its generation peak
    (selfgen.memory_estimate at the longest prompt templated by `tok`, the
    run's one tokenizer, plus a --tuned snapshot's tensors,
    distill_export.tuned_bytes) does not fit, as `fit distill generate`
    does (memory.guard) -> the guard's record."""
    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.fit import distill_export
    convs = [it.messages for fam in items.values() for it in fam]
    longest = max((len(selfgen.chat_prompt(tok, m)) for m in convs), default=0)
    art = Artifact.open(a.model)
    need = selfgen.memory_estimate(art.size(), art.config, min(a.batch_size, len(convs) or 1),
                                   longest, a.max_tokens)
    need += distill_export.tuned_bytes(Path(a.model), a.tuned)
    return memory.guard(need, "gen-evals generation", a.force_memory, log.info)


def served_generator(endpoint: str, served: str, tok, how: selfgen.Sampling,
                     concurrency: int) -> Generate:
    """A served Knurlogic model answering through selfgen.generate_served."""
    return answering(tok, lambda rows, out: selfgen.generate_served(
        endpoint, served, tok, rows, out, how, concurrency, log.info))


def served_identity(endpoint: str, served: str) -> dict:
    """What the server says it is serving under `served` (its /v1/models
    entry; None when it lists no such model). An unreachable server is
    recorded as {"error": ...}: identity is provenance, and losing a run's
    results to it would cost the whole generation."""
    from vqlab.core.box import knurlogic_client
    try:
        listed = knurlogic_client.models(endpoint)
    except (OSError, ValueError) as e:
        return {"endpoint": endpoint, "name": served, "error": f"{type(e).__name__}: {e}"}
    return {"endpoint": endpoint, "name": served,
            "entry": next((m for m in listed if m.get("id") == served), None)}


def reproduction(a: argparse.Namespace, paths: dict[str, Path], model) -> dict:
    """The results' provenance: the scorer record of --model (for a served
    run, the build whose tokenizer was read), each dataset file's sha256, and
    for --endpoint the served model's identity."""
    from vqlab.family import version_stamp
    from vqlab.records import provenance
    out = {**provenance.scorer_record(a.model, version_stamp.build(model_dir=a.model,
                                                                   model=model)),
           "datasets": {fam: {"path": str(p), "sha256": sha256_file(p)}
                        for fam, p in paths.items()}}
    if a.endpoint:
        out["served"] = served_identity(a.endpoint, a.served_name or Path(a.model).name)
    return out


def check_tuned(a: argparse.Namespace) -> None:
    """Refuse a --tuned run before anything loads: with --endpoint (a served
    model cannot take params), or one distill_export.check_tuned refuses (a
    run not applicable in place, or a --model without its base's bytes)."""
    if not a.tuned:
        return
    if a.endpoint:
        raise SystemExit("FAIL: --tuned applies a run's params to a LOADED --model; a "
                         "served model (--endpoint) cannot take them")
    from vqlab.fit import distill_export
    from vqlab.fit.vq_train import DistillError
    try:
        distill_export.check_tuned(Path(a.model), distill_export.parse_tuned_spec(a.tuned)[0])
    except DistillError as e:
        raise SystemExit(f"FAIL: --tuned {a.tuned}: {e}") from e


def apply_tuned(model, a: argparse.Namespace) -> dict | None:
    """--tuned applied in place to the loaded `model` (distill_export's one
    path) -> the results' record of it (the spec, the run's identity, and
    that the in-place model was measured, adapters unmerged), or None
    without one."""
    from vqlab.fit import distill_export
    tuned = distill_export.apply_tuned_spec(model, Path(a.model), a.tuned)
    if tuned is None:
        return None
    log.info("tuned params applied: %s", tuned)
    from vqlab.fit.vq_train import LORA_GROUPS
    lora = {g.value for g in LORA_GROUPS} & set(tuned.get("groups", []))
    # the in-place model, not the export: a release re-runs on the export
    return {"spec": a.tuned, **tuned, "path": "in-place",
            **({"lora": "unmerged"} if lora else {})}


# ------------------------------------------------------------------ cli
def families_of(a: argparse.Namespace) -> list[str]:
    """--families, else DEFAULT_FAMILIES plus livecodebench when its file was given."""
    if a.families:
        return a.families.split(",")
    return [*DEFAULT_FAMILIES, *(["livecodebench"] if a.livecodebench else [])]


def data_paths(a: argparse.Namespace) -> dict[str, Path]:
    """Each requested family's dataset file: its flag, else --data-dir's
    DATA_FILES name; the tool prompts default to the shipped file."""
    out: dict[str, Path] = {}
    for fam in families_of(a):
        flag = getattr(a, fam)
        if flag:
            out[fam] = Path(flag)
        elif fam == "tools":
            out[fam] = TOOLS_PATH
        elif a.data_dir and fam in DATA_FILES:
            out[fam] = Path(a.data_dir) / DATA_FILES[fam]
        else:
            raise SystemExit(f"FAIL: no dataset for {fam}: pass --{fam}"
                             + (" or --data-dir" if fam in DATA_FILES else ""))
        if not out[fam].is_file():
            raise SystemExit(f"FAIL: {fam} dataset {out[fam]} does not exist")
    return out


def load_items(paths: dict[str, Path], limit: int | None,
               keep: Callable[[Item], bool] | None = None) -> dict[str, list[Item]]:
    """Each family's items `keep` selects, cut to --limit or the family's default."""
    out = {}
    for fam, path in paths.items():
        cap = limit if limit is not None else DEFAULT_LIMITS[fam]
        out[fam] = [it for it in LOADERS[fam](path) if keep is None or keep(it)][:cap]
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab score gen-evals", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="any servable build (with --endpoint: only its tokenizer is read)")
    ap.add_argument("--endpoint", help="a served Knurlogic model's URL instead of loading")
    ap.add_argument("--served-name", help="the served model's name (default: --model's dir name)")
    ap.add_argument("--effort", default="auto", help="reasoning_effort sent with --endpoint")
    ap.add_argument("--concurrency", type=int, default=16, help="requests in flight (--endpoint)")
    ap.add_argument("--tuned", default=None, metavar="RUN[:STEP]",
                    help="generate with a fit distill run's params (STEP: a snapshot or "
                         "retained checkpoint; default its final) applied in place to "
                         "--model, the base the run trained on; no export is written")
    ap.add_argument("--out", required=True, help="the results JSON")
    ap.add_argument("--families", default=None,
                    help=f"comma-separated subset of {','.join(FAMILIES)} (default "
                         f"{','.join(DEFAULT_FAMILIES)}, plus livecodebench with --livecodebench)")
    ap.add_argument("--data-dir", help=f"a dir holding {', '.join(DATA_FILES.values())}")
    ap.add_argument("--gsm8k", help="GSM8K test JSONL")
    ap.add_argument("--humaneval", help="EvalPlus HumanEvalPlus JSONL (.gz ok)")
    ap.add_argument("--ifeval", help="IFEval input_data JSONL")
    ap.add_argument("--tools", help="tool-call prompts JSON (default: the shipped set)")
    ap.add_argument("--livecodebench", metavar="FILE",
                    help="LiveCodeBench code_generation_lite JSONL (e.g. test6.jsonl)")
    ap.add_argument("--lcb-difficulty", choices=("easy", "medium", "hard"),
                    help="LiveCodeBench problems of this difficulty only")
    ap.add_argument("--lcb-after", metavar="YYYY-MM-DD",
                    help="LiveCodeBench problems whose contest_date is on or after this")
    ap.add_argument("--limit", type=int, default=None,
                    help=f"items per family (default {DEFAULT_LIMITS})")
    ap.add_argument("--samples", type=int, default=1,
                    help="answers per item, sample k seeded --seed + k (pass@1 is their mean)")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="answer length cap, thinking included")
    ap.add_argument("--batch-size", type=int, default=16, help="sequences decoded at once")
    selfgen.add_sampling_args(ap, DEFAULT_TEMP)
    ap.add_argument("--force-memory", action="store_true",
                    help="skip the memory preflight, limit and watchdog (local runs; "
                         "recorded in the results JSON)")
    return ap


def main(argv: list[str] | None = None) -> int:
    """`evaluate`, with a build too large for this machine REFUSED and a
    memory pause exiting PAUSED_EXIT (a queue reruns it), as score kl does."""
    with memory.exit_codes():
        return evaluate(argv)


def evaluate(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = parser().parse_args(argv)
    if bad := set(families_of(a)) - set(FAMILIES):
        raise SystemExit(f"FAIL: unknown families {sorted(bad)}")
    if a.samples < 1:
        raise SystemExit("FAIL: --samples must be at least 1")
    how = selfgen.sampling_of(a, DEFAULT_TEMP)
    if a.samples > 1 and how.temp == 0:
        raise SystemExit(f"FAIL: --samples {a.samples} at temperature 0 is one greedy "
                         "answer repeated; pass --temp or --sampling")
    check_tuned(a)
    paths = data_paths(a)
    for fam in sorted(CODE_FAMILIES & set(paths)):
        try:
            code_sandbox.sandbox_exec()
        except code_sandbox.SandboxUnavailable as e:
            raise SystemExit(f"FAIL: {fam}: {e}") from e
    items = load_items(paths, a.limit,
                       lambda it: lcb_selected(it, a.lcb_difficulty, a.lcb_after))
    hows = sample_samplings(how, a.samples)
    from mlx_lm.utils import load_tokenizer
    tok = load_tokenizer(Path(a.model))    # the one tokenizer: guard, prompts, counts
    if a.endpoint:
        generates = [served_generator(a.endpoint, a.served_name or Path(a.model).name, tok,
                                      h, a.concurrency) for h in hows]
        mem, model, tuned = None, None, None
    else:
        from vqlab.family.model_loader import load_artifact
        mem = guard_memory(a, items, tok)
        model, _ = load_artifact(a.model)
        tuned = apply_tuned(model, a)
        check = memory.step_watchdog("gen-evals generation", a.force_memory, mem, log.info)
        generates = [local_generator(model, tok, h, a.batch_size, check) for h in hows]
    # provenance BEFORE the generation: a server gone or a dataset moved by
    # the time it finishes must not cost the results
    made = reproduction(a, paths, model)
    results = run(items, generates,
                  lambda s: len(tok.encode(s, add_special_tokens=False)))
    write_json_atomic(Path(a.out), {
        "model": str(a.model), "endpoint": a.endpoint, "sampling": dataclasses.asdict(how),
        "samples": a.samples, "sample_seeds": [h.seed for h in hows],
        "batch_size": a.batch_size, "memory": mem, "args": vars(a), **made,
        "tuned": tuned,
        "families": results})
    print(format_table(results))
    log.info("-> %s", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
