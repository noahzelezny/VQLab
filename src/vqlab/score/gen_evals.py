#!/usr/bin/env python3
"""vqlab score gen-evals: what a build GENERATES, on four quick families.

KL and ppl say how far a build's next-token distribution moved; they do not
say whether its answers still work. This runs greedy, thinking-on
generation over

  gsm8k      exact match on the final number (GSM8K test, `####` gold);
  humaneval  pass@1, completion + HumanEval+ tests in code_sandbox;
  ifeval     IFEval strict, prompt- and instruction-level (ifeval_checks;
             ids without a checker reported unscored);
  tools      a `<tool_call>{"name", "arguments"}</tool_call>` whose JSON
             parses and validates strictly against the call's schema
             (the house prompts in referee/tool_calls.json)

and reports per family the score, the mean thinking length (tokens inside
<think>...</think>) and a refusal-phrase rate, as a JSON file and a table.

    vqlab score gen-evals --model <build> --data-dir <dir> --out gen.json
    vqlab score gen-evals --model <build> --endpoint <url> --gsm8k <file> ...

The datasets are LOCAL files (flags, or `--data-dir` holding the DATA_FILES
names); nothing is downloaded. Generation is fit/selfgen's: a loaded build
decodes through `continuous_answers`, a served Knurlogic model answers
through `served_answer` (`--model` then supplies only the tokenizer). The
two paths are different harnesses: never compare a number across them.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from vqlab.fit import selfgen
from vqlab.score import code_sandbox, ifeval_checks, json_schema
from vqlab.util.fs import read_jsonl, write_json_atomic

log = logging.getLogger(__name__)

FAMILIES = ("gsm8k", "humaneval", "ifeval", "tools")
DEFAULT_LIMITS = {"gsm8k": 200, "humaneval": 164, "ifeval": 200, "tools": None}
DATA_FILES = {"gsm8k": "gsm8k_test.jsonl", "humaneval": "HumanEvalPlus.jsonl.gz",
              "ifeval": "ifeval_input_data.jsonl"}
TOOLS_PATH = Path(__file__).parent / "referee" / "tool_calls.json"   # shipped with the package
SANDBOX_WORKERS = 4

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
@dataclass(frozen=True)
class Split:
    """An answer cut at its thinking: `thinking` inside <think>...</think>
    (the template may have opened the tag in the prompt), `answer` after it.
    An unterminated think block is all thinking and no answer."""
    thinking: str
    answer: str


def split_thinking(text: str) -> Split:
    body = text.split("<think>", 1)[1] if "<think>" in text else text
    if "</think>" in body:
        thinking, answer = body.split("</think>", 1)
        return Split(thinking.strip(), answer.strip())
    if "<think>" in text:
        return Split(body.strip(), "")
    return Split("", text.strip())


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
    """EvalPlus's HumanEvalPlus.jsonl(.gz): {task_id, prompt, entry_point, test}."""
    return [Item("humaneval", r["task_id"],
                 _user(f"{HUMANEVAL_INSTRUCTION}\n\n```python\n{r['prompt']}```"),
                 {k: r[k] for k in ("prompt", "entry_point", "test")})
            for r in read_jsonl(path, strict=True)]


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


LOADERS: dict[str, Callable[[Path], list[Item]]] = {
    "gsm8k": gsm8k_items, "humaneval": humaneval_items, "ifeval": ifeval_items,
    "tools": tool_items}


# -------------------------------------------------------------- grading
NUMBER = r"-?\$?\d[\d,]*(?:\.\d+)?"


def final_number(answer: str) -> str | None:
    """The answer's final number: after the last `####`, else the last
    \\boxed{}, else after "answer is", else the last number in the text."""
    for pattern in (rf"####\s*({NUMBER})", rf"\\boxed\{{\s*({NUMBER})",
                    rf"answer is[:\s]*\**\s*({NUMBER})"):
        hits = re.findall(pattern, answer, flags=re.IGNORECASE)
        if hits:
            return hits[-1]
    hits = re.findall(NUMBER, answer)
    return hits[-1] if hits else None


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
    """Prompt + completion + tests + check(entry_point). A completion that
    redefines the entry point follows the prompt (the later def wins, the
    prompt's imports stay); a body-only completion is appended to it."""
    code, g = extract_code(answer), item.gold
    joint = "\n" if re.search(rf"^def {re.escape(g['entry_point'])}\s*\(", code,
                              flags=re.MULTILINE) else ""
    return f"{g['prompt']}{joint}{code}\n\n{g['test']}\n\ncheck({g['entry_point']})\n"


def grade_humaneval(item: Item, answer: str) -> dict:
    res = code_sandbox.run_program(humaneval_program(item, answer))
    return {"pass": res.passed, "timed_out": res.timed_out, "stderr": res.stderr_tail}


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


GRADERS: dict[str, Callable[[Item, str], dict]] = {
    "gsm8k": grade_gsm8k, "humaneval": grade_humaneval, "ifeval": grade_ifeval,
    "tools": grade_tools}


# -------------------------------------------------------------- harness
def run_family(family: str, items: Sequence[Item], generate: Generate,
               count_tokens: CountTokens) -> dict:
    """Generate every item's answer, grade it, and summarize the family."""
    texts = generate([it.messages for it in items])
    splits = [split_thinking(t) for t in texts]
    grade = GRADERS[family]
    with ThreadPoolExecutor(SANDBOX_WORKERS if family == "humaneval" else 1) as pool:
        grades = list(pool.map(grade, items, [s.answer for s in splits]))
    rows = [{"id": it.id, **g, "think_tokens": count_tokens(s.thinking) if s.thinking else 0,
             "refusal": is_refusal(s.answer), "text": t}
            for it, s, g, t in zip(items, splits, grades, texts, strict=True)]
    return {"summary": summarize(family, rows), "items": rows}


def summarize(family: str, rows: list[dict]) -> dict:
    """Score over the scored items, mean thinking tokens, refusal rate; IFEval
    adds instruction-level accuracy and the unscored ids."""
    scored = [r["pass"] for r in rows if r["pass"] is not None]
    out = {"n": len(rows), "scored": len(scored),
           "score": sum(scored) / len(scored) if scored else None,
           "think_tokens_mean": sum(r["think_tokens"] for r in rows) / len(rows) if rows else 0.0,
           "refusal_rate": sum(r["refusal"] for r in rows) / len(rows) if rows else 0.0}
    if family == "ifeval":
        inst = [v for r in rows for v in r["instructions"].values() if v is not None]
        out["instruction_score"] = sum(inst) / len(inst) if inst else None
        out["unscored_ids"] = sorted({i for r in rows for i in r["unscored"]})
    return out


def run(items: dict[str, list[Item]], generate: Generate, count_tokens: CountTokens) -> dict:
    """Every family in `items`, in FAMILIES order."""
    out = {}
    for fam in (f for f in FAMILIES if f in items):
        log.info("%s: %d items", fam, len(items[fam]))
        out[fam] = run_family(fam, items[fam], generate, count_tokens)
    return out


def format_table(results: dict) -> str:
    lines = [f"{'family':<10} {'n':>5} {'scored':>6} {'score':>7} {'think':>8} {'refusal':>8}"]
    for fam, r in results.items():
        s = r["summary"]
        score = f"{s['score']:.3f}" if s["score"] is not None else "-"
        lines.append(f"{fam:<10} {s['n']:>5} {s['scored']:>6} {score:>7} "
                     f"{s['think_tokens_mean']:>8.1f} {s['refusal_rate']:>8.3f}")
        if s.get("unscored_ids"):
            lines.append(f"{'':<10} unscored ids: {', '.join(s['unscored_ids'])}")
    return "\n".join(lines)


# ----------------------------------------------------------- generators
def local_generator(model, tok, how: selfgen.Sampling, batch_size: int) -> Generate:
    """A loaded build answering through selfgen.continuous_answers."""
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    def gen(convs: list[list[dict]]) -> list[str]:
        if how.seed >= 0:
            mx.random.seed(how.seed)
        prompts = [selfgen.chat_prompt(tok, m) for m in convs]
        out = [""] * len(prompts)
        for i, ids in selfgen.continuous_answers(model, tok, prompts,
                                                 make_sampler(temp=how.temp),
                                                 how.max_tokens, batch_size):
            out[i] = tok.decode(ids[len(prompts[i]):])
        return out
    return gen


def served_generator(endpoint: str, served: str, tok, how: selfgen.Sampling,
                     concurrency: int) -> Generate:
    """A served Knurlogic model answering through selfgen.served_answer."""
    def gen(convs: list[list[dict]]) -> list[str]:
        rows = [{"id": f"gen-evals/{i}", "messages": m} for i, m in enumerate(convs)]
        with ThreadPoolExecutor(concurrency) as pool:
            return [r["answer"] for r in pool.map(
                lambda row: selfgen.served_answer(endpoint, served, tok, row, how), rows)]
    return gen


# ------------------------------------------------------------------ cli
def data_paths(a: argparse.Namespace) -> dict[str, Path]:
    """Each requested family's dataset file: its flag, else --data-dir's
    DATA_FILES name; the tool prompts default to the shipped file."""
    out: dict[str, Path] = {}
    for fam in a.families.split(","):
        flag = getattr(a, fam)
        if flag:
            out[fam] = Path(flag)
        elif fam == "tools":
            out[fam] = TOOLS_PATH
        elif a.data_dir:
            out[fam] = Path(a.data_dir) / DATA_FILES[fam]
        else:
            raise SystemExit(f"FAIL: no dataset for {fam}: pass --{fam} or --data-dir")
        if not out[fam].is_file():
            raise SystemExit(f"FAIL: {fam} dataset {out[fam]} does not exist")
    return out


def load_items(paths: dict[str, Path], limit: int | None) -> dict[str, list[Item]]:
    """Each family's items, cut to --limit or the family's default."""
    out = {}
    for fam, path in paths.items():
        cap = limit if limit is not None else DEFAULT_LIMITS[fam]
        out[fam] = LOADERS[fam](path)[:cap]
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
    ap.add_argument("--out", required=True, help="the results JSON")
    ap.add_argument("--families", default=",".join(FAMILIES),
                    help=f"comma-separated subset of {','.join(FAMILIES)}")
    ap.add_argument("--data-dir", help=f"a dir holding {', '.join(DATA_FILES.values())}")
    ap.add_argument("--gsm8k", help="GSM8K test JSONL")
    ap.add_argument("--humaneval", help="EvalPlus HumanEvalPlus JSONL (.gz ok)")
    ap.add_argument("--ifeval", help="IFEval input_data JSONL")
    ap.add_argument("--tools", help="tool-call prompts JSON (default: the shipped set)")
    ap.add_argument("--limit", type=int, default=None,
                    help=f"items per family (default {DEFAULT_LIMITS})")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="answer length cap, thinking included")
    ap.add_argument("--batch-size", type=int, default=16, help="sequences decoded at once")
    ap.add_argument("--temp", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--seed", type=int, default=1234, help="sampling seed; -1 = unseeded")
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    a = parser().parse_args(argv)
    if bad := set(a.families.split(",")) - set(FAMILIES):
        raise SystemExit(f"FAIL: unknown families {sorted(bad)}")
    items = load_items(data_paths(a), a.limit)
    how = selfgen.Sampling(a.max_tokens, a.temp, a.seed, a.effort)
    if a.endpoint:
        from mlx_lm.utils import load_tokenizer
        tok = load_tokenizer(Path(a.model))
        generate = served_generator(a.endpoint, a.served_name or Path(a.model).name, tok,
                                    how, a.concurrency)
    else:
        from vqlab.family.model_loader import load_artifact
        model, tok = load_artifact(a.model)
        generate = local_generator(model, tok, how, a.batch_size)
    results = run(items, generate, lambda s: len(tok.encode(s, add_special_tokens=False)))
    write_json_atomic(Path(a.out), {
        "model": str(a.model), "endpoint": a.endpoint, "sampling": vars(how),
        "batch_size": a.batch_size, "families": results})
    print(format_table(results))
    log.info("-> %s", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
