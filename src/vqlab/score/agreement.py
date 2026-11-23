"""`score agreement`: does a small model's greedy pick agree with a big
model's, teacher-forced over the SAME tokens, and in what run lengths?

The first experiment of the self-drafting plan: if a draft model's top-1
matches the verifier's in long runs, speculative decoding pays. No new
forward loop: each model's per-position top-k comes from the scorer the KL
gate already uses (`vqlab stream-score --corpus FILE --save-topk 64 --out
DIR`, or the resident `vqlab score kl cache`), so both arms are one harness.

    texts    Chuck agent traces -> ONE chat-templated corpus file plus a span
             sidecar (each token's span type, under the ids stream-score's
             `clamps.corpus_ids` reads from that file).
    compare  two top-k caches over that corpus -> top-1 agreement, accepted
             run lengths, the same per span type, and a predicted speculative
             speedup per block size.

Position p of a cache predicts token p+1, so position p carries the span
type of token p+1. Tool results and the prompt are not model output: they
are reported but left out of the headline and of the speedup simulation
(a speculative decoder never drafts them; they are prefilled).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from vqlab.util.fs import write_json_atomic
from vqlab.util.hashing import sha256_file

_log = logging.getLogger(__name__)

BLOCKS = (4, 8, 16)
# Cost of one draft token and of one verify pass over a block, as fractions
# of one big-model decode token. UNMEASURED placeholders: the plan models
# verify as ~0.78 + 0.22 x (distinct experts touched / k), and a 3B-active
# draft against a 17B-active verifier by active bytes (~0.18). Measure both
# (vqlab active-bytes, decode-timeline) before quoting a speedup.
DRAFT_COST_PLACEHOLDER = 0.18
VERIFY_COST_PLACEHOLDER = 1.0
SPANS_SUFFIX = ".spans.npz"
HIST_MAX = 64   # run lengths above this share the last histogram bin


class Span(IntEnum):
    """What a token is, read from the rendered template's markers."""
    PROMPT = 0        # system / user turns and template framing
    THINKING = 1      # inside <think>...</think>
    TOOL_ARGS = 2     # inside <tool_call>...</tool_call>
    TOOL_RESULT = 3   # inside <tool_response>...</tool_response> (not model output)
    TEXT = 4          # plain assistant text
    PLAN = 5          # assistant text lines that are numbered or bulleted steps


EXCLUDED = frozenset({Span.PROMPT, Span.TOOL_RESULT})

# Qwen3.5 / 3.6 chat-template markers (both families' templates).
_TURN = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(?:<\|im_end\|>|\Z)", re.DOTALL)
_INNER = {"assistant": ((re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL),
                         Span.THINKING),
                        (re.compile(r"<tool_call>.*?(?:</tool_call>|\Z)", re.DOTALL),
                         Span.TOOL_ARGS)),
          "user": ((re.compile(r"<tool_response>.*?(?:</tool_response>|\Z)", re.DOTALL),
                    Span.TOOL_RESULT),),
          "tool": ((re.compile(r"<tool_response>.*?(?:</tool_response>|\Z)", re.DOTALL),
                    Span.TOOL_RESULT),)}
_PLAN_LINE = re.compile(r"^[ \t]*(?:\d+[.)]|[-*]|Step \d+:?)[ \t]+.*$", re.MULTILINE)


def classify(text: str) -> np.ndarray:
    """Span type (int8) of every character of a rendered conversation.

    Outside any turn, and in system / user turns, it is PROMPT; an assistant
    turn is TEXT except its think blocks, tool calls and plan-step lines; a
    tool response anywhere is TOOL_RESULT."""
    out = np.full(len(text), Span.PROMPT, dtype=np.int8)
    for turn in _TURN.finditer(text):
        role, start = turn.group(1), turn.start(2)
        body = turn.group(2)
        if role == "assistant":   # its closing marker is model output too
            out[start:turn.end()] = Span.TEXT
            for line in _PLAN_LINE.finditer(body):
                out[start + line.start():start + line.end()] = Span.PLAN
        for pat, span in _INNER.get(role, ()):
            for m in pat.finditer(body):
                out[start + m.start():start + m.end()] = span
    return out


# ---------------------------------------------------------------- traces -> messages

def tool_schema(t: dict) -> dict:
    """A Chuck (Anthropic-style) tool definition as the OpenAI form chat
    templates render."""
    return {"type": "function",
            "function": {"name": t["name"],
                         "description": t.get("description", ""),
                         "parameters": (t.get("input_schema") or t.get("parameters")
                                        or {})}}


def _assistant(parts: list[dict]) -> dict:
    thinking = "".join(p.get("thinking", "") for p in parts
                       if p.get("type") == "thinking")
    text = "".join(p.get("text", "") for p in parts if p.get("type") == "text")
    calls = [{"type": "function",
              "function": {"name": p["name"], "arguments": p.get("input") or {}}}
             for p in parts if p.get("type") == "tool_use"]
    msg: dict = {"role": "assistant", "content": text.strip()}
    if thinking:
        msg["reasoning_content"] = thinking.strip()
    if calls:
        msg["tool_calls"] = calls
    return msg


def _result_text(content: object) -> str:
    if isinstance(content, list):
        return "".join(c.get("text", "") if isinstance(c, dict) else str(c)
                       for c in content)
    return str(content)


def trace_messages(records: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """(messages, tools) of one Chuck trace: the session_start prompt, then
    every `message` record in order, assistant parts mapped to
    reasoning_content / content / tool_calls and tool_result parts to
    `tool` messages."""
    messages: list[dict] = []
    tools: list[dict] = []
    for r in records:
        kind = r.get("kind")
        if kind == "session_start":
            messages = [dict(m) for m in r.get("messages") or []]
            tools = [tool_schema(t) for t in r.get("tools") or []]
        elif kind == "message":
            messages += chat_messages(r.get("role", "user"), r.get("content") or "")
    return messages, tools


def chat_messages(role: str, content: str | list[dict]) -> list[dict]:
    """One Chuck message (a string, or Anthropic-style parts) as the
    chat-template messages it renders as: assistant parts -> one message
    with reasoning_content / content / tool_calls, each tool_result part ->
    a `tool` message, each text part -> a `role` message. The one converter
    of Chuck messages (traces here, `chuck export calls` rows in fit dspark)."""
    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if role == "assistant":
        return [_assistant(content)]
    out = []
    for p in content:
        if p.get("type") == "tool_result":
            out.append({"role": "tool", "content": _result_text(p.get("content"))})
        elif p.get("type") == "text":
            out.append({"role": role, "content": p.get("text", "")})
    return out


def trace_files(root: Path, limit: int) -> list[Path]:
    """The first `limit` finished traces (*.jsonl) under `root`, sorted."""
    return sorted(root.rglob("*.jsonl"))[:limit]


# ---------------------------------------------------------------- texts

def token_spans(char_spans: np.ndarray, offsets: list[tuple[int, int]]) -> np.ndarray:
    """Each token's span type: that of its first character (a zero-width
    token takes the span at its offset, PROMPT past the end)."""
    n = len(char_spans)
    return np.array([char_spans[s] if s < n else Span.PROMPT for s, _ in offsets],
                    dtype=np.int8)


def corpus_spans(tok, text: str) -> tuple[np.ndarray, np.ndarray]:
    """(ids, span per id) of `text` exactly as `clamps.corpus_ids` encodes
    it (tok.encode, BOS-led when the tokenizer has a BOS), untruncated.
    Refuses when the offset encoding disagrees with tok.encode."""
    ids = list(tok.encode(text))
    enc = tok(text, return_offsets_mapping=True)
    if list(enc["input_ids"]) != ids:
        raise SystemExit("FAIL: the tokenizer's offset encoding differs from encode(); "
                         "spans cannot be placed on the scorer's ids")
    spans = token_spans(classify(text), enc["offset_mapping"])
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and (not ids or ids[0] != bos):
        ids, spans = [bos, *ids], np.concatenate([[Span.PROMPT], spans]).astype(np.int8)
    return np.asarray(ids, dtype=np.int32), spans


def render(tok, files: list[Path]) -> str:
    """The traces through `tok`'s own chat template, one after another."""
    parts = []
    for f in files:
        records = [json.loads(line) for line in f.read_text().splitlines()
                   if line.strip()]
        messages, tools = trace_messages(records)
        if not messages:
            _log.warning("%s: no conversation, skipped", f)
            continue
        parts.append(tok.apply_chat_template(messages, tools=tools or None,
                                             tokenize=False))
    return "".join(parts)


def texts_main(a: argparse.Namespace) -> int:
    from transformers import AutoTokenizer  # CPU only: no model is loaded
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    files = trace_files(Path(a.traces), a.max)
    if not files:
        raise SystemExit(f"FAIL: no *.jsonl traces under {a.traces}")
    text = render(tok, files)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    ids, spans = corpus_spans(tok, text)
    tok_json = Path(a.tokenizer) / "tokenizer.json"
    np.savez(str(out) + SPANS_SUFFIX, ids=ids, spans=spans)
    write_json_atomic(Path(str(out) + ".json"), {
        "corpus": str(out), "traces": [str(f) for f in files], "tokens": len(ids),
        "tokenizer": str(a.tokenizer),
        "tokenizer_sha256": sha256_file(tok_json) if tok_json.is_file() else None,
        "span_counts": {s.name: int((spans == s).sum()) for s in Span}})
    _log.info("%d traces -> %s: %d tokens; score with --tokens %d", len(files), out,
              len(ids), len(ids) - 1)
    return 0


# ---------------------------------------------------------------- compare

def top1(indices: np.ndarray, logprobs: np.ndarray) -> np.ndarray:
    """The argmax id of each position of an (unsorted) top-k: [S, k] -> [S]."""
    best = np.argmax(logprobs, axis=-1)[:, None]
    return np.take_along_axis(indices, best, axis=-1)[:, 0]


def runs(match: np.ndarray) -> np.ndarray:
    """Lengths of the maximal runs of True in `match`."""
    m = np.concatenate([[False], match.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def segments(keep: np.ndarray) -> Iterator[slice]:
    """Maximal contiguous slices where `keep` is True."""
    m = np.concatenate([[False], keep.astype(bool), [False]])
    d = np.diff(m.astype(np.int8))
    for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        yield slice(int(s), int(e))


@dataclass(frozen=True)
class Blocks:
    """A greedy speculative pass over one match sequence at block size B:
    the draft proposes B tokens, the verifier accepts the leading matches
    and emits one token of its own after the first miss (or after a full
    block)."""
    blocks: int
    accepted: int
    emitted: int


def simulate(match: np.ndarray, block: int) -> Blocks:
    """Walk `match` block by block from its start (see Blocks)."""
    i, n, nb, acc, emit = 0, len(match), 0, 0, 0
    while i < n:
        window = match[i:i + block]
        miss = np.flatnonzero(~window)
        k = int(miss[0]) if miss.size else len(window)
        nb += 1
        acc += k
        step = min(k + 1, n - i)
        emit += step
        i += step
    return Blocks(nb, acc, emit)


def speedup(blocks: Blocks, block: int, draft_cost: float, verify_cost: float) -> float:
    """Tokens emitted per block over the block's cost in big-model tokens:
    E[emitted] / (B x draft_cost + verify_cost)."""
    if not blocks.blocks:
        return float("nan")
    return (blocks.emitted / blocks.blocks) / (block * draft_cost + verify_cost)


def _histogram(lengths: np.ndarray) -> dict[str, int]:
    h = np.bincount(np.minimum(lengths, HIST_MAX), minlength=HIST_MAX + 1)
    return {(f"{i}+" if i == HIST_MAX else str(i)): int(c)
            for i, c in enumerate(h) if c and i}


def _summary(match: np.ndarray, keep: np.ndarray) -> dict:
    """Agreement and run lengths over the kept positions, runs split at
    every gap in `keep`."""
    lengths = np.concatenate([runs(match[s]) for s in segments(keep)]
                             or [np.zeros(0, int)])
    n = int(keep.sum())
    return {"positions": n,
            "agreement": float(match[keep].mean()) if n else float("nan"),
            "runs": int(lengths.size),
            "mean_run": float(lengths.mean()) if lengths.size else 0.0,
            "run_histogram": _histogram(lengths.astype(int))}


def agreement(a_top1: np.ndarray, b_top1: np.ndarray, spans: np.ndarray | None,
              draft_cost: float, verify_cost: float) -> dict:
    """The whole report from two top-1 sequences and (optionally) the span
    type of each position's predicted token."""
    match = a_top1 == b_top1
    if spans is None:
        spans = np.full(len(match), Span.TEXT, dtype=np.int8)
    headline = ~np.isin(spans, [int(s) for s in EXCLUDED])
    by_span = {s.name: _summary(match, spans == s) for s in Span if (spans == s).any()}
    spec = {}
    for b in BLOCKS:
        total = Blocks(0, 0, 0)
        for seg in segments(headline):
            r = simulate(match[seg], b)
            total = Blocks(total.blocks + r.blocks, total.accepted + r.accepted,
                           total.emitted + r.emitted)
        spec[str(b)] = {"blocks": total.blocks,
                        "accepted_per_block": (total.accepted / total.blocks
                                               if total.blocks else 0.0),
                        "emitted_per_block": (total.emitted / total.blocks
                                              if total.blocks else 0.0),
                        "speedup": speedup(total, b, draft_cost, verify_cost)}
    return {"headline": _summary(match, headline),
            "all_positions": _summary(match, np.ones_like(match)),
            "by_span": by_span,
            "excluded_from_headline": sorted(s.name for s in EXCLUDED),
            "speculative": spec,
            "costs": {"draft_cost": draft_cost, "verify_cost": verify_cost,
                      "placeholder": ((draft_cost, verify_cost)
                                      == (DRAFT_COST_PLACEHOLDER,
                                          VERIFY_COST_PLACEHOLDER))}}


def check_same_tokens(a: np.ndarray, b: np.ndarray) -> None:
    """Refuse two caches over different token ids (another corpus, length
    or tokenizer)."""
    if a.shape != b.shape or not np.array_equal(a, b):
        raise SystemExit(f"FAIL: the caches hold different token ids (shapes "
                         f"{a.shape} vs {b.shape}): same corpus, --tokens and "
                         f"tokenizer required")


def position_spans(sidecar: Path, tokens: np.ndarray) -> np.ndarray:
    """The span of each cache position (that of token p+1), after checking
    the sidecar's ids are the cache's."""
    z = np.load(sidecar)
    ids, spans = z["ids"], z["spans"]
    if len(ids) < len(tokens) or not np.array_equal(ids[:len(tokens)], tokens):
        raise SystemExit(f"FAIL: {sidecar} was not made from the corpus these caches "
                         f"scored (token ids differ)")
    return spans[1:len(tokens)]


def _cache_top1(cache: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """(tokens [S+1], top-1 [S], meta) of a single-row top-k cache."""
    from vqlab.core.source import topk_cache as tc
    meta = json.loads((cache / tc.META).read_text())
    tokens = np.asarray(tc.mapped(cache / tc.TOKENS, "tokens"))
    idx = tc.mapped(cache / tc.TOPK, "indices")
    lp = tc.mapped(cache / tc.TOPK, "logprobs")
    if tokens.shape[0] != 1:
        raise SystemExit(f"FAIL: {cache} holds {tokens.shape[0]} rows; agreement "
                         f"reads a one-row corpus cache")
    return (tokens[0],
            top1(np.asarray(idx[0]), np.asarray(lp[0], dtype=np.float32)), meta)


def _print(report: dict) -> None:
    h = report["headline"]
    print(f"headline (model output only): agreement {h['agreement']:.4f} over "
          f"{h['positions']} positions, mean accepted run {h['mean_run']:.2f} "
          f"({h['runs']} runs)")
    for name, s in report["by_span"].items():
        tag = " [excluded]" if name in report["excluded_from_headline"] else ""
        print(f"  {name:<12} agreement {s['agreement']:.4f}  "
              f"mean run {s['mean_run']:6.2f}  positions {s['positions']}{tag}")
    c = report["costs"]
    print(f"speculative (draft {c['draft_cost']}, verify {c['verify_cost']}"
          f"{', UNMEASURED placeholders' if c['placeholder'] else ''}):")
    for b, s in report["speculative"].items():
        print(f"  B={b:>2}: accepted/block {s['accepted_per_block']:.2f}  "
              f"emitted/block {s['emitted_per_block']:.2f}  "
              f"predicted speedup {s['speedup']:.2f}x")


def compare_main(a: argparse.Namespace) -> int:
    ta, pa, ma = _cache_top1(Path(a.cache_a))
    tb, pb, mb = _cache_top1(Path(a.cache_b))
    check_same_tokens(ta, tb)
    spans = position_spans(Path(a.spans), ta) if a.spans else None
    report = agreement(pa, pb, spans, a.draft_cost, a.verify_cost)
    report["caches"] = {
        "a": {"dir": a.cache_a, "model": ma.get("model") or ma.get("teacher")},
        "b": {"dir": a.cache_b, "model": mb.get("model") or mb.get("teacher")}}
    report["spans"] = a.spans
    _print(report)
    if a.json_out:
        write_json_atomic(Path(a.json_out), report)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("texts",
                       help="render Chuck traces into one chat-templated corpus "
                            "+ a span sidecar")
    t.add_argument("--traces", required=True,
                   help="a folder searched for *.jsonl traces")
    t.add_argument("--tokenizer", required=True,
                   help="a model dir holding tokenizer.json / tokenizer_config.json")
    t.add_argument("--out", required=True, help="the corpus .txt to write")
    t.add_argument("--max", type=int, default=8,
                   help="traces to render (sorted by path)")
    c = sub.add_parser("compare", help="top-1 agreement of two top-k caches")
    c.add_argument("cache_a")
    c.add_argument("cache_b")
    c.add_argument("--spans", help=f"the `texts` sidecar (<corpus>{SPANS_SUFFIX})")
    c.add_argument("--draft-cost", type=float, default=DRAFT_COST_PLACEHOLDER,
                   help="one draft token, in big-model tokens "
                        "(default: unmeasured placeholder)")
    c.add_argument("--verify-cost", type=float, default=VERIFY_COST_PLACEHOLDER,
                   help="one verify pass over a block, in big-model tokens "
                        "(default: unmeasured placeholder)")
    c.add_argument("--json-out", help="write the report here")
    a = ap.parse_args(argv)
    return texts_main(a) if a.cmd == "texts" else compare_main(a)


if __name__ == "__main__":
    raise SystemExit(main())
