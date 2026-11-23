"""DSpark training rows: `chuck export calls` rows -> token ids + completion
span + span kinds, split by run id.

One input row is one model call (`chuck export calls`: `messages`, the
request exactly as sent; `completion`, the assistant message it produced;
`tools`; `meta` with `run_id` and `model`). Each renders through the trunk's
own chat template (score/agreement.py owns the Chuck -> template message
mapping and the span classifier): the request with the generation prompt,
then the completion as the rest of the same rendering, so the ids are the
request's ids followed by the completion's, as the server saw and emitted
them. A call whose full rendering does not begin with its request rendering
cannot be split and is counted, never guessed.

Written under --out (configured storage):

    tokens.npy  int32, every row's ids back to back
    spans.npy   int8, each id's agreement.Span (PROMPT for the request)
    rows.jsonl  per row: run_id, model, split, start, length, completion
                [c0, c1) (row-local), kind counts
    data.json   the inputs, counts and the split rule

The split is a pure function of the run id (HOLDOUT_FRAC of sha256 space,
plus any --holdout-runs), so every call of a held-out run is held out and a
re-export with more runs keeps every earlier run on its side.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vqlab.score.agreement import Span, chat_messages, classify, token_spans, tool_schema
from vqlab.util.fs import write_json_atomic

_log = logging.getLogger(__name__)

HOLDOUT_FRAC = 0.05          # plan: hold out 5% by run id
TOKENS, SPANS, ROWS, DATA = "tokens.npy", "spans.npy", "rows.jsonl", "data.json"
TRAIN, VALID = "train", "valid"
END_OF_TURN = "<|im_end|>"   # the Qwen3.5/3.6 template's turn end: the last token emitted


def split_of(run_id: str, holdout: frozenset[str] = frozenset(),
             frac: float = HOLDOUT_FRAC) -> str:
    """valid when the run is named in `holdout` or its sha256 falls in the
    first `frac` of the hash space, else train."""
    if run_id in holdout:
        return VALID
    h = int(hashlib.sha256(run_id.encode()).hexdigest()[:8], 16)
    return VALID if h < frac * 2 ** 32 else TRAIN


@dataclass(frozen=True)
class Row:
    """One rendered call."""
    run_id: str
    model: str
    split: str
    start: int
    length: int
    completion: tuple[int, int]
    kinds: dict[str, int]


class Rendered:
    """A call's request and full text through the template."""

    def __init__(self, prompt: str, full: str) -> None:
        self.prompt, self.full = prompt, full

    @property
    def completion(self) -> str | None:
        """The completion's text through its turn end, or None when the
        full rendering does not extend the request's."""
        if not self.full.startswith(self.prompt):
            return None
        rest = self.full[len(self.prompt):]
        end = rest.rfind(END_OF_TURN)
        return rest[:end + len(END_OF_TURN)] if end >= 0 else rest


def render(tok, row: dict) -> Rendered:
    """A `chuck export calls` row through `tok`'s chat template."""
    msgs = [m for msg in row["messages"] for m in chat_messages(msg["role"], msg["content"])]
    done = row["completion"]
    tail = chat_messages(done.get("role", "assistant"), done["content"])
    tools = [tool_schema(t) for t in row.get("tools") or []] or None
    prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True,
                                     tokenize=False)
    full = tok.apply_chat_template(msgs + tail, tools=tools, tokenize=False)
    return Rendered(prompt, full)


def tokenize(tok, r: Rendered, completion: str) -> tuple[list[int], int, np.ndarray]:
    """(ids, completion start c0, span per id): the request's ids then the
    completion's, each encoded without special tokens added; the spans are
    classify() over the full rendering, read at each completion token's
    first character."""
    req = list(tok(r.prompt, add_special_tokens=False)["input_ids"])
    enc = tok(completion, add_special_tokens=False, return_offsets_mapping=True)
    off = len(r.prompt)
    chars = classify(r.prompt + completion)
    spans = token_spans(chars, [(s + off, e + off) for s, e in enc["offset_mapping"]])
    ids = req + list(enc["input_ids"])
    return ids, len(req), np.concatenate([np.full(len(req), Span.PROMPT, np.int8), spans])


def read_calls(files: Iterable[Path]) -> Iterator[dict]:
    for f in files:
        with f.open() as fh:
            yield from (json.loads(line) for line in fh if line.strip())


@dataclass
class Written:
    """What `write` wrote and skipped."""
    rows: int = 0
    tokens: int = 0
    skipped: Counter | None = None


def write(tok, calls: Iterable[dict], out: Path, holdout: frozenset[str] = frozenset(),
          models: tuple[str, ...] = (), frac: float = HOLDOUT_FRAC) -> Written:
    """Render, tokenize and split every call into `out` (module docstring).
    `models`: keep only calls whose meta.model contains one of them."""
    out.mkdir(parents=True, exist_ok=True)
    ids_all: list[np.ndarray] = []
    spans_all: list[np.ndarray] = []
    rows: list[Row] = []
    skipped: Counter = Counter()
    pos = 0
    for call in calls:
        meta = call.get("meta") or {}
        model, run_id = str(meta.get("model") or ""), str(meta.get("run_id") or "")
        if models and not any(m in model for m in models):
            skipped["model"] += 1
            continue
        if not call.get("completion"):     # a call that left no completion on record
            skipped["no_completion"] += 1
            continue
        r = render(tok, call)
        completion = r.completion
        if completion is None:
            skipped["template_mismatch"] += 1
            continue
        ids, c0, spans = tokenize(tok, r, completion)
        if len(ids) - c0 < 2:
            skipped["short_completion"] += 1
            continue
        kinds = Counter(Span(int(s)).name for s in spans[c0:])
        rows.append(Row(run_id, model, split_of(run_id, holdout, frac), pos, len(ids),
                        (c0, len(ids)), dict(kinds)))
        ids_all.append(np.asarray(ids, np.int32))
        spans_all.append(spans)
        pos += len(ids)
    np.save(out / TOKENS, np.concatenate(ids_all) if ids_all else np.zeros(0, np.int32))
    np.save(out / SPANS, np.concatenate(spans_all) if spans_all else np.zeros(0, np.int8))
    (out / ROWS).write_text("".join(json.dumps(asdict(r)) + "\n" for r in rows))
    done = Written(len(rows), pos, skipped)
    write_json_atomic(out / DATA, {
        "rows": done.rows, "tokens": done.tokens, "skipped": dict(skipped),
        "splits": dict(Counter(r.split for r in rows)), "holdout_frac": frac,
        "holdout_runs": sorted(holdout), "models": list(models),
        "split_rule": "sha256(run_id)[:8] < frac * 2**32, or a --holdout-runs id"})
    return done


class Dataset:
    """A `write` dir, memory-mapped."""

    def __init__(self, d: Path) -> None:
        self.dir = Path(d)
        self.tokens = np.load(self.dir / TOKENS, mmap_mode="r")
        self.spans = np.load(self.dir / SPANS, mmap_mode="r")
        recs = [json.loads(line) for line in (self.dir / ROWS).read_text().splitlines()]
        self.rows = [Row(**{**r, "completion": tuple(r["completion"])}) for r in recs]

    def split(self, name: str, models: tuple[str, ...] = ()) -> list[Row]:
        return [r for r in self.rows
                if r.split == name and (not models or any(m in r.model for m in models))]

    def ids(self, r: Row) -> np.ndarray:
        return np.asarray(self.tokens[r.start:r.start + r.length])

    def kinds(self, r: Row) -> np.ndarray:
        return np.asarray(self.spans[r.start:r.start + r.length])
