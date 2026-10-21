"""All calibration TEXT: a model sampling from bare seeds, and a model's
answers to a prompt file.

The one generator behind `fit reselect calibrate` (the ARTIFACT generates,
F68) and `fit distill targets` (the TEACHER generates). F69/F70: plain
temperature-1 sampling from one-word seeds beats steered seeds and a
corpus for calibration, and needs no external text.

Which model generates is the caller's choice; this module owns the seeds,
the sampling settings of record, the pool assembly into rows, and answers
to a prompt file's conversations (`distill generate`): batched here or
served by Knurlogic, split across boxes by `shard_of`, and packed into
training rows by `text_rows`. Nothing here scores text: the teacher's
top-k over it is fit/targets.py's.

An answer file carries a sidecar record (`<out>.json`, `answer_record`):
how it was sampled, by which model or endpoint, from which prompt file (by
sha256). A resume must match it, so one file never mixes two writers; and
`targets --text` reads it to warn about prompts left unanswered.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import read_json, read_jsonl, write_json_atomic
from vqlab.util.hashing import sha256_file

# overnight_reselect.py SEEDS, verbatim (F69/F70 plain-sampling recipe)
SEEDS = ["The", "In", "A", "One", "When", "It", "We", "After", "Every",
         "def", "import", "class", "if", "for", "Let", "Suppose",
         "Given", "x", "1", "#"]
TEMP = 1.0
MAX_PER_SEED = 512


def stream_generator(model, tokenizer, sampler, max_tokens: int = MAX_PER_SEED
                     ) -> Callable[[str | list[int]], list[int]]:
    """prompt -> the pool tokens it contributes, sampled from `model` through
    mlx-lm's stream_generate. A text seed contributes encode(seed + text),
    exactly the reselect recipe of record; a token prompt contributes its
    ids plus the generated ids (there is no text to re-encode)."""
    from mlx_lm import stream_generate

    def gen(prompt: str | list[int]) -> list[int]:
        resp = list(stream_generate(model, tokenizer, prompt, max_tokens=max_tokens,
                                    sampler=sampler))
        if isinstance(prompt, str):
            return tokenizer.encode(prompt + "".join(r.text for r in resp))
        return list(prompt) + [int(r.token) for r in resp]

    return gen


def generate_pool(generate: Callable[[str | list[int]], list[int]],
                  prompts: Sequence[str | list[int]], n_tokens: int
                  ) -> tuple[list[int], list[str | list[int]]]:
    """Cycle `prompts` through `generate`, concatenating each contribution,
    until the pool holds >= n_tokens; truncate to n_tokens. Returns (pool,
    the prompts used, in order)."""
    if not prompts:
        raise ValueError("no prompts to generate from")
    pool: list[int] = []
    used: list[str | list[int]] = []
    i = 0
    while len(pool) < n_tokens:
        p = prompts[i % len(prompts)]
        i += 1
        got = generate(p)
        if not got:
            raise RuntimeError(f"prompt {p!r} contributed no tokens")
        pool += got
        used.append(p)
    return pool[:n_tokens], used


def bare_prompts(tokenizer) -> dict[str, list[int]]:
    """The non-text prompts a tokenizer supports: a lone BOS (raw, no chat
    framing) and an empty user turn in the chat template. A tokenizer with
    neither contributes none."""
    out = {}
    bos = getattr(tokenizer, "bos_token_id", None)
    if bos is not None:
        out["bos"] = [int(bos)]
    try:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": ""}],
                                            add_generation_prompt=True, tokenize=True)
    except (ValueError, AttributeError, TypeError):
        ids = None
    if ids:
        out["chat"] = [int(t) for t in ids]
    return out


def prompts_for(tok, seeds: str) -> tuple[list, list[str]]:
    """(prompts, their names) for `--seeds`: `text` = the 20 one-word seeds;
    `builtin` adds a bare BOS and an empty chat turn where the tokenizer has
    them (raw and chat-framed generations both)."""
    prompts, names = list(SEEDS), list(SEEDS)
    if seeds == "builtin":
        for name, ids in bare_prompts(tok).items():
            prompts.append(ids)
            names.append(f"<{name}>")
    return prompts, names


def selfgen_rows(model, tok, prompts, n_tokens: int, seq_len: int, gen_seed: int,
                 temp: float, max_per_seed: int) -> np.ndarray:
    """[n_tokens // seq_len, seq_len] rows of `model`'s generations."""
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    if gen_seed >= 0:
        mx.random.seed(gen_seed)
    gen = stream_generator(model, tok, make_sampler(temp=temp), max_per_seed)
    pool, _ = generate_pool(gen, prompts, n_tokens)
    n = len(pool) // seq_len
    return np.array(pool[:n * seq_len], dtype=np.int32).reshape(n, seq_len)


# ---------------------------------------------------------------- answers
# a 16k-token answer in a 32-wide batch decodes at ~10 tok/s per row
ANSWER_TIMEOUT_S = 4 * 3600
# one-off prompts: a finished request keeps nothing in Knurlogic's prompt
# cache beyond its system prompt, so 1,700 of them do not churn it
NO_CACHE_KEEP = {"X-Cache-Keep": "none"}
SEED_MASK = 0x7FFFFFFF     # a request seed is a non-negative 31-bit int


@dataclass(frozen=True)
class Sampling:
    """How an answer is sampled (`distill generate`'s flags)."""
    max_tokens: int
    temp: float
    seed: int             # -1: unseeded
    effort: str = "auto"  # reasoning_effort, served answers only


def shard_of(prompt_id: str, n: int) -> int:
    """The `--shard` (of `n`) a prompt belongs to: a stable hash of its id, so
    two boxes split one file without overlap and a resume keeps its half."""
    return zlib.crc32(prompt_id.encode()) % n


def request_seed(seed: int, prompt_id: str) -> int:
    """A served request's seed: the run's seed offset by the prompt's hash,
    masked to 31 bits (a server refuses a seed past int32)."""
    return (seed + shard_of(prompt_id, 2 ** 31)) & SEED_MASK


def served_answer(endpoint: str, served: str, tok, row: dict, how: Sampling) -> dict:
    """One conversation answered by a served model (Knurlogic's
    /v1/chat/completions, thinking at `how.effort`): the prompt rendered here
    with the artifact's own template and the thinking switch the server
    reports it applied, plus the completion's token ids from logprobs
    (thinking, a forced think-end and the end token included)."""
    from vqlab.core.box import knurlogic_client as kc
    doc = {"model": served, "messages": row["messages"], "max_tokens": how.max_tokens,
           "temperature": how.temp, "logprobs": True, "reasoning_effort": how.effort}
    if how.seed >= 0:
        doc["seed"] = request_seed(how.seed, row["id"])
    resp = kc.post(endpoint, doc, timeout=ANSWER_TIMEOUT_S, headers=NO_CACHE_KEEP)
    choice = resp["choices"][0]
    thinking = (resp.get("usage") or {}).get("knurlogic", {}).get("thinking") or {}
    prompt = tok.apply_chat_template(row["messages"], add_generation_prompt=True,
                                     tokenize=True,
                                     enable_thinking=thinking.get("applied", "on") != "off")
    done = [int(x["id"]) for x in choice["logprobs"]["content"]]
    return {"id": row["id"], "category": row.get("category"), "holdout": bool(row.get("holdout")),
            "tokens": [int(t) for t in prompt] + done, "finish": choice.get("finish_reason"),
            "thinking": thinking}


def answer_record_path(out: Path) -> Path:
    """An answer file's sidecar record."""
    return Path(out).with_suffix(".json")


def answer_record(how: Sampling, model: Path, endpoint: str | None, served: str | None,
                  prompts: Path, shard: int, shards: int) -> dict:
    """What decides an answer file's text: the sampling, the writer (a model
    dir, or an endpoint and the served name; the model's template frames the
    prompt either way), the prompt file by content and this box's share."""
    return {"sampling": dataclasses.asdict(how), "model": str(Path(model).resolve()),
            "endpoint": endpoint, "served_name": served if endpoint else None,
            "prompts": str(Path(prompts).resolve()), "prompts_sha256": sha256_file(prompts),
            "shard": shard, "shards": shards}


def check_answer_record(out: Path, record: dict) -> None:
    """Write `out`'s record, or refuse a resume whose record differs (the
    file would mix two writers), naming the keys."""
    f = answer_record_path(out)
    if f.exists() and Path(out).exists():
        old = read_json(f)
        diff = sorted(k for k in record if old.get(k) != record[k])
        if diff:
            raise DistillError(f"{out} was written with different {', '.join(diff)} "
                               f"({f}); give a new --out, or delete both to start over")
        return
    write_json_atomic(f, record)


def drop_torn_tail(out: Path) -> None:
    """Cut a last line a killed writer left without its newline (every
    answer is written as one whole line, so only the last can be torn)."""
    out = Path(out)
    if not out.exists():
        return
    data = out.read_bytes()
    if data and not data.endswith(b"\n"):
        out.write_bytes(data[:data.rfind(b"\n") + 1])


@contextlib.contextmanager
def _answer_sink(out: Path, total: int, log: Callable[[str], None]
                 ) -> Iterator[Callable[[dict], None]]:
    """put(answer): appended to `out` as one flushed line, progress logged
    every 16 answers and at the last."""
    done, n_tok = 0, 0
    with Path(out).open("a") as f:
        def put(rec: dict) -> None:
            nonlocal done, n_tok
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done, n_tok = done + 1, n_tok + len(rec["tokens"])
            if done % 16 == 0 or done == total:
                log(f"  answered {done}/{total} ({n_tok} tokens)")
        yield put


def generate_served(endpoint: str, served: str, tok, todo: list[dict], out: Path,
                    how: Sampling, concurrency: int, log: Callable[[str], None]) -> None:
    """`concurrency` requests in flight (the server batches them), each line
    appended to `out` as its answer lands."""
    with _answer_sink(out, len(todo), log) as put, ThreadPoolExecutor(concurrency) as pool:
        futs = [pool.submit(served_answer, endpoint, served, tok, r, how) for r in todo]
        for fut in as_completed(futs):
            put(fut.result())


def batch_answers(model, tokenizer, conversations: Sequence[list[dict]], sampler,
                  max_tokens: int, batch_size: int) -> list[list[int]]:
    """Each conversation (chat messages ending in a user turn), chat-framed
    with the generation prompt, plus the model's answer: prompt ids + answer
    ids, decoded `batch_size` sequences at a time through mlx-lm's
    BatchGenerator (one sequence at a time is bandwidth-idle on a MoE)."""
    from mlx_lm import batch_generate
    prompts = [[int(t) for t in tokenizer.apply_chat_template(
        c, add_generation_prompt=True, tokenize=True)] for c in conversations]
    out = batch_generate(model, tokenizer, prompts, max_tokens=max_tokens,
                         return_token_ids=True, sampler=sampler,
                         completion_batch_size=batch_size)
    return [p + list(map(int, a)) for p, a in zip(prompts, out.token_ids, strict=True)]


def generate_local(model, tok, todo: list[dict], out: Path, how: Sampling, batch_size: int,
                   log: Callable[[str], None]) -> None:
    """Answer `todo` with a loaded model, `batch_size` conversations at a
    time (`batch_answers`), appending one line per answer to `out`."""
    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler
    if how.seed >= 0:
        mx.random.seed(how.seed)
    sampler = make_sampler(temp=how.temp)
    with _answer_sink(out, len(todo), log) as put:
        for i in range(0, len(todo), batch_size):
            part = todo[i:i + batch_size]
            ids = batch_answers(model, tok, [r["messages"] for r in part], sampler,
                                how.max_tokens, batch_size)
            for r, t in zip(part, ids, strict=True):
                put({"id": r["id"], "category": r.get("category"),
                     "holdout": bool(r.get("holdout")), "tokens": t})


def _answers(path: Path) -> list[dict]:
    """A generate file's answers; a torn line is a refusal that says why."""
    try:
        return read_jsonl(path, strict=True)
    except ValueError as e:
        raise DistillError(f"{path} has a torn line (a generate run was killed while "
                           f"writing it); re-run the same `fit distill generate` to "
                           f"repair and finish it") from e


def warn_unanswered(path: Path, log: Callable[[str], None]) -> None:
    """Log how many of the prompt file's ids (this file's shard) the answer
    file lacks, from its record; nothing when it has no record."""
    rec_f = answer_record_path(path)
    if not rec_f.exists():
        return
    rec = read_json(rec_f)
    prompts = Path(rec["prompts"])
    if not prompts.exists() or sha256_file(prompts) != rec["prompts_sha256"]:
        log(f"WARNING: {prompts} moved or changed since {path} was written; unanswered "
            f"prompts not checked")
        return
    want = {r["id"] for r in read_jsonl(prompts, strict=True)
            if shard_of(r["id"], rec["shards"]) == rec["shard"]}
    missing = sorted(want - {r["id"] for r in _answers(path)})
    if missing:
        log(f"WARNING: {len(missing)} of {len(want)} prompts are unanswered in {path} "
            f"(e.g. {missing[:3]}); re-run `fit distill generate` to finish them")


def text_rows(path: Path, seq_len: int, holdout: bool, n_rows: int | None = None
              ) -> tuple[np.ndarray, int]:
    """Rows packed from a `generate` file's token lists (those whose holdout
    flag is `holdout`), in file order, each sequence whole before the next,
    the tail short of a full row dropped -> ([<= n_rows (all when None),
    seq_len] rows, possibly none, and the number of full rows the file
    holds)."""
    pool = [t for r in _answers(path) if bool(r.get("holdout")) == holdout
            for t in r["tokens"]]
    available = len(pool) // seq_len
    n = available if n_rows is None else min(n_rows, available)
    return np.array(pool[:n * seq_len], dtype=np.int32).reshape(n, seq_len), available
