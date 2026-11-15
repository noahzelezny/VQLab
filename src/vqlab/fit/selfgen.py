"""All calibration TEXT: a model sampling from bare seeds, and a model's
answers to a prompt file.

The one generator behind `fit reselect calibrate` (the ARTIFACT generates,
F68) and `fit distill targets` (the TEACHER generates). F69/F70: plain
temperature-1 sampling from one-word seeds beats steered seeds and a
corpus for calibration, and needs no external text.

Which model generates is the caller's choice; this module owns the seeds,
the sampling settings of record, reselect's one-at-a-time pool
(`generate_pool`), distill's batched, resumable self-generated text file
(`selfgen_text`, `--text`'s format, one line per sequence), and answers
to a prompt file's conversations (`distill generate`): continuously
batched here (`continuous_answers`, with the peak `memory_estimate` the
command guards before loading) or served by Knurlogic, split across
boxes by `shard_of`, and packed into training rows by `text_rows`.
Nothing here scores text: the teacher's top-k over it is fit/targets.py's.

An answer file carries a sidecar record (`<out>.json`, `answer_record`):
how it was sampled, by which model or endpoint, from which prompt file (by
sha256). A resume must match it, so one file never mixes two writers; and
`targets --text` reads it to warn about prompts left unanswered. A local
run that resumes notes under `runs` whether its text is the one an
unkilled run would have written (`resume_facts`: not when sampled).
"""
from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import time
import zlib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vqlab.core.artifacts.artifact import text_config
from vqlab.core.source import mem_estimate
from vqlab.fit.vq_train import DistillError
from vqlab.util.fs import GIB, read_json, read_jsonl, write_json_atomic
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


def read_seeds_file(path: Path) -> list[str]:
    """`--seeds-file`'s seeds, expanded: one per line, `<seed>\\t<weight>`
    repeating it `weight` (a positive int, default 1) times in place; blank
    lines and `#` comments skipped. An empty list is refused."""
    seeds: list[str] = []
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        seed, _, weight = line.partition("\t")
        try:
            k = int(weight) if weight.strip() else 1
        except ValueError:
            k = 0
        if k < 1 or not seed.strip():
            raise DistillError(f"{path}:{n}: want '<seed>' or '<seed>\\t<positive int>', "
                               f"got {line!r}")
        seeds += [seed.strip()] * k
    if not seeds:
        raise DistillError(f"{path} holds no seeds")
    return seeds


def prompts_for(tok, seeds: str, seeds_file: Path | None = None, framing: str = "raw"
                ) -> tuple[list, list[str]]:
    """(prompts, their names) for `--seeds` / `--seeds-file`: `text` = the 20
    one-word seeds; `builtin` adds a bare BOS and an empty chat turn where the
    tokenizer has them (raw and chat-framed generations both). A seeds file
    replaces both (`read_seeds_file`). `framing` = `raw` uses each seed as a
    text prefix; `chat` sends it as a user turn through the chat template."""
    names = read_seeds_file(seeds_file) if seeds_file is not None else list(SEEDS)
    prompts: list = list(names)
    if framing == "chat":
        prompts = [[int(t) for t in tok.apply_chat_template(
            [{"role": "user", "content": s}], add_generation_prompt=True, tokenize=True)]
            for s in names]
    if seeds_file is None and seeds == "builtin":
        for name, ids in bare_prompts(tok).items():
            prompts.append(ids)
            names.append(f"<{name}>")
    return prompts, names


SELFGEN_TEXT = "selfgen.jsonl"    # a split's self-generated text, `--text`'s format


def _seed_ids(tok, prompt: str | list[int]) -> list[int]:
    """A seed's prompt ids: a text seed encoded, a token prompt as is."""
    return [int(t) for t in (tok.encode(prompt) if isinstance(prompt, str) else prompt)]


def selfgen_text(model, tok, prompts: Sequence[str | list[int]], out: Path, n_tokens: int,
                 gen_seed: int, temp: float, max_per_seed: int, batch_size: int,
                 log: Callable[[str], None]) -> None:
    """Self-generate into `out` (one `--text`-format line per sequence:
    seed ids + sampled ids) until it holds >= n_tokens, `batch_size`
    sequences at a time through `batch_continue`. Sequence j continues
    prompts[j % len(prompts)]; batch b is sampled under gen_seed + b, so a
    killed run resumes from the lines on disk and writes what an unkilled
    run would have (the caller's `check_answer_record` keeps one writer)."""
    import mlx.core as mx
    if not prompts:
        raise ValueError("no prompts to generate from")
    drop_torn_tail(out)
    done = read_answers(out) if Path(out).exists() else []
    n, have = len(done), sum(len(r["tokens"]) for r in done)
    sampler = Sampling(max_per_seed, temp, gen_seed).sampler()
    estimate = max(n, -(-n_tokens // max_per_seed))
    with _answer_sink(out, estimate, log, "generated", "sequences", n, have) as put:
        j = n - n % batch_size       # the first batch not whole on disk
        while have < n_tokens:
            if gen_seed >= 0:
                mx.random.seed((gen_seed + j // batch_size) & SEED_MASK)
            ids = batch_continue(model, tok, [_seed_ids(tok, prompts[(j + i) % len(prompts)])
                                              for i in range(batch_size)],
                                 sampler, max_per_seed, batch_size)
            for t in ids[n - j:]:
                if not t:
                    raise RuntimeError("a seed contributed no tokens")
                put({"id": f"selfgen-{n}", "category": None, "holdout": False, "tokens": t})
                n, have = n + 1, have + len(t)
            j += batch_size


# ---------------------------------------------------------------- answers
# a 16k-token answer in a 32-wide batch decodes at ~10 tok/s per row
ANSWER_TIMEOUT_S = 4 * 3600
# one-off prompts: a finished request keeps nothing in Knurlogic's prompt
# cache beyond its system prompt, so 1,700 of them do not churn it
NO_CACHE_KEEP = {"X-Cache-Keep": "none"}
SEED_MASK = 0x7FFFFFFF     # a request seed is a non-negative 31-bit int
# local generation: memory checked every this many decode steps (~3 s at the
# ~10 tok/s per row ANSWER_TIMEOUT_S is sized from)
CHECK_EVERY_STEPS = 32
# A BatchGenerator's Metal buffer count grows with its lifetime: the 27B at
# batch 16 died in metal::malloc ("Resource limit (499000) exceeded", a
# buffer COUNT, at 58 GiB in use) ~40 min into one generator, twice, and
# emptying the buffer cache every 256 steps did not stop it (F217). F215's
# fixed batches, a fresh generator per batch, never hit it. So a generator
# lives RECYCLE_AFTER_STEPS decode steps, then its live sequences MOVE to a
# fresh one (each one's own extracted cache, its sampled-but-unfed next
# token as the prompt), so no slot idles through a drain. A drain instead
# (F217's first fix) left a 96 GB box at ~64 answer tok/s against a ~150 ceiling.
RECYCLE_AFTER_STEPS = 4096
PREFILL_BATCH = 8          # mlx-lm BatchGenerator's prefill_batch_size default
# mlx-lm releases whose BatchGenerator internals `_prefilling` and `_moved`
# read were tested (test_selfgen.py's recycle tests); any other is refused
BATCH_INTERNALS_MLX_LM = ("0.32.",)


def check_batch_internals(version: str | None) -> None:
    """Refuse an mlx-lm (`version`; None: not installed) whose BatchGenerator
    internals continuous_answers reads were never tested: a moved private
    attribute would otherwise fail mid-run, or recycle sequences wrongly."""
    if not (version and version.startswith(BATCH_INTERNALS_MLX_LM)):
        raise DistillError(f"mlx-lm {version} is untested with continuous_answers' "
                           f"BatchGenerator internals (tested: "
                           f"{', '.join(v + 'x' for v in BATCH_INTERNALS_MLX_LM)}); "
                           f"run the recycle tests in test_selfgen.py on it, then add it")


# a budgeted generator starts at most one prompt every this many decode
# steps (one at once when nothing is live). It only de-synchronises the
# sequences, so their finishes, refills and prefills spread out instead of
# arriving together; it does not lower the priced peak (the padded batch
# follows its oldest row, and CACHE_COPIES still holds)
ADMIT_GAP_STEPS = 16


@dataclass
class Admission:
    """When a generator may start a waiting prompt, which live answers run
    apart, and what its run peaked at. With `budget_bytes` (`--kv-budget`),
    a prompt starts only when the caches' projected peak still fits:
    cache_peak_bytes over every live sequence and the new one, plus the
    caches held apart (`held`, mem_estimate.held_cache_bytes). Each is
    projected (`project`) at its own prompt + max tokens, or with
    `reserve_tokens` (`--kv-reserve-tokens`) at its current length plus that
    reserve (never past its cap). The full cap is the conservative
    projection: mlx-lm pads every row of the batch cache to the longest, so
    the oldest live sequence sets every row's length. But answers are
    heavy-tailed (the 27B's mostly end at 1-9k under a 32k cap), so pricing
    every one at its cap runs half the slots that fit.

    A reserve alone cannot shrink a batch already admitted, and survivors
    are exactly the long answers, so the budget is a HARD cap, enforced
    every step: when the live caches at their CURRENT lengths price past it
    (`over`, counted in `over_budget_steps`), the generator recycles at
    once (forced_recycles) and continuous_answers sets the longest live
    sequences apart until the rest fits, which also ends the rest's padding
    to their length. The memory watchdog is NOT this backstop (a pressure
    level can arrive after Metal's working set is already exceeded).
    `isolate_tokens` (`--isolate-tokens`): at any recycle, live sequences
    longer than this are set apart too. A set-apart sequence waits with its
    cache held (priced unpadded); the held ones run as batches of their own,
    each taken in order while it fits priced at prompt + its whole cap
    (`held_batch`), as soon as nothing is live, no prompt is left, or the
    held ones alone fill the budget.

    `gap_steps` staggers starts (0: every free slot at once, the unbudgeted
    path). `--batch-size` stays the upper bound on live sequences. Prompts
    start in file order: when the head of the queue does not fit, it waits
    and no shorter prompt behind it is let past. None of this changes what
    a sequence is conditioned on, only the schedule; tiny CPU models give
    the same greedy text under every schedule (test_selfgen.py), but a
    sequence's batch neighbours and a moved cache's re-insertion can change
    its float rounding on a real model (F87: batch composition shifts
    loglikelihoods), so greedy text at 27B is the same recipe, not
    guaranteed the same ids."""
    cfg: dict | None = None             # the arch config pricing the budget
    budget_bytes: int | None = None     # None: --batch-size alone decides
    gap_steps: int = 0
    reserve_tokens: int | None = None   # None: project every sequence at its cap
    isolate_tokens: int | None = None   # None: no sequence leaves its batch
    held: list[int] = dataclasses.field(default_factory=list)  # lengths held apart
    peak_live_tokens: int = 0           # the most tokens live sequences held at once
    peak_live_sequences: int = 0
    admissions: int = 0                 # prompts started
    isolations: int = 0                 # sequences moved apart at a recycle
    over_budget_steps: int = 0          # steps whose live caches priced past the budget
    forced_recycles: int = 0            # recycles an over-budget step forced

    def project(self, current: int, final: int) -> int:
        """The length a sequence now `current` long, capped at `final`, is
        priced at."""
        if self.reserve_tokens is None:
            return final
        return min(current + self.reserve_tokens, final)

    def priced(self, lengths: Sequence[int]) -> int:
        """Bytes live sequences of `lengths` cost with the held caches."""
        return (cache_peak_bytes(self.cfg, lengths)
                + mem_estimate.held_cache_bytes(self.cfg, self.held))

    def fits(self, projected: Sequence[int]) -> bool:
        """Whether live sequences of `projected` lengths fit the budget."""
        return self.budget_bytes is None or self.priced(projected) <= self.budget_bytes

    def note(self, live_tokens: int, live_sequences: int,
             current: Sequence[int] = ()) -> bool:
        """Keep the peaks one decode step reached -> whether its live
        sequences, at their `current` lengths, priced past the budget
        (counted; the generator then recycles)."""
        self.peak_live_tokens = max(self.peak_live_tokens, live_tokens)
        self.peak_live_sequences = max(self.peak_live_sequences, live_sequences)
        over = bool(current) and not self.fits(current)
        self.over_budget_steps += over
        return over

    def held_batch(self, finals: Sequence[int], batch_size: int) -> int:
        """How many of the held sequences (their whole `finals`, prompt +
        cap, in order) the next held batch takes: while the batch at its
        finals plus the rest still held fits, at most `batch_size`, and at
        least one (a sequence that fits nowhere still has to finish)."""
        n = 1
        while n < min(len(finals), batch_size):
            rest, self.held = self.held, list(finals[n + 1:])
            ok = self.fits(finals[:n + 1])
            self.held = rest
            if not ok:
                break
            n += 1
        return n

    def record(self) -> dict:
        """A run entry's admission facts (note_answer_run)."""
        gib = None if self.budget_bytes is None else round(self.budget_bytes / GIB, 2)
        return {"kv_budget_gib": gib, "admit_gap_steps": self.gap_steps,
                "kv_reserve_tokens": self.reserve_tokens,
                "isolate_tokens": self.isolate_tokens,
                "peak_live_tokens": self.peak_live_tokens,
                "peak_live_sequences": self.peak_live_sequences,
                "admissions": self.admissions, "isolations": self.isolations,
                "over_budget_steps": self.over_budget_steps,
                "forced_recycles": self.forced_recycles}


BATCHING = "continuous"    # answer records name it: refill as sequences finish


@dataclass(frozen=True)
class Sampling:
    """How an answer is sampled (`distill generate`'s and `score gen-evals`'
    flags). The filters' zeros are mlx-lm make_sampler's own "off", so a
    record written before they existed reads as these defaults."""
    max_tokens: int
    temp: float
    seed: int             # -1: unseeded
    effort: str = "auto"  # reasoning_effort, served answers only
    top_p: float = 0.0    # nucleus mass kept; 0 = off
    top_k: int = 0        # most likely tokens kept; 0 = off
    min_p: float = 0.0    # floor relative to the top token's probability; 0 = off
    preset: str | None = None  # the --sampling name these values expand, for the reader

    def sampler(self):
        """The one mlx-lm sampler these settings name (every local answer)."""
        from mlx_lm.sample_utils import make_sampler
        return make_sampler(temp=self.temp, top_p=self.top_p, min_p=self.min_p,
                            top_k=self.top_k)

    def request_fields(self) -> dict:
        """The OpenAI-style request fields for a served answer: the
        temperature, and each filter only when it is on (an unfiltered
        request stays the request it always was)."""
        on = {k: v for k, v in dataclasses.asdict(self).items()
              if k in FILTERS_OFF and v != FILTERS_OFF[k]}
        return {"temperature": self.temp, **on}


# the filters' "off" values (mlx-lm make_sampler's defaults)
FILTERS_OFF: dict[str, float] = {"top_p": 0.0, "top_k": 0, "min_p": 0.0}


# named --sampling presets, expanded into the flags (and recorded expanded).
# qwen-thinking: Qwen3's documented thinking-mode recommendation
# (Temperature=0.6, TopP=0.95, TopK=20, MinP=0; Qwen3 model cards,
# "Best Practices"); greedy decoding is advised against in thinking mode.
SAMPLING_PRESETS: dict[str, dict] = {
    "qwen-thinking": {"temp": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
}


def add_sampling_args(p, temp: float) -> None:
    """--temp/--top-p/--top-k/--min-p/--sampling/--seed on `p` (`temp`: the
    command's default, named in the help); read back with `sampling_of`."""
    p.add_argument("--temp", type=float, default=None,
                   help=f"sampling temperature (default {temp}; 0 = greedy)")
    p.add_argument("--top-p", type=float, default=None, help="nucleus mass kept (0 = off)")
    p.add_argument("--top-k", type=int, default=None, help="most likely tokens kept (0 = off)")
    p.add_argument("--min-p", type=float, default=None,
                   help="drop tokens below this fraction of the top one's probability (0 = off)")
    p.add_argument("--sampling", choices=sorted(SAMPLING_PRESETS), default=None,
                   help="a named preset of the four above (explicit flags override it); "
                        "qwen-thinking = temp 0.6, top_p 0.95, top_k 20")
    p.add_argument("--seed", type=int, default=1234, help="sampling seed; -1 = unseeded")


def sampling_of(a, temp: float) -> Sampling:
    """`add_sampling_args`' flags as one Sampling: the preset expanded, then
    any explicit flag over it, then the command's defaults (`temp`)."""
    base = {"temp": temp, **FILTERS_OFF,
            **SAMPLING_PRESETS.get(a.sampling or "", {})}
    given = {k: getattr(a, k) for k in base if getattr(a, k) is not None}
    return Sampling(a.max_tokens, seed=a.seed, effort=a.effort, preset=a.sampling,
                    **{**base, **given})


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
    /v1/chat/completions, thinking at `how.effort`, its loop guard on so a
    repeating think block is nudged rather than run to the cap): the prompt rendered here
    with the artifact's own template and the thinking switch the server
    reports it applied, plus the completion's token ids from logprobs
    (thinking, a forced think-end and the end token included)."""
    from vqlab.core.box import knurlogic_client as kc
    doc = {"model": served, "messages": row["messages"], "max_tokens": how.max_tokens,
           **how.request_fields(), "logprobs": True, "reasoning_effort": how.effort,
           "reasoning_loop": True}
    if how.seed >= 0:
        doc["seed"] = request_seed(how.seed, row["id"])
    resp = kc.post(endpoint, doc, timeout=ANSWER_TIMEOUT_S, headers=NO_CACHE_KEEP)
    choice = resp["choices"][0]
    thinking = (resp.get("usage") or {}).get("knurlogic", {}).get("thinking") or {}
    prompt = tok.apply_chat_template(row["messages"], add_generation_prompt=True,
                                     tokenize=True,
                                     enable_thinking=thinking.get("applied", "on") != "off")
    done = [int(x["id"]) for x in choice["logprobs"]["content"]]
    finish = choice.get("finish_reason")
    return {**answer_row(tok, row, prompt, done, STOP_LENGTH if finish == "length"
                         else STOP_EOS), "finish": finish, "thinking": thinking}


# why an answer ended (its record's `stop`): the model's end token, or the cap
STOP_EOS, STOP_LENGTH = "eos", "length"


def answer_row(tok, row: dict, prompt: Sequence[int], answer: Sequence[int],
               stop: str) -> dict:
    """One answered conversation as `generate` stores it: the prompt's id,
    category and holdout flag, the writer-template ids of prompt + answer
    (`tokens`, `prompt_tokens` of them the prompt), the conversation itself
    (`messages`, `answer` text), so a later step can re-render it under
    another model's template (targets --student-template), and why it
    ended (`stop`: STOP_EOS, or STOP_LENGTH at its cap, so a consumer can
    leave unfinished answers out)."""
    return {"id": row["id"], "category": row.get("category"),
            "holdout": bool(row.get("holdout")),
            "tokens": [int(t) for t in prompt] + [int(t) for t in answer],
            "prompt_tokens": len(prompt), "messages": row["messages"],
            "answer": tok.decode([int(t) for t in answer]), "stop": stop}


def stop_of(rec: dict, cap: int | None) -> str | None:
    """Why `rec` ended: its `stop`, else (a record written before `stop`
    existed) a served answer's `finish`, else its answer length against
    `cap`, its file's --max-tokens (a local answer drops its EOS, so one
    that ended on EOS is shorter than the cap); None when nothing says."""
    if "stop" in rec:
        return rec["stop"]
    if rec.get("finish") is not None:
        return STOP_LENGTH if rec["finish"] == "length" else STOP_EOS
    if cap is None:
        return None
    return STOP_LENGTH if len(rec["tokens"]) - rec["prompt_tokens"] >= cap else STOP_EOS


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
            "shard": shard, "shards": shards, "batching": BATCHING}


def note_answer_run(out: Path, run: dict, replace_last: bool = False) -> None:
    """Append one run's own facts (its memory guard: estimate, limit,
    `--force-memory`, thermal pauses) to `out`'s record under `runs`, or
    with `replace_last` rewrite the entry this run appended (its facts as
    they stand once the run ends); never compared on a resume, since each
    attempt sees different free memory."""
    f = answer_record_path(out)
    rec = read_json(f)
    runs = rec.get("runs", [])
    write_json_atomic(f, {**rec, "runs": [*(runs[:-1] if replace_last else runs), run]})


def resume_facts(how: Sampling, answered: int) -> dict:
    """What a local `generate` run notes about resuming (its `runs` entry):
    with `answered` answers already on disk, a sampled run (temp > 0)
    draws the rest from an RNG state, and beside batch neighbours, an
    unkilled run would not have, so its text differs from an unkilled
    run's (still a valid sample of the same recipe); greedy text does not."""
    if not answered:
        return {}
    return {"resumed_after": answered, "same_text_as_unkilled": how.temp == 0}


def recorded_sampling(record: dict) -> dict:
    """An answer record's `sampling` block as an identity: a record from
    before the filters reads as them off, and the preset's name is left out
    (its values are what decide the text)."""
    return {k: v for k, v in {**FILTERS_OFF, **record.get("sampling", {})}.items()
            if k != "preset"}


# what names the writer of an answer file's text (answer_record, plus generate's --tuned)
WRITER_KEYS = ("model", "tuned")
# what decides a continued answer's distribution (max_tokens only caps it)
DISTRIBUTION_KEYS = ("temp", "top_p", "top_k", "min_p", "effort")


def check_continuable(src: Path, how: Sampling, writer: dict | None = None) -> None:
    """Refuse continuing `src`'s answers under sampling other than they were
    drawn at: a continuation is a draw from the source's distribution only
    when every DISTRIBUTION_KEYS value matches (greedy both: the filters
    cannot move an argmax, so only the temperature is compared), and by
    the writer that drew them: `writer`'s WRITER_KEYS (this run's answer
    record) against the source's (`tuned` absent: untuned; `model` absent:
    a record from before it was kept, not compared)."""
    f = answer_record_path(src)
    if not f.exists():
        raise DistillError(f"{src} has no record ({f}): its sampling is unknown, so a "
                           "continuation cannot be a draw from it")
    rec = read_json(f)
    diff = [k for k in WRITER_KEYS if writer is not None and (k in rec or k == "tuned")
            and rec.get(k) != writer.get(k)]
    if diff:
        raise DistillError(f"{src} was written with "
                           f"{', '.join(f'{k}={rec.get(k)}' for k in diff)}; continue it "
                           f"under the same writer (this run: "
                           f"{', '.join(f'{k}={writer.get(k)}' for k in diff)})")
    was, now = recorded_sampling(rec), dataclasses.asdict(how)
    keys = ("temp",) if was.get("temp") == 0 and how.temp == 0 else DISTRIBUTION_KEYS
    diff = [k for k in keys if was.get(k) != now[k]]
    if diff:
        raise DistillError(f"{src} was sampled with "
                           f"{', '.join(f'{k}={was.get(k)}' for k in diff)}; continue it "
                           f"under the same sampling (this run: "
                           f"{', '.join(f'{k}={now[k]}' for k in diff)})")


def check_answer_record(out: Path, record: dict) -> None:
    """Write `out`'s record, or refuse a resume whose record differs (the
    file would mix two writers), naming the keys."""
    f = answer_record_path(out)
    if f.exists() and Path(out).exists():
        old = read_json(f)
        if "sampling" in old:
            old = {**old, "sampling": recorded_sampling(old)}
        new = {**record, "sampling": recorded_sampling(record)}
        diff = sorted(k for k in new if old.get(k) != new[k])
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
def _answer_sink(out: Path, total: int, log: Callable[[str], None], verb: str = "answered",
                 noun: str = "prompts", done: int = 0, n_tok: int = 0
                 ) -> Iterator[Callable[[dict], None]]:
    """put(record): appended to `out` as one flushed line, progress logged
    every 16 records, at `total` and at the end as `<verb> N/total <noun>, T tokens,
    X tok/s` (queue/eta.py reads it). `done`/`n_tok` are what a resumed
    file already holds; the rate counts this run's tokens only."""
    t0, fresh, logged = time.monotonic(), 0, done

    def report() -> None:
        nonlocal logged
        rate = fresh / max(time.monotonic() - t0, 1e-9)
        log(f"  {verb} {done}/{total} {noun}, {n_tok} tokens, {rate:.1f} tok/s")
        logged = done

    with Path(out).open("a") as f:
        def put(rec: dict) -> None:
            nonlocal done, n_tok, fresh
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done, n_tok, fresh = done + 1, n_tok + len(rec["tokens"]), fresh + len(rec["tokens"])
            if done % 16 == 0 or done == total:
                report()
        yield put
    if done != logged:
        report()


def generate_served(endpoint: str, served: str, tok, todo: list[dict], out: Path,
                    how: Sampling, concurrency: int, log: Callable[[str], None]) -> None:
    """`concurrency` requests in flight (the server batches them), each line
    appended to `out` as its answer lands."""
    with _answer_sink(out, len(todo), log) as put, ThreadPoolExecutor(concurrency) as pool:
        futs = [pool.submit(served_answer, endpoint, served, tok, r, how) for r in todo]
        for fut in as_completed(futs):
            put(fut.result())


def batch_continue(model, tokenizer, prompts: Sequence[list[int]], sampler,
                   max_tokens: int, batch_size: int) -> list[list[int]]:
    """Each prompt's ids plus the model's continuation of it, decoded
    `batch_size` sequences at a time (`continuous_answers`, collected back
    into prompt order)."""
    out: list[list[int]] = [[] for _ in prompts]
    for i, ids in continuous_answers(model, tokenizer, prompts, sampler, max_tokens,
                                     batch_size):
        out[i] = ids
    return out


@dataclass
class _Live:
    """A sequence moving between generators: its prompt index, its answer
    ids (the last one sampled but not yet fed: the next generator's prompt)
    and its cache (the prompt and every answer id but the last)."""
    index: int
    answer: list[int]
    cache: list


def continuous_answers(model, tokenizer, prompts: Sequence[list[int]], sampler,
                       max_tokens: int | Sequence[int], batch_size: int,
                       check: Callable[[], None] | None = None,
                       admission: Admission | None = None
                       ) -> Iterator[tuple[int, list[int]]]:
    """(index into `prompts`, its ids plus the continuation) as each sequence
    finishes, `batch_size` live sequences at a time through an mlx-lm
    BatchGenerator: a finished sequence's rows leave the batch's caches and
    the next prompt is admitted, so memory follows the live sequences, not
    the longest answer of a fixed batch. `max_tokens` caps every
    continuation, or each prompt's own (one per prompt: a continued answer's
    room left under its total cap). Every RECYCLE_AFTER_STEPS steps the
    live sequences move to a fresh generator (its buffer count grows with
    its lifetime). An EOS ends a sequence and is not kept, as batch_generate
    does. `check()` runs every CHECK_EVERY_STEPS decode steps
    (memory.watchdog: it raises, and the answers already yielded stand).
    `admission` (default: every free slot at once, no budget) decides when
    a waiting prompt starts and which live sequences a recycle sets apart
    (`isolate_tokens`: they wait, cache held, and run as their own batch
    once nothing else is live or waiting), and keeps the run's peaks; it
    changes only the schedule (greedy answers are the same on the tiny CPU
    models; on a real model a schedule can move float rounding, as the
    Admission docstring says). An mlx-lm outside
    BATCH_INTERNALS_MLX_LM is refused first."""
    import mlx.core as mx

    from vqlab.family import version_stamp
    check_batch_internals(version_stamp.versions()["mlx_lm"])
    admission = admission if admission is not None else Admission()
    caps = ([max_tokens] * len(prompts) if isinstance(max_tokens, int)
            else [int(c) for c in max_tokens])
    if len(caps) != len(prompts) or min(caps, default=1) < 1:
        raise DistillError(f"{len(caps)} caps for {len(prompts)} prompts, each must be >= 1")
    todo = collections.deque(range(len(prompts)))
    moving: list[_Live] = []
    held: list[_Live] = []

    def length(m: _Live) -> int:
        return len(prompts[m.index]) + len(m.answer)

    def final(m: _Live) -> int:
        return len(prompts[m.index]) + caps[m.index]
    while todo or moving or held:
        queue = todo
        if held:
            fills = admission.held_batch([final(m) for m in held], batch_size) < len(held)
            if not moving or not todo or fills:     # a held batch, no prompt joins it
                held += moving
                n = admission.held_batch([final(m) for m in held], batch_size)
                moving, held, queue = held[:n], held[n:], collections.deque()
        admission.held = [length(m) for m in held]
        moving = yield from _one_generator(model, tokenizer, prompts, queue, moving, sampler,
                                           caps, batch_size, check, admission)
        moving, apart = _set_apart(moving, length, admission, bool(todo or held))
        held += apart
        mx.clear_cache()


def _set_apart(moving: list[_Live], length: Callable[[_Live], int], admission: Admission,
               others: bool) -> tuple[list[_Live], list[_Live]]:
    """A recycle's live sequences -> (the ones that stay in the batch, the
    ones set apart): longer than `admission.isolate_tokens` (when `others`
    are waiting or some stay; else they ARE the batch), then the longest
    until the rest at its current lengths fits the budget beside the held
    caches (the hard cap; one always stays)."""
    iso = admission.isolate_tokens
    out = {k for k, m in enumerate(moving) if iso is not None and length(m) > iso}
    if out and not (others or len(out) < len(moving)):
        out = set()
    stay = sorted((k for k in range(len(moving)) if k not in out),
                  key=lambda k: length(moving[k]))
    held = list(admission.held)
    while len(stay) > 1:
        admission.held = held + [length(moving[k]) for k in out]
        if admission.fits([length(moving[k]) for k in stay]):
            break
        out.add(stay.pop())
    admission.held = held
    admission.isolations += len(out)
    return ([m for k, m in enumerate(moving) if k not in out],
            [m for k, m in enumerate(moving) if k in out])


def _one_generator(model, tokenizer, prompts: Sequence[list[int]], todo: collections.deque,
                   moving: list[_Live], sampler, caps: Sequence[int], batch_size: int,
                   check: Callable[[], None] | None, admission: Admission):
    """continuous_answers' one generator: the `moving` sequences resumed,
    prompts taken from `todo` as slots free and `admission` allows; after
    RECYCLE_AFTER_STEPS (once no prompt is mid-prefill) it stops and returns
    its live sequences."""
    from mlx_lm.generate import BatchGenerator
    gen = BatchGenerator(model, stop_tokens=[[t] for t in tokenizer.eos_token_ids],
                         sampler=sampler, max_tokens=max(caps),
                         completion_batch_size=batch_size,
                         prefill_batch_size=min(batch_size, PREFILL_BATCH))
    index: dict[int, int] = {}
    got: dict[int, list[int]] = {}

    last_admit = -admission.gap_steps

    def final(i: int) -> int:
        return len(prompts[i]) + caps[i]

    def admit(step: int) -> None:
        """Start waiting prompts while a slot is free, the gap has passed
        and the budget holds (one regardless when nothing is live)."""
        nonlocal last_admit
        take: list[int] = []
        projected = [admission.project(len(prompts[i]) + len(got[u]), final(i))
                     for u, i in index.items()]
        while todo and len(index) + len(take) < batch_size:
            new = admission.project(len(prompts[todo[0]]), final(todo[0]))
            if index or take:
                if admission.gap_steps and (take or step - last_admit < admission.gap_steps):
                    break
                if not admission.fits([*projected, new]):
                    break
            take.append(todo.popleft())
            projected.append(new)
        if take:
            last_admit = step
            admission.admissions += len(take)
            uids = gen.insert([list(prompts[i]) for i in take],
                              max_tokens=[caps[i] for i in take])
            for u, i in zip(uids, take, strict=True):
                index[u], got[u] = i, []
    try:
        _resume(gen, moving, prompts, caps, index, got)
        steps = 0
        admit(steps)
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason != "stop":
                    got[r.uid].append(int(r.token))
                if r.finish_reason is not None:
                    i = index.pop(r.uid)
                    yield i, [int(t) for t in prompts[i]] + got.pop(r.uid)
            steps += 1
            current = [len(prompts[i]) + len(got[u]) for u, i in index.items()]
            over = admission.note(sum(current), len(index), current) and len(index) > 1
            if check is not None and steps % CHECK_EVERY_STEPS == 0:
                check()
            if not over:
                admit(steps)
            if (steps >= RECYCLE_AFTER_STEPS or over) and not _prefilling(gen):
                admission.forced_recycles += over and steps < RECYCLE_AFTER_STEPS
                done, live = _moved(gen, index, got, set(tokenizer.eos_token_ids), caps)
                for i, answer in done:
                    yield i, [int(t) for t in prompts[i]] + answer
                return live
        return []
    finally:
        gen.close()


def _resume(gen, moving: list[_Live], prompts: Sequence[list[int]], caps: Sequence[int],
            index: dict[int, int], got: dict[int, list[int]]) -> None:
    """Insert the `moving` sequences into `gen` (each its own cache, its
    unfed next id as the prompt) and let go of them: `moving` is emptied
    and this frame ends, so once the generator merges a cache into its
    batch nothing else holds it (a reference left in the caller's frame
    kept every moved cache alive for the next generator's whole life)."""
    if not moving:
        return
    uids = gen.insert([m.answer[-1:] for m in moving],
                      max_tokens=[caps[m.index] - len(m.answer) for m in moving],
                      caches=[m.cache for m in moving],
                      all_tokens=[list(prompts[m.index]) + m.answer[:-1] for m in moving])
    for u, m in zip(uids, moving, strict=True):
        index[u], got[u] = m.index, m.answer
    moving.clear()


def _owned(cache) -> None:
    """Give an extracted cache arrays of its own, computed now. mlx-lm's
    extract slices the batch: an ArraysCache row is a view of the batch's
    recurrent state, and a KV row comes back as a view too when it has no
    padding and fills its 256-token steps (mx.contiguous returns a
    contiguous slice as is), so the extracted row would keep the WHOLE old
    batch's buffer alive. `x * 1` is an elementwise op, so it writes a new
    buffer, and it is exact (it keeps -0 and NaN bits)."""
    import mlx.core as mx
    from mlx.utils import tree_map
    state = tree_map(lambda x: x * 1 if isinstance(x, mx.array) else x, cache.state)
    mx.eval(state_arrays(state))
    cache.state = state


def state_arrays(state) -> list:
    """Every array in a cache's `state` (its None slots skipped)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    return [x for _, x in tree_flatten(state) if isinstance(x, mx.array)]


def _prefilling(gen) -> bool:
    """A prompt is queued or mid-prefill (it cannot move yet). This and
    `_moved` read mlx-lm BatchGenerator internals (no public API exposes a
    live sequence's unfed next id); BATCH_INTERNALS_MLX_LM names the tested
    mlx-lm releases (continuous_answers refuses any other), and the recycle
    tests in test_selfgen.py fail if those internals move."""
    return bool(gen._unprocessed_sequences) or len(gen._prompt_batch) > 0


def _moved(gen, index: dict[int, int], got: dict[int, list[int]], eos: set[int],
           caps: Sequence[int]) -> tuple[list[tuple[int, list[int]]], list[_Live]]:
    """The generator's live sequences with their own extracted caches and the
    next id each sampled (mlx-lm's GenerationBatch keeps it unfed) ->
    (sequences that id finishes: EOS or their length cap, as (prompt index,
    answer)), (the rest, to move)."""
    batch = gen._generation_batch
    if not len(batch):
        return [], []
    nxt = batch._next_tokens.tolist()
    caches = gen.extract_cache(list(batch.uids))
    done, live = [], []
    for k, u in enumerate(batch.uids):
        t, answer = int(nxt[k]), got[u]
        if t in eos:
            done.append((index[u], answer))
        elif len(answer) + 1 >= caps[index[u]]:
            done.append((index[u], [*answer, t]))
        else:
            for c in caches[u][0]:
                _owned(c)       # so the old batch's buffers go with its generator
            live.append(_Live(index[u], [*answer, t], caches[u][0]))
    return done, live


@dataclass(frozen=True)
class Job:
    """One answer to write: its prompt row (id, messages, category,
    holdout), the rendered prompt ids, the answer ids already written (a
    continued answer's; empty for a fresh one) and the fields its record
    adds (a continuation's provenance)."""
    row: dict
    prompt: list[int]
    before: list[int] = dataclasses.field(default_factory=list)
    extra: dict = dataclasses.field(default_factory=dict)


def fresh_jobs(tok, rows: Sequence[dict]) -> list[Job]:
    """A prompt file's rows to answer from scratch."""
    return [Job(r, chat_prompt(tok, r["messages"])) for r in rows]


# a continued answer's seed rule (its record's `seed_rule`)
CONTINUED_SEED_RULE = ("--seed seeds one RNG stream over the whole batch, as a fresh run, "
                       "so sampled text is a valid draw at the same temperature, not "
                       "reproducible row by row; greedy text is the uncapped run's in exact "
                       "arithmetic, but the prefix's KV is rebuilt by prefill rather than "
                       "decode and batch neighbours differ (F87), so at scale a greedy "
                       "continuation can part from the uncapped ids")


def continuation(src: Path, cap: int) -> tuple[list[dict], list[Job]]:
    """An answer file's answers for `generate --continue-capped`: (the ones
    that ended on EOS, carried as they are with `stop` filled in), (the
    ones that hit their cap, as Jobs that resume from their own ids to a
    whole answer of `cap`, each record naming the file, its sha256 and row,
    the answer ids it had and the seed rule, CONTINUED_SEED_RULE, which
    also scopes the greedy claim). Continuing a sampled answer
    at the temperature it was drawn at is a draw from the same uncapped
    distribution: the prefix was sampled token by token, and the rest is
    sampled conditioned on it, exactly as an uncapped run draws it.
    Refused: a record nothing says the stop of, or a cap not above an
    answer's length."""
    src = Path(src)
    src_cap, sha = file_cap(src), sha256_file(src)
    finished: list[dict] = []
    jobs: list[Job] = []
    for row, r in enumerate(read_answers(src)):
        stop = stop_of(r, src_cap)
        if stop is None:
            raise DistillError(f"{src} row {row} has no `stop` and no record "
                               f"({answer_record_path(src)}) "
                               f"naming its cap: cannot tell whether it finished")
        before = r["tokens"][r["prompt_tokens"]:]
        if stop == STOP_EOS:
            finished.append({**r, "stop": stop})
        elif len(before) >= cap:
            raise DistillError(f"{src} row {row} already holds {len(before)} answer ids; "
                               f"--max-tokens {cap} (the whole answer's cap) must exceed it")
        else:
            jobs.append(Job(r, r["tokens"][:r["prompt_tokens"]], before, {
                "continued_from": {"file": str(src.resolve()), "sha256": sha, "row": row},
                "tokens_before": len(before), "seed_rule": CONTINUED_SEED_RULE}))
    return finished, jobs


def stamped_answers(path: Path) -> list[dict]:
    """An answer file's answers, each carrying its `stop` (stop_of against
    the file record's --max-tokens); one nothing says the stop of keeps
    none, and a consumer that needs it refuses the record."""
    cap = file_cap(path)
    return [r if (s := stop_of(r, cap)) is None else {**r, "stop": s}
            for r in read_answers(path)]


def finished_answers(path: Path) -> tuple[list[dict], list[dict]]:
    """An answer file's answers (`stamped_answers`) -> (the ones that did not
    stop at their cap, the ones that did); one nothing says the stop of is
    kept."""
    recs = stamped_answers(path)
    capped = [r for r in recs if r.get("stop") == STOP_LENGTH]
    return [r for r in recs if r.get("stop") != STOP_LENGTH], capped


def file_cap(path: Path) -> int | None:
    """The --max-tokens an answer file's record names (None: no record)."""
    rec_f = answer_record_path(path)
    return read_json(rec_f).get("sampling", {}).get("max_tokens") if rec_f.exists() else None


def append_answers(out: Path, recs: Sequence[dict]) -> None:
    """Append whole answer records to `out`, one flushed line each."""
    with Path(out).open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)


def generate_local(model, tok, todo: list[Job], out: Path, how: Sampling, batch_size: int,
                   log: Callable[[str], None], check: Callable[[], None] | None = None,
                   admission: Admission | None = None) -> None:
    """Write `todo` with a loaded model, `batch_size` live conversations at a
    time (`continuous_answers`, each from its prompt plus the answer it
    already has, until EOS or a whole answer of `how.max_tokens`),
    appending each answer to `out` as it finishes, so a pause (`check`
    raising memory.MemoryPressure) keeps every finished answer and a rerun
    resumes by id. `admission`: as continuous_answers."""
    import mlx.core as mx
    if how.seed >= 0:
        mx.random.seed(how.seed)
    prefixes = [[*j.prompt, *j.before] for j in todo]
    caps = [how.max_tokens - len(j.before) for j in todo]
    with _answer_sink(out, len(todo), log) as put:
        for i, ids in continuous_answers(model, tok, prefixes, how.sampler(),
                                         caps, batch_size, check, admission):
            j, answer = todo[i], ids[len(todo[i].prompt):]
            stop = STOP_LENGTH if len(answer) >= how.max_tokens else STOP_EOS
            put({**answer_row(tok, j.row, j.prompt, answer, stop), **j.extra})


def chat_prompt(tok, messages: list[dict], generation_prompt: bool = True) -> list[int]:
    """A conversation through `tok`'s chat template (with the generation
    prompt unless told not to), as ids; a tokenizer that returns a
    BatchEncoding is unwrapped."""
    got = tok.apply_chat_template(messages, add_generation_prompt=generation_prompt,
                                  tokenize=True)
    return [int(t) for t in (got["input_ids"] if hasattr(got, "keys") else got)]


# A generator's caches are briefly held twice, and not only at a recycle:
# every admission (BatchKVCache.extend pads and concatenates the batch with
# the new rows) and every finish (filter gathers the surviving rows) builds
# a new batch cache while the old one still exists, and a recycle holds the
# old batch beside its extracted copies, then those copies beside the next
# generator's merged batch. The 27B at batch 12 and 16384 tokens, priced at
# 66.5 GiB with one copy, died in BatchGenerator._step ("Insufficient
# Memory") ~35-40 min in, twice, the first recycle's time: the moved copies
# then also stayed alive through the whole next generator (since released,
# `_resume` / `_owned`).
CACHE_COPIES = 2


def memory_estimate(weights_bytes: int, cfg: dict, batch_size: int, prompt_tokens: int,
                    max_tokens: int, kv_budget: int | None = None) -> int:
    """Bytes `generate` peaks at: the weights, the batch's caches
    (`cache_peak_bytes`, `batch_size` sequences each as long as the longest
    prompt plus every answer token, or `kv_budget` bytes when the budget
    admits fewer) and one decode step's fp32 logits and logprobs. `cfg` is
    a config.json dict (a VLM's text_config is used)."""
    t = text_config(cfg)
    caches = cache_peak_bytes(t, [prompt_tokens + max_tokens] * batch_size)
    return (weights_bytes + (caches if kv_budget is None else min(caches, kv_budget))
            + mem_estimate.logits_bytes(batch_size, t["vocab_size"], copies=2))


# What the default KV budget leaves unspent below the room it is given,
# beyond ONE SEQUENCE's cache peak at the run's shape: memory the estimate
# does not price (the decode step's activations, a prefill chunk, sampling
# and mask buffers, the buffer cache between clears). NOT MEASURED: no clean
# peak of a long generate run exists yet (the batch-6 run that held ~26%
# of 96 GiB free predates the moved-cache release); replace it with the
# measured residue once a run records one.
UNPRICED_BYTES = 2 * GIB


def default_kv_budget(room: int, weights_bytes: int, cfg: dict, batch_size: int,
                      prompt_tokens: int, max_tokens: int) -> int:
    """`--kv-budget` when none is given: the `room` a job may use here
    (memory.usable_bytes) less the weights and the logits (kv_room) and a
    slack of one sequence's cache peak plus UNPRICED_BYTES, so the budget
    never spends to the guard's headroom; never less than one sequence of
    the longest prompt (a box too small then pauses at the guard instead of
    admitting nothing) nor more than the whole batch needs."""
    t = text_config(cfg)
    one = cache_peak_bytes(t, [prompt_tokens + max_tokens])
    whole = cache_peak_bytes(t, [prompt_tokens + max_tokens] * batch_size)
    spare = kv_room(room, weights_bytes, t, batch_size) - one - UNPRICED_BYTES
    return max(one, min(whole, spare))


def kv_room(room: int, weights_bytes: int, cfg: dict, batch_size: int) -> int:
    """What `room` bytes leave the caches beside the weights and the
    logits of `batch_size` sequences: the most a KV budget may be."""
    return room - weights_bytes - mem_estimate.logits_bytes(
        batch_size, text_config(cfg)["vocab_size"], copies=2)


def budget_slots(kv_budget: int, cfg: dict, batch_size: int, prompt_tokens: int,
                 max_tokens: int) -> int:
    """How many sequences of the longest prompt `kv_budget` holds at once,
    up to `batch_size` (0: not even one)."""
    t = text_config(cfg)
    return max((n for n in range(batch_size + 1)
                if cache_peak_bytes(t, [prompt_tokens + max_tokens] * n) <= kv_budget),
               default=0)


def cache_peak_bytes(cfg: dict, lengths: Sequence[int]) -> int:
    """The most a generator's caches take with sequences of `lengths` live:
    mlx-lm's padded batch cache (mem_estimate.batch_cache_bytes: every row
    as long as the longest, KV over the full-attention layers plus a
    hybrid's recurrent state), CACHE_COPIES times for the transient
    copy an admission, a finish or a recycle makes."""
    return CACHE_COPIES * mem_estimate.batch_cache_bytes(cfg, lengths)


def read_answers(path: Path) -> list[dict]:
    """A generate file's answers; a torn line is a refusal that says why."""
    try:
        return read_jsonl(path, strict=True)
    except ValueError as e:
        raise DistillError(f"{path} has a torn line (a generate run was killed while "
                           f"writing it); re-run the same `fit distill generate` to "
                           f"repair and finish it") from e


def warn_unanswered(path: Path, log: Callable[[str], None]) -> None:
    """Log how many of the prompt file's ids (this file's shard) the answer
    file lacks, from its record; nothing when it has no record or its record
    names no prompt file (a self-generated text file answers no prompts)."""
    rec_f = answer_record_path(path)
    if not rec_f.exists():
        return
    rec = read_json(rec_f)
    if "prompts" not in rec:
        return
    prompts = Path(rec["prompts"])
    if not prompts.exists() or sha256_file(prompts) != rec["prompts_sha256"]:
        log(f"WARNING: {prompts} moved or changed since {path} was written; unanswered "
            f"prompts not checked")
        return
    want = {r["id"] for r in read_jsonl(prompts, strict=True)
            if shard_of(r["id"], rec["shards"]) == rec["shard"]}
    missing = sorted(want - {r["id"] for r in read_answers(path)})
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
    pool = [t for r in read_answers(path) if bool(r.get("holdout")) == holdout
            for t in r["tokens"]]
    available = len(pool) // seq_len
    n = available if n_rows is None else min(n_rows, available)
    return np.array(pool[:n * seq_len], dtype=np.int32).reshape(n, seq_len), available
