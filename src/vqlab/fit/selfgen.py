"""Self-generated calibration text: a model sampling from bare seeds.

The one generator behind `fit reselect calibrate` (the ARTIFACT generates,
F68) and `fit distill targets` (the TEACHER generates). F69/F70: plain
temperature-1 sampling from one-word seeds beats steered seeds and a
corpus for calibration, and needs no external text.

Which model generates is the caller's choice; this module owns the seeds,
the sampling settings of record, the pool assembly, and batched answers to
a prompt file's conversations (`distill generate`).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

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
