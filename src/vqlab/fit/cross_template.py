"""Cross-template targets: a teacher scores a conversation under ITS chat
template, the student trains on the same conversation under ITS OWN.

`fit distill targets --text FILE --student-template DIR` (F215 did this by
hand). A `generate` record carries its messages, the writer-template ids
(`tokens`, the first `prompt_tokens` of them the prompt) and the answer.
The writer is the teacher (its own answers) or the student (on-policy: the
student's answers, graded by the teacher); the stored prompt must be one of
the two templates' renderings. The teacher scores `prompt_t + answer` under
its own template whoever wrote it; the student's row is `prompt_s + answer`,
the same answer ids after its own prompt. Two templates of one tokenizer
family share the vocabulary and merges, so the answer span is the SAME ids
in both rows:
`align` asserts it token by token (an id the two vocabularies spell
differently is a misaligned row, refused, never silently re-tokenized), and
the teacher's top-k at the position predicting answer token i is copied to
the student's position predicting it (`Rows.remap`).

END OF TURN. A locally generated answer is stored without the end-of-turn
id it stopped on (a served one carries it), so an answer that ended there
(`stop` eos) gets that id back unless it already ends on it (`ANSWER_END`):
the position predicting it is a target like any other, and the student
learns where the teacher stops. Without it no row ever trained the stop,
and both F217 LoRA runs (teacher- and student-written) began looping by
step 50 (HumanEval+ cap hits 1 -> 20-22). A capped answer keeps no end id:
it did not stop; a record whose stop nothing says (written before `stop`,
no file record naming its cap) is refused rather than trained either way.

MASK. Every other position (the prompt, the template's framing, the row's
padding) gets loss weight 0 (topk_cache.WEIGHTS). One conversation per row,
never packed with another, so no position sees a second conversation
through its context. At one row length (`build_rows`) a long answer is
truncated to it; under length buckets (`bucket_rows`, `targets --buckets`)
each conversation goes whole into the smallest bucket that holds it, and
one longer than the largest is dropped and counted, never clipped.

EXTRA IDS. Ids the teacher's tokenizer has that the student's spells
differently or lacks, plus any named (`drop_ids`; Qwen3.8's seven audio
ids 248070-76 are listed by Qwen3.6's tokenizer too, so they are named)
are dropped from the teacher's top-k as each batch is scored (logprob to
fp16's minimum: zero probability, so their mass falls into the rest of the
vocabulary) and their mass logged; a cache whose mean dropped mass passes
MAX_DROPPED_MASS is refused.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from vqlab.core.source import topk_cache
from vqlab.fit.selfgen import STOP_EOS, chat_prompt, stop_of
from vqlab.fit.vq_train import DistillError

log = logging.getLogger(__name__)

MAX_DROPPED_MASS = 1e-3     # the plan's refusal threshold, mean per answer position
MAX_REFUSED_FRAC = 0.02     # the plan's stop condition for misaligned rows
FP16_MIN = -65504.0         # a dropped id's logprob: exp() is exactly 0
PROMPT_FILLS = "the prompt fills the row"
ANSWER_END = "eos"          # the targets identity's answer_end: finished answers end on EOS


def drop_ids(teacher_tok, student_tok, also: Iterable[int] = ()) -> np.ndarray:
    """Teacher ids dropped from its top-k: those the student's vocabulary
    lacks or spells differently, plus `also` (ids both vocabularies list
    that the student never trained on, which no tokenizer can tell)."""
    sv = student_tok.get_vocab()
    lacks = {i for t, i in teacher_tok.get_vocab().items() if sv.get(t) != i}
    return np.array(sorted(lacks | set(also)), dtype=np.int32)


def generation_suffix(tok, messages: list[dict]) -> list[int]:
    """The ids the template appends to open the assistant turn (Qwen's
    `<|im_start|>assistant\\n<think>\\n`): what the answer continues."""
    full, bare = chat_prompt(tok, messages), chat_prompt(tok, messages, False)
    if full[:len(bare)] != bare:
        return full
    return full[len(bare):]


@dataclass(frozen=True)
class Aligned:
    """One conversation in both templates: the teacher's prompt ids, the
    student's, and the answer ids they share."""
    id: str
    teacher_prompt: list[int]
    student_prompt: list[int]
    answer: list[int]


def align(rec: dict, teacher_tok, student_tok) -> Aligned | str:
    """A `generate` record under both templates -> Aligned, or why it is
    refused: no messages (written before records carried them), a stored
    prompt neither template reproduces (the writer is the teacher or the
    student), the two templates opening the assistant turn differently
    (different thinking markup), or an answer id the two vocabularies spell
    differently (the end-of-turn id included: a finished answer ends on
    it, see END OF TURN), or no `stop` (selfgen.stamped_answers fills it
    from the file's cap)."""
    if "messages" not in rec or "prompt_tokens" not in rec:
        return "no messages/prompt_tokens (re-run generate)"
    stop = stop_of(rec, None)
    if stop is None:
        return "no stop: finished or capped unknown (re-run generate)"
    msgs, n = rec["messages"], int(rec["prompt_tokens"])
    pw, ans = [int(t) for t in rec["tokens"][:n]], [int(t) for t in rec["tokens"][n:]]
    eos = int(student_tok.eos_token_id)
    if stop == STOP_EOS and ans[-1:] != [eos]:
        ans.append(eos)
    pt, ps = chat_prompt(teacher_tok, msgs), chat_prompt(student_tok, msgs)
    if pw not in (pt, ps):
        return "neither template reproduces the stored prompt"
    if generation_suffix(teacher_tok, msgs) != generation_suffix(student_tok, msgs):
        return "the templates open the assistant turn differently"
    if (teacher_tok.convert_ids_to_tokens(ans) != student_tok.convert_ids_to_tokens(ans)):
        return "an answer id differs between the vocabularies"
    return Aligned(rec["id"], pt, ps, ans)


@dataclass
class Rows:
    """Teacher and student rows, one conversation each, and the student's
    loss weights; `spans[r]` = (teacher start, student start, n): row r's
    positions predicting its n answer tokens."""
    teacher: np.ndarray                  # [N, S] int32
    student: np.ndarray                  # [N, S] int32
    weights: np.ndarray                  # [N, S] float32
    spans: list[tuple[int, int, int]]
    refused: dict[str, int] = field(default_factory=dict)   # reason -> rows

    def remap(self, drop: np.ndarray) -> topk_cache.Transform:
        """A topk_cache.Transform: a teacher batch's top-k moved onto the
        student's positions (every other position: index 0 at FP16_MIN,
        weight 0), `drop` ids zeroed; sums the answer positions and the
        mass dropped there."""

        def transform(start: int, idx: mx.array, lp: mx.array):
            i, p = np.array(idx), np.array(lp)
            out_i, out_p = np.zeros_like(i), np.full_like(p, FP16_MIN)
            dropped = positions = 0.0
            for r in range(i.shape[0]):
                t0, s0, n = self.spans[start + r]
                ti, tp = i[r, t0:t0 + n], p[r, t0:t0 + n].copy()
                if len(drop):
                    hit = np.isin(ti, drop)
                    dropped += float((np.exp(tp.astype(np.float32)) * hit).sum())
                    tp[hit] = FP16_MIN
                out_i[r, s0:s0 + n], out_p[r, s0:s0 + n] = ti, tp
                positions += n
            return (mx.array(out_i), mx.array(out_p),
                    {"answer_positions": positions, "dropped_mass": dropped})
        return transform


def row_need(a: Aligned) -> int:
    """Row positions `a` needs whole: both prompts' predicting positions up
    to the longer one, then one per answer token (position p predicts
    token p+1, so the last token needs no position of its own). A row of
    exactly row_need positions therefore holds the conversation whole: its
    final answer token is a target, never an input, and is not stored."""
    return max(len(a.teacher_prompt), len(a.student_prompt)) - 1 + len(a.answer)


def _aligned(recs: Iterable[dict], teacher_tok, student_tok, refused: dict[str, int]
             ) -> Iterator[Aligned]:
    """The records that align, in file order; the others counted by reason."""
    for rec in recs:
        a = align(rec, teacher_tok, student_tok)
        if isinstance(a, str):
            refused[a] = refused.get(a, 0) + 1
            continue
        yield a


def _rows(kept: list[tuple[Aligned, int]], seq_len: int, pad_teacher: int,
          pad_student: int, refused: dict[str, int]) -> Rows:
    """Rows of `seq_len` from (conversation, answer tokens kept) pairs."""
    teacher, student, weights, spans = [], [], [], []
    for a, n in kept:
        # position p predicts token p+1: answer token i (row position
        # len(prompt) + i) is predicted at len(prompt) - 1 + i
        t0, s0 = len(a.teacher_prompt) - 1, len(a.student_prompt) - 1
        teacher.append(_padded(a.teacher_prompt + a.answer[:n], seq_len, pad_teacher))
        student.append(_padded(a.student_prompt + a.answer[:n], seq_len, pad_student))
        w = np.zeros(seq_len, np.float32)
        w[s0:s0 + n] = 1.0
        weights.append(w)
        spans.append((t0, s0, n))
    return Rows(_stack(teacher, seq_len, np.int32), _stack(student, seq_len, np.int32),
                _stack(weights, seq_len, np.float32), spans, refused)


def build_rows(recs: Iterable[dict], teacher_tok, student_tok, seq_len: int,
               pad_teacher: int, pad_student: int, n_rows: int | None = None) -> Rows:
    """One row per aligned conversation (in file order, up to `n_rows`),
    its answer truncated so both prompts and it fit `seq_len`. A
    conversation whose prompt alone fills the row is refused. (`bucket_rows`
    never truncates: it drops what does not fit.)"""
    refused: dict[str, int] = {}
    kept: list[tuple[Aligned, int]] = []
    for a in _aligned(recs, teacher_tok, student_tok, refused):
        n = min(len(a.answer), seq_len - (row_need(a) - len(a.answer)))
        if n <= 0:
            refused[PROMPT_FILLS] = refused.get(PROMPT_FILLS, 0) + 1
            continue
        kept.append((a, n))
        if n_rows is not None and len(kept) >= n_rows:
            break
    return _rows(kept, seq_len, pad_teacher, pad_student, refused)


@dataclass
class BucketedRows:
    """`bucket_rows`' result: each bucket's rows (every bucket, possibly
    empty), the refusals (misaligned: `check_refusals` rates them) and the
    conversations dropped whole for being longer than the largest bucket
    (the rule, not a refusal: never clipped, never rated)."""
    rows: dict[int, Rows]
    refused: dict[str, int]
    too_long: int
    longest_dropped: int        # the longest dropped conversation's row_need (0: none)

    @property
    def spans(self) -> list[tuple[int, int, int]]:
        return [s for r in self.rows.values() for s in r.spans]


def bucket_rows(recs: Iterable[dict], teacher_tok, student_tok, buckets: Sequence[int],
                pad_teacher: int, pad_student: int) -> BucketedRows:
    """Each aligned conversation (in file order) WHOLE in the smallest of
    `buckets` (ascending row lengths) that holds it (`row_need`); one
    longer than the largest is dropped and counted, never truncated."""
    refused: dict[str, int] = {}
    kept: dict[int, list[tuple[Aligned, int]]] = {b: [] for b in buckets}
    too_long = longest = 0
    for a in _aligned(recs, teacher_tok, student_tok, refused):
        need = row_need(a)
        fit = next((b for b in buckets if need <= b), None)
        if fit is None:
            too_long += 1
            longest = max(longest, need)
            continue
        kept[fit].append((a, len(a.answer)))
    return BucketedRows({b: _rows(k, b, pad_teacher, pad_student, {})
                         for b, k in kept.items()}, refused, too_long, longest)


def _stack(rows: list, seq_len: int, dtype) -> np.ndarray:
    return np.array(rows, dtype).reshape(len(rows), seq_len)


def _padded(ids: Sequence[int], seq_len: int, pad: int) -> list[int]:
    return list(ids[:seq_len]) + [pad] * max(0, seq_len - len(ids))


def check_refusals(rows: Rows, what: str) -> None:
    """Log the refused rows by reason; refuse the split when more than
    MAX_REFUSED_FRAC of its conversations were refused. The denominator is
    the conversations `build_rows` READ: with `n_rows` set it stops once
    that many rows are built, so the rate is over that prefix of the file,
    and the conversations after it are neither counted nor checked (a
    reader that needs a whole-file rate builds without `n_rows`). Under
    length buckets (`BucketedRows`) the conversations dropped for being
    longer than the largest bucket are in neither count: they aligned, and
    dropping them is the rule, not a refusal."""
    bad = sum(rows.refused.values())
    total = bad + len(rows.spans)
    for why, k in sorted(rows.refused.items()):
        log.warning("%s: %d rows refused: %s", what, k, why)
    if total and bad / total > MAX_REFUSED_FRAC:
        raise DistillError(f"{what}: {bad} of {total} conversations refused "
                           f"({bad / total:.1%} > {MAX_REFUSED_FRAC:.0%}): "
                           f"{rows.refused}")


def check_dropped(sums: dict[str, float], what: str) -> float:
    """The mean extra-id mass per answer position (logged); refused above
    MAX_DROPPED_MASS."""
    mass = sums.get("dropped_mass", 0.0) / max(1.0, sums.get("answer_positions", 0.0))
    log.info("%s: extra-id mass %.3e per answer position", what, mass)
    if mass > MAX_DROPPED_MASS:
        raise DistillError(f"{what}: the teacher put {mass:.3e} of its mass per answer "
                           f"position on ids the student lacks (> {MAX_DROPPED_MASS})")
    return mass
