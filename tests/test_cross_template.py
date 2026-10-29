"""fit/cross_template.py: two templates of one vocabulary, the answer span
aligned and asserted, the mask, the top-k moved onto the student's rows and
the teacher's extra ids dropped."""
import mlx.core as mx
import numpy as np
import pytest

from vqlab.fit import cross_template as X
from vqlab.fit.vq_train import DistillError

VOCAB = {f"t{i}": i for i in range(20)}
SYS, OPEN = [1, 2], [3, 4]       # the teacher's extra system line; the assistant opener


class Tok:
    """A chat template over a toy vocabulary: [system?] + one id per user
    turn's length + OPEN when a generation prompt is asked."""

    def __init__(self, system: bool, extra: dict | None = None, opener=OPEN) -> None:
        self.system, self.vocab, self.opener = system, {**VOCAB, **(extra or {})}, opener
        self.inv = {i: t for t, i in self.vocab.items()}
        self.eos_token_id = 0

    def get_vocab(self):
        return dict(self.vocab)

    def convert_ids_to_tokens(self, ids):
        return [self.inv.get(i, "<unk>") for i in ids]

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        ids = (SYS if self.system else []) + [5 + len(m["content"]) for m in messages]
        return ids + (self.opener if add_generation_prompt else [])


TEACHER = Tok(system=True, extra={"audio0": 30, "audio1": 31})
STUDENT = Tok(system=False)
MSGS = [{"role": "user", "content": "hey"}]


def _rec(rid, answer, holdout=False, msgs=MSGS, tok=TEACHER, stop="length"):
    """A generate record; capped by default, so `answer` is the whole span
    (a finished one, stop "eos", gets the end-of-turn id appended)."""
    prompt = tok.apply_chat_template(msgs, True, True)
    return {"id": rid, "holdout": holdout, "messages": msgs, "prompt_tokens": len(prompt),
            "tokens": prompt + answer, "stop": stop}


def test_drop_ids_are_the_teachers_ids_the_student_lacks_plus_those_named():
    assert X.drop_ids(TEACHER, STUDENT).tolist() == [30, 31]
    assert X.drop_ids(STUDENT, STUDENT).tolist() == []
    assert X.drop_ids(STUDENT, STUDENT, [7, 3]).tolist() == [3, 7]


def test_align_keeps_the_answer_ids_and_each_templates_prompt():
    a = X.align(_rec("a", [10, 11, 12]), TEACHER, STUDENT)
    assert a.teacher_prompt == [1, 2, 8, 3, 4] and a.student_prompt == [8, 3, 4]
    assert a.answer == [10, 11, 12]


def test_align_takes_the_students_own_answers_scored_under_the_teachers_template():
    a = X.align(_rec("s", [10, 11], tok=STUDENT), TEACHER, STUDENT)   # on-policy text
    assert a.teacher_prompt == [1, 2, 8, 3, 4] and a.student_prompt == [8, 3, 4]
    assert a.answer == [10, 11]


def test_a_finished_answer_gets_its_end_of_turn_id_back_a_capped_one_does_not():
    eos = STUDENT.eos_token_id
    done = X.align(_rec("e", [10, 11], stop="eos"), TEACHER, STUDENT)
    capped = X.align(_rec("l", [10, 11], stop="length"), TEACHER, STUDENT)
    assert done.answer == [10, 11, eos] and capped.answer == [10, 11]
    served = X.align(_rec("s", [10, 11, eos], stop="eos"), TEACHER, STUDENT)
    assert served.answer == [10, 11, eos]            # stored with it: not doubled
    unknown = {k: v for k, v in _rec("u", [10]).items() if k != "stop"}
    assert "no stop" in X.align(unknown, TEACHER, STUDENT)
    assert "no stop" in X.align({**unknown, "finish": None}, TEACHER, STUDENT)
    assert X.align({**unknown, "finish": "stop"}, TEACHER, STUDENT).answer == [10, eos]


def test_align_refuses_what_does_not_line_up():
    assert "no messages" in X.align({"id": "x", "tokens": [1]}, TEACHER, STUDENT)
    bad_prompt = {**_rec("b", [10]), "tokens": [9, 9, 9, 9, 9, 10]}
    assert "neither template reproduces" in X.align(bad_prompt, TEACHER, STUDENT)
    assert "differ" in X.align(_rec("c", [10, 30]), TEACHER, STUDENT)   # an audio id
    other = Tok(system=False, opener=[3, 6])
    assert "assistant turn" in X.align(_rec("d", [10]), TEACHER, other)


def test_rows_mask_everything_but_the_answer_and_never_pack():
    recs = [_rec("a", [10, 11, 12]), _rec("b", [13, 14])]
    rows = X.build_rows(recs, TEACHER, STUDENT, seq_len=8, pad_teacher=0, pad_student=0)
    assert rows.student.tolist() == [[8, 3, 4, 10, 11, 12, 0, 0], [8, 3, 4, 13, 14, 0, 0, 0]]
    assert rows.teacher[0].tolist() == [1, 2, 8, 3, 4, 10, 11, 12]
    # student position 2 (the opener's last id) predicts the first answer id
    assert rows.weights.tolist()[0] == [0, 0, 1, 1, 1, 0, 0, 0]
    assert rows.spans == [(4, 2, 3), (4, 2, 2)]


def test_a_long_answer_is_truncated_so_both_rows_hold_its_predictions():
    rows = X.build_rows([_rec("a", list(range(6, 20)))], TEACHER, STUDENT, seq_len=8,
                        pad_teacher=0, pad_student=0)
    t0, _, n = rows.spans[0]
    assert t0 + n == 8 and n == 4 and rows.weights[0].sum() == 4
    rows = X.build_rows([_rec("a", [10])], TEACHER, STUDENT, seq_len=4, pad_teacher=0,
                        pad_student=0)
    assert rows.refused == {X.PROMPT_FILLS: 1} and len(rows.spans) == 0


def test_remap_moves_the_teachers_topk_and_drops_extra_ids():
    rows = X.build_rows([_rec("a", [10, 11, 12])], TEACHER, STUDENT, seq_len=8,
                        pad_teacher=0, pad_student=0)
    k = 2
    idx = np.zeros((1, 8, k), np.int32)
    lp = np.full((1, 8, k), np.log(0.5), np.float16)
    idx[0, 4:7] = [[10, 30], [11, 1], [12, 2]]          # teacher answer positions
    out_i, out_p, sums = rows.remap(np.array([30]))(0, mx.array(idx), mx.array(lp))
    out_i, out_p = np.array(out_i), np.array(out_p)
    assert out_i[0, 2:5].tolist() == [[10, 30], [11, 1], [12, 2]]
    assert out_p[0, 2, 1] == np.float16(X.FP16_MIN) and out_p[0, 3, 1] == lp[0, 0, 0]
    assert (out_p[0, :2] == np.float16(X.FP16_MIN)).all()
    assert sums == {"answer_positions": 3.0, "dropped_mass": pytest.approx(0.5, abs=1e-3)}


def test_refusal_and_dropped_mass_thresholds():
    rows = X.Rows(np.zeros((49, 4)), np.zeros((49, 4)), np.zeros((49, 4)), [(0, 0, 1)] * 49,
                  {"why": 1})
    X.check_refusals(rows, "ok")                        # 1 of 50 = 2%
    rows.refused = {"why": 2}
    with pytest.raises(DistillError, match="refused"):
        X.check_refusals(rows, "bad")
    assert X.check_dropped({"answer_positions": 1e4, "dropped_mass": 1.0}, "ok") == 1e-4
    with pytest.raises(DistillError, match="lacks"):
        X.check_dropped({"answer_positions": 10.0, "dropped_mass": 1.0}, "bad")


def test_bucket_rows_put_each_conversation_whole_in_the_smallest_bucket_that_holds_it():
    # the teacher's prompt is 5 ids: a conversation needs 4 + len(answer) positions
    recs = [_rec("a", [10] * 3), _rec("b", [10] * 4), _rec("c", [10] * 5),
            _rec("d", [10] * 12), _rec("e", [10] * 13), _rec("f", [10, 30])]
    b = X.bucket_rows(recs, TEACHER, STUDENT, (8, 16), 0, 0)
    assert [len(b.rows[8].spans), len(b.rows[16].spans)] == [2, 2]
    assert b.rows[8].student.shape == (2, 8) and b.rows[16].student.shape == (2, 16)
    assert [n for _, _, n in b.rows[16].spans] == [5, 12]     # whole, never clipped
    assert b.too_long == 1 and b.longest_dropped == 17
    assert sum(b.refused.values()) == 1 and len(b.spans) == 4  # the audio id: refused


def test_a_conversation_exactly_filling_a_bucket_is_kept_whole():
    a = X.align(_rec("a", [10] * 4), TEACHER, STUDENT)
    assert X.row_need(a) == 8
    b = X.bucket_rows([_rec("a", [10] * 4)], TEACHER, STUDENT, (8,), 0, 0)
    t0, _, n = b.rows[8].spans[0]
    assert n == 4 and t0 + n == 8 and b.too_long == 0
    # finished: its end-of-turn id is one more target, and the row holds it
    done = _rec("d", [10] * 4, stop="eos")
    assert X.row_need(X.align(done, TEACHER, STUDENT)) == 9
    assert X.bucket_rows([done], TEACHER, STUDENT, (8,), 0, 0).too_long == 1
    b = X.bucket_rows([done], TEACHER, STUDENT, (9,), 0, 0)
    t0, s0, n = b.rows[9].spans[0]
    assert n == 5 and t0 + n == 9 and b.rows[9].weights[0, s0 + 4] == 1
    assert b.rows[9].teacher[0, -1] == 10         # the end id is a target, never an input
