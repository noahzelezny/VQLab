"""fit/selfgen.py: the shared self-generation pool (reselect + distill)."""
import pytest

from vqlab.fit import selfgen


def test_pool_cycles_prompts_and_truncates():
    calls = []

    def gen(p):
        calls.append(p)
        return [len(calls)] * 3

    pool, used = selfgen.generate_pool(gen, ["a", [7]], 7)
    assert pool == [1, 1, 1, 2, 2, 2, 3] and used == ["a", [7], "a"]


def test_pool_refusals():
    with pytest.raises(ValueError):
        selfgen.generate_pool(lambda p: [1], [], 4)
    with pytest.raises(RuntimeError):
        selfgen.generate_pool(lambda p: [], ["a"], 4)


def test_the_recipe_of_record_is_unchanged():
    # reselect's bank manifest records these; moving them moves its sha
    assert selfgen.SEEDS[:3] == ["The", "In", "A"] and len(selfgen.SEEDS) == 20
    assert (selfgen.TEMP, selfgen.MAX_PER_SEED) == (1.0, 512)


class _Tok:
    bos_token_id = 1

    def __init__(self, chat):
        self.chat = chat

    def apply_chat_template(self, msgs, add_generation_prompt, tokenize):
        if not self.chat:
            raise ValueError("no chat template")
        return [1, 5, 6]


def test_bare_prompts():
    assert selfgen.bare_prompts(_Tok(True)) == {"bos": [1], "chat": [1, 5, 6]}
    assert selfgen.bare_prompts(_Tok(False)) == {"bos": [1]}
