"""_layout.legacy_path: corpus paths recorded by a teacher cache resolve here."""
from vqlab import _layout


def test_another_checkouts_corpus_path_resolves_to_this_package():
    elsewhere = "/elsewhere/checkout/src/vqlab/referee/" + _layout.CORPORA["prose"]
    assert _layout.legacy_path(elsewhere) == str(_layout.corpus("prose"))


def test_unknown_file_under_referee_is_left_alone():
    assert _layout.legacy_path("/elsewhere/vqlab/score/referee/x.txt") == \
        "/elsewhere/vqlab/score/referee/x.txt"
