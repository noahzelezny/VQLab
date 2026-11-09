"""core/source/ple_stream.py: which index keys belong to which sharded
table. Names only; nothing is loaded."""
from vqlab.core.source import ple_stream


def test_a_shard_key_belongs_to_the_table_on_its_own_layer():
    key = "model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight"
    assert ple_stream._same_table(key, "model.layers.2.ple.ple_embedding.ngram_embedding")
    assert not ple_stream._same_table(key, "model.layers.0.ple.ple_embedding.ngram_embedding")


def test_the_loaders_prefix_rename_does_not_split_a_table():
    """The index says model.language_model.layers.1, the loaded module
    language_model.model.layers.1: the same table."""
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight"
    assert ple_stream._same_table(
        key, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding")
