"""records/provenance.py shard_fingerprint: v2 sees a same-size rewrite
anywhere a stripe lands (v1 saw only the head), and a v1 stamp stays
checkable in its own format."""
from vqlab.records import provenance as P
from vqlab.util.hashing import HEAD

SIZE = 12 * HEAD + 123      # odd size: the tail stripe is not aligned


def _shard(d, data: bytes):
    d.mkdir(exist_ok=True)
    (d / "model.safetensors").write_bytes(data)
    return d


def _flip(d, off: int):
    p = d / "model.safetensors"
    b = bytearray(p.read_bytes())
    b[off] ^= 0xFF
    p.write_bytes(bytes(b))


def test_v2_sees_same_size_rewrites_past_the_head(tmp_path):
    a = _shard(tmp_path / "a", bytes(SIZE))
    fp1, fp2 = P.shard_fingerprint(a, version=1), P.shard_fingerprint(a)
    assert fp2.startswith(P.FINGERPRINT_V2) and len(fp1) == 16
    for off in (SIZE - 1, (SIZE - HEAD) // 2 + 5):        # the tail, an interior stripe
        _flip(a, off)
        assert P.shard_fingerprint(a, version=1) == fp1     # v1 is blind to it
        assert P.shard_fingerprint(a) != fp2
        _flip(a, off)
    assert P.shard_fingerprint(a) == fp2


def test_positions_depend_on_size_only_and_a_small_shard_is_hashed_whole(tmp_path):
    a = _shard(tmp_path / "a", bytes(range(256)) * 40)
    b = _shard(tmp_path / "b", bytes(range(256)) * 40)
    assert P.shard_fingerprint(a) == P.shard_fingerprint(b)
    _flip(b, 9000)
    assert P.shard_fingerprint(a) != P.shard_fingerprint(b)


def test_a_stamp_matches_in_its_own_format(tmp_path):
    a = _shard(tmp_path / "a", bytes(SIZE))
    v1, v2 = P.shard_fingerprint(a, version=1), P.shard_fingerprint(a)
    assert P.fingerprint_version(v1) == 1 and P.fingerprint_version(v2) == 2
    assert P.fingerprint_matches(a, v1) and P.fingerprint_matches(a, v2)
    _flip(a, SIZE - 1)
    assert not P.fingerprint_matches(a, v2)
