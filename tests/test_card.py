"""vqlab card: every number equals its source; TODOs, a foreign fingerprint
and mixed builds refuse. CPU only, a tiny fixture artifact, no mlx."""
import json
import struct

import pytest

from vqlab.core.artifacts.artifact import sizes
from vqlab.records import provenance
from vqlab.ship import card as C
from vqlab.ship import card_tables as CT
from vqlab.util.fs import GIB

CORP = ("prose", "code", "lit")


def _st(path, tensors):
    hdr, off = {}, 0
    for name, n in tensors.items():
        hdr[name] = {"dtype": "U8", "shape": [n], "data_offsets": [off, off + n]}
        off += n
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


def _artifact(tmp_path):
    a = tmp_path / "TheDrainFlorist--Tiny-VQ-3.0bpw"
    a.mkdir()
    text = {"model.embed_tokens.weight": 4000, "model.layers.0.mlp.switch_mlp.up_proj.codes": 3000,
            "model.layers.1.mlp.switch_mlp.up_proj.codes": 3000}
    _st(a / "model-00001-of-00001.safetensors", text)
    _st(a / "model-vision-graft.safetensors", {"vision_tower.patch.weight": 900})
    _st(a / "mtp-head-q6.safetensors", {"mtp.0.proj.weight": 500})
    (a / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 10000},
         "weight_map": {**{k: "model-00001-of-00001.safetensors" for k in text},
                        "vision_tower.patch.weight": "model-vision-graft.safetensors"}}))
    (a / "config.json").write_text(json.dumps({
        "model_type": "tiny_moe", "num_hidden_layers": 2,
        "quantization": {"group_size": 64, "bits": 8, "mode": "affine"},
        "vq_modules": {
            "model.layers.0.mlp.switch_mlp.up_proj":
                {"experts": 8, "out": 16, "in": 16, "k": 2048, "dim": 4, "pack_bits": 11},
            "model.layers.1.mlp.switch_mlp.up_proj":
                {"experts": 8, "out": 16, "in": 16, "k": 4096, "dim": 4, "pack_bits": 12}}}))
    (a / "LICENSE").write_text("MIT License\n\nCopyright ...")
    return a


def _kl(tmp_path, art, fp=None, numerics=("x", "x")):
    def per(vals, num):
        return {c: {"mean_kl_millinats": v, "kl_positions": 12288, "scorer_variant": "v",
                    "numerics": {"mlx": num, "mlx_lm": "0.1", "scorer_variant": "v"},
                    "measured": {"fingerprint": fp} if fp else {}}
                for c, v in zip(CORP, vals)}
    j = tmp_path / "kl.json"
    j.write_text(json.dumps({
        "table": {"ref": per((90.0, 30.0, 20.0), numerics[0]),
                  "cand": per((60.0, 18.0, 6.0), numerics[1])},
        "rungs": {"ref": "/nope", "cand": str(art)}, "reference": "ref",
        "measured": {"cand": {"fingerprint": fp}} if fp else {},
        "changed_during_run": [],
        "paired": {"cand": {c: {"delta": -12.34, "t": -4.5} for c in CORP}}}))
    return j


def _extra(tmp_path, body):
    p = tmp_path / "extra.md"
    p.write_text(body)
    return p


@pytest.fixture(autouse=True)
def _no_real_config(tmp_path, monkeypatch):
    """Never read the developer's own config: a card's support block comes
    from [card] in it."""
    monkeypatch.setenv("VQLAB_CONFIG", str(tmp_path / "absent.toml"))


FULL = "A tiny build.\n\n## Changelog\n\n2026-10-03: first.\n\n## Limitations\n\n- Small.\n"


def test_numbers_come_from_sources(tmp_path, capsys):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, fp=provenance.shard_fingerprint(art))
    rc = C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand",
                 "--base-model", "org/Tiny", "--extra-md", str(_extra(tmp_path, FULL))])
    out = capsys.readouterr().out
    assert rc == 0
    s = sizes(art)
    assert f"**{s['text'] / GIB:.1f} GiB text weights.**" in out
    assert s["tower"] and f"Vision tower +{s['tower'] / GIB:.2f} GiB" in out
    assert f"MTP draft head +{(s['mtp'] + s['mtp_sidecar']) / GIB:.2f} GiB" in out
    assert f"full download {s['download'] / GIB:.1f} GiB" in out
    assert CT.render([str(j)], {}, "cand") in out           # the card-tables output, verbatim
    assert "-12.3 (t -4.5)" in out
    assert "| d4/K2048 (11-bit codes, 2.75 code bits per weight) | 0 | 1 | 8 |" in out
    assert "| d4/K4096 (12-bit codes, 3 code bits per weight) | 1 | 1 | 8 |" in out
    assert "8-bit affine (group 64)" in out
    assert "license: mit" in out and "base_model: org/Tiny" in out
    assert "hf download TheDrainFlorist/Tiny-VQ-3.0bpw" in out
    assert "TODO" not in out
    assert "## Support this work" not in out           # no [card] table: no block


def test_support_block_from_config(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "vqlab.toml"
    cfg.write_text('[card]\nsponsor_url = "https://sponsor.example/fake"\n'
                   'contact = "fake@example.com"\nblurb = "Fake blurb."\n')
    monkeypatch.setenv("VQLAB_CONFIG", str(cfg))
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, fp=provenance.shard_fingerprint(art))
    assert C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand",
                   "--base-model", "org/Tiny", "--extra-md", str(_extra(tmp_path, FULL))]) == 0
    out = capsys.readouterr().out
    assert "## Support this work" in out and "Fake blurb." in out
    assert "(https://sponsor.example/fake)" in out
    assert "[fake@example.com](mailto:fake@example.com)" in out


def test_support_block_partial_and_empty():
    assert C.sponsor_block({}) == ""
    only = C.sponsor_block({"contact": "https://contact.example/form"})
    assert "Contact: [https://contact.example/form](https://contact.example/form)" in only
    assert "Sponsor" not in only


def test_todo_refuses_unless_draft(tmp_path, capsys):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art)
    args = ["--artifact", str(art), "--kl", str(j), "--this", "cand", "--base-model", "org/Tiny"]
    assert C.main(args) == 1
    assert "TODO(card)" in capsys.readouterr().out
    assert C.main(args + ["--draft"]) == 0


def test_spelling_fails(tmp_path, capsys):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art)
    rc = C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--base-model", "o/T",
                 "--extra-md", str(_extra(tmp_path, FULL.replace("A tiny", "An optimised")))])
    assert rc == 1
    assert "optimised -> optimized" in capsys.readouterr().err


def test_fingerprint_mismatch_refuses(tmp_path):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, fp="0000000000000000")
    with pytest.raises(SystemExit) as e:
        C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"])
    assert e.value.code == 2


def test_fingerprint_before_text_free_sidecar_accepted(tmp_path, capsys):
    art = _artifact(tmp_path)
    side = art / "mtp-head-q6.safetensors"
    side.rename(tmp_path / "held")
    fp = provenance.shard_fingerprint(art)               # scored before the MTP head arrived
    (tmp_path / "held").rename(side)
    j = _kl(tmp_path, art, fp=fp)
    assert C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"]) == 0
    assert "`mtp-head-q6.safetensors`" in capsys.readouterr().out


def test_a_v1_fingerprint_stamp_is_checked_in_its_own_format(tmp_path, capsys):
    """KL JSONs stamped before the v2 fingerprint still match their artifact
    (with and without a later text-free sidecar); a changed weight refuses."""
    art = _artifact(tmp_path)
    side = art / "mtp-head-q6.safetensors"
    side.rename(tmp_path / "held")
    before_side = provenance.shard_fingerprint(art, version=1)
    (tmp_path / "held").rename(side)
    for fp in (provenance.shard_fingerprint(art, version=1), before_side):
        j = _kl(tmp_path, art, fp=fp)
        assert C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"]) == 0
    j = _kl(tmp_path, art, fp="0123456789abcdef")
    with pytest.raises(SystemExit) as e:
        C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"])
    assert e.value.code == 2


def test_mixed_builds_refuse(tmp_path):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, numerics=("0.31", "0.32"))
    with pytest.raises(SystemExit) as e:
        C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"])
    assert e.value.code == 2


@pytest.mark.parametrize("where", ["row", "ladder"])
def test_an_unvalidated_scorer_refuses_the_card(tmp_path, capsys, where):
    """A card never prints a number rule 5 has not vouched for: one stamped
    row, or the ladder's own list of stamped cells, refuses it."""
    import json
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, fp=provenance.shard_fingerprint(art))
    d = json.loads(j.read_text())
    if where == "row":
        d["table"]["ref"]["prose"]["unvalidated"] = True
    else:
        d["unvalidated_cells"] = ["ref x prose"]
    j.write_text(json.dumps(d))
    with pytest.raises(SystemExit) as e:
        C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"])
    assert e.value.code == 2
    assert "UNVALIDATED" in capsys.readouterr().err


def test_an_unstamped_ladder_of_an_unvalidated_family_refuses_the_card(tmp_path, capsys):
    """A pre-stamp (old-head) deepseek_v4 ladder JSON carries no stamp: the
    family's scorer state now refuses the card anyway."""
    import json
    art = _artifact(tmp_path)
    cfg = json.loads((art / "config.json").read_text())
    (art / "config.json").write_text(json.dumps({**cfg, "model_type": "deepseek_v4"}))
    j = _kl(tmp_path, art, fp=provenance.shard_fingerprint(art))
    with pytest.raises(SystemExit) as e:
        C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft"])
    assert e.value.code == 2 and "rule 5" in capsys.readouterr().err


def test_mtp_sidecar_with_unprefixed_keys_is_not_text(tmp_path):
    """A packed MTP head stores block.* / fc.* keys (no mtp. prefix);
    outside the index and named mtp-head*, it is a sidecar, not text."""
    import json

    import mlx.core as mx

    from vqlab.ship import card
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"model.norm.weight": mx.ones((4,))})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.norm.weight": "model.safetensors"}}))
    want = provenance.files_fingerprint([tmp_path / "model.safetensors"])
    mx.save_safetensors(str(tmp_path / "mtp-head-q6.safetensors"), {"block.mlp.down_proj.weight": mx.ones((4,))})
    assert card.text_match(tmp_path, want) == ["mtp-head-q6.safetensors"]


def _card(tmp_path, *flags):
    art = _artifact(tmp_path)
    j = _kl(tmp_path, art, fp=provenance.shard_fingerprint(art))
    return C.main(["--artifact", str(art), "--kl", str(j), "--this", "cand", "--draft",
                   "--base-model", "org/Tiny", "--extra-md", str(_extra(tmp_path, FULL)),
                   *flags])


def test_repo_and_owner_name_the_hub_repo(tmp_path, capsys):
    assert _card(tmp_path, "--repo", "alice/Other-VQ") == 0
    assert "hf download alice/Other-VQ" in capsys.readouterr().out
    (tmp_path / "o").mkdir()
    assert _card(tmp_path / "o", "--owner", "bob") == 0
    assert "hf download bob/Tiny-VQ-3.0bpw" in capsys.readouterr().out


@pytest.mark.parametrize("repo", ["alice", "/M", "alice/", "a/b/c"])
def test_a_repo_that_is_not_owner_slash_name_refuses(tmp_path, repo):
    with pytest.raises(C.config.RepoIdError, match="not a Hub repo id"):
        _card(tmp_path, "--repo", repo)
