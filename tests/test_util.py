"""vqlab.util: the shared helpers, and the old private names that now point
at them (kept for one release)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re

import pytest

from vqlab.util import clock, fs, hashing, log


def test_sha256_file_whole_head_md5_and_missing(tmp_path):
    p = tmp_path / "f.bin"
    data = os.urandom(3 << 20)
    p.write_bytes(data)
    assert hashing.sha256_file(p) == hashlib.sha256(data).hexdigest()
    assert hashing.sha256_file(p, 1 << 20) == hashlib.sha256(data[:1 << 20]).hexdigest()
    assert hashing.sha256_file(p, algo="md5") == hashlib.md5(data).hexdigest()
    assert hashing.sha256_file(tmp_path / "nope", missing_ok=True) is None
    try:
        hashing.sha256_file(tmp_path / "nope")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("missing file must raise without missing_ok")


def test_git_blob_sha1_matches_git(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"hello\n")
    assert hashing.git_blob_sha1(p) == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_fingerprint_shape(tmp_path):
    from vqlab.records import provenance
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "a.safetensors").write_bytes(b"x" * 10)
    (tmp_path / provenance.RECORD).write_text(json.dumps({"id": "abc"}))
    fp = hashing.fingerprint(tmp_path)
    assert fp["provenance_id"] == "abc"
    assert fp["shards"]["a.safetensors"]["bytes"] == 10
    assert fp["files"]["config.json"] == hashlib.sha256(b"{}").hexdigest()


def test_clock():
    n = clock.now()
    assert n.tzinfo is not None and abs((dt.datetime.now(dt.timezone.utc) - n).total_seconds()) < 5
    s = clock.now_iso()
    assert dt.datetime.fromisoformat(s).tzinfo is not None and "." not in s
    assert clock.slug("a b/c:d.e-f") == "a_b_c_d.e-f"
    assert len(clock.slug("x" * 100)) == 40


def test_log(capsys):
    log.make_log("[t]")("hi", 1)
    log.make_log(stamp=True)("there")
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "[t] hi 1"
    assert out[1].startswith("[") and out[1].endswith("] there")


def test_dir_bytes(tmp_path):
    (tmp_path / "a.safetensors").write_bytes(b"x" * 5)
    (tmp_path / "b.json").write_bytes(b"y" * 3)
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.safetensors").write_bytes(b"z" * 7)
    (tmp_path / "link.safetensors").symlink_to(tmp_path / "a.safetensors")
    assert fs.dir_bytes(tmp_path) == 15
    assert fs.dir_bytes(tmp_path, suffixes=(".safetensors",)) == 12
    assert fs.dir_bytes(tmp_path, suffixes=(".safetensors",), recursive=False) == 5
    assert fs.dir_bytes(tmp_path / "missing", recursive=False) == 0


def test_building_renames_its_partial_only_when_the_block_completes(tmp_path):
    out = tmp_path / "out"
    part = tmp_path / ("out" + fs.PARTIAL)
    part.mkdir()
    (part / "torn.safetensors").write_bytes(b"torn")       # what a SIGTERM leaves
    said = []
    with fs.building(out, said.append) as d:
        assert d == part and not any(d.iterdir())          # the stale partial is gone
        assert not out.exists()
        (d / "config.json").write_text("{}")
    assert (out / "config.json").exists() and not part.exists()
    assert said and "stale" in said[0]
    with pytest.raises(FileExistsError), fs.building(out):
        pass                                               # a finished out refuses


def test_building_removes_its_partial_when_the_block_raises(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(RuntimeError), fs.building(out) as d:
        (d / "config.json").write_text("{}")
        raise RuntimeError("killed mid-write")
    assert not out.exists() and not (tmp_path / ("out" + fs.PARTIAL)).exists()


def test_building_says_where_a_build_it_could_not_rename_is(tmp_path, monkeypatch):
    def refuse(self, target):
        raise OSError("cross-device link")
    monkeypatch.setattr(fs.pathlib.Path, "rename", refuse)
    said = []
    with pytest.raises(OSError), fs.building(tmp_path / "out", said.append, what="export") as d:
        (d / "config.json").write_text("{}")
    assert (d / "config.json").exists()                    # the whole build is kept
    assert "export completed" in said[-1] and str(d) in said[-1]


def test_mount_roots_are_platform_independent_and_inside_abs_roots():
    assert fs.MOUNT_ROOTS == ("/Volumes", "/mnt")
    assert set(fs.MOUNT_ROOTS) <= set(fs.ABS_PATH_ROOTS)
    assert "/media" in fs.ABS_PATH_ROOTS and "/media" not in fs.MOUNT_ROOTS


def test_mount_point_is_the_root_and_its_first_child():
    root = fs.MOUNT_ROOTS[0]
    assert fs.mount_point(f"{root}/A B/x") == f"{root}/A B"
    assert fs.mount_point(root) is None
    assert fs.mount_point("rel/A/x") is None


def test_roots_pattern_dedupes_takes_extra_and_escapes():
    pat = fs.roots_pattern(("/tmp", "/a.b"))
    assert pat.count("tmp") == 1
    assert re.fullmatch(pat, "a.b") and not re.fullmatch(pat, "aXb")
    assert re.fullmatch(pat, "home") and not re.fullmatch(pat, "opt")

