"""fit/dspark_mtp: the trunk's MTP head scored as a one-token drafter: a
chunk at a time on one cache it drafts what one forward over the whole row
drafts, and eval puts it on the held-out table at block 1."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
from dspark_fixtures import dataset, tiny

from vqlab.fit import dspark, dspark_mtp
from vqlab.fit import dspark_data as data
from vqlab.fit.dspark_mtp import MtpDrafter
from vqlab.mtp import registry


def _mtp_sidecar(t, path):
    """A random MTP head for the tiny trunk, saved unquantized."""
    spec = registry.resolve(t.trunk.text)
    head = spec.head_cls()(t.trunk.text, spec.arch_module(t.trunk.text))
    head.norm_e, head.norm_h, head.norm_out = (head._norm(mx.zeros(head.D), 1.0)
                                               for _ in range(3))
    head.fc = mx.random.normal((head.D, 2 * head.D)) * 0.1
    head.save(path, bits=0)
    return path


def test_mtp_head_is_scored_as_a_one_token_drafter(tmp_path, cpu, monkeypatch):
    t = tiny(tmp_path)
    ds = dataset(tmp_path / "data", [(f"r{i}", 6, 7) for i in range(6)])
    d = data.Dataset(ds)
    drafter = MtpDrafter.load(t.trunk, _mtp_sidecar(t, tmp_path / "mtp.safetensors"))
    r = d.split(data.VALID)[0]
    ids, c0 = d.ids(r), r.completion[0]
    a = dspark.anchors_of(ids, c0, len(ids), 1)
    tp = dspark.trunk_pass(t.trunk, ids, c0, drafter.target_layers)
    # one chunk == 4 positions at a time on one cache == the head over the whole row
    got = np.array(drafter.draft_row(t.trunk, tp.main_h, ids, a.pos))[:, 0]
    monkeypatch.setattr(dspark_mtp, "CHUNK", 4)
    assert np.array(drafter.draft_row(t.trunk, tp.main_h, ids, a.pos))[:, 0].tolist() \
        == got.tolist()
    whole = drafter.head.draft_logits(tp.main_h[None, :-1], mx.array(ids[None, 1:]))
    assert got.tolist() == np.array(mx.argmax(whole[0], axis=-1))[a.pos].tolist()
    ev = dspark.EvalSet(d, d.split(data.VALID), 64, 3, 1)
    rep = dspark.score(drafter, t.trunk, ev)
    assert len(rep["all"]["per_depth"]) == 1
    assert rep["all"]["mean_run"] <= rep["all"]["ceiling_run"] == 1.0
