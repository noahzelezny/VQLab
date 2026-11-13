"""layer-leverage on every probed family (qwen3_5 dense and vision-wrapped,
qwen3_5_moe, deepseek_v4, glm5_next, qwen4_exp): tiny random models, CPU.
A student identical to its teacher drifts nowhere; a student with one
perturbed layer shows local damage at that layer alone and its trajectory
jumps there."""
import mlx.core as mx
import mlx.utils
import pytest
from test_stream_score import _tiny_factory, _tiny_qwen4_factory, _tiny_vendored_factory

from vqlab.family import plugins
from vqlab.plan import layer_leverage

FAMILIES = ["qwen3_5", "qwen3_5_moe", "deepseek_v4", "glm5_next", "qwen4_exp"]
IDS = list(range(3, 24))          # 20 positions: five chunks of 4


def _builder(mt):
    if mt in ("deepseek_v4", "glm5_next"):
        return _tiny_vendored_factory(mt)[1]
    if mt == "qwen4_exp":
        return _tiny_qwen4_factory()[1]
    return _tiny_factory(moe=mt == "qwen3_5_moe")[1]


def _args():
    return type("A", (), {"chunk": 4, "lazy_over_gb": 8.0, "start_layer": 0})()


def _walk(mt, student):
    build = _builder(mt)
    rows, start_rel = layer_leverage.walk(layer_leverage.PROBES[mt]["setup"], build(),
                                          student(build), IDS, _args())
    assert start_rel == 0.0               # embeddings are never perturbed here
    return rows


def _layers(m):
    """The decoder layers, under the vision wrapper when there is one."""
    return getattr(m, "language_model", m).model.layers


def _perturbed(build, layer):
    """A fresh copy with every float weight of `layer` scaled by 1.1."""
    m = build()
    blk = _layers(m)[layer]
    blk.update(mlx.utils.tree_map(
        lambda w: w * 1.1 if mx.issubdtype(w.dtype, mx.floating) else w, blk.parameters()))
    return m


@pytest.mark.parametrize("mt", FAMILIES)
def test_identical_student_reads_zero_at_every_layer(mt):
    mx.set_default_device(mx.cpu)
    rows = _walk(mt, lambda build: build())
    assert [r["layer"] for r in rows] == list(range(len(rows)))
    assert all(r["local_rel"] == 0.0 and r["traj_rel"] == 0.0 for r in rows)


@pytest.mark.parametrize("mt", FAMILIES)
def test_a_perturbed_layer_shows_its_jump_there(mt):
    mx.set_default_device(mx.cpu)
    for k in range(len(_layers(_builder(mt)()))):
        rows = _walk(mt, lambda build, k=k: _perturbed(build, k))
        local = [r["local_rel"] for r in rows]
        traj = [r["traj_rel"] for r in rows]
        assert [i for i, v in enumerate(local) if v > 0] == [k]
        assert all(v == 0.0 for v in traj[:k])
        assert traj[k] > 1e-3
        assert layer_leverage.top_jump(rows)[0] == k


def test_a_start_layer_past_the_last_layer_is_refused_before_any_setup():
    mx.set_default_device(mx.cpu)
    build = _builder("qwen3_5")
    args = _args()
    args.start_layer = len(_layers(build()))

    def setup(*_):
        raise AssertionError("a refused run must not embed or build caches")
    with pytest.raises(SystemExit, match="leaves no layer to rank"):
        layer_leverage.walk(setup, build(), build(), IDS, args)


# gemma4 is a shipped family plugin with no layer-leverage probe yet (no
# streamed walk written for it); every other plugin's model types have one.
UNPROBED = {"gemma4", "gemma4_text"}


def test_every_family_plugin_but_the_named_exclusions_has_a_probe():
    types = {mt for p in plugins().values() for mt in p.model_types}
    assert types - UNPROBED == set(layer_leverage.PROBES) == set(FAMILIES)
