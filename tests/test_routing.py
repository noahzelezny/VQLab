"""routing: the opt-in MoE routing record/replay hook (route-probe), on a
tiny real mlx-lm sparse-MoE block, CPU only."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
qn = pytest.importorskip("mlx_lm.models.qwen3_5")

from vqlab.score import routing  # noqa: E402

ARGS = SimpleNamespace(hidden_size=16, moe_intermediate_size=8,
                       shared_expert_intermediate_size=8, norm_topk_prob=True,
                       num_experts=8, num_experts_per_tok=2)


class Toy(nn.Module):
    """One MoE layer at `layers.0.mlp`, the path the scorer's models use."""

    def __init__(self, seed):
        super().__init__()
        mx.random.seed(seed)
        self.layers = [nn.Module()]
        self.layers[0].mlp = qn.SparseMoeBlock(ARGS)

    def __call__(self, x):
        return self.layers[0].mlp(x)


@pytest.fixture(autouse=True)
def on_cpu():
    with mx.stream(mx.cpu):
        yield


def _x(seed=1, n=6):
    return mx.random.normal((1, n, ARGS.hidden_size), key=mx.random.key(seed))


def _chunks(model, x, size=4):
    parts = [model(x[:, s:s + size]) for s in range(0, x.shape[1], size)]
    return mx.concatenate(parts, axis=1)


def _record(model, x, path):
    probe = routing.Probe(mode=routing.Mode.RECORD)
    routing.install(model, probe)
    y = _chunks(model, x)
    probe.save(path, {"t": "1"})
    return y


def _replay(model, path, weights):
    probe = routing.Probe(mode=routing.Mode.REPLAY, weights=weights,
                          routes=routing.load_routes(path))
    routing.install(model, probe)
    return probe


def test_record_leaves_output_and_self_replay_is_exact(tmp_path):
    x = _x()
    plain = Toy(0)
    want = _chunks(plain, x)
    rec = tmp_path / "own.safetensors"
    got = _record(Toy(0), x, rec)
    assert mx.array_equal(want, got)
    routes = routing.load_routes(rec)
    assert list(routes) == [0] and routes[0][0].shape == (6, 2)
    model = Toy(0)
    probe = _replay(model, rec, routing.Weights.OWN)
    assert mx.array_equal(_chunks(model, x), want)
    probe.check_consumed()


def test_forced_teacher_routing_reproduces_the_teacher(tmp_path):
    """A student that differs from its teacher only in the router, replaying
    the teacher's indices and weights, computes the teacher's output."""
    x = _x()
    teacher, student = Toy(0), Toy(0)
    student.layers[0].mlp.gate.weight = mx.random.normal(
        student.layers[0].mlp.gate.weight.shape, key=mx.random.key(9))
    rec = tmp_path / "teacher.safetensors"
    want = _record(teacher, x, rec)
    assert not np.allclose(np.array(_chunks(student, x)), np.array(want))
    _replay(student, rec, routing.Weights.RECORDED)
    assert np.allclose(np.array(_chunks(student, x)), np.array(want), atol=1e-6)


def test_replay_refuses_running_past_the_record(tmp_path):
    rec = tmp_path / "r.safetensors"
    _record(Toy(0), _x(n=4), rec)
    model = Toy(0)
    probe = _replay(model, rec, routing.Weights.OWN)
    with pytest.raises(SystemExit, match="positions"):
        _chunks(model, _x(n=8))
    with pytest.raises(SystemExit, match="replayed"):
        routing.Probe(mode=routing.Mode.REPLAY, routes=probe.routes).check_consumed()


def test_install_refuses_a_model_without_moe():
    with pytest.raises(SystemExit, match="no top-k"):
        routing.install(nn.Linear(2, 2), routing.Probe(mode=routing.Mode.RECORD))


def test_disagreement_ignores_order_within_a_set(tmp_path):
    a = {"inds.3": mx.array([[0, 1], [2, 3], [4, 5]], dtype=mx.uint32),
         "probs.3": mx.zeros((3, 2))}
    b = {"inds.3": mx.array([[1, 0], [2, 4], [4, 5]], dtype=mx.uint32),
         "probs.3": mx.zeros((3, 2))}
    mx.save_safetensors(str(tmp_path / "a.safetensors"), a)
    mx.save_safetensors(str(tmp_path / "b.safetensors"), b)
    got = routing.disagreement(tmp_path / "a.safetensors", tmp_path / "b.safetensors")
    assert got == {3: pytest.approx(1 / 3)}


def test_route_probe_arms_record_then_replay_the_right_files(tmp_path):
    from vqlab.score import route_probe as rp
    arms = {a.name: a for a in rp.ARMS}
    assert rp.arm_args(arms["normal"], tmp_path, "prose") == [
        "--route-record", str(tmp_path / "routes" / "normal__prose.safetensors")]
    assert rp.arm_args(arms["self"], tmp_path, "prose")[1].endswith("normal__prose.safetensors")
    assert rp.arm_args(arms["teacher_rt"], tmp_path, "code") == [
        "--route-replay", str(tmp_path / "routes" / "teacher__code.safetensors"),
        "--route-weights", "recorded"]
    # the self-check is settled before the teacher is ever loaded
    assert [a.name for a in rp.ARMS[:2]] == ["normal", "self"]


def test_self_check_demands_bitwise_equality(tmp_path):
    from vqlab.score import route_probe as rp
    (tmp_path / "per-pos").mkdir()
    kl = mx.array([1.0, 2.0, 3.0])
    for arm, arr in (("normal", kl), ("self", kl)):
        mx.save_safetensors(str(rp.per_pos_file(tmp_path, arm, "c")), {"kl_millinats": arr})
    assert rp.self_check(tmp_path, "c")
    mx.save_safetensors(str(rp.per_pos_file(tmp_path, "self", "c")),
                        {"kl_millinats": kl + 1e-6})
    assert not rp.self_check(tmp_path, "c")
