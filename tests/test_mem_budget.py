"""core/source/mem_budget.py: the streamed layer walk, one row
(stream_layers) and several (stream_rows), and the per-row head
(row_logits). CPU, fake layers; nothing is loaded."""
import mlx.core as mx

from vqlab.core.source import mem_budget


class _Core:
    def __init__(self, n):
        self.layers = [None] * n


def _no_eval(monkeypatch):
    monkeypatch.setattr(mem_budget, "eval_params_budgeted", lambda blk, b: (0, 0))


def test_stream_layers_checks_memory_after_every_layer(monkeypatch):
    _no_eval(monkeypatch)
    checks = []
    h = mem_budget.stream_layers(_Core(3), [None] * 3, mx.zeros((1, 2)), 8.0,
                                 lambda blk, c, h: [h + 1], lambda: checks.append(1))
    assert checks == [1, 1, 1] and float(h[0, 0]) == 3.0


def test_stream_rows_passes_every_row_through_a_layer_before_the_next(monkeypatch):
    """Rows meet only in the layer loop: each row's forward sees its own
    activations, its own layer cache and its row index, row by row, one layer at a time,
    and the walk holds the only references to the caches and inputs."""
    _no_eval(monkeypatch)
    seen = []
    caches = [["c00", "c01"], ["c10", "c11"]]
    hs = [mx.ones((1, 1)), mx.ones((1, 3))]

    def forward(_blk, c, h, r):
        seen.append((c, h.shape[1], r))
        return [h * 2 + 1]
    checks = []
    out = mem_budget.stream_rows(_Core(2), caches, hs, 8.0, forward,
                                 lambda: checks.append(1))
    assert seen == [("c00", 1, 0), ("c10", 3, 1), ("c01", 1, 0), ("c11", 3, 1)]
    assert caches == [] and hs == [] and checks == [1, 1]
    assert [h.shape for h in out] == [(1, 1), (1, 3)]
    assert float(out[0][0, 0]) == float(out[1][0, 2]) == 7.0


def test_stream_rows_releases_each_rows_input_once_it_has_passed(monkeypatch):
    """Between layers a pass holds one activation array per row, not two:
    when row r runs, every earlier row's INPUT to this layer is gone."""
    _no_eval(monkeypatch)
    real = mem_budget.stream_layers
    live = []

    def spy(core, caches, h, lazy, forward, check=None):
        def watched(blk, c, ins):
            probe.ins = ins                  # the layer's input list, as the walk holds it
            return forward(blk, c, ins)
        return real(core, caches, h, lazy, watched, check)

    def probe(_blk, _c, h, _r):
        live.append(sum(x is not None for x in probe.ins))
        return [h + 1]
    monkeypatch.setattr(mem_budget, "stream_layers", spy)
    rows = [mx.zeros((1, 2)) for _ in range(3)]
    mem_budget.stream_rows(_Core(2), [[None, None] for _ in rows], rows, 8.0, probe)
    # rows 0, 1, 2 of each layer see 3, 2, 1 inputs still held
    assert live == [3, 2, 1, 3, 2, 1]


def test_row_logits_yields_each_rows_head_in_chunks_and_empties_the_list():
    hs = [mx.ones((1, 5, 2)), mx.ones((1, 2, 2)) * 2]
    out = list(mem_budget.row_logits(hs, 2, lambda h: h * 3))
    assert hs == [] and [o.shape for o in out] == [(5, 2), (2, 2)]
    assert out[0].dtype == mx.float32 and float(out[1][0, 0]) == 6.0


def test_row_logits_holds_only_the_yielded_logits_between_rows():
    """While suspended at a row's logits the generator frame keeps no chunk
    list or activations: either would be another whole [S, V] copy beside
    the logits the caller holds (12 GiB at 12288 tokens on a 248k vocab)."""
    gen = mem_budget.row_logits([mx.ones((1, 5, 2)), mx.ones((1, 3, 2))], 2, lambda h: h)
    first = next(gen)
    held = {k: v for k, v in gen.gi_frame.f_locals.items()
            if isinstance(v, mx.array) or (isinstance(v, list) and v and k != "rows")}
    assert set(held) == {"out"} and held["out"] is first
    assert gen.gi_frame.f_locals["rows"][0] is None
