"""core/source/mem_budget.py: the streamed layer walk, one row
(stream_layers) and several (stream_rows), and the per-row head
(row_logits). CPU, fake layers; nothing is loaded."""
import mlx.core as mx

from vqlab.core.source import mem_budget


class _Core:
    def __init__(self, n):
        self.layers = [None] * n


def _no_eval(monkeypatch):
    monkeypatch.setattr(mem_budget, "eval_params_budgeted", lambda blk, b, *_: (0, 0))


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

    def spy(core, caches, h, lazy, forward, check=None, streamed=None):
        def watched(blk, c, ins):
            probe.ins = ins                  # the layer's input list, as the walk holds it
            return forward(blk, c, ins)
        return real(core, caches, h, lazy, watched, check, streamed)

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


class _Ple:
    """A fake block shaped like qwen4_exp's layer 1: n-gram shards that
    together exceed the budget, beside an expert stack and a norm."""
    def __init__(self):
        self.tensors = {f"ngram_embedding.shard_{i}.weight": mx.zeros((64, 64))
                        for i in range(4)}                    # 16 KiB each
        self.tensors["experts.gate_up_proj"] = mx.zeros((96, 64))   # 24 KiB
        self.tensors["norm.weight"] = mx.zeros((64,))

    def parameters(self):
        return self.tensors


def _evaluated(monkeypatch, streamed):
    """(names evaluated eagerly, kept bytes, skipped bytes) at a 40 KiB budget."""
    got = []
    monkeypatch.setattr(mem_budget.mx, "eval", got.extend)
    blk = _Ple()
    kept, skipped = mem_budget.eval_params_budgeted(blk, 40 * 1024 / mem_budget.GIB,
                                                    streamed, "layers.1.")
    names = {n for n, a in blk.tensors.items() if any(a is g for g in got)}
    return names, kept, skipped


def test_streamed_tables_leave_the_budget_and_the_rest_is_read_eagerly(monkeypatch):
    from vqlab.core.source.ple_stream import is_streamed_table
    names, kept, skipped = _evaluated(monkeypatch, is_streamed_table)
    assert names == {"experts.gate_up_proj", "norm.weight"}
    assert kept == 96 * 64 * 4 + 64 * 4 and skipped == 0


def test_without_streamed_the_budget_is_spent_cheapest_first(monkeypatch):
    """The behaviour before --stream-ple reached the walk, unchanged: the
    shards (each cheaper than the expert stack) take the budget and the
    expert stack is left lazy."""
    names, _, skipped = _evaluated(monkeypatch, None)
    assert "experts.gate_up_proj" not in names and "norm.weight" in names
    assert sum(n.startswith("ngram") for n in names) == 2
    assert skipped == 2 * 64 * 64 * 4 + 96 * 64 * 4


def test_stream_rows_hands_the_matcher_to_every_layer(monkeypatch):
    seen = []

    def spy(_blk, _b, streamed=None, prefix=""):
        seen.append((streamed, prefix))
        return 0, 0
    monkeypatch.setattr(mem_budget, "eval_params_budgeted", spy)

    def match(_k):
        return False
    mem_budget.stream_rows(_Core(2), [[None, None]], [mx.zeros((1, 1))], 8.0,
                           lambda _b, _c, h, _r: [h], streamed=match)
    assert seen == [(match, "layers.0."), (match, "layers.1.")]
