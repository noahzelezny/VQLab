"""The leverage ranking rule (plan/leverage_rank.py), mlx-free: the jump in
traj_rel, the first layer against start_rel, rows in layer order, and the
one order alloc-sweep and layer-leverage's headline share."""
import json

import pytest

from vqlab.plan import alloc_sweep, leverage_rank


def _row(layer, traj, local=0.0):
    return {"layer": layer, "local_rel": local, "traj_rel": traj}


def _order(record):
    return leverage_rank.ranked(leverage_rank.jumps(record))


def test_ranks_by_the_rise_in_traj_rel_not_local_rel():
    rows = [_row(2, 0.05, local=0.9), _row(3, 0.30, local=0.1), _row(4, 0.32, local=0.8)]
    assert _order({"layers": rows}) == [3, 2, 4]


def test_the_first_layer_is_measured_against_start_rel():
    rows = [_row(0, 0.21), _row(1, 0.30)]
    assert _order({"layers": rows, "start_rel": 0.2}) == [1, 0]
    assert _order({"layers": rows}) == [0, 1]           # an old record: against 0


def test_a_bare_row_list_ranks_against_zero():
    assert _order([_row(0, 0.1), _row(1, 0.5)]) == [1, 0]


def test_rows_are_taken_in_layer_order_not_file_order():
    rows = [_row(0, 0.1), _row(1, 0.5), _row(2, 0.55)]
    assert _order({"layers": rows[::-1]}) == _order({"layers": rows}) == [1, 0, 2]


@pytest.mark.parametrize("record", [{"top_jump": [3, 1], "final_traj_rel": 0.4},
                                    {"layers": []}, []],
                         ids=["summary", "empty-layers", "empty-list"])
def test_a_map_without_rows_is_refused(record):
    with pytest.raises(SystemExit, match="ranks no layers"):
        leverage_rank.jumps(record)


def test_alloc_sweep_orders_layers_as_the_headline_does(tmp_path):
    record = {"layers": [_row(0, 0.21, 0.5), _row(1, 0.30), _row(2, 0.32, 0.1)],
              "start_rel": 0.2}
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(record))
    order, _ = alloc_sweep.rank_layers([str(path)])
    assert order == _order(record) == [1, 2, 0]


def test_alloc_sweep_refuses_a_summary_instead_of_a_map(tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps({"top_jump": [1], "final_traj_rel": 0.3}))
    with pytest.raises(SystemExit, match="ranks no layers"):
        alloc_sweep.rank_layers([str(path)])
