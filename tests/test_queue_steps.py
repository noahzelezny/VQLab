"""queue/steps: which step args are inputs and outputs, and the preflight redirect."""
from vqlab.queue import steps


def test_kl_pair_reads_the_per_position_dir_kl_ladder_writes(tmp_path):
    # 2026-10-18 F208 preflight: kl-pair's --per-pos-dir was taken for an
    # output, redirected to an empty folder, and never checked to exist
    assert steps.path_args(["--per-pos-dir", "/V/pp"], "kl-ladder") == ([], ["/V/pp"])
    assert steps.path_args(["--per-pos-dir", "/V/pp"], "kl-pair") == (["/V/pp"], [])
    om = {}
    steps.redirect_outs(["--per-pos-dir", "/V/pp"], tmp_path / "score", om, "kl-ladder")
    assert steps.redirect_outs(["--per-pos-dir", "/V/pp", "--arm", "a"],
                               tmp_path / "pair", om, "kl-pair") == \
        ["--per-pos-dir", str(tmp_path / "score" / "pp"), "--arm", "a"]


def test_a_dir_name_argument_is_checked_as_its_dir():
    # 2026-10-23 F216: kl-snapshots --ref-per-pos DIR:NAME was checked as the
    # literal path DIR:NAME and the step failed before it ran
    assert steps.path_args(["--ref-per-pos", "/V/perpos:base"], "score") == (["/V/perpos"], [])
    assert steps.bare_path("prose=/V/c") == "/V/c"
    assert steps.bare_path("http://x") == "http://x"
    # preflight's redirect keeps the name: strip_name still strips a prefix only
    assert steps.strip_name("/V/perpos:base") == "/V/perpos:base"
    assert steps.path_args(["--tuned=/V/run:40"], "score") == (["/V/run"], [])


def test_a_colon_in_any_other_path_is_part_of_the_path():
    """Only a flag known to take DIR:NAME loses a trailing `:name`."""
    assert steps.path_args(["--model", "/V/a:b", "/V/c:d"], "score") == (["/V/a:b", "/V/c:d"], [])
    assert steps.bare_path("/V/run:40") == "/V/run:40"
    assert steps.bare_path("/V/run:40", "--tuned") == "/V/run"


def test_a_flag_owns_only_its_own_value():
    """`--flag=value` owns no next arg, and a flag's value is followed by
    positionals: neither is taken for the flag's (stripped of a :name, or
    counted as its output)."""
    got = steps.path_args(["--tuned=/V/run:4", "/V/a:b"], "score")
    assert got == (["/V/run", "/V/a:b"], [])
    got = steps.path_args(["--per-pos-dir=/V/pp", "/V/x"], "kl-ladder")
    assert got == (["/V/x"], ["/V/pp"])
    assert steps.path_args(["--tuned", "/V/r:2", "/V/a:b"], "score") == (["/V/r", "/V/a:b"], [])
