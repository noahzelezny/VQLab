"""queue/steps: which step args are inputs and outputs, and the preflight redirect."""
from vqlab import config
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
    assert steps.bare_path("/V/run:150", "--init-from") == "/V/run"   # train --init-from RUN[:STEP]
    assert steps.bare_paths("/V/a:128,/V/b", "--skip-seen-from") == ["/V/a", "/V/b"]
    assert steps.bare_paths("/V/a:1,/V/b", "--tuned") == ["/V/a:1,/V/b"]   # not a list flag
    assert steps.path_args(["--skip-seen-from", "/V/a:128,/V/b:32", "--out", "/V/c"],
                           "train")[0] == ["/V/a", "/V/b"]
    assert steps.path_args(["--skip-seen-from=/V/a,/V/b:3"])[0] == ["/V/a", "/V/b"]
    # a relative item is no path in either form
    assert (steps.path_args(["--skip-seen-from=/V/a,b"])[0]
            == steps.path_args(["--skip-seen-from", "/V/a,b"])[0] == ["/V/a"])


def test_a_flag_owns_only_its_own_value():
    """`--flag=value` owns no next arg, and a flag's value is followed by
    positionals: neither is taken for the flag's (stripped of a :name, or
    counted as its output)."""
    got = steps.path_args(["--tuned=/V/run:4", "/V/a:b"], "score")
    assert got == (["/V/run", "/V/a:b"], [])
    got = steps.path_args(["--per-pos-dir=/V/pp", "/V/x"], "kl-ladder")
    assert got == (["/V/x"], ["/V/pp"])
    assert steps.path_args(["--tuned", "/V/r:2", "/V/a:b"], "score") == (["/V/r", "/V/a:b"], [])


def test_a_train_preflight_names_its_real_out(tmp_path, monkeypatch):
    """A preflight of `fit distill train` writes to the preflight dir; the
    step's env says where the real run writes, so the trainer's memory guard
    can price from a sibling run measured beside the real --out."""
    st = {"name": "train", "cmd": "distill",
          "args": ["train", "--artifact", "/V/a", "--out", "/V/runs/b", "--steps", "100"]}
    om = {}
    args = steps.redirect_outs(st["args"] + ["--steps", "2"], tmp_path / "pf", om, st["cmd"])
    pf_out = str(tmp_path / "pf" / "b")
    assert args[args.index("--out") + 1] == pf_out
    outs = steps.preflight_outs(args, {**om, "/V/other": str(tmp_path / "x")})
    assert outs == {pf_out: "/V/runs/b"}            # this step's outputs only
    state = {"tree": str(tmp_path), "qdir": "q", "commit": "c"}
    env = steps.env(state, outs)
    monkeypatch.setenv(config.PREFLIGHT_OUTS_ENV, env[config.PREFLIGHT_OUTS_ENV])
    assert str(config.preflight_real_out(pf_out)) == "/V/runs/b"
    assert config.preflight_real_out("/V/elsewhere") is None
    # a real step's env carries none, nor one inherited from the runner's
    assert config.PREFLIGHT_OUTS_ENV not in steps.env(state)


def test_paths_under_linux_mount_and_home_roots_are_pathlike():
    text = 'a = "/mnt/store/x.json"; b = "/home/u/run"'
    assert steps._PATHLIKE.findall(text) == ["/mnt/store/x.json", "/home/u/run"]


def test_earlier_output_is_the_longest_output_a_path_lies_under():
    outs = {"/V/build", "/V/build/pin"}
    assert steps.earlier_output("/V/build/pin/config.json", outs) == "/V/build/pin"
    assert steps.earlier_output("/V/build", outs) == "/V/build"
    assert steps.earlier_output("/V/buildx", outs) is None


def test_after_must_be_a_list_of_names():
    st = {"name": "s", "cmd": "smoke", "args": ["--n", "1"], "preflight": {"skip": "x"}}
    assert steps.validate({"steps": [dict(st)], "after": ["night-a", "/q/1-b"]}) == []
    assert steps.validate({"steps": [dict(st)], "after": "night-a"}) == [
        "after must be a list of queue dirs or queue names"]
    for bad in (True, 0, -5, "60"):
        assert steps.validate({"steps": [dict(st)], "after_timeout_s": bad}) == [
            "after_timeout_s must be a positive number of seconds (absent: unbounded)"]
    assert steps.validate({"steps": [dict(st)], "after_timeout_s": 3600}) == []


def test_an_after_dir_must_be_absolute():
    st = {"name": "s", "cmd": "smoke", "args": ["--n", "1"], "preflight": {"skip": "x"}}
    assert steps.validate({"steps": [dict(st)], "after": ["q/1-a"]}) == [
        "after: a queue dir must be an absolute path (a name needs no slash)"]
    assert steps.validate({"steps": [dict(st)], "after": ["/q/1-a", "night-a"]}) == []
