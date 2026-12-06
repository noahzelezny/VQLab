"""knurlogic_client.rank_logs reads a pipeline job's rank logs, and for a
load one machine serves alone (no job folder) the server's own log for the
port it serves on."""
from vqlab.core.box import knurlogic_client as kc

HEADER = "artifact  arm-a  (qwen3_5_moe, 36.4 GiB)\nruntime   stock mlx-lm\n"


def _cache(home, monkeypatch):
    monkeypatch.setattr(kc.pathlib.Path, "home", classmethod(lambda cls: home))
    root = home / ".cache/knurlogic"
    root.mkdir(parents=True)
    return root


def test_job_rank_logs_win(tmp_path, monkeypatch):
    root = _cache(tmp_path, monkeypatch)
    (root / "jobs/j1").mkdir(parents=True)
    (root / "jobs/j1/rank0.log").write_text("artifact  arm-a\n")
    (root / "serve-8080.log").write_text("artifact  other\n")
    logs = kc.rank_logs("j1", {"here": None}, "http://127.0.0.1:8080/v1")
    assert logs == {"here": "artifact  arm-a\n"}


def test_single_machine_load_reads_its_server_log(tmp_path, monkeypatch):
    root = _cache(tmp_path, monkeypatch)
    (root / "serve-8080.log").write_text(HEADER)
    (root / "serve-8081.log").write_text("artifact  other\n")
    assert kc.rank_logs("j1", {"here": None}, "http://127.0.0.1:8080/v1") == {"here": HEADER}


def test_no_url_no_fallback(tmp_path, monkeypatch):
    root = _cache(tmp_path, monkeypatch)
    (root / "serve-8080.log").write_text(HEADER)
    assert kc.rank_logs("j1", {"here": None}) == {"here": ""}


def test_remote_machine_falls_back_over_ssh(monkeypatch):
    asked = []

    class _P:
        def __init__(self, stdout):
            self.stdout = stdout

    def run(argv, **kw):
        asked.append(argv[-1])
        return _P(HEADER if "serve-8080.log" in argv[-1] else "")

    monkeypatch.setattr("subprocess.run", run)
    logs = kc.rank_logs("j1", {"peer": "user@peer"}, "http://peer.test:8080/v1")
    assert logs == {"peer": HEADER}
    assert asked == ["cat ~/.cache/knurlogic/jobs/j1/rank*.log 2>/dev/null",
                     "cat ~/.cache/knurlogic/serve-8080.log 2>/dev/null"]
