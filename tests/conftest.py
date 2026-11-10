"""Put vqlab's stage folders on sys.path, as `vqlab <cmd>` does, so tests can
import runtime modules by their bare names (vq_switch, vq_dense, ...), and
the shared `lab_dirs` fixture."""
import atexit
import os
import pathlib
import shutil
import sys
import tempfile
import types

import pytest

# never create a lab folder in the real home directory (agents/first_run.py);
# set before anything runs, so subprocess `vqlab` calls inherit it too
os.environ["VQLAB_NO_SETUP"] = "1"
# ...and never write into the real lab: every store a test (or a `vqlab`
# subprocess it runs) could append to, and the Knurlogic models dir a finished
# preflight removes its links from, points into one throwaway folder. The
# writer-contract geo-builds filed 2,484 fixture fits into the real fit store
# before this (2026-10-10..17). A test that needs its own location still sets it.
_SANDBOX = pathlib.Path(tempfile.mkdtemp(prefix="vqlab-tests-"))
atexit.register(shutil.rmtree, _SANDBOX, ignore_errors=True)
for _var, _sub in (("VQLAB_FIT_STORE", "fits"), ("VQLAB_RECORDS", "records"),
                   ("VQLAB_QUEUE_DIR", "queues"), ("VQLAB_LOG_DIR", "log"),
                   ("VQLAB_PREFLIGHT_DIR", "preflight"), ("KNURLOGIC_MODELS", "models")):
    os.environ[_var] = str(_SANDBOX / _sub)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
# `import vqlab` no longer installs Knurlogic's architectures; the suite
# loads models the way the CLI does, so it opts in (VQLAB_VENDORED_ARCH=0: stock).
import vqlab  # noqa: E402
from vqlab import _layout  # noqa: E402,F401

vqlab.use_knurlogic_arch()


ROOT = pathlib.Path(__file__).resolve().parents[1]


def pytest_collection_modifyitems(config, items):
    """A `checkout` test needs the git tree (root docs, `git ls-files`, the
    GUI's source, the ratchet's linters); an unpacked sdist has none."""
    if (ROOT / ".git").exists():
        return
    skip = pytest.mark.skip(reason="needs the source checkout, not an sdist")
    for item in items:
        if item.get_closest_marker("checkout"):
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def _isolated():
    """Every test leaves the process as it found it: MLX's default device
    (a test, or library code such as `fit distill --device cpu`, may set
    it), every VQLAB_* variable, and vqlab.config's cached file reads."""
    import mlx.core as mx

    from vqlab import config
    device = mx.default_device()
    env = {k: v for k, v in os.environ.items() if k.startswith("VQLAB_")}
    yield
    mx.set_default_device(device)
    for k in [k for k in os.environ if k.startswith("VQLAB_") and k not in env]:
        del os.environ[k]
    os.environ.update(env)
    config._file_paths.cache_clear()
    config._file_table.cache_clear()


@pytest.fixture(autouse=True)
def _no_thermal_sensor(monkeypatch):
    """No test reads this machine's die: a hot box would pause a step
    watchdog mid-test. Tests of the thermal wait give it a fake sensor."""
    from vqlab.core.box import thermal
    monkeypatch.setattr(thermal, "die_temp", lambda: None)


@pytest.fixture
def cpu():
    """Run the test on the CPU device (tiny models; deterministic scatter-
    adds); `_isolated` restores the device after it."""
    import mlx.core as mx
    mx.set_default_device(mx.cpu)


@pytest.fixture
def lab_dirs(tmp_path, monkeypatch):
    """Every lab location these tests touch, each an empty folder under
    tmp_path: .records, .queues, .scratch, .teachers, .families, .models and
    .hf_cache (and .root)."""
    env = {"records": "VQLAB_RECORDS", "queues": "VQLAB_QUEUE_DIR", "scratch": "VQLAB_SCRATCH",
           "teachers": "VQLAB_TEACHERS_DIR", "families": "VQLAB_FAMILIES_DIR",
           "models": "VQLAB_MODELS_DIR", "hf_cache": "HF_HUB_CACHE"}
    dirs = {}
    for name, var in env.items():
        dirs[name] = tmp_path / name
        dirs[name].mkdir()
        monkeypatch.setenv(var, str(dirs[name]))
    return types.SimpleNamespace(root=tmp_path, **dirs)


def _tiny_staged(tmp_path_factory, name: str, **kw):
    """synthetic_model.tiny_staged_artifact(**kw), built on the CPU."""
    import mlx.core as mx

    from vqlab.selftest import synthetic_model as sm
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        return sm.tiny_staged_artifact(tmp_path_factory.mktemp(name), **kw)
    finally:
        mx.set_default_device(device)


@pytest.fixture(scope="module")
def staged_artifact(tmp_path_factory):
    """A tiny staged qwen3_5_moe artifact (two refinement stages on every
    expert stack, synthetic_model.tiny_staged_artifact), built on the CPU
    once per module."""
    return _tiny_staged(tmp_path_factory, "staged")


@pytest.fixture(scope="module")
def staged_artifact_sz(tmp_path_factory):
    """staged_artifact over a skip-zero base (its dead rows a row table)."""
    return _tiny_staged(tmp_path_factory, "staged-sz", skipzero=True)


@pytest.fixture(scope="module")
def staged_artifact_d8(tmp_path_factory):
    """staged_artifact over a d8-K256 base (widths 256): d8-K256 stages."""
    return _tiny_staged(tmp_path_factory, "staged-d8", k=256, dim=8, width=256)
