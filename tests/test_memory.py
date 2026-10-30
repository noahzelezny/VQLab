"""core/box/memory.py: what is available, who holds it, the pressure
watchdog and the preflight refusals (no allocation; the machine's numbers
are faked)."""
import pytest

from vqlab.core.box import memory as M
from vqlab.util.fs import GIB

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  100.
Pages active:                                 999.
Pages inactive:                              200.
Pages speculative:                            30.
Pages wired down:                             999.
Pages purgeable:                               4.
"""


def test_vm_stat_counts_free_inactive_speculative_purgeable():
    assert M.parse_vm_stat(VM_STAT) == 16384 * 334


def test_vm_stat_counts_file_backed_cache_when_it_exceeds_the_inactive_list():
    cached = VM_STAT + "File-backed pages:                          500.\n"
    assert M.parse_vm_stat(cached) == 16384 * (100 + 4 + 500)
    small = VM_STAT + "File-backed pages:                           50.\n"
    assert M.parse_vm_stat(small) == 16384 * 334


def test_meminfo_reads_mem_available():
    assert M.parse_meminfo("MemTotal: 10 kB\nMemAvailable:    2048 kB\n") == 2048 * 1024


def test_the_live_machine_answers():
    assert 0 < M.available_bytes() <= M.ram_bytes()
    assert M.pressure() in ("normal", "warn", "critical")
    assert all(h.rss_bytes >= 0 for h in M.top_holders(2))


def _machine(monkeypatch, ram_gib, avail_gib):
    monkeypatch.setattr(M, "ram_bytes", lambda: ram_gib * GIB)
    monkeypatch.setattr(M, "available_bytes", lambda: avail_gib * GIB)
    monkeypatch.setattr(M, "top_holders", lambda n=5: [M.Holder(7, 3 * GIB, "hog")])


def test_require_bytes_refuses_too_big_and_pauses_too_busy(monkeypatch):
    _machine(monkeypatch, 96, 20)
    with pytest.raises(ValueError, match="larger machine"):
        M.require_bytes(100 * GIB, "x")
    with pytest.raises(M.MemoryPressure) as e:
        M.require_bytes(30 * GIB, "x")
    assert "hog (pid 7) 3.0 GiB" in e.value.report()
    assert e.value.report().startswith("PAUSED-MEMORY:")
    M.require_bytes(10 * GIB, "x")


def test_pressure_falls_back_to_the_available_fraction(monkeypatch):
    monkeypatch.setattr(M.sys, "platform", "linux")
    _machine(monkeypatch, 100, 3)
    assert M.pressure() == "critical"
    with pytest.raises(M.MemoryPressure, match="critical"):
        M.watchdog("training")
    _machine(monkeypatch, 100, 8)
    assert M.pressure() == "warn"
    _machine(monkeypatch, 100, 50)
    assert M.pressure() == "normal"
    M.watchdog("training")


def test_wait_for_room_until_it_fits_or_stops(monkeypatch):
    monkeypatch.setattr(M.sys, "platform", "linux")
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    avail = iter([1] * 4 + [60] * 4)
    monkeypatch.setattr(M, "ram_bytes", lambda: 100 * GIB)
    monkeypatch.setattr(M, "available_bytes", lambda: next(avail) * GIB)
    assert M.wait_for_room(10 * GIB, 0, lambda: False)
    assert not M.wait_for_room(10 * GIB, 0, lambda: True)


def test_allocation_failures_are_recognized():
    assert M.is_allocation_failure(RuntimeError("[metal::malloc] Unable to allocate 9 bytes"))
    assert not M.is_allocation_failure(RuntimeError("shape mismatch"))
    assert not M.is_allocation_failure(ValueError("alloc"))


def test_guard_refuses_before_loading_or_sets_the_limit(monkeypatch):
    _machine(monkeypatch, 96, 50)
    limits = []
    monkeypatch.setattr(M, "apply_limit", limits.append)
    capped = []
    monkeypatch.setattr(M, "cap_cache", lambda: capped.append(True))
    monkeypatch.setattr(M, "gpu_working_set_bytes", lambda: 84 * GIB)
    rec = M.guard(10 * GIB, "x", False, lambda _m: None)
    assert rec == {"estimate_gib": 10.0, "forced": False, "limit_applied": True,
                   "limit_gib": 46.0}
    assert limits == [46 * GIB]
    assert capped == [True]
    # --force-memory skips the preflight and the limit, not the cache cap
    assert M.guard(10 * GIB, "x", True, lambda _m: None)["limit_applied"] is False
    assert limits == [46 * GIB] and capped == [True, True]
    with pytest.raises(M.TooLargeForMachine):
        M.guard(200 * GIB, "x", False, lambda _m: None)
    with pytest.raises(M.MemoryPressure):
        M.guard(60 * GIB, "x", False, lambda _m: None)
    # the GPU's working set caps the limit when it is the smaller
    monkeypatch.setattr(M, "gpu_working_set_bytes", lambda: 40 * GIB)
    assert M.guard(10 * GIB, "x", False, lambda _m: None)["limit_gib"] == 40.0


def test_gpu_working_set_falls_back_to_ram(monkeypatch):
    import builtins
    import sys
    import types
    monkeypatch.setattr(M, "ram_bytes", lambda: 96 * GIB)
    fake = types.ModuleType("mlx.core")
    fake.device_info = lambda: {"max_recommended_working_set_size": 84 * GIB}
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    sys.modules["mlx"].core = fake
    assert M.gpu_working_set_bytes() == 84 * GIB
    fake.device_info = dict                       # a device that reports no working set
    assert M.gpu_working_set_bytes() == 96 * GIB

    def no_device():
        raise RuntimeError("no Metal device")
    fake.device_info = no_device
    assert M.gpu_working_set_bytes() == 96 * GIB
    real_import = builtins.__import__

    def no_mlx(name, *a, **k):
        if name.startswith("mlx"):
            raise ImportError(name)
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_mlx)
    assert M.gpu_working_set_bytes() == 96 * GIB


def test_a_job_past_the_gpu_working_set_is_too_large_even_with_memory_free(monkeypatch):
    _machine(monkeypatch, 96, 90)
    monkeypatch.setattr(M, "gpu_working_set_bytes", lambda: 70 * GIB)
    with pytest.raises(M.TooLargeForMachine, match=r"GPU keeps at most 70\.0 GiB"):
        M.require_bytes(75 * GIB, "x")
    M.require_bytes(60 * GIB, "x")


def test_force_memory_skips_the_guard_and_is_recorded(monkeypatch):
    _machine(monkeypatch, 0, 0)
    logged = []
    assert M.guard(10 * GIB, "x", True, logged.append) == {
        "estimate_gib": 10.0, "forced": True, "limit_applied": False}
    assert "--force-memory" in logged[0]


def test_step_watchdog_trips_at_critical_and_is_off_when_forced(monkeypatch):
    monkeypatch.setattr(M, "pressure", lambda: "critical")
    _machine(monkeypatch, 96, 1)
    M.step_watchdog("x", True)()          # --force-memory: the pressure check is off
    with pytest.raises(M.MemoryPressure, match="during x"):
        M.step_watchdog("x", False)()


def test_exit_codes_refuse_a_job_too_large_and_pause_one_under_pressure(capsys):
    with pytest.raises(SystemExit, match="REFUSED: too big"), M.exit_codes():
        raise M.TooLargeForMachine("too big")
    with pytest.raises(SystemExit) as e, M.exit_codes():
        raise M.MemoryPressure("busy")
    assert e.value.code == M.PAUSED_EXIT and "busy" in capsys.readouterr().err
    with M.exit_codes():
        pass
