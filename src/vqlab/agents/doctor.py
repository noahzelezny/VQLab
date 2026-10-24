#!/usr/bin/env python3
"""vqlab doctor: which interpreter, packages, storage and credentials this run would use.

    vqlab doctor            # report; exit 1 if anything would stop a fit or a score
    vqlab doctor --json

Operators lost hours on 2026-10-02 to commands that ran under the wrong
interpreter, without `vqlab` on PATH, or without the Hugging Face token.
This prints every one of those facts, from the running process, and touches
no GPU (it reads the Metal device description, never allocates on it).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import shutil
import sys

from vqlab import config as _config
from vqlab.agents import thermal_guard
from vqlab.core.box import thermal
from vqlab.util.hashing import sha256_file
from vqlab.util.fs import GIB


# Disk: writers refuse below their own margins; say so before they do
LOW_FREE_WARN_GIB = 200
LOW_FREE_PROBLEM_GIB = 30
STALE_DAYS = 14
# a campaign folder is named for its finding (F197-vision-exp) or its date
CAMPAIGN = re.compile(r"^(F\d{2,4})\b")


def _findings_text() -> str:
    try:
        return _config.findings_log().read_text()
    except OSError:
        return ""


def stale_scratch(root, now=None) -> list:
    """Top-level scratch folders untouched for STALE_DAYS+ days whose name no
    finding mentions (an F-prefixed name counts as its finding's): campaign
    leftovers nobody closed. Metadata only -- no du over terabytes."""
    import time
    root = pathlib.Path(root)
    if not root.is_dir():
        return []
    now = now or time.time()
    text = _findings_text()
    out = []
    preflight = _config.preflight_dir().name
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_", preflight)):
            continue
        age = (now - d.stat().st_mtime) / 86400
        if age < STALE_DAYS:
            continue
        m = CAMPAIGN.match(d.name)
        if (m and m.group(1) in text) or d.name in text:
            continue
        out.append({"name": d.name, "age_days": int(age)})
    return sorted(out, key=lambda x: -x["age_days"])


# architectures the lab's families load through mlx-lm (the family's model_type)
ARCHES = ("deepseek_v4", "qwen3_5_moe", "qwen3_5", "gemma4", "glm4_moe", "qwen4_exp")


def _pkg(name):
    try:
        from importlib.metadata import version
        v = version(name)
    except Exception:
        v = None
    spec = importlib.util.find_spec(name.replace("-", "_"))
    path = None
    if spec and spec.origin:
        path = str(pathlib.Path(spec.origin).parent)
    elif spec and spec.submodule_search_locations:          # namespace package (mlx)
        path = str(list(spec.submodule_search_locations)[0])
    return {"version": v, "path": path}


def package_version(name: str) -> str | None:
    """An installed distribution's version, or None."""
    return _pkg(name)["version"]


def metal_info() -> dict:
    """{"available", "device", "memory_gib"} of this machine's GPU, or
    {"available": False, "error"} when mlx cannot say."""
    try:
        import mlx.core as mx
        dev_info = getattr(mx, "device_info", None) or mx.metal.device_info
        info = dev_info() if mx.metal.is_available() else {}
        return {"available": mx.metal.is_available(), "device": info.get("device_name"),
                "memory_gib": round(info.get("memory_size", 0) / GIB)}
    except Exception as e:
        return {"available": False, "error": str(e)}


def memory_info() -> dict:
    """RAM, what is available now, the pressure level and the top holders."""
    from vqlab.core.box import memory
    try:
        return {"ram_gib": round(memory.ram_bytes() / GIB, 1),
                "available_gib": round(memory.available_bytes() / GIB, 1),
                "pressure": memory.pressure(),
                "holders": [str(h) for h in memory.top_holders(3)]}
    except (OSError, ValueError, AttributeError) as e:
        return {"error": str(e)}


def _hf_token():
    if os.environ.get("HF_TOKEN"):
        return "$HF_TOKEN"
    home = pathlib.Path(os.environ.get("HF_HOME", pathlib.Path.home() / ".cache/huggingface"))
    return str(home / "token") if (home / "token").exists() else None


def cache_problems(caches=None, scratch=None) -> list:
    """A registered KL teacher cache is reference data: the release gate's
    numbers are measured against it. One that is missing is a broken gate, and
    one that lives in scratch is one cleanup away from it (the 397B's
    full-vocab caches were deleted with scratch on 2026-10-03). Keep caches
    beside the teachers (<teachers>/caches/<teacher>/)."""
    from vqlab.family import registry
    caches = registry.teacher_caches() if caches is None else caches
    s = os.path.realpath(scratch or _config.scratch())
    out = []
    for c in caches:
        p = _config.expand(c.get("path") or "")
        name = f"{c.get('teacher')} {c.get('corpus')} cache"
        if not p or not os.path.isdir(p):
            out.append(f"{name} is registered but missing: {p} (its KL gate cannot run)")
        elif os.path.realpath(p) == s or os.path.realpath(p).startswith(s + os.sep):
            out.append(f"{name} lives in scratch ({p}); move it to <teachers>/caches/ "
                       "and update teacher_caches.json, or a cleanup can delete it")
    return out


def distill_exports(scratch=None) -> list[dict]:
    """Every `kl-snapshots --export` artifact under scratch (`<run>/exports/
    step_N`, ~36 GB each on the 35B): {path, bytes, rebuildable} where
    rebuildable means its run still keeps the snapshot (scratch's `exports`
    class, which lists it with its rm line)."""
    from vqlab.agents import scratch as reclaim
    from vqlab.util.fs import dir_bytes
    items, kept = reclaim.export_items([pathlib.Path(scratch or _config.scratch())], [])
    return ([{"path": i.path, "bytes": i.bytes, "rebuildable": True} for i in items]
            + [{"path": k.path, "bytes": dir_bytes(pathlib.Path(k.path)),
                "rebuildable": False} for k in kept])


def exports_note(exports: list[dict]) -> list[str]:
    """The note doctor prints for `distill_exports` (none when there are none)."""
    if not exports:
        return []
    n_re = sum(e["rebuildable"] for e in exports)
    size = sum(e["bytes"] for e in exports) / GIB
    return [f"{len(exports)} distill snapshot export(s) under runs' exports/ ({size:.1f} GiB, "
            f"{n_re} rebuildable from their run): `vqlab lab scratch reclaimable` lists them"]


def thermal_problems() -> list[str]:
    """Processes a thermal-guard left stopped with no guard running, and
    the line that resumes them."""
    left = thermal_guard.left_stopped(thermal.guard_paused_path(), thermal_guard.lock_path())
    if not left:
        return []
    return ["thermal-guard left processes stopped and no guard is running: "
            + ", ".join(f"{t.command} (pid {t.pid})" for t in left)
            + f"; resume them with `{thermal_guard.recovery_hint(t.pid for t in left)}` "
            "(or start `vqlab lab thermal-guard`, which resumes them)"]


def report():
    import vqlab
    from vqlab import config as C
    r = {"python": sys.executable, "vqlab": {"version": getattr(vqlab, "__version__", None),
                                              "path": str(pathlib.Path(vqlab.__file__).parent)},
         "vqlab_on_path": shutil.which("vqlab"), "packages": {}, "arch_files": {}, "storage": {},
         "hf_home": os.environ.get("HF_HOME"), "hf_token": _hf_token(),
         "problems": thermal_problems(), "notes": []}
    src = pathlib.Path(vqlab.__file__).parent.parent
    installed = _pkg("vqlab")["version"] is not None
    if (src.parent / "pyproject.toml").exists() and "site-packages" not in str(src):
        r["notes"].append(f"vqlab runs from the checkout {src}"
                          + (" (editable install)" if installed else
                             " via PYTHONPATH, not installed: `pip install -e . --no-deps`"))
    own = pathlib.Path(sys.executable).parent / "vqlab"
    if own.exists() and r["vqlab_on_path"] != str(own):
        r["notes"].append(f"this interpreter's `vqlab` is {own}, but the shell's PATH "
                          f"{'finds ' + r['vqlab_on_path'] if r['vqlab_on_path'] else 'does not reach it'}: "
                          f"activate the environment, or call {own} directly")
    elif not own.exists() and not r["vqlab_on_path"]:
        r["notes"].append("`vqlab` is not installed in this interpreter: `pip install -e . --no-deps`, "
                          "or run `python -m vqlab.cli`")
    for p in ("mlx", "mlx-lm", "mlx-vlm", "knurlogic"):
        r["packages"][p] = _pkg(p)
    if not r["packages"]["mlx"]["version"]:
        r["problems"].append("mlx is not importable in this interpreter: nothing can fit or score")
    r["metal"] = metal_info()
    r["memory"] = memory_info()
    if r["memory"].get("pressure") == "critical":
        r["problems"].append("memory pressure is critical: long jobs will pause (exit 75) "
                             "until it eases; see the holders above")
    mlm = r["packages"]["mlx-lm"]["path"]
    if mlm:
        for arch in ARCHES:
            try:
                spec = importlib.util.find_spec(f"mlx_lm.models.{arch}")
            except Exception:
                spec = None
            r["arch_files"][arch] = sha256_file(spec.origin)[:12] if spec and spec.origin else None
            if r["arch_files"][arch] is None:
                r["notes"].append(f"mlx-lm has no {arch} architecture: VQLab cannot load, score or "
                                  f"convert that family in this interpreter")
    for key, fn in (("scratch", C.scratch), ("models", C.models), ("teachers", C.teachers)):
        p = fn()
        ok = p.exists()
        free = shutil.disk_usage(p).free / GIB if ok else None
        r["storage"][key] = {"path": str(p), "exists": ok,
                             "writable": ok and os.access(p, os.W_OK),
                             "free_gib": round(free, 1) if free is not None else None}
        if not ok:
            r["problems"].append(f"{key} root {p} does not exist (unmounted volume?)")
        elif free < LOW_FREE_PROBLEM_GIB:
            r["problems"].append(f"{key} volume has {free:.0f} GiB free: writers will refuse; "
                                 f"run `vqlab lab scratch reclaimable`")
        elif free < LOW_FREE_WARN_GIB:
            r["notes"].append(f"{key} volume has {free:.0f} GiB free (under {LOW_FREE_WARN_GIB})")
    for w in C.legacy_warnings():
        r["notes"].append("WARNING: " + w)
    r["stale_scratch"] = stale_scratch(C.scratch())
    if r["stale_scratch"]:
        names = ", ".join(f"{d['name']} ({d['age_days']}d)" for d in r["stale_scratch"][:8])
        more = len(r["stale_scratch"]) - 8
        r["notes"].append(f"{len(r['stale_scratch'])} scratch folder(s) untouched for "
                          f"{STALE_DAYS}+ days and named in no finding: {names}"
                          + (f" and {more} more" if more > 0 else "")
                          + ". Close them out (AGENTS.md: close a campaign's scratch)")
    r["notes"].extend(exports_note(r.setdefault("distill_exports", distill_exports())))
    r["problems"].extend(cache_problems())
    from vqlab.agents import updates
    r["release"] = updates.release_doc()
    if not r["hf_token"]:
        r["notes"].append("no Hugging Face token (HF_TOKEN or $HF_HOME/token): downloads of gated "
                          "repos and publish will fail")
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqlab doctor", description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    r = report()
    if a.json:
        print(json.dumps(r, indent=1))
        return 1 if r["problems"] else 0
    print(f"python      {r['python']}")
    print(f"vqlab       {r['vqlab']['version']}  {r['vqlab']['path']}")
    print(f"on PATH     {r['vqlab_on_path'] or '-'}")
    for p, v in r["packages"].items():
        print(f"{p:11s} {v['version'] or '-':12s} {v['path'] or ''}")
    m = r["metal"]
    print(f"metal       {m.get('device') or '-'}  {m.get('memory_gib', '-')} GiB" if m.get("available")
          else f"metal       unavailable {m.get('error', '')}")
    mem = r["memory"]
    print(f"memory      {mem['available_gib']} of {mem['ram_gib']} GiB available, pressure "
          f"{mem['pressure']}; top: {', '.join(mem['holders']) or '-'}" if "error" not in mem
          else f"memory      unknown {mem['error']}")
    for k, v in r["arch_files"].items():
        print(f"arch        {k}.py " + (f"sha {v}" if v else "MISSING"))
    for k, v in r["storage"].items():
        print(f"{k:11s} {v['path']}  " + (f"{v['free_gib']} GiB free" if v["exists"] else "MISSING"))
    print(f"HF_HOME     {r['hf_home'] or '-'}  token: {'yes' if r['hf_token'] else 'no'}")
    if r["release"]["update"]:
        print(f"update      vqlab {r['release']['latest']} is out: {r['release']['command']}")
    for n in r["notes"]:
        print(f"note: {n}")
    for p in r["problems"]:
        print(f"PROBLEM: {p}")
    return 1 if r["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
