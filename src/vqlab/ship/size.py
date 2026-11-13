#!/usr/bin/env python3
"""vqlab size: an artifact's size three ways, from its own headers.

    vqlab size <artifact> [--json] [--name-check]

text (the headline every card quotes), + vision tower, + MTP head (indexed
or sidecar), and the full download. The 397B indexes its MTP head while
GLM and DeepSeek ship it as a sidecar, so "index total" is not "text".
Then the whole-model bpw (text bytes x 8 / text weights: what a rung's
name carries) and the VQ-coded surface's own rate. --name-check compares
the first against the bpw in the directory name (exit 1 unless it matches;
not combinable with --json).
"""
from __future__ import annotations

import argparse
import json
import sys

from vqlab.core.artifacts.artifact_size import (  # noqa: F401  (index_total_size re-exported)
    GIB,
    index_total_size,
    name_check,
    size_report,
)


def check_index(path: str, fix: bool) -> int:
    """`--check-index` / `--fix-index`: 0 when the index total_size is right
    (or was just fixed), 1 when it is wrong (or a fix had nothing to do)."""
    import pathlib
    from vqlab.core.artifacts.artifact import Artifact, write_index
    art = Artifact.open(path)
    p = pathlib.Path(path) / "model.safetensors.index.json"
    doc = json.loads(p.read_text())
    have, want, state = index_total_size(path)
    print(f"index total_size {have} vs tensor bytes {want}: {state}")
    if have != want and fix:
        md = {k: v for k, v in (doc.get("metadata") or {}).items() if k != "total_size"}
        write_index(art.dir, art.index, total_size=want, metadata=md)
        print(f"rewrote {p.name} (total_size {want})")
        from vqlab.records import provenance
        if (art.dir / provenance.RECORD).exists():
            # an in-place edit is an AMENDMENT: the prior record goes to
            # history, and this one says exactly what changed
            provenance.write_build_record(
                art.dir, tool="size --fix-index",
                argv=["size", str(art.dir), "--fix-index"],
                method={"recorded_by": "size --fix-index",
                        "note": f"index metadata.total_size {have} -> {want} (tensor bytes); "
                                "weight_map and every shard unchanged"},
                full_hash={"model.safetensors.index.json"})
            print("build record amended (prior record kept in history)")
        return 0
    if fix:
        print(f"--fix-index: {p.name} already correct; nothing rewritten")
        return 1                      # a writer that changed nothing
    return 0 if have == want else 1


def check_name(path: str) -> int:
    """`--name-check`: 0 when the name's bpw is the whole-model bpw, else 1
    (off, no bpw in the name, or "bpw unknown" as plain `vqlab size` says)."""
    try:
        named, got, state = name_check(path)
    except (ValueError, KeyError) as e:
        print(f"bpw unknown: {e}")
        return 1
    print(f"name bpw {named} vs whole-model bpw (text) {got:.2f}: {state}")
    return 0 if state == "ok" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqlab size", description=__doc__.split("\n")[0])
    ap.add_argument("artifact")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true")
    ap.add_argument("--check-index", action="store_true",
                    help="exit 1 if the index's metadata.total_size is missing or differs from the "
                         "shards' tensor bytes (loaders size and place models by it)")
    ap.add_argument("--fix-index", action="store_true",
                    help="rewrite metadata.total_size from the shards (the weight_map is "
                         "unchanged); a shipped artifact then needs its index re-published")
    out.add_argument("--name-check", action="store_true",
                     help="exit 0 only if the whole-model bpw is within half a step (0.05) of "
                          "the bpw in the directory name; 1 when it is off, when the name "
                          "carries no bpw, or when the weights cannot be counted")
    a = ap.parse_args(argv)
    if a.name_check:
        return check_name(a.artifact)
    if a.check_index or a.fix_index:
        return check_index(a.artifact, a.fix_index)
    s = size_report(a.artifact)
    if a.json:
        print(json.dumps(s, indent=1))
        return 0
    where = (f", sidecar {', '.join(s['mtp_files'])}" if s["mtp_files"]
             else ", indexed" if s["mtp"] else "")
    print(f"text weights      {s['text'] / GIB:8.2f} GiB")
    print(f"+ vision tower    {s['text_plus_tower'] / GIB:8.2f} GiB"
          f"   (tower {s['tower'] / GIB:.2f})")
    print(f"+ MTP head        {s['text_plus_tower_plus_mtp'] / GIB:8.2f} GiB"
          f"   (head {s['mtp_total'] / GIB:.2f}{where})")
    print(f"full download     {s['download'] / GIB:8.2f} GiB")
    if "bpw_error" in s:
        print(f"bpw unknown: {s['bpw_error']}")
        return 0
    print(f"whole-model bpw (text) {s['whole_model_bpw']:5.2f}"
          f"   ({s['text_params'] / 1e9:.2f}B weights)")
    print(f"VQ-surface bpw         {s['vq_bpw']:5.2f}"
          f"   ({s['vq_params'] / 1e9:.2f}B weights VQ-coded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
