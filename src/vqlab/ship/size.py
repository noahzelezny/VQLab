#!/usr/bin/env python3
"""vqlab size: an artifact's size three ways, from its own headers.

    vqlab size <artifact> [--json] [--name-check]

text (the headline every card quotes), + vision tower, + MTP head (indexed
or sidecar), and the full download. The 397B indexes its MTP head while
GLM and DeepSeek ship it as a sidecar, so "index total" is not "text".
Then the whole-model bpw (text bytes x 8 / text weights: what a rung's
name carries) and the VQ-coded surface's own rate. --name-check compares
the first against the bpw in the directory name (exit 1 when it is off).
"""
from __future__ import annotations

import argparse
import json
import sys

from vqlab.core.artifacts.artifact import sizes
from vqlab.core.artifacts.artifact_size import (  # noqa: F401  (index_total_size re-exported)
    GIB,
    index_total_size,
    name_check,
    text_bpw,
)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqlab size", description=__doc__.split("\n")[0])
    ap.add_argument("artifact")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--check-index", action="store_true",
                    help="exit 1 if the index's metadata.total_size is missing or differs from the "
                         "shards' tensor bytes (loaders size and place models by it)")
    ap.add_argument("--fix-index", action="store_true",
                    help="rewrite metadata.total_size from the shards (the weight_map is "
                         "unchanged); a shipped artifact then needs its index re-published")
    ap.add_argument("--name-check", action="store_true",
                    help="exit 1 if the whole-model bpw is off the bpw in the directory name "
                         "by half a step (0.05) or more")
    a = ap.parse_args(argv)
    if a.name_check:
        named, got, state = name_check(a.artifact)
        print(f"name bpw {named} vs whole-model bpw (text) {got:.2f}: {state}")
        return 0 if state == "ok" else 1
    if a.check_index or a.fix_index:
        import pathlib
        from vqlab.core.artifacts.artifact import Artifact, write_index
        art = Artifact.open(a.artifact)
        p = pathlib.Path(a.artifact) / "model.safetensors.index.json"
        doc = json.loads(p.read_text())
        have, want, state = index_total_size(a.artifact)
        print(f"index total_size {have} vs tensor bytes {want}: {state}")
        if have != want and a.fix_index:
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
        if a.fix_index:
            print(f"--fix-index: {p.name} already correct; nothing rewritten")
            return 1                      # a writer that changed nothing
        return 0 if have == want else 1
    s = sizes(a.artifact)
    r = text_bpw(a.artifact)
    s.update(text_params=r.text_params, whole_model_bpw=round(r.bpw, 4),
             vq_params=r.vq_params, vq_bpw=round(r.vq_bpw, 4))
    if a.json:
        print(json.dumps(s, indent=1))
        return 0
    mtp = s["mtp"] + s["mtp_sidecar"]
    where = (f", sidecar {', '.join(s['mtp_files'])}" if s["mtp_files"]
             else ", indexed" if s["mtp"] else "")
    print(f"text weights      {s['text'] / GIB:8.2f} GiB")
    print(f"+ vision tower    {(s['text'] + s['tower']) / GIB:8.2f} GiB"
          f"   (tower {s['tower'] / GIB:.2f})")
    print(f"+ MTP head        {(s['text'] + s['tower'] + mtp) / GIB:8.2f} GiB"
          f"   (head {mtp / GIB:.2f}{where})")
    print(f"full download     {s['download'] / GIB:8.2f} GiB")
    print(f"whole-model bpw (text) {r.bpw:5.2f}   ({r.text_params / 1e9:.2f}B weights)")
    print(f"VQ-surface bpw         {r.vq_bpw:5.2f}   ({r.vq_params / 1e9:.2f}B weights VQ-coded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
