#!/usr/bin/env python3
"""teacher-prep: an official release -> an exact MLX-layout teacher, one command.

    vqlab teacher-prep --src <downloaded release dir> --out <teacher dir> [--layers 0-0]

Steps (each refuses loudly rather than guessing):
1. Guard: the source must be a real download (`hf download --local-dir`), never
   the HF cache. Cache blobs are content-addressed and shared; rewriting a
   header there corrupts every snapshot that points at it.
2. Relabel F8_E8M0 as U8 in the safetensors headers, in place: bytes untouched,
   header length unchanged (JSON whitespace pad), idempotent. mx.load refuses
   F8_E8M0; as U8 the E8M0 exponents load and the family sanitize decodes them.
3. Disk preflight: the output volume must hold about the source size again.
4. sanitize-stream (one layer at a time through the runtime's Model.sanitize;
   tensors the runtime model has no parameter for are dropped AND listed).

A CONSOLIDATED release (Mistral 5: params.json, consolidated-*.safetensors,
tekken.json; no config.json) is LINKED instead, in seconds and no disk: --out
gets the config.json and Hugging Face tokenizer files Knurlogic reads out of
the release, and relative links to its shards under the names every loader
globs. The tensors keep the maker's names and the runtime's sanitize maps them
on load, so the release folder must stay where it is.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import sys

from vqlab.build import sanitize_stream
from vqlab.core.artifacts.artifact import CONFIG, read_header, write_index
from vqlab.util.fs import GIB, read_json, write_json


def relabel_e8m0(src: pathlib.Path) -> int:
    n_t = 0
    for p in sorted(src.glob("*.safetensors")):
        h, base = read_header(p, with_base=True, metadata=True)
        hit = [k for k, v in h.items()
               if k != "__metadata__" and v["dtype"] == "F8_E8M0"]
        if not hit:
            continue
        for k in hit:
            h[k]["dtype"] = "U8"
        new, n = json.dumps(h, separators=(",", ":")).encode(), base - 8
        if len(new) > n:
            raise SystemExit(f"{p.name}: relabelled header grew ({len(new)} > {n})")
        with open(p, "r+b") as fh:
            fh.seek(8)
            fh.write(new + b" " * (n - len(new)))
        n_t += len(hit)
    return n_t


def guard_source(src: pathlib.Path) -> None:
    if not (src / "config.json").exists():
        raise SystemExit(f"{src}: no config.json")
    if "/hub/models--" in str(src.resolve()) or any(
            p.is_symlink() for p in src.glob("*.safetensors")):
        raise SystemExit(f"{src}: looks like the HF cache (symlinked blobs). "
                         "Download with `hf download <repo> --local-dir <dir>` "
                         "and point --src there; cache blobs are never rewritten.")


PARAMS = "params.json"


def link_consolidated(src: pathlib.Path, out: pathlib.Path) -> None:
    """Make `out` a teacher that is links into the consolidated release `src`."""
    try:
        from knurlogic.engine.families.mistral5 import tokenizer
        from knurlogic.machine import consolidated
    except ImportError as e:
        raise SystemExit(f"{src}: a consolidated release needs a knurlogic that reads "
                         f"Mistral 5 ({e})") from e
    config = consolidated.to_config(read_json(src / PARAMS))
    if config is None:
        raise SystemExit(f"{src}: {PARAMS} is not a model Knurlogic reads (Mistral 5 only)")
    names = {}
    for f in sorted(src.glob(consolidated.WEIGHTS_GLOB)):
        names[f.name] = f.name.replace("consolidated", "model", 1)
        link = out / names[f.name]
        link.unlink(missing_ok=True)
        link.symlink_to(os.path.relpath(f.resolve(), out.resolve()))
    weight_map = read_json(src / consolidated.INDEX)["weight_map"]
    if missing := set(weight_map.values()) - set(names):
        raise SystemExit(f"{src}: the index names shards that are not there: {sorted(missing)}")
    write_index(out, {k: names[f] for k, f in weight_map.items()})
    write_json(out / CONFIG, config, indent=2)
    tokenizer.load(src, eos_token_ids=config["eos_token_id"]).save_pretrained(out)
    shutil.copyfile(src / tokenizer.TEKKEN, out / tokenizer.TEKKEN)
    print(f"linked {len(names)} shards of {src.name}, {len(weight_map)} tensors", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqlab teacher-prep")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", help="LO-HI subset (preflight); default all")
    ap.add_argument("--no-relabel", action="store_true")
    a, rest = ap.parse_known_args(argv)
    src, out = pathlib.Path(a.src), pathlib.Path(a.out)
    if (src / PARAMS).exists() and not (src / CONFIG).exists():
        if a.layers:
            raise SystemExit("--layers: a consolidated release is linked whole")
        out.mkdir(parents=True, exist_ok=True)
        link_consolidated(src, out)
        return 0
    guard_source(src)
    need = sum(p.stat().st_size for p in src.glob("*.safetensors"))
    if a.layers:
        need = 0
    out.mkdir(parents=True, exist_ok=True)
    have = shutil.disk_usage(out).free
    if have < need * 1.05:
        raise SystemExit(f"disk preflight: {out} has {have / GIB:.0f} GiB free, "
                         f"needs ~{need * 1.05 / GIB:.0f} GiB")
    if not a.no_relabel:
        print(f"relabelled {relabel_e8m0(src)} F8_E8M0 tensors as U8", flush=True)
    args = ["--src", str(src), "--out", str(out)] + (
        ["--layers", a.layers] if a.layers else []) + rest
    return sanitize_stream.main(args)


if __name__ == "__main__":
    sys.exit(main())
