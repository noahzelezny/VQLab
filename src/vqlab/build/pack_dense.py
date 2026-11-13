#!/usr/bin/env python3
"""Pack a DENSE VQ artifact's codes in place (new output dir).

pack.py speaks the expert format ([E, OUT, NSUB]); dense e4b
artifacts carry 2D codes for VQLinear and row-table codes for VQEmbedding.
Same vq_pack layout (32 codes/block, NSUB %% 32 == 0), so the packed words
are identical to what the expert packer would emit — only the walking
differs. Loader shim reads pack_bits/in from config, so the artifact stays
self-contained.

    ./pack_dense.py --src <unpacked artifact> --out <packed artifact>
"""
import argparse
import sys
import pathlib
import shutil

import mlx.core as mx
import numpy as np

from vqlab.core.artifacts import codepack
from vqlab.util.fs import GIB, read_json, write_json
from vqlab.core.artifacts.artifact import (
    Artifact,
    copy_config_files,
    copy_tokenizer_files,
    write_index,
)

def _pack_bits(meta: dict) -> int:
    """The width the loop below packs this module to (0: left as is), decided
    from its config entry by codepack.pack_bits_for, the one packing rule."""
    return 0 if meta.get("pack_bits") else codepack.pack_bits_for(
        meta["k"], meta["in"] // meta["dim"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    SRC, OUT = pathlib.Path(args.src), pathlib.Path(args.out)

    cfg = read_json(SRC / "config.json")
    vq_l, vq_e = cfg.get("vq_linear", {}), cfg.get("vq_embed", {})



    odd = sorted(m for m, e in {**vq_l, **vq_e}.items() if e["k"] & (e["k"] - 1))
    if odd:
        raise SystemExit(f"REFUSED: {len(odd)} module(s) in {SRC} have a K that is not a "
                         f"power of two (e.g. {odd[0]}); the packer stores log2(K)-bit "
                         "codes. Nothing written")
    if not any(_pack_bits(m) for m in list(vq_l.values()) + list(vq_e.values())):
        raise SystemExit(f"REFUSED: nothing in {SRC} to pack (no vq_linear/vq_embed module, "
                         "or every one is already packed, byte-aligned or NSUB-unaligned); "
                         "nothing written")
    OUT.mkdir(parents=True, exist_ok=True)
    idx = Artifact(SRC).index
    targets = {m + ".codes": m for m in list(vq_l) + list(vq_e)}

    new_map, shard_no = {}, 0
    packed_n = skipped = 0
    for sh in sorted(set(idx.values())):
        # MATERIALISE ON THE CPU STREAM (FINDINGS IV.1). mx.load is LAZY, and
        # every tensor that is NOT packed below passes through still-lazy — its
        # read is then paid inside a GPU command buffer when save_safetensors
        # forces evaluation, which can silently yield ZEROS. That is the exact
        # mechanism confirmed in E123 (fitter, read returned zeros to one consumer
        # and correct bytes to the next) and the cause of the L60 zeroed splice in
        # build_dense_vq (013d2bb); pack had the same defect. This is the
        # THIRD file in the family, found 2026-08-21 before its first use on a
        # real dense rung. Do NOT remove the eval.
        with mx.stream(mx.cpu):
            data = dict(mx.load(str(SRC / sh)))
            mx.eval(list(data.values()))
        for k in list(data):
            m = targets.get(k)
            if m is None:
                continue
            meta = vq_l.get(m) or vq_e.get(m)
            if meta.get("pack_bits"):
                continue                      # already packed: never pack twice
            nsub = meta["in"] // meta["dim"]
            if nsub % 32:
                print(f"  SKIP {m}: NSUB={nsub} not %32");  skipped += 1
                continue
            # byte-aligned codes are copied through (codepack's rules)
            packed, bits = codepack.pack_codes(m, np.array(data[k])[None], meta["k"])
            if not bits:
                continue
            data[k] = packed[0]
            meta["pack_bits"] = bits
            packed_n += 1
        shard_no += 1
        name = f"model-{shard_no:05d}.safetensors"
        mx.save_safetensors(str(OUT / name), data)
        # Read back what we just wrote and refuse all-zero tensors. The write-side
        # twin of the assertion above; build_dense_vq carries the same check.
        with mx.stream(mx.cpu):
            back = mx.load(str(OUT / name))
            mx.eval(list(back.values()))
        zeroed = [k for k, v in back.items()
                  if v.size and bool(mx.all(v == 0))]
        if zeroed:
            raise SystemExit(f"FATAL: {name} has {len(zeroed)} all-zero tensor(s) "
                             f"after write, first={zeroed[0]} — do not ship this "
                             f"artifact.")
        del back
        for k in data:
            new_map[k] = name
        del data
        mx.clear_cache()

    # metadata.total_size from the shards just written: loaders size and
    # place a model by it, and check-release refuses an index without it
    write_index(OUT, new_map)
    write_json(OUT / "config.json", cfg, indent=1)
    copy_tokenizer_files(SRC, OUT)
    copy_config_files(SRC, OUT)
    if (SRC / "model.py").exists():
        shutil.copy(SRC / "model.py", OUT / "model.py")
    tot = sum(p.stat().st_size for p in OUT.glob("*.safetensors"))
    print(f"packed {packed_n} code tensors ({skipped} skipped) -> {OUT}")
    print(f"  {tot/GIB:.2f} GiB of tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
