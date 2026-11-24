"""mtp-dspark-init: an UNTRAINED (random-init) DSpark drafter sidecar for a
qwen3_5_moe trunk.

    vqlab mtp-dspark-init --model <trunk artifact> [--out <file>] [--seed 1234]
        [--block-size 8] [--target-layers 11,23,35,39] [--markov-rank 256]
        [--noise-token-id 248319] [--intermediate-size 4096] [--window 128]
        [--stages 2] [--target-norm]

Why: the serving side (knurlogic, docs/design/qwen-dspark.md section 2) has to
prove a sidecar loads, drafts and verifies -- the emitted tokens equal plain
decoding -- before any drafter is trained. A random head drafts badly, which
costs rejections, never a wrong token, so it is the cheapest loadable
contract test. The trained drafter later replaces these bytes, same names.

The layout and the writer live in mtp/dspark_sidecar.py, below both this
tool and `fit dspark`, which starts its runs from this sidecar.
"""
from __future__ import annotations

import argparse
import logging
import pathlib
import sys

from vqlab.mtp.dspark_sidecar import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_INTERMEDIATE,
    DEFAULT_MARKOV_RANK,
    DEFAULT_NOISE_TOKEN_ID,
    DEFAULT_SEED,
    DEFAULT_STAGES,
    DEFAULT_TARGET_LAYERS,
    DEFAULT_WINDOW,
    SIDECAR,
    build,
)
from vqlab.util.fs import GIB


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vqlab mtp-dspark-init", description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the trunk artifact dir")
    ap.add_argument("--out", help=f"default <model>/{SIDECAR}")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="-1 = random")
    ap.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    ap.add_argument("--target-layers", default=",".join(map(str, DEFAULT_TARGET_LAYERS)))
    ap.add_argument("--markov-rank", type=int, default=DEFAULT_MARKOV_RANK)
    ap.add_argument("--noise-token-id", type=int, default=DEFAULT_NOISE_TOKEN_ID)
    ap.add_argument("--intermediate-size", type=int, default=DEFAULT_INTERMEDIATE)
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                    help="committed positions per stage window (`dspark_window`)")
    ap.add_argument("--stages", type=int, default=DEFAULT_STAGES,
                    help="drafter stages (`dspark_num_stages`)")
    ap.add_argument("--target-norm", action="store_true",
                    help="an RMSNorm gain per target layer before main_proj "
                         "(`dspark_target_norm`)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    model = pathlib.Path(a.model)
    out = pathlib.Path(a.out) if a.out else model / SIDECAR
    meta = build(model, out, seed=a.seed, block_size=a.block_size,
                 targets=tuple(int(t) for t in a.target_layers.split(",")),
                 rank=a.markov_rank, noise_id=a.noise_token_id, intermediate=a.intermediate_size,
                 window=a.window, stages=a.stages, target_norm=a.target_norm)
    print(f"{out}: {out.stat().st_size / GIB:.3f} GiB")
    for k, v in meta.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
