#!/usr/bin/env python3
"""vqlab reselect -- activation-aware (G-aware) code re-selection, as a tool.

    vqlab reselect calibrate --model ART --out BANK [--tokens 8192] [--per-expert]
                             [--stream] [--dry-run]
    vqlab reselect apply --artifact ART --grams BANK --target TEACHER --out NEW [--min-rows 64]
    vqlab reselect selftest [--dir D]      CPU-only synthetic check, no model

WHY THIS IS BEING RE-TESTED. F67-F75 measured that re-picking each
subvector's code (codebook FIXED) to minimize output-space error under a
block-diagonal activation Gram improves KL-to-teacher (mean -2.2% 35B /
-1.9% Flash, P99.9 tails -8..-10%), top-1 agreement and the 35B's task
benchmarks. F76-F78 then REJECTED it because wikitext ppl worsened (+0.45%
35B, +1.9% Flash-2.1) -- and F78 was judged by the ppl gate, which was the
release gate at the time. Since F118 (2026-09-16) the release gate is
paired 3-corpus KL (`vqlab kl-ladder`, |t|>2); ppl is printed, not gated. A
method rejected on an instrument that is no longer the gate gets re-tested
on the instrument that is. Whatever the kl-ladder says, ppl WILL be printed
on the card WITH ITS SIGN (it is expected to be worse, per F76-F78).

THE RECIPE OF RECORD (scratch: overnight_reselect.py = F71 calibration +
referee, assemble_reselect.py = F71 artifact, reselect_35b_param.py /
reselect_bf16_35b.py = F77/F78 arms, flash_reselect_offline.py +
d2_reselect.py = F72/F75 Flash) -- kept here faithfully:

  calibrate
    * the model that GENERATES and is CAPTURED is the VQ ARTIFACT ITSELF
      (overnight_reselect.py: `load(MODEL_ART)`, default art_xtpad), not the
      teacher. "The model will find its own activations" (F68). Kept.
    * 20 plain one-word seeds (below, verbatim), cycled; temp 1.0, no
      top-p/top-k; max 512 new tokens per seed; pool = encode(seed + gen)
      concatenated until >= N tokens, truncated to N (default 8192: F69
      saturation). F70: plain sampling beats steered seeds and a corpus.
    * capture = re-forward the pool in 2048-token chunks (no KV cache across
      chunks) with every VQSwitchLinear's __call__ hooked; per module
      G = sum X^T X over every row the module sees, divided by the row count.
      Full IN x IN Grams are banked (F74's ICM probe needed them); apply
      only ever reads the D x D diagonal blocks.
  apply
    * target W = teacher weights, fp32. F71 used the affine-8bit dequant,
      F77 bf16; F78 found the ppl verdict invariant to that. Either works
      here (`--target` may be an unquantized or an affine-quantized mlx dir).
    * scales RECOMPUTED from the target: max|W| per group + 1e-8, stored in
      the base artifact's vq_scales dtype (the old scripts replaced the
      artifact's scales too -- see "changed" below).
    * per subvector j: code = argmin_c (w_j - c)^T G_jj (w_j - c) over the
      normalized subvector w_j = W_j / scale, codebook unchanged. Computed
      as xGx - 2 xG c^T + cGc, exactly the old expression.
    * codebooks are NOT retuned: F67 measured tables-only at ~+0.5%,
      "nearly worthless". The old scripts never retuned tables either.
    * block-diagonal only: F74 measured full-Gram ICM overfitting
      catastrophically (+56% train, -20% held-out).

WHAT CHANGED vs the scratch scripts (each deliberate):
  * seed: default 1234 (lab rule), -1 = unseeded. The old run used
    mx.random.seed(11); the bank's manifest records which was used.
  * group size is read from the artifact's config (`vq_modules[m].group`),
    not hard-coded 64 (flash_reselect_offline.py hard-coded it).
  * packing uses runtime/vq_pack.pack (bit-identical layout to the old
    inline pack(); unaligned tails are padded). Unpacked (uint8/uint16)
    codes, e.g. Flash d2 layers 0-1 (d2_reselect.py), stay unpacked in
    their own dtype -- one code path for both formats.
  * `--scales keep` is offered (normalize the target by the SHIPPED scales,
    so only codes change). Default `recompute` is the recipe of record.
    The old arms changed codes AND scales at once, so F76-F78 never
    separated a code effect from a scale effect.
  * a module whose codebook/scales/target is missing is an ERROR, not a
    silent skip (assemble_reselect.py skipped silently).
  * the output is a new dir: untouched shards and runtime files are
    symlinked/copied, rewritten shards are new files, and a build record
    (vqlab_provenance.json) names the recipe, the calibration manifest hash
    and the seed. Never in place.
  * the argmin runs on the device you name (`--device cpu|gpu`), per-module
    checkpointed in <out>.parts/ so a GPU-timeout crash resumes (F77 ops).

PER-EXPERT GRAMS (`calibrate --per-expert`; plan of record 2026-11-04,
397B 2.2 reselect, arm A2). The pooled bank gives every expert of a module
the same Gram, though each expert only ever sees the rows routed to it.
--per-expert banks, per module, only what apply reads: the D x D diagonal
blocks per expert, [E, IN/D, D, D] fp32, each the mean over the rows routed
to that expert, plus the per-expert row count and the module's pooled
blocks [IN/D, D, D] (the row-weighted mean of the expert blocks, i.e. every
routed (token, expert) pair once). Full IN x IN is never banked per expert.
Rows come from the runtime's own routing idiom (x broadcast to
indices.shape, one row per (token, expert) pair; sorted or not). apply then
re-picks expert e's codes under its own blocks; an expert with fewer than
--min-rows routed rows falls back to the pooled blocks, and the report
records per module how many did.

Memory. A module's accumulator is E * IN * D * 4 bytes, against IN * IN * 4
for the pooled full Gram: the SAME size when E * D == IN (512 experts x d8
at IN 4096: 64 MiB both), half at d4, and LARGER when E * D > IN (the down
projections, IN 1024: 4x at d8). It is not a smaller bank in general: the
397B VQ-2.2 (180 modules, d8/d4 mixed) banks 7.81 GiB per expert against
7.73 GiB pooled. The per-expert bank is kept in HOST memory (numpy): each
hooked call scatter-adds its rows into a fresh device accumulator (one
module's [E, IN/D, D, D], 64 MiB at IN 4096 d8) that is added onto the host
bank and freed, so Metal holds the weights plus one module's accumulator,
its scatter copy and one OUTER_ROWS chunk of outer products (~0.2 GiB), plus
the forward's own activations (~1 GiB at a 2048-token chunk). Kept on Metal,
the 397B's 7.8 GiB bank beside ~95 GiB of weights and the default 8 GiB
buffer cache crossed the 128 GB box's working set (F218); the capture also
caps the cache at CAPTURE_CACHE_BYTES. GPU scatter-add accumulates with fp32
atomics, so the bank is not bit-reproducible on GPU (recorded in the
manifest).

WHY THE RESIDENT CAPTURE STILL PAGED (F218, measured 2026-11-04 on small
models, nothing large loaded). On unified memory the host bank and Metal are
the SAME DRAM: moving the bank to numpy turned a Metal OOM into swap, it did
not shrink the job. The resident capture holds the whole model's weights AND
the whole bank at once, and the bank is whole after the FIRST chunk (every
module sees rows in every chunk), which is why a smaller --capture-chunk did
not help and the box paged within one chunk's time. Ruled out, each measured
with mx.get_peak_memory: the mid-forward evals keeping earlier layers'
activations (Metal peak over weights flat across 2, 4 and 8 layers), the VQ
prefill path materializing expert weights (a 397B-shaped K16384 d8 expert
block peaks 0.85 GiB at 2048 tokens hooked or not), routed_rows' broadcast
and the device->host copies (the hook adds ~0.1 GiB), and growth across
chunks (active and process RSS flat over 8 chunks). The one multiplier
found is stock mlx-lm's ops-path gated delta, which keeps every token's
recurrent state alive (S x Hv x Dv x Dk x 4 B: 9.1 GiB per linear-attention
layer at 2048 tokens of the 397B's shape, 2.8 at 512); it only runs on a
model left in training mode or off the GPU, and Knurlogic's arch evaluates
it every 64 tokens, so it is not what paged. The fix is to not hold the
model and the bank together:

`calibrate --stream` (qwen3_5 / qwen3_5_moe) captures layer by layer: the
artifact loads lazily, the pool is embedded once and its hidden states
([tokens, hidden] bf16, 256 MiB for 32k tokens of the 397B) are kept; then
for each decoder layer its weights alone are materialized, the pool runs
through it in --capture-chunk pieces with its VQSwitchLinear modules
hooked, the hidden states become its output, the layer is freed
(mem_budget.stream_layers, the streamed scorers' walk) and its modules'
Grams are written to the bank and dropped. Each piece runs with no cache,
exactly as the resident model(ids) call does (zero recurrent state and
position 0 per piece; mem_budget.qwen3_5_chunks), so the Grams are the
resident capture's. Peak ~ the top-level weights + the largest layer + the
hidden states three times (briefly, at a layer's concat: its input, the
pieces and the joined output; 0.75 GiB at 32k tokens) + one piece's
activations + one layer's bank: ~6.5 GiB for the 397B VQ-2.2 against
~100 GiB resident. Generation (no --tokens-from)
still runs on a resident load, which is freed before the streamed reload.

Scope: MoE expert modules (VQSwitchLinear, [E, OUT, *] codes) -- what the
recipe of record covered. Dense VQLinear is not handled. A SKIP-ZERO module
(sz-pack: sz_codes / sz_scales hold the live rows only, docs/SKIPZERO.md) is
re-selected on its live rows alone; dead rows stay dead, sz_rowmask and
sz_shape are not rewritten, and calibrate takes the expert count from the
runtime module (num_experts), since its codes' first axis counts live rows.
Fits are NOT filed into the fit store: re-selected codes reuse the base's
codebook and are not a k-means fit of that recipe; filing them would let
`geo-build --pool` reuse them as one.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import glob
import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from vqlab import config
from vqlab.core.artifacts.artifact import INDEX, Artifact, write_with_tensors
from vqlab.core.artifacts.codepack import refuse_trellis
from vqlab.family.version_stamp import model_type_of
from vqlab.fit import selfgen, vq_train
from vqlab.records import provenance
from vqlab.runtime import vq_pack, vq_switch
from vqlab.util.fs import GIB, building, read_json, write_json
from vqlab.util.hashing import sha256_file
from vqlab.util.log import make_log

if TYPE_CHECKING:
    import mlx.core as mx

SCHEMA = "vqlab.reselect.grams/1"
MANIFEST = "manifest.json"
# written beside tokens.npy before the capture: who generated the pool
POOL_RECORD = "pool.json"
GRAMS_DIR = "grams"          # the bank subdirectory holding one file per module
GRAM_POOLED = "pooled"          # manifest gram_kind: one full IN x IN Gram per module
GRAM_PER_EXPERT = "per_expert"  # manifest gram_kind: [E, IN/D, D, D] blocks + pooled blocks
OUTER_ROWS = 512                # rows per scatter-add of x x^T blocks: 512 * IN * D * 4 B
                                # = 64 MiB transient at IN 4096, d8
MIN_ROWS = 64                   # default --min-rows (see its help)

CAPTURE_CHUNK = 2048
# the families whose decoder stack --stream walks (mem_budget.qwen3_5_chunks:
# layers take (x, mask=, cache=), mask by is_linear; the streamed scorer's
# walk, stream_score.score_qwen3_5_moe). Any other model_type is refused.
STREAM_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe")
# per-block eager-eval budget for --stream (eval_params_budgeted): far above
# any reselect target's layer (the 397B VQ-2.2's largest is 2.07 GiB)
STREAM_LAZY_OVER_GB = 8.0
# 1 GiB: the 397B capture holds ~95 GiB of weights of a ~112 GiB working set
CAPTURE_CACHE_BYTES = 1 << 30
SCALE_EPS = 1e-8
MODULE_CLASS = "VQSwitchLinear"
_AP = None


_log = make_log(stamp=True)


def _require_storage(p):
    config.require_storage(p)




def module_file(module: str) -> str:
    """A module's file name in a bank's grams/ dir and apply's parts dir."""
    return module.replace("/", "_") + ".safetensors"


def bank_path(bank: str | Path, module: str) -> Path:
    """Where a bank keeps one module's Gram tensors: <bank>/grams/<module>."""
    return Path(bank) / GRAMS_DIR / module_file(module)


def load_gram(bank: str | Path, module: str) -> np.ndarray:
    """A pooled calibrate bank's [IN, IN] float32 input Gram for `module`
    (the mean x^T x over the rows it saw), read on the CPU stream. Refuses a
    missing bank file and a per-expert bank (no full Gram to return)."""
    import mlx.core as mx
    path = bank_path(bank, module)
    if not path.exists():
        raise SystemExit(f"no Gram for {module} in bank {bank} (looked for {path})")
    with mx.stream(mx.cpu):
        tensors = mx.load(str(path))
        if "gram" not in tensors:
            raise SystemExit(
                f"{module}: bank {bank} is per-expert ({sorted(tensors)}), "
                "not a pooled Gram; calibrate without --per-expert")
        g = tensors["gram"]
        mx.eval(g)
    return np.array(g)


# ======================================================================= math
def gram_blocks(G, dim):
    """[IN, IN] Gram -> [IN/dim, dim, dim] diagonal blocks."""
    G = np.asarray(G, dtype=np.float32)
    n = G.shape[0] // dim
    idx = np.arange(n)
    return G.reshape(n, dim, n, dim)[idx, :, idx, :]


def _per_block(blocks: np.ndarray, R: int) -> tuple[np.ndarray, int]:
    """[nsub, D, D] (one Gram for every row) or [E, nsub, D, D] (expert e owns
    rows e*R/E .. (e+1)*R/E) -> ([nb, nsub, D, D], rows per block)."""
    b4 = blocks[None] if blocks.ndim == 3 else blocks
    assert R % b4.shape[0] == 0, (R, b4.shape)
    return b4, R // b4.shape[0]


def reselect_codes(Wn, codebook, blocks, *, rows_per_chunk=None, eval_every=4):
    """G-aware re-selection. Wn: [R, IN] NORMALIZED target rows; codebook
    [K, D]; blocks [IN/D, D, D] pooled, or [E, IN/D, D, D] per expert with
    Wn's rows expert-major (normalize's layout). Returns int codes [R, IN/D].

    code[r, j] = argmin_c (w - c)^T G_j (w - c), w = Wn[r, jD:(j+1)D], G the
    block of r's expert; the old scripts' expression xGx - 2 xG c^T + cGc,
    computed in fp32 on the current MLX default device (mx.set_default_device
    picks CPU/GPU). Per expert, rows_per_chunk must be whole experts."""
    import mlx.core as mx
    R, IN = Wn.shape
    D = codebook.shape[1]
    nsub = IN // D
    b4, per = _per_block(np.asarray(blocks, dtype=np.float32), R)
    assert nsub * D == IN and b4.shape[1:] == (nsub, D, D), (Wn.shape, blocks.shape)
    pooled = b4.shape[0] == 1
    rows_per_chunk = rows_per_chunk or R
    assert pooled or rows_per_chunk % per == 0, (rows_per_chunk, per)
    cb = mx.array(np.asarray(codebook, dtype=np.float32))
    Gb = mx.array(b4)
    out = np.empty((R, nsub), dtype=np.int64)
    for r0 in range(0, R, rows_per_chunk):
        Wc = mx.array(np.asarray(Wn[r0:r0 + rows_per_chunk], dtype=np.float32))
        nr = Wc.shape[0]
        ne = 1 if pooled else nr // per
        Gc = Gb if pooled else Gb[r0 // per:r0 // per + ne]       # [ne, nsub, D, D]
        Wc = Wc.reshape(ne, -1, nsub, D).transpose(2, 0, 1, 3)    # [nsub, ne, r, D]
        mx.eval(Wc)
        cps = []
        for j in range(nsub):
            Gj = Gc[:, j]                                         # [ne, D, D]
            Xj = Wc[j]
            XG = Xj @ Gj
            CG = cb @ Gj
            d = mx.sum(XG * Xj, -1, keepdims=True) - 2 * (XG @ cb.T) \
                + mx.sum(CG * cb, -1)[:, None]
            cps.append(mx.argmin(d, axis=-1).reshape(-1))
            if j % eval_every == 0:      # Metal watchdog: bound lazy argmins
                mx.eval(cps[-1])
        cc = mx.stack(cps, axis=1)
        mx.eval(cc)
        out[r0:r0 + nr] = np.array(cc)
        del Wc, cps, cc
        mx.clear_cache()
    return out


def blockdiag_error(Wn, codes, codebook, blocks):
    """Per-row sum_j e_j^T G_j e_j, e = w - codebook[code] (normalized space),
    blocks pooled or per expert as in reselect_codes, which minimizes it
    exactly, subvector by subvector."""
    R, IN = Wn.shape
    D = codebook.shape[1]
    nsub = IN // D
    b4, per = _per_block(np.asarray(blocks), R)
    E = (Wn.reshape(R, nsub, D) - codebook[codes]).reshape(-1, per, nsub, D)
    return np.einsum("brjd,bjde,brje->br", E, b4, E).reshape(R)


def routed_rows(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array]:
    """One row per (token, expert) pair, as VQSwitchLinear.__call__ forms them
    (x broadcast to indices.shape; gate/up unsorted repeat a token per expert,
    sorted and down already carry one row per pair). -> ([N, IN] fp32, [N])."""
    import mlx.core as mx
    IN = x.shape[-1]
    idx = indices.flatten()
    X = mx.broadcast_to(x, (*indices.shape, 1, IN)).reshape(idx.size, IN)
    return X.astype(mx.float32), idx


def accumulate_expert_blocks(acc: mx.array, rows: mx.array, X: mx.array,
                             idx: mx.array, dim: int) -> tuple[mx.array, mx.array]:
    """acc [E, IN/dim, dim, dim] += each row's x_j x_j^T at its expert and
    rows [E] += 1 per row, by scatter-add in OUTER_ROWS chunks, so no more
    than OUTER_ROWS outer products (OUTER_ROWS * IN * dim * 4 bytes) exist at
    once. Returns (acc, rows)."""
    import mlx.core as mx
    nsub = X.shape[1] // dim
    for r0 in range(0, X.shape[0], OUTER_ROWS):
        Xs = X[r0:r0 + OUTER_ROWS].reshape(-1, nsub, dim)
        acc = acc.at[idx[r0:r0 + OUTER_ROWS]].add(Xs[..., :, None] * Xs[..., None, :])
        mx.eval(acc)
    rows = rows.at[idx].add(1)
    mx.eval(rows)
    return acc, rows


def expert_bank(sums: np.ndarray, rows: np.ndarray) -> dict[str, np.ndarray]:
    """Per-expert block SUMS [E, nsub, D, D] and row counts [E] -> the banked
    tensors: expert_blocks (each expert's mean; zeros where no row routed),
    expert_rows, and blocks = the pooled mean over every routed row."""
    sums = np.asarray(sums, dtype=np.float32)
    rows = np.asarray(rows, dtype=np.int64)
    eb = sums / np.maximum(rows, 1)[:, None, None, None]
    return {"expert_blocks": eb, "expert_rows": rows,
            "blocks": sums.sum(0) / max(int(rows.sum()), 1)}


def bank_blocks(tensors: dict[str, np.ndarray], dim: int,
                min_rows: int) -> tuple[np.ndarray, int]:
    """A module's banked tensors -> (blocks for reselect_codes, experts that
    fell back). Pooled bank: the full Gram's diagonal blocks, 0 fallbacks.
    Per-expert bank: [E, nsub, D, D], an expert below min_rows rows taking
    the pooled blocks; an unrouted expert always does (its blocks are zero,
    under which every code ties and argmin returns code 0)."""
    if "gram" in tensors:
        return gram_blocks(tensors["gram"], dim), 0
    eb = np.array(tensors["expert_blocks"], dtype=np.float32)
    low = np.asarray(tensors["expert_rows"]) < max(min_rows, 1)
    eb[low] = np.asarray(tensors["blocks"], dtype=np.float32)
    return eb, int(low.sum())


def normalize(W, group, scales=None):
    """W [E, OUT, IN] fp32 -> (Wn [E*OUT, IN], scales [E, OUT, IN/group]).
    scales=None: recompute max|W| per group + 1e-8 (recipe of record). A
    shipped scale of 0 (a dead row, kept by --scales keep) divides by 1: its
    weights are zero either way, and 0/0 would poison J_train with NaN."""
    E, OUT, IN = W.shape
    Wg = W.reshape(E, OUT, IN // group, group)
    if scales is None:
        scales = np.abs(Wg).max(-1) + SCALE_EPS
    Wn = (Wg / np.where(scales == 0, 1.0, scales)[..., None]).reshape(E * OUT, IN)
    return Wn.astype(np.float32), scales.astype(np.float32)


# ================================================================ calibrate
def cmd_calibrate(a):
    cfg = read_json(os.path.join(a.model, "config.json"))
    vqm = cfg.get("vq_modules") or cfg.get("text_config", {}).get("vq_modules") or {}
    plan = {
        "schema": SCHEMA, "model": os.path.realpath(a.model),
        "model_role": "base artifact (VQ student): the recipe of record "
                      "generates from and captures the artifact itself (F68)",
        "seed": a.seed if a.seed >= 0 else "unseeded",
        "seeds": selfgen.SEEDS, "tokens": a.tokens,
        "sampling": {"temp": selfgen.TEMP, "top_p": None, "top_k": None,
                     "max_tokens_per_seed": selfgen.MAX_PER_SEED,
                     "sampler": "mlx_lm.sample_utils.make_sampler(temp=1.0)"},
        "gram_kind": GRAM_PER_EXPERT if a.per_expert else GRAM_POOLED,
        "capture": {"chunk": a.capture_chunk,
                    "stream": a.stream,
                    "tokens_from": a.tokens_from and os.path.realpath(a.tokens_from),
                    "module_class": MODULE_CLASS,
                    **({"gram": "per expert: D x D diagonal blocks [E, IN/D, D, D], "
                                "fp32, / that expert's routed rows; plus pooled "
                                "blocks / all routed rows",
                        "rows": "one per routed (token, expert) pair (routed_rows)",
                        "outer_rows": OUTER_ROWS,
                        "accumulation": "scatter-add, fp32 atomics; not "
                                        "bit-reproducible on GPU"}
                       if a.per_expert else
                       {"gram": "full IN x IN, fp32, / rows seen",
                        "rows": "every row the module's __call__ receives "
                                "(gate/up: each token once; down: each routed "
                                "(token, expert) pair, pooled across experts)"})},
        "vq_modules_in_config": len(vqm),
        "out": a.out,
    }
    if a.stream and model_type_of(a.model) not in STREAM_MODEL_TYPES:
        sys.exit(f"--stream walks {', '.join(STREAM_MODEL_TYPES)} decoder stacks; "
                 f"{a.model} is {model_type_of(a.model)!r}")
    if a.dry_run:
        print("DRY RUN -- nothing loaded, nothing written. Plan:")
        print(json.dumps(plan, indent=1))
        if a.per_expert:    # also resident for the whole capture
            est = sum(int(v["experts"]) * int(v["in"]) * int(v["dim"]) * 4
                      for v in vqm.values())
        else:
            est = sum(int(v["in"]) ** 2 * 4 for v in vqm.values())
        print(f"bank size ~{est / GIB:.2f} GiB ({len(vqm)} modules, "
              f"{plan['gram_kind']})")
        return 0
    if not vqm:     # before anything is written: no half-made bank dir
        sys.exit(f"{a.model} lists no vq_modules -- wrong artifact?")
    _require_storage(a.out)
    out = Path(a.out)
    out.mkdir()

    import mlx.core as mx
    from mlx_lm.sample_utils import make_sampler

    from vqlab.core.box import memory
    # freed buffers would otherwise stay cached beside a ~95 GiB student and a
    # resident bank: the 397B per-expert capture ran out of GPU memory and paged
    # ~55 GB/min within a minute without the cap (F218, 2026-11-04)
    memory.cap_cache(CAPTURE_CACHE_BYTES)
    if a.seed >= 0:
        mx.random.seed(a.seed)
    from vqlab.family import model_loader
    model = None
    if a.tokens_from:   # a pool this artifact already generated: capture only
        ids, src = load_pool(Path(a.tokens_from), a.tokens, a.model)
        seed, used = src["seed"], src["seeds_used"]
        plan["seed"] = seed     # the pool's, not this run's: nothing is sampled here
        plan["pool"] = src      # the whole record, a "reconstructed" note included
        _log(f"reusing {len(ids)} calibration tokens from {a.tokens_from}")
    else:
        model, tok = model_loader.load_artifact(a.model)
        _log(f"self-generating {a.tokens} calibration tokens")
        ids, used = selfgen.generate_pool(
            selfgen.stream_generator(model, tok, make_sampler(temp=selfgen.TEMP),
                                     selfgen.MAX_PER_SEED),
            selfgen.SEEDS, a.tokens)
        seed = plan["seed"]
    write_pool(out, ids, a.model, seed, used)

    if a.stream:
        model = None    # the generator's resident weights go before the lazy reload
    rows = _bank(a, model, ids, out)
    assert rows, f"{a.model}: config lists vq_modules but no {MODULE_CLASS} was hooked"
    gdir = out / GRAMS_DIR
    plan.update(seeds_used=used, rows=rows, modules=sorted(rows),
                tokens_sha256=sha256_file(out / "tokens.npy"),
                created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                code=provenance.code_state(__file__))
    write_json(out / MANIFEST, plan, indent=1)
    _log(f"CALIBRATE-DONE: {len(rows)} Grams -> {gdir}")
    return 0


def _bank(a, model, ids: list[int], out: Path) -> dict[str, int]:
    """Capture the pool into <out>/grams/ -> rows per module: streamed from
    a lazy load (the caller has dropped any resident one), or resident on
    `model` (loaded here when --tokens-from skipped generation)."""
    import mlx.core as mx

    from vqlab.family import model_loader
    if a.stream:
        gc.collect()
        mx.clear_cache()
        model, _ = model_loader.load_artifact(a.model, lazy=True)
        return stream_capture(model, ids, out, per_expert=a.per_expert,
                              chunk=a.capture_chunk)
    if model is None:
        model, _ = model_loader.load_artifact(a.model)
    grams, counts = _capture(model, ids, per_expert=a.per_expert, chunk=a.capture_chunk)
    return _write_bank(out, grams, counts, per_expert=a.per_expert)


def write_pool(out: Path, ids: list[int], model: str, seed, used) -> dict:
    """tokens.npy plus its POOL_RECORD, written before the capture so a pool
    survives a capture that dies (F218) and can be reused by --tokens-from."""
    np.save(out / "tokens.npy", np.array(ids, dtype=np.int64))
    rec = {"model": os.path.realpath(model), "seed": seed, "seeds_used": used,
           "tokens": len(ids), "tokens_sha256": sha256_file(out / "tokens.npy")}
    write_json(out / POOL_RECORD, rec, indent=1)
    return rec


def load_pool(path: Path, n: int, model: str) -> tuple[list[int], dict]:
    """The first `n` ids of a pool an earlier calibrate saved (tokens.npy)
    and its POOL_RECORD. Refused without the record, when another model
    generated it (the recipe captures the artifact's OWN generations, F68),
    or when it holds fewer than `n` (a shorter pool is another calibration)."""
    rec_path = path.parent / POOL_RECORD
    if not rec_path.is_file():
        sys.exit(f"{path}: no {POOL_RECORD} beside it, so who generated "
                 f"the pool is unknown")
    rec = read_json(str(rec_path))
    if rec["model"] != os.path.realpath(model):
        sys.exit(f"{path} was generated by {rec['model']}, "
                 f"not {os.path.realpath(model)}")
    if rec["tokens_sha256"] != sha256_file(path):
        sys.exit(f"{path} does not match its {POOL_RECORD} (tokens_sha256)")
    ids = [int(t) for t in np.load(path)]
    if len(ids) < n:
        sys.exit(f"{path} holds {len(ids)} tokens, fewer than --tokens {n}")
    return ids[:n], rec


@contextlib.contextmanager
def _hooked(model, *, per_expert: bool) -> Iterator[tuple[dict, dict]]:
    """Every VQSwitchLinear of `model` hooked (the class the artifact's own
    runtime defines, found on the model): yields the host (grams, counts)
    dicts each call adds into, empty when there is none. Pooled: full
    X^T X sums and row counts per module. Per expert: [E, IN/D, D, D] block
    sums and [E] row counts, each routed (token, expert) pair added at its
    expert. Modules are known by id, never held: a held module would keep a
    streamed layer's weights alive after the walk drops the layer."""
    import mlx.core as mx
    grams: dict = {}
    counts: dict = {}
    from vqlab.core.artifacts.staged_bundle import refuse_staged
    refuse_staged(model, "reselect's input statistics")
    found = [(n, m) for n, m in model.named_modules()
             if type(m).__name__ == MODULE_CLASS]
    if not found:
        yield grams, counts
        return
    cls = type(found[0][1])
    name_of = {id(m): n for n, m in found}
    del found
    orig_call = cls.__call__

    def hook(self, xx, indices, *args, **kw):
        nm = name_of.get(id(self))
        if nm is not None and per_expert:
            X, idx = routed_rows(xx, indices)
            # the runtime's own expert count: codes.shape[0] is the LIVE-row
            # count on a skip-zero module (70095 on the 397B VQ-2.2, F218)
            E, D = int(self.num_experts), self["codebook"].shape[1]
            assert int(mx.max(idx)) < E, (nm, int(mx.max(idx)), E)
            # this call's rows into a fresh device accumulator, then onto the
            # HOST bank (F218: see the module docstring)
            acc, cnt = accumulate_expert_blocks(
                mx.zeros((E, X.shape[1] // D, D, D), dtype=mx.float32),
                mx.zeros((E,), dtype=mx.int32), X, idx, D)
            if nm not in grams:
                grams[nm] = np.zeros(acc.shape, dtype=np.float32)
                counts[nm] = np.zeros(cnt.shape, dtype=np.int64)
            grams[nm] += np.array(acc)
            counts[nm] += np.array(cnt)
        elif nm is not None:
            X = xx.reshape(-1, xx.shape[-1]).astype(mx.float32)
            g = np.array(X.T @ X)     # onto the host bank, as the per-expert one
            grams[nm] = grams[nm] + g if nm in grams else g
            counts[nm] = counts.get(nm, 0) + X.shape[0]
        return orig_call(self, xx, indices, *args, **kw)

    cls.__call__ = hook
    try:
        yield grams, counts
    finally:
        cls.__call__ = orig_call


def _capture(model, ids: list[int], *, per_expert: bool,
             chunk: int = CAPTURE_CHUNK) -> tuple[dict, dict]:
    """The resident capture: re-forward the pool through the whole model in
    `chunk`-token pieces (no cache across pieces) with every VQSwitchLinear
    hooked (_hooked) -> (grams, counts)."""
    import mlx.core as mx
    _log("capturing per-module Grams")
    with _hooked(model, per_expert=per_expert) as (grams, counts):
        for i in range(0, len(ids), chunk):
            mx.eval(model(mx.array([ids[i:i + chunk]])))
            mx.clear_cache()
    return grams, counts


def stream_capture(model, ids: list[int], out: Path, *, per_expert: bool,
                   chunk: int = CAPTURE_CHUNK) -> dict[str, int]:
    """The layer-streamed capture (`--stream`, module docstring) of a lazily
    loaded qwen3_5-family `model`: the same Grams as _capture, written to
    <out>/grams/ one layer at a time -> rows per module. Consumes the model
    (stream_layers drops each layer it has run, and the embedding)."""
    import mlx.core as mx

    from vqlab.core.source.mem_budget import qwen3_5_chunks, stream_layers
    _log("streaming the capture, one layer at a time")
    core = getattr(model, "language_model", model).model
    rows: dict[str, int] = {}
    (out / GRAMS_DIR).mkdir()
    with _hooked(model, per_expert=per_expert) as (grams, counts):
        with mx.stream(mx.cpu):
            mx.eval(core.embed_tokens.parameters())
        h = core.embed_tokens(mx.array([ids]))
        mx.eval(h)
        core.embed_tokens = None       # the capture never reads the table again
        def write_layer():
            for n in list(grams):
                rows[n] = _write_module(out, n, grams.pop(n), counts.pop(n),
                                        per_expert=per_expert)
        stream_layers(core, [None] * len(core.layers), h, STREAM_LAZY_OVER_GB,
                      lambda blk, c, x: qwen3_5_chunks(blk, c, x, chunk), write_layer)
    return rows


def _write_module(out: Path, n: str, gram: np.ndarray, count, *,
                  per_expert: bool) -> int:
    """One module's safetensors (bank_path): pooled {"gram"}, or the
    expert_bank tensors -> its row count."""
    import mlx.core as mx
    if per_expert:
        bank = expert_bank(gram, count)
        rows = int(bank["expert_rows"].sum())
        tensors = {k: mx.array(v) for k, v in bank.items()}
    else:
        rows = int(count)
        tensors = {"gram": mx.array(gram / count)}
    mx.save_safetensors(str(bank_path(out, n)), tensors,
                        metadata={"module": n, "rows": str(rows)})
    return rows


def _write_bank(out: Path, grams: dict, counts: dict, *,
                per_expert: bool) -> dict[str, int]:
    """Every captured module into <out>/grams/ -> rows per module."""
    (out / GRAMS_DIR).mkdir()
    return {n: _write_module(out, n, grams[n], counts[n], per_expert=per_expert)
            for n in sorted(grams)}


# ==================================================================== apply
class TensorIndex:
    """tensor name -> real file, over one mlx safetensors dir."""

    def __init__(self, d):
        # absolute once, here: map values are joined with d, and every reader
        # (vq_train.teacher_tensor, expert_src) joins them again with the dir.
        # absolute, not resolved: a hub snapshot loads by its link path
        self.d = d = str(Path(d).absolute())
        if os.path.exists(os.path.join(d, INDEX)):
            self.map = {k: os.path.join(d, v) for k, v in Artifact(d).index.items()}
        else:
            import mlx.core as mx
            self.map = {}
            for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
                for k in mx.load(f):
                    self.map[k] = f

    def has(self, k):
        return k in self.map

    def get(self, k):
        """Load on the CPU stream with eval INSIDE the block (FINDINGS IV.1)."""
        import mlx.core as mx
        with mx.stream(mx.cpu):
            # load by the LINK path: a hub snapshot's realpath is an extension-
            # less blobs/<sha>, whose format mx.load cannot infer
            v = mx.load(self.map[k])[k]
            mx.eval(v)
        return v


# switch_mlp projection -> (Hugging Face fused tensor, which half of its
# second-to-last axis): mlx-lm's qwen3_5_moe sanitize, which a teacher loaded
# through mlx-lm gets (gate = gate_up_proj[..., :mid, :], up = [..., mid:, :])
FUSED_EXPERTS = {"gate_proj": ("gate_up_proj", 0), "up_proj": ("gate_up_proj", 1),
                 "down_proj": ("down_proj", None)}


def _fused_expert_weight(tix, n: str):
    """A Hugging Face teacher's expert weight for the mlx module `n`
    (language_model.model.layers.L.mlp.switch_mlp.P), read the way mlx-lm's
    qwen3_5_moe sanitize builds it from model.language_model.layers.L.mlp.
    experts.{gate_up_proj,down_proj}; None when the target has no such tensor."""
    head, _, proj = n.rpartition(".switch_mlp.")
    if proj not in FUSED_EXPERTS or not head.startswith("language_model.model."):
        return None
    tensor, half = FUSED_EXPERTS[proj]
    key = f"model.language_model.{head[len('language_model.model.'):]}.experts.{tensor}"
    if not tix.has(key):
        return None
    w = tix.get(key)
    if half is None:
        return w
    mid = w.shape[-2] // 2
    return w[..., :mid, :] if half == 0 else w[..., mid:, :]


def _target_weight(tix, tcfg, n, entry: dict):
    """Module n's teacher weight as fp32 numpy [E, OUT, IN] (target_tensor,
    whole); exits when its shape is not the config `entry`'s."""
    import mlx.core as mx
    refuse_trellis(n, entry, "reselect")
    want = (int(entry.get("experts") or 1), int(entry["out"]), int(entry["in"]))
    w = target_tensor(tix, tcfg, n, switch=want[0] > 1)
    with mx.stream(mx.cpu):
        w = w.astype(mx.float32)
        if w.ndim == 2:
            w = w[None]
        mx.eval(w)
    if tuple(w.shape) != want:
        sys.exit(f"REFUSED: the target's {n} is {tuple(w.shape)}, the artifact's is {want} "
                 "(experts, out, in): not the teacher this artifact was fit from")
    return np.array(w)


def target_tensor(tix, tcfg, n, switch: bool):
    """Module n's teacher weight [E, OUT, IN] as an evaluated mx array in its
    stored dtype (an affine teacher dequantized), so a caller can take fp32
    copies one expert chunk at a time instead of the whole module. `switch`:
    n is an expert stack (vq_train.teacher_tensor's fallback layouts)."""
    import mlx.core as mx
    k = n + ".weight"
    if tix.has(k):
        w = tix.get(k)
    elif (w := _fused_expert_weight(tix, n)) is None:
        try:      # the other layouts a module name resolves to (vq_train.teacher_tensor)
            key, w = vq_train.teacher_tensor(tix.d, tix.map, n, switch)
        # RuntimeError: a shard mlx cannot open (a wrong path, a bad file)
        except (vq_train.DistillError, RuntimeError) as e:
            sys.exit(f"target has no {k} in a layout this tool reads: {e}")
        if not mx.issubdtype(w.dtype, mx.floating):     # packed affine words
            sys.exit(f"REFUSED: the target's {key} is quantized ({w.dtype}) under another "
                     "spelling than the artifact's; give its bf16 teacher")
    if tix.has(n + ".scales"):
        q = (tcfg.get("quantization") or {})
        q = q.get(n, q)
        with mx.stream(mx.cpu):
            w = mx.dequantize(w, tix.get(n + ".scales"), tix.get(n + ".biases"),
                              group_size=int(q.get("group_size", 64)),
                              bits=int(q.get("bits", 8)))
            mx.eval(w)
    return w


class BaseRows(NamedTuple):
    """A module's shipped codes and scales as ROWS. Plain: [E, OUT, *] with
    every row live. Skip-zero (sz-pack, docs/SKIPZERO.md): the compact
    [NLIVE, *] live rows, expert-major in sz_rowmask order, under the
    sz_* names; dead rows are not stored and stay dead."""
    codes: mx.array
    scales: mx.array
    live: np.ndarray            # bool [E, OUT]
    codes_key: str
    scales_key: str
    shape: mx.array | None      # sz_shape (skip-zero)
    rowmask: mx.array | None    # sz_rowmask (skip-zero)

    @property
    def skipzero(self) -> bool:
        return self.rowmask is not None

    def full_scales(self) -> mx.array:
        """Scales as [E, OUT, G], a dead row's 0 (normalize divides it by 1)."""
        import mlx.core as mx
        if not self.skipzero:
            return self.scales
        compact = np.array(self.scales)
        full = np.zeros(self.live.shape + compact.shape[1:], compact.dtype)
        full[self.live] = compact          # live rows in expert-major order
        return mx.array(full)


def base_rows(aix: TensorIndex, n: str, E: int, OUT: int) -> BaseRows:
    """Module n's shipped codes/scales (BaseRows) for a target of [E, OUT, *]."""
    if not aix.has(n + ".sz_rowmask"):
        return BaseRows(aix.get(n + ".codes"), aix.get(n + ".vq_scales"),
                        np.ones((E, OUT), dtype=bool), n + ".codes",
                        n + ".vq_scales", None, None)
    shape, rowmask = aix.get(n + ".sz_shape"), aix.get(n + ".sz_rowmask")
    assert [int(v) for v in shape.tolist()[:2]] == [E, OUT], (n, shape.tolist(), E, OUT)
    live = vq_switch.skipzero_live(np.array(rowmask), E, OUT)   # what the loader reads
    codes, scales = aix.get(n + ".sz_codes"), aix.get(n + ".sz_scales")
    assert codes.shape[0] == scales.shape[0] == int(live.sum()), \
        (n, codes.shape, scales.shape, int(live.sum()))
    return BaseRows(codes, scales, live, n + ".sz_codes", n + ".sz_scales",
                    shape, rowmask)


def unpack_rows(packed: np.ndarray, nsub: int, bits: int) -> np.ndarray:
    """Packed code rows [R, WPR] (any leading shape, flattened) -> [R, nsub]."""
    p = np.asarray(packed)
    p = p.reshape(-1, 1, p.shape[-1])
    return vq_pack.unpack(p, nsub, bits).reshape(p.shape[0], nsub)


def code_rows(codes: np.ndarray, nsub: int, k: int) -> np.ndarray:
    """Stored code rows (packed uint32 words, or one code per entry; any
    leading shape) of a K-entry codebook -> int64 code ids [R, nsub]."""
    c = np.asarray(codes)
    if c.dtype == np.uint32:
        return unpack_rows(c, nsub, vq_pack.bits_for_k(k)).astype(np.int64)
    return c.reshape(-1, nsub).astype(np.int64)


def by_expert(live: np.ndarray, blocks: np.ndarray,
              fn: Callable[[slice, np.ndarray], np.ndarray]) -> np.ndarray:
    """fn(rows, blocks) over the live rows of `live` [E, OUT] (rows = a slice
    of them in compact, expert-major order), concatenated. Pooled blocks, or
    every row live: one call. Per-expert blocks over ragged live rows (a
    skip-zero module): one call per expert with live rows, on its own
    [IN/D, D, D] blocks, since reselect_codes' per-expert form needs the same
    row count for every expert."""
    if blocks.ndim == 3 or live.all():
        return fn(slice(None), blocks)
    ends = np.cumsum(live.sum(1))
    starts = ends - live.sum(1)
    return np.concatenate([fn(slice(s0, s1), blocks[e])
                           for e, (s0, s1) in enumerate(zip(starts, ends, strict=True))
                           if s1 > s0])


def _method(a, man_sha, man):
    return {"recipe": "G-aware code re-selection (F67-F75): codebook fixed, "
                      "per-subvector argmin of (w-c)^T G_jj (w-c) under the "
                      "BLOCK-DIAGONAL activation Gram (F74: full-Gram overfits); "
                      "no table retune (F67)",
            "gram": "self-generated calibration from the base artifact",
            "gram_kind": man.get("gram_kind", GRAM_POOLED),
            "min_rows": (a.min_rows if man.get("gram_kind") == GRAM_PER_EXPERT
                         else None),
            "calibration_manifest_sha256": man_sha,
            "calibration_seed": man.get("seed"),
            "calibration_tokens": man.get("tokens"),
            "calibration_model": man.get("model"),
            "target": os.path.realpath(a.target),
            "scales": ("recomputed max-abs per group + 1e-8 (recipe of record)"
                       if a.scales == "recompute" else "kept from base artifact"),
            "tables_retuned": False,
            "argmin_device": a.device,
            "why": "re-test under the F118 KL gate; F78 rejected it on ppl, "
                   "which is now printed on the card with its sign, not gated"}


def _reselect_module(a, aix: TensorIndex, vqm: dict, n: str,
                     W: np.ndarray) -> tuple[dict, dict]:
    """Re-select module n's codes against target W [E, OUT, IN] (and, with
    --scales recompute, its scales) -> (the tensors replacing its shipped
    ones, its report row)."""
    import mlx.core as mx
    cb = np.array(aix.get(n + ".codebook").astype(mx.float32))
    K, D = cb.shape
    group = int(vqm[n].get("group", 64))
    E, OUT, IN = W.shape
    nsub = IN // D
    base = base_rows(aix, n, E, OUT)
    if not base.live.any():          # a wholly dead skip-zero module: nothing to code
        return {base.codes_key: base.codes, base.scales_key: base.scales}, {
            "dim": int(D), "k": int(K), "origin": "reselect", "skipzero": base.skipzero,
            "rows": 0, "changed_frac": 0.0, "J_train_base_codes": 0.0,
            "J_train_new": 0.0, "J_train_gain": 0.0, "gram_kind": None,
            "experts_fallback": 0}
    Wn, scl = normalize(W, group, None if a.scales == "recompute"
                        else np.array(base.full_scales().astype(mx.float32)))
    del W
    live_flat = base.live.reshape(-1)
    if not live_flat.all():          # skip-zero: only the live rows are coded
        Wn, scl = Wn[live_flat], scl.reshape(E * OUT, -1)[live_flat]
    blocks, n_fallback = bank_blocks(
        {k: np.array(v) for k, v in
         mx.load(str(bank_path(a.grams, n))).items()},
        D, a.min_rows)
    assert blocks.shape[-3:] == (nsub, D, D) and blocks.ndim in (3, 4) \
        and (blocks.ndim == 3 or blocks.shape[0] == E), (n, blocks.shape, E, IN)
    codes = by_expert(base.live, blocks, lambda s, b: reselect_codes(
        Wn[s], cb, b, rows_per_chunk=a.row_chunk * OUT))
    bc = np.array(base.codes)
    R = codes.shape[0]               # E * OUT, or the live rows
    old = code_rows(bc, nsub, K)
    new_t = (vq_pack.pack(codes.reshape(R, 1, nsub), vq_pack.bits_for_k(K)).reshape(bc.shape)
             if bc.dtype == np.uint32 else codes.reshape(bc.shape).astype(bc.dtype))
    j_old = float(by_expert(base.live, blocks, lambda s, b: blockdiag_error(
        Wn[s], old[s], cb, b)).sum())
    j_new = float(by_expert(base.live, blocks, lambda s, b: blockdiag_error(
        Wn[s], codes[s], cb, b)).sum())
    r = {"dim": int(D), "k": int(K), "origin": "reselect",
         "skipzero": base.skipzero, "rows": int(R),
         "changed_frac": float((old != codes).mean()),
         "J_train_base_codes": j_old, "J_train_new": j_new,
         "J_train_gain": (j_old - j_new) / j_old if j_old else 0.0,
         "gram_kind": GRAM_PER_EXPERT if blocks.ndim == 4 else GRAM_POOLED,
         "experts_fallback": n_fallback}
    return {base.codes_key: mx.array(new_t),
            base.scales_key: mx.array(scl.reshape(base.scales.shape))
            .astype(base.scales.dtype)}, r


def _assemble(a, mods, parts, report, man_path, man_sha, man):
    """Write the NEW dir `a.out` from the module parts: rewritten shards new,
    everything else linked, then the report and the build record. Built in
    <out>.partial and renamed once its record is written: a queue stop's
    SIGTERM leaves only a partial, which the rerun replaces from .parts."""
    import mlx.core as mx
    new = {}
    for n in mods:
        new.update(mx.load(os.path.join(parts, module_file(n))))
    with building(a.out, _log, what="apply") as d:
        write_with_tensors(Artifact(a.artifact), d, new)
        write_json(d / "reselect_report.json", report, indent=1)
        provenance.write_build_record(
            d, tool="reselect", script=__file__, ap=_AP, args=a,
            method=_method(a, man_sha, man),
            inputs=[("base", a.artifact), ("teacher", a.target),
                    ("calibration", man_path)],
            modules=report,
            full_hash={p.name for p in d.iterdir() if not p.is_symlink()})


def cmd_apply(a):
    import mlx.core as mx
    mx.set_default_device(mx.cpu if a.device == "cpu" else mx.gpu)
    if os.path.exists(a.out):
        sys.exit(f"REFUSED: {a.out} exists; apply always writes a NEW dir")
    if os.path.realpath(a.out) == os.path.realpath(a.artifact):
        sys.exit("REFUSED: never in place")
    if not a.allow_any_out:
        _require_storage(a.out)
    man_path = os.path.join(a.grams, MANIFEST)
    man = read_json(man_path)
    assert man.get("schema") == SCHEMA, man.get("schema")
    man_sha = sha256_file(man_path)

    cfg = read_json(os.path.join(a.artifact, "config.json"))
    vqm = cfg.get("vq_modules") or cfg.get("text_config", {}).get("vq_modules")
    tcfg = read_json(os.path.join(a.target, "config.json"))
    aix, tix = TensorIndex(a.artifact), TensorIndex(a.target)
    mods = sorted(man["modules"])
    if a.modules:
        want = set(a.modules.split(","))
        mods = [m for m in mods if m in want]
    if not mods:
        sys.exit("REFUSED: no banked module selected (see --modules); nothing to apply")
    missing = [m for m in mods if m not in vqm or not
               (aix.has(m + ".codes") or aix.has(m + ".sz_codes"))]
    if missing:
        sys.exit(f"{len(missing)} banked modules absent from the artifact, e.g. {missing[:3]}")

    parts = a.out.rstrip("/") + ".parts"
    os.makedirs(parts, exist_ok=True)
    report = {}
    t0 = time.time()
    for i, n in enumerate(mods):
        part = os.path.join(parts, module_file(n))
        rep = os.path.join(parts, module_file(n) + ".json")
        if os.path.exists(part) and os.path.exists(rep):
            report[n] = read_json(rep)
            continue
        tensors, r = _reselect_module(a, aix, vqm, n, _target_weight(tix, tcfg, n, vqm[n]))
        mx.save_safetensors(part, tensors)
        del tensors                   # nothing of a module outlives its part file
        write_json(rep, r)
        report[n] = r
        mx.clear_cache()
        _log(f"[{i + 1}/{len(mods)}] {n}: {100 * r['changed_frac']:.1f}% codes changed, "
             f"J_train {100 * r['J_train_gain']:+.2f}% [{time.time() - t0:.0f}s]")

    if a.scales == "keep" and not any(r["changed_frac"] for r in report.values()):
        # codes-only and not one code moved: the output would be the input
        sys.exit("REFUSED: re-selection changed no code in any module (--scales keep); "
                 "nothing to write")

    _assemble(a, mods, parts, report, man_path, man_sha, man)
    gains = [r["J_train_gain"] for r in report.values()]
    _log(f"APPLY-DONE: {len(report)} modules, median J_train gain "
         f"{100 * float(np.median(gains)):+.2f}% -> {a.out}")
    return 0


# ===================================================================== main
def _min_rows(text: str) -> int:
    """--min-rows parser: refuses < 1, since an unrouted expert's blocks are
    zero and would re-pick code 0 everywhere."""
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be >= 1 (an unrouted expert's blocks are zero)")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(prog="vqlab reselect",
                                 description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="self-generate from the base artifact, bank block Grams")
    c.add_argument("--model", required=True,
                   help="the VQ artifact to generate from and capture (recipe of record: the base artifact itself)")
    c.add_argument("--out", required=True, help="new Gram-bank dir (under the scratch root)")
    c.add_argument("--tokens", type=int, default=8192, help="calibration tokens (F69: saturates by 8k)")
    c.add_argument("--seed", type=int, default=1234, help="sampling seed; -1 = unseeded")
    c.add_argument("--per-expert", action="store_true",
                   help="bank each expert's D x D diagonal blocks over the rows "
                        "routed to it (plus pooled blocks), not one pooled Gram")
    c.add_argument("--capture-chunk", type=int, default=CAPTURE_CHUNK,
                   help="tokens per capture forward. Bounds the activations "
                        "only: a resident capture also holds every weight and the "
                        "whole bank (F218), which --stream does not")
    c.add_argument("--tokens-from", default=None, metavar="TOKENS.npy",
                   help="capture from a pool this artifact already generated "
                        "(an earlier bank's tokens.npy) instead of generating anew")
    c.add_argument("--stream", action="store_true",
                   help="capture layer by layer from a lazy load (qwen3_5 families): "
                        "peak is one layer + the pool's hidden states, not the "
                        "whole model + the whole bank; the same Grams")
    c.add_argument("--dry-run", action="store_true", help="print the plan, load nothing")
    p = sub.add_parser("apply", help="re-select codes into a NEW artifact dir")
    p.add_argument("--artifact", required=True, help="base VQ artifact (never edited)")
    p.add_argument("--grams", required=True, help="bank dir from `calibrate`")
    p.add_argument("--target", required=True, help="teacher weights (mlx dir; bf16 or affine)")
    p.add_argument("--out", required=True, help="new artifact dir (must not exist)")
    p.add_argument("--scales", choices=["recompute", "keep"], default="recompute",
                   help="recompute = recipe of record; keep = shipped scales, codes-only")
    p.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--row-chunk", type=int, default=8, help="experts per argmin chunk")
    p.add_argument("--min-rows", type=_min_rows, default=MIN_ROWS,
                   help="per-expert bank only: an expert with fewer routed rows "
                        "uses the module's pooled blocks, since a D x D block "
                        "averaged over a handful of rows is noise and is "
                        "rank-deficient below D rows; must be >= 1, as an "
                        "unrouted expert's blocks are zero (default %(default)s)")
    p.add_argument("--modules", default=None, help="comma list: only these modules")
    p.add_argument("--allow-any-out", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("selftest", help="CPU synthetic check (no model, no GPU)")
    s.add_argument("--dir", default=None)
    a = ap.parse_args(argv)
    global _AP
    _AP = ap
    if a.cmd == "calibrate":
        return cmd_calibrate(a)
    if a.cmd == "apply":
        return cmd_apply(a)
    # moved to vqlab.selftest (untangle step 14); `vqlab reselect selftest`
    # is routed there by the CLI (commands.SELFTEST_ROUTES)
    sys.exit("reselect's self-check lives in vqlab.selftest.reselect_fixture: "
             "run `vqlab reselect selftest`")


if __name__ == "__main__":
    sys.exit(main())
