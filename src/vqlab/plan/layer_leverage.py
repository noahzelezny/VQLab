"""Layer-leverage probe: which layers' quantization damage matters most.

One interleaved streamed pass over teacher + student (stream_score's E18
layer-streaming, both models lazy, one layer of each resident at a time).
At every layer both blocks are fed the TEACHER's hidden state, giving
per-layer LOCAL damage with no compounding; the student's own trajectory
is advanced alongside, giving the compounding curve for free.

Per layer, two numbers:
  local_rel  ||S_i(h_t) - T_i(h_t)|| / ||T_i(h_t)||   (damage injected here)
  traj_rel   ||h_s - h_t|| / ||h_t|| after layer i    (accumulated drift;
             a JUMP between consecutive layers marks a high-leverage layer)

The headline ranking is `top_jump` (the JUMP in traj_rel). local_rel stays
in each row as isolation damage, NOT a ranking signal: downstream layers
launder isolated damage, and ranking by it lost to the jump on every corpus
(F95).

This is a RANKING instrument for allocation decisions (which layers earn
bigger K), not a quality score: hidden-state norms are not output KL, and
the verdict on any mixed build is still the referee + KL scorer.

FAMILY SUPPORT IS EXPLICIT, same argument as stream_score: a streamed loop
re-implements the forward; unknown model_type is a hard error. A family is
one `setup` in PROBES (embedding, masks/caches, the block call); the walk
and its memory pattern are shared.

    python -m vqlab.cli layer-leverage --teacher <bf16 dir> --student <dir>
        --corpus <txt> [--tokens N] [--out probe.json]

Known issues, FIXED 2026-08-29 (verified equal-output on a tiny resident
pair; large-model peak is unmeasured until the next real probe run — per
the probe-duration rule, treat the improvement as expected, not measured):
  - the three per-layer forwards were eval'd as one batch with both models'
    layer weights resident (112.3 GiB peak on a 96 GiB box vs the 335 GiB
    teacher) — now evaluated sequentially, teacher layer freed first;
  - models were loaded outside a CPU-stream block, so the lazy shard-read
    ops were GPU-stream-bound at creation (the IV.1 network-share watchdog class,
    seen on a peer box ~22:40 08-29) — loads now happen under mx.stream(mx.cpu).
"""
import argparse
import gc
import importlib
import json
import pathlib
import time
from collections.abc import Callable
from typing import NamedTuple

import mlx.core as mx

from vqlab.core.box import memory
from vqlab.core.source.mem_budget import eval_params_budgeted, qwen3_5_chunks
from vqlab.family import deepseek_v4 as ds4
from vqlab.family import mistral5
from vqlab.family import model_loader as runtime_load
from vqlab.plan import leverage_rank
from vqlab.util.fs import GIB, read_json


def _rel(a, b):
    """||a - b|| / ||b||, computed in float32 off the fp16 activations."""
    a32 = a.astype(mx.float32)
    b32 = b.astype(mx.float32)
    num = mx.sqrt(mx.sum(mx.square(a32 - b32)))
    den = mx.sqrt(mx.sum(mx.square(b32)))
    return float((num / den).item())


# The walk evals each block through eval_params_budgeted: qwen4_exp's layer 1
# is 100.3 GiB of PLE tables in bf16 (F115); the budget
# is per BLOCK. The tables are a LOOKUP (a forward gathers only the rows its
# token ids touch) and their lazy reads were bound to the CPU stream inside
# load_model (see the WATCHDOG note in main), so leaving them lazy is free.

# forward(blk, i, h) -> layer i's output on hidden state h
Forward = Callable[[object, int, mx.array], mx.array]


class Arm(NamedTuple):
    """One model, ready to walk: its decoder core (`.layers`), the stack's
    input hidden state, and one Forward per pass the walk makes over each
    layer (the teacher makes one, the student two: local and trajectory).
    A family whose layers keep a cache gives each pass its own cache list,
    built here, before the walk drops any layer."""
    core: object
    h: mx.array
    forwards: list[Forward]


def _embedded(model, ids: mx.array, embed: Callable | None = None):
    """(lm, core, h): the text model under any vision wrapper
    (language_model.model...), its core, and the evaluated stack input
    (`embed(core, ids)` when the family builds more than the embedding)."""
    lm = getattr(model, "language_model", model)
    core = lm.model
    with mx.stream(mx.cpu):
        mx.eval(core.embed_tokens.parameters())
    h = embed(core, ids) if embed else core.embed_tokens(ids)
    mx.eval(h)
    return lm, core, h


def _cached(lm, passes: int, chunks: Callable) -> list[Forward]:
    """One Forward per pass, each over its own make_cache() list (built now,
    while every layer is still present): `chunks(blk, cache, h)` is the
    family's chunk loop, one output per piece."""
    def forward_over(caches: list) -> Forward:
        def forward(blk, i, h):
            cache, caches[i] = caches[i], None
            parts = chunks(blk, cache, h)
            return mx.concatenate(parts, axis=1) if len(parts) > 1 else parts[0]
        return forward
    return [forward_over(lm.make_cache()) for _ in range(passes)]


def setup_qwen4_exp(model, ids, _args, passes: int) -> Arm:
    """Mirrors stream_score.score_qwen4_exp's forward exactly (same layer
    signature, same hc tiling, ids/prev_ctx fed so the PLE path runs)."""
    from mlx_lm.models.qwen4_exp import create_attention_mask, create_ssm_mask
    _, core, h = _embedded(model, ids)
    mask = create_attention_mask(h, None)
    lin = [i for i, l in enumerate(core.layers)
           if l.layer_type == "linear_attention"]
    conv = create_ssm_mask(h, None) if lin else None
    prev = None
    if core.ple_layers:
        ctx = core.args.ngram_size - 1
        eos = core.args.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        prev = mx.full((ids.shape[0], ctx), eos, ids.dtype)
    h = mx.tile(h, (1, 1, core.hc))
    mx.eval(h)

    def forward(blk, _i, h):
        return blk(h, core.rope, mask, conv, None, None, ids, prev)
    return Arm(core, h, [forward] * passes)


def setup_glm5_next(model, ids, _args, passes: int) -> Arm:
    """Mirrors stream_score.score_glm5_next (rule 5 passed 2026-11-14 on a
    real build, exact at 2048 and 12288; that run tested the scorer's chunked
    walk, this probe walks each layer whole): masks on
    pre-broadcast h, hc_mult broadcast + contiguous,
    per-layer is_linear mask dispatch, layer(x, mask, cache). The hc mean /
    final norm / head are irrelevant here — the probe compares hidden
    states, so trajectories stay in the (B, S, hc, D) representation."""
    _, core, h = _embedded(model, ids)
    lang = importlib.import_module(type(core).__module__)
    attn_mask = lang.create_attention_mask(h, None, return_array=True)
    ssm_mask = lang.create_ssm_mask(h, None)
    h = mx.contiguous(mx.broadcast_to(h[:, :, None, :],
                                      (*h.shape[:2], core.hc_mult, h.shape[-1])))
    mx.eval(h)

    def forward(blk, _i, h):
        return blk(h, mask=ssm_mask if blk.is_linear else attn_mask, cache=None)
    return Arm(core, h, [forward] * passes)


def setup_qwen3_5(model, ids, args, passes: int) -> Arm:
    """qwen3_5 (dense Qwen3.8-27B) and qwen3_5_moe (397B, 35B): the layer
    walk of stream_score.score_qwen3_5_moe, through mem_budget.qwen3_5_chunks
    with a cache per layer. GatedDeltaNet keeps recurrent state on 3 layers
    in 4, so the forward is chunk-dependent (F111) and runs at --chunk as the
    scorer does. No hc bookends: h is (B, S, D). Dense vs MoE lives inside
    `.mlp`, which the walk never touches."""
    lm, core, h = _embedded(model, ids)
    return Arm(core, h, _cached(
        lm, passes, lambda blk, c, h: qwen3_5_chunks(blk, c, h, args.chunk)))


def setup_deepseek_v4(model, ids, args, passes: int) -> Arm:
    """deepseek_v4 (DeepSeek-V4-Flash): the layer walk of
    family.deepseek_v4.score_deepseek_v4 -- the scorer's numerics variant,
    the hc broadcast (h stays (B, S, hc_mult, D); hc_head collapses it only
    after the stack), each block chunked over its own DeepseekV4Cache with
    the chunk's token ids (the hash-routed layers read them)."""
    lm, core, h = _embedded(model, ids, ds4.embed)
    ds4.apply_variant(core)
    return Arm(core, h, _cached(
        lm, passes, lambda blk, c, h: ds4.block_chunks(blk, c, h, ids, args.chunk)))


def setup_mistral5(model, ids, args, passes: int) -> Arm:
    """mistral5 (Mistral 5 Nano / Flash): the layer walk of
    family.mistral5.score_mistral5 -- the embedding in every stream of the
    wide residual, each block chunked over its own cache. A tiny random model
    of this family grows an early block's drift at later ones, so a jump here
    can belong to an earlier block: confirm a pick with kl-ladder."""
    lm, core, h = _embedded(model, ids, mistral5.embed)
    return Arm(core, h, _cached(
        lm, passes, lambda blk, c, h: mistral5.block_chunks(blk, c, h, args.chunk)))


def _depth(teacher, student, start_layer: int) -> int:
    """The layer count both models share, refused when they differ or when
    --start-layer leaves no layer to rank: read before any setup, so a
    refused run evaluates no embedding and builds no cache."""
    n, n_s = (len(getattr(m, "language_model", m).model.layers)
              for m in (teacher, student))
    if n_s != n:
        raise SystemExit(f"FAIL: layer count mismatch (teacher {n}, "
                         f"student {n_s})")
    if start_layer >= n:
        raise SystemExit(f"FAIL: --start-layer {start_layer} leaves no layer "
                         f"to rank (the model has {n}: 0..{n - 1})")
    return n


def walk(setup: Callable[..., Arm], teacher, student, ids_list, args
         ) -> tuple[list[dict], float]:
    """(per-layer local_rel / traj_rel rows, start_rel) for one
    teacher/student pair: `setup` is the family's (PROBES); the loop and its
    memory pattern are every family's. start_rel is the drift the first
    ranked layer receives: the embedding's, or 0 after a shared prologue."""
    n = _depth(teacher, student, args.start_layer)
    rows = []
    ids = mx.array([ids_list[:-1]])
    t_core, h_t, (t_fwd,) = setup(teacher, ids, args, 1)
    s_core, h_s, (s_local_fwd, s_traj_fwd) = setup(student, ids, args, 2)
    # embeddings are not VQ'd, so the two trajectories must start identical;
    # a mismatch here means the models disagree before any expert runs.
    start_rel = _rel(h_s, h_t)
    if start_rel > 1e-3:
        print(f"WARNING: trajectories differ at the embedding "
              f"(rel {start_rel:.2e}) — local numbers are still valid, "
              f"traj numbers include this offset.", flush=True)

    for i in range(n):
        t_blk, s_blk = t_core.layers[i], s_core.layers[i]
        # SHARED PROLOGUE (--start-layer): run the front of the network on the
        # STUDENT alone and hand both arms the same hidden state.
        #
        # qwen4_exp keeps its PLE n-gram tables in layer 1, and in bf16 they
        # are 96 GiB in 128 shards. _ShardedEmbedding materialises every shard
        # it touches -- with 1024 probe tokens that is all 128 -- and holds
        # them live in one put_along_axis chain, so the TEACHER's layer 1
        # alone exceeds a 96 GiB box no matter how the eval is batched. The
        # student's tables are QUANTIZED (55 of 320 bytes per row on the 3.2
        # rung, ~17 GiB) and fit comfortably.
        #
        # Sound for ALLOCATION, which is what the map is for: layers 0-1 are
        # protected on every rung of this family (all four keep them at the
        # top width, and alloc-sweep is passed --protect 0,1), so their damage
        # is never reallocated. It DOES change what traj_rel means -- drift
        # accumulated from --start-layer, not from the embedding -- so the
        # record stamps it and maps with different start layers must not be
        # averaged together.
        if i < args.start_layer:
            with mx.stream(mx.cpu):
                eval_params_budgeted(s_blk, args.lazy_over_gb)
            h_s = s_traj_fwd(s_blk, i, h_s)     # same forward as the ranked path
            mx.eval(h_s)
            h_t = h_s                           # both arms share the front
            start_rel = 0.0
            t_core.layers[i] = None
            s_core.layers[i] = None
            del t_blk, s_blk
            gc.collect()
            mx.clear_cache()
            print(f"  layer {i}: shared prologue (student only), not ranked",
                  flush=True)
            continue
        with mx.stream(mx.cpu):
            _, t_skip = eval_params_budgeted(t_blk, args.lazy_over_gb)
            _, s_skip = eval_params_budgeted(s_blk, args.lazy_over_gb)
        if t_skip or s_skip:
            print(f"  layer {i}: left "
                  f"{(t_skip + s_skip) / GIB:.1f} GiB lazy "
                  f"(over --lazy-over-gb)", flush=True)
        t0 = time.time()
        # MEMORY (fix 2026-08-29, see docstring known-issues): the original
        # built all three forwards and eval'd them as ONE batch — one command
        # buffer holding three layer graphs' intermediates, with BOTH models'
        # layer weights resident throughout (112.3 GiB peak on a 96 GiB box
        # against the 335 GiB teacher). Now each forward is eval'd alone, and
        # the teacher's layer weights are released before the student runs.
        # Same ops, same values — only concurrency changes.
        t_out = t_fwd(t_blk, i, h_t)
        mx.eval(t_out)
        t_core.layers[i] = None                 # teacher weights out of the
        del t_blk                               # peak before student runs
        s_local = s_local_fwd(s_blk, i, h_t)    # injected: teacher h
        mx.eval(s_local)
        local = _rel(s_local, t_out)
        del s_local                             # freed before the 3rd graph
        s_traj = s_traj_fwd(s_blk, i, h_s)      # student trajectory
        mx.eval(s_traj)
        traj = _rel(s_traj, t_out)
        rows.append({"layer": i, "local_rel": round(local, 6),
                     "traj_rel": round(traj, 6)})
        # rebind trajectories, dropping the PREVIOUS layer's h_t/h_s before
        # collect so no stale activation survives into the next iteration.
        h_t, h_s = t_out, s_traj
        s_core.layers[i] = None
        del t_out, s_traj, s_blk
        gc.collect()
        mx.clear_cache()
        print(f"  layer {i}/{n-1}  local {local:.4f}  traj {traj:.4f}  "
              f"{time.time()-t0:.1f}s "
              f"(peak {mx.get_peak_memory()/GIB:.1f}G)", flush=True)
    return rows, round(start_rel, 6)        # rounded as the rows are


def top_jump(rows: list[dict], start_rel: float = 0.0, n: int = 8) -> list[int]:
    """The headline ranking, top n: leverage_rank's rule (the JUMP in
    traj_rel, the first ranked layer against start_rel), the one alloc-sweep
    orders by."""
    return leverage_rank.ranked(
        leverage_rank.jumps({"layers": rows, "start_rel": start_rel}))[:n]


# model_type -> the family's setup and its runtime_load family; "chunked":
# its forward runs at --chunk (the others run each layer whole, unchunked);
# "variant": the numerics variant of the part of the scorer this walk runs,
# stamped into the record (deepseek_v4: trunk_variant, never "+f32-head": the
# probe compares hidden states and never reaches the head). glm5_next:
# loop validated on a tiny resident pair (see docstring). qwen3_5,
# qwen3_5_moe, deepseek_v4, mistral5: on tiny random models an identical student reads
# zero at every layer and a perturbed layer shows its jump there
# (tests/test_layer_leverage.py).
PROBES = {
    "qwen4_exp": {"setup": setup_qwen4_exp, "family": "qwen4_exp"},
    "glm5_next": {"setup": setup_glm5_next, "family": "glm5_next"},
    "qwen3_5": {"setup": setup_qwen3_5, "family": "qwen3_5", "chunked": True},
    "qwen3_5_moe": {"setup": setup_qwen3_5, "family": "qwen3_5", "chunked": True},
    "deepseek_v4": {"setup": setup_deepseek_v4, "family": "deepseek_v4",
                    "chunked": True, "variant": ds4.trunk_variant},
    "mistral5": {"setup": setup_mistral5, "family": "mistral5", "chunked": True},
}


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {n}")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, help="bf16 teacher dir")
    ap.add_argument("--student", required=True, help="quantized artifact dir")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--tokens", type=int, default=1024,
                    help="ranking needs fewer tokens than a ladder score")
    ap.add_argument("--start-layer", type=int, default=0,
                    help="run layers below this on the STUDENT only and hand "
                         "both arms the same hidden state, instead of ranking "
                         "them. Use --start-layer 2 on qwen4_exp: its layer 1 "
                         "holds 96 GiB of bf16 PLE tables that no 96 GiB box "
                         "can materialise, and layers 0-1 are protected on "
                         "every rung anyway. Maps with different start layers "
                         "are NOT comparable and must not be averaged.")
    ap.add_argument("--lazy-over-gb", type=float, default=8.0,
                    help="per-BLOCK budget for the eager parameter eval; "
                         "anything over it is left lazy, largest first. "
                         "qwen4_exp layer 1 holds 96 GiB of PLE n-gram "
                         "tables in 0.75 GiB shards, which no eager eval "
                         "fits and which a forward only GATHERS from.")
    ap.add_argument("--chunk", type=_positive, default=512,
                    help="positions per forward piece on the families whose "
                         "layers keep a cache (qwen3_5, qwen3_5_moe, "
                         "deepseek_v4, mistral5): their forward is chunk-dependent, so "
                         "it runs as the KL scorer does (stream-score --chunk). "
                         "qwen4_exp and glm5_next run each layer whole and "
                         "ignore it; their record stamps chunk null")
    ap.add_argument("--out", default=None, help="write per-layer JSON here")
    a = ap.parse_args()

    from mlx_lm.utils import load_tokenizer
    sp = pathlib.Path(a.student)
    cfg = read_json(sp / "config.json")
    mt = cfg.get("model_type") or cfg.get("text_config", {}).get("model_type")
    if mt not in PROBES:
        raise SystemExit(f"FAIL: no layer-leverage probe for "
                         f"model_type={mt!r}. Supported: {sorted(PROBES)}.")
    entry = PROBES[mt]
    # Cap MLX's buffer cache: with three forwards per layer the cache can
    # hold a layer's worth of freed intermediates between clear_cache calls.
    memory.cap_cache()
    # Knurlogic's architecture serves every family (deepseek_v4 exists only
    # there): install its finder before the import below, as the load would.
    runtime_load.install_vendored_arch()
    # IMPORT THE ARCH FIRST, OUTSIDE ANY CPU-STREAM BLOCK (fix 2026-08-30).
    # mlx-vlm's hyper_connection builds its fused sinkhorn Metal kernel AT
    # IMPORT TIME behind `if mx.default_device() != mx.gpu: return None`, and
    # a cpu-stream context reports default_device() as CPU. Importing the arch
    # inside the watchdog block below therefore leaves that kernel permanently
    # None, and the first GPU forward dies with "'NoneType' object is not
    # callable" -- 40 minutes into a streamed pass. The two concerns are
    # separable: the watchdog needs the WEIGHT-READ ops created under the CPU
    # stream, not the module import.
    importlib.import_module(
        f"{runtime_load.runtime_for(entry['family'])}.models.{mt}")
    # WATCHDOG (fix 2026-08-29): a stream binds at OP-CREATION time, and the
    # lazy shard-read ops are created HERE, inside load_model — not at the
    # per-layer eval. Loading outside a CPU-stream block leaves every weight
    # read on the GPU stream, where a network-share stall inside a command buffer is
    # a Metal watchdog kill (IV.1's class; bit fit_ple the same way). The
    # per-layer `with mx.stream(mx.cpu): mx.eval(...)` was never enough on
    # its own — creation is what binds.
    with mx.stream(mx.cpu):
        teacher, _ = runtime_load.load_for_family(entry["family"],
                                                  pathlib.Path(a.teacher),
                                                  lazy=True)
        student, _ = runtime_load.load_for_family(entry["family"], sp,
                                                  lazy=True)
    print(runtime_load.resolved_runtime_note(student), flush=True)
    tok = load_tokenizer(sp)
    ids = tok.encode(pathlib.Path(a.corpus).read_text())[: a.tokens + 1]
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and (not ids or ids[0] != bos):
        ids = [bos] + ids[: a.tokens]

    rows, start_rel = walk(entry["setup"], teacher, student, ids, a)
    variant = entry.get("variant")
    rec = {"top_jump": top_jump(rows, start_rel), "teacher": a.teacher,
           "student": str(sp), "corpus": a.corpus, "tokens": len(ids) - 1,
           "start_layer": a.start_layer, "start_rel": start_rel,
           "chunk": a.chunk if entry.get("chunked") else None,
           "variant": variant() if variant else None, "layers": rows}
    print(json.dumps({"top_jump": rec["top_jump"],
                      "final_traj_rel": rows[-1]["traj_rel"]}), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(rec, indent=1))
        print(f"per-layer record -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
