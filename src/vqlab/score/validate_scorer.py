"""vqlab score validate-scorer -- house rule 5 as an instrument.

A streamed scorer (stream_score.SCORERS) re-implements its family's
forward one layer at a time. It is VALIDATED only once that walk has
reproduced the model's own forward on a real artifact, at a short length
and at the gate's: F111/F112 showed the error class is length-GROWING
(qwen4_exp's broken pass was 0.02 off at 2048 tokens and read 274 at
12288). Until now that check was a scratch script per family; this is it,
recorded.

    vqlab score validate-scorer --model <artifact> [--corpus prose]
        [--tokens 2048,12288] [--chunk 512]

Per length, on the artifact loaded through the loader the scorer uses
(stream_score.load_model):
  (a) the family's streamed scorer (SCORERS[model_type]["fn"]) over the
      corpus row, its fp32 logits kept, then
  (b) the reference on a fresh, RESIDENT load: the model's own __call__ in
      --chunk blocks with one shared make_cache() list, at the house chunk
      (512). That is not the runtime's prefill (mlx-lm prefills at
      prefill_step_size 2048) and the metric is chunk-dependent (F111), so
      the reference is the house scoring chunk, which is what every
      kl-ladder number is measured at.
Each reference chunk is compared with the same positions of (a) as it is
made, in float64 on the CPU stream, so no second whole [S, V] copy exists.
The streamed logits do not stay in RAM across (b): they are SPILLED, chunk
by chunk, to an fp32 .npy under the configured scratch root, freed, and
memory-mapped read-only, and each reference chunk reads back only its own
positions (spill_logits). The spill is always taken, never conditional on
the price: it is one code path, the round trip is exact fp32 (the same
values are compared), and it costs one sequential write of the [S, V]
array (~7 GiB at 12288 x a 150k vocab) against holding that array
resident beside the whole model, which is what refused a ~97 GiB build on
a 128 GB box. A scratch volume that cannot hold it is refused before the
weights are read; the file is removed after the comparison, failure
included, and its path and size are printed.

THE VERDICT (float64, stated tolerances, at EVERY length):
  |mean NLL(streamed) - mean NLL(reference)|  <= MAX_MEAN_NLL_DELTA  (1e-5 nats)
  mean KL(reference || streamed) per position  <= MAX_MEAN_KL         (1e-6 nats)
  max  KL(reference || streamed) per position  <= MAX_POSITION_KL     (1e-4 nats)
  over the reference's top-TOPK (64, the top-k the teacher caches store and
  kl-ladder reads):
    max  |logprob delta|                       <= MAX_TOPK_LOGPROB_DELTA       (1e-4 nats)
    |mean signed logprob delta|                <= MAX_TOPK_MEAN_SIGNED_DELTA   (1e-5 nats)
Why these: the smallest paired effects the gate reports are sub-millinat
(F138: prose -0.605 mnats at |t| = 4.31). Against that, the mean-NLL and
signed top-64 bounds (0.01 mnats) sit 60x under, the mean-KL bound (0.001
mnats) 600x under, and the max bounds (0.1 mnats, per position or per
entry) only ~6x under: a max is one position, not a mean the gate pairs.
A path that only ROUNDS differently in fp32 (a one-ulp disagreement in the
logits, ~1e-7 relative) moves the mean NLL by ~1e-7 and the KL at second
order (~1e-12), so it passes; a position offset, a drifting bias or a
wrong head moves them by orders of magnitude more, so it fails. For a
family whose head writes bf16 logits, one bf16 ulp near a logit of 10 is
~0.06 nats, past the max bounds: there the verdict is effectively
bitwise, and the rounding-only pass holds for float32-head arithmetic only.
-inf logits, exactly: an entry the REFERENCE gives -inf has zero
probability, so its KL term is masked to 0 whatever the streamed side
holds; it can only fail through normalisation (mass the streamed side puts
there is missing elsewhere). An entry only the STREAMED side gives -inf is
an infinite KL and fails. A TARGET both sides give -inf makes both NLLs
infinite and their difference nan: that is refused with its own message
(the corpus asks for a token neither pass can produce), never compared.
The earlier rule-5 runs' criterion
("direct 4.842402 streamed 4.842402") was bitwise-or-luck: a 6-decimal ppl
string flips on the fp32 rounding of a mean, and top-1 agreement flips on
a bf16 tie. Both are still printed and recorded (`ppl_*`, `top1_agreement`,
`exact`) but neither is required.

`rule5` is true only when the lengths include 2048 and 12288 at chunk 512;
any other run is a diagnostic. A corpus shorter than a requested length is
refused, never truncated. The memory price is the larger of the streamed
phase (stream_score.memory_need) and the resident phase (everything the
model class loads, vision tower included, plus the cache,
one chunk read back from the spilled streamed logits and one chunk's
comparison temporaries); a price over this
machine's budget is REFUSED before the weights are read (memory.guard),
never swapped into. There is no --force-memory.

It NEVER edits SCORERS. The JSON record (under <records>/scorer-validations/,
vqlab.config.records()) is the evidence a maintainer cites when they flip a
scorer's "validated". Exit 0 on PASS, 1 on FAIL.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import hashlib
import json
import math
import os
import pathlib
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.utils
import numpy as np

from vqlab import _layout, config
from vqlab.core.box import memory
from vqlab.core.source import clamps, mem_estimate
from vqlab.family import variant_for
from vqlab.score import stream_score
from vqlab.util.fs import read_json
from vqlab.util.hashing import sha256_file

RECORDS_SUBDIR = "scorer-validations"   # under vqlab.config.records()
SPILL_SUBDIR = "validate-scorer-spill"  # under vqlab.config.scratch(); emptied after each length
HOUSE_CHUNK = 512                       # the chunk every published KL / ppl is scored at
RULE5_LENGTHS = (2048, 12288)           # short, and the gate's length (F111/F112)
TOPK = 64                               # the top-k a teacher cache stores, kl-ladder reads
MAX_MEAN_NLL_DELTA = 1e-5               # nats; 0.01 mnats, 60x under F138's 0.605 mnats
MAX_MEAN_KL = 1e-6                      # nats per position; 600x under the same
MAX_POSITION_KL = 1e-4                  # nats; no single position may carry a real error
MAX_TOPK_LOGPROB_DELTA = 1e-4           # nats, over the reference's top-TOPK; ~6x under F138
MAX_TOPK_MEAN_SIGNED_DELTA = 1e-5       # nats, the same entries' mean signed delta
# float64 [chunk, V] arrays alive at once while a chunk is compared: both
# logits, both logprob arrays, the KL terms, and the exp / difference temporaries
COMPARE_F64_COPIES = 8
# float32 [chunk, V] arrays beside them: the reference chunk's cast, the
# streamed slice, and their difference for max |d|
COMPARE_F32_COPIES = 3


@dataclass(frozen=True)
class LengthResult:
    """One length's comparison of the streamed walk against the reference."""
    tokens: int
    ids_sha256: str
    mean_nll_reference: float
    mean_nll_streamed: float
    mean_kl: float
    max_kl: float
    max_topk_logprob_delta: float
    mean_topk_signed_delta: float
    max_abs_logit_diff: float
    top1_agreement: float
    exact: bool

    @property
    def ppl_reference(self) -> float:
        return math.exp(self.mean_nll_reference)

    @property
    def ppl_streamed(self) -> float:
        return math.exp(self.mean_nll_streamed)

    @property
    def passed(self) -> bool:
        """The float64 verdict at this length (the module docstring's bounds)."""
        return (abs(self.mean_nll_streamed - self.mean_nll_reference) <= MAX_MEAN_NLL_DELTA
                and self.mean_kl <= MAX_MEAN_KL and self.max_kl <= MAX_POSITION_KL
                and self.max_topk_logprob_delta <= MAX_TOPK_LOGPROB_DELTA
                and abs(self.mean_topk_signed_delta) <= MAX_TOPK_MEAN_SIGNED_DELTA)

    def record(self) -> dict:
        return {**asdict(self), "ppl_reference": round(self.ppl_reference, 6),
                "ppl_streamed": round(self.ppl_streamed, 6), "passed": self.passed}


def chunked_logits(entry: dict, model, row: list[int], chunk: int) -> Iterator[mx.array]:
    """The model's own __call__ over `row` (its last id the final target) in
    `chunk`-position blocks with one shared make_cache() list -> each
    block's fp32 [c, V] logits, evaluated, in order. A scorer entry's
    `prepare` (its numerics variant, e.g. deepseek_v4's) is applied first,
    so the reference computes what the scorer is meant to."""
    if entry.get("prepare"):
        entry["prepare"](model)
    lm = getattr(model, "language_model", model)
    cache = (getattr(model, "make_cache", None) or lm.make_cache)()
    ids = mx.array([row[:-1]])
    for s in range(0, ids.shape[1], chunk):
        out = model(ids[:, s:s + chunk], cache=cache)
        part = getattr(out, "logits", out)[0].astype(mx.float32)
        mx.eval(part)
        yield part


def chunked_forward(entry: dict, model, row: list[int], chunk: int) -> mx.array:
    """chunked_logits as one fp32 [len - 1, V] array (tiny models only)."""
    return mx.concatenate(list(chunked_logits(entry, model, row, chunk)), axis=0)


class Comparison:
    """Running float64 sums over the chunks of one row: fed the reference's
    and the streamed pass's logits for the same positions, one chunk at a
    time, so neither side's whole-row float64 copy ever exists."""

    def __init__(self, row: list[int]) -> None:
        self.row, self.pos = row, 0
        self.nll_ref = self.nll_got = self.kl_sum = 0.0
        self.kl_max = self.topk_max = self.abs_max = self.topk_signed = 0.0
        self.top1 = self.topk_n = 0
        self.exact = True

    def add(self, ref: mx.array, got: mx.array) -> None:
        if ref.shape != got.shape:
            raise SystemExit(f"FAIL: reference logits {ref.shape} vs streamed {got.shape}")
        n = ref.shape[0]
        tgt = mx.array(self.row[self.pos + 1:self.pos + 1 + n])[:, None]
        self.exact = self.exact and bool(mx.array_equal(ref, got).item())
        self.abs_max = max(self.abs_max, float(mx.max(mx.abs(ref - got)).item()))
        self.top1 += int(mx.sum(mx.argmax(ref, -1) == mx.argmax(got, -1)).item())
        with mx.stream(mx.cpu):                    # float64 is CPU-only in MLX
            r = ref.astype(mx.float64)
            g = got.astype(mx.float64)
            lr = r - mx.logsumexp(r, axis=-1, keepdims=True)
            lg = g - mx.logsumexp(g, axis=-1, keepdims=True)
            self.nll_ref -= float(mx.sum(mx.take_along_axis(lr, tgt, -1)).item())
            self.nll_got -= float(mx.sum(mx.take_along_axis(lg, tgt, -1)).item())
            pr = mx.exp(lr)
            # -inf on both sides is the same zero-probability entry: 0, not nan
            kl = mx.sum(mx.where(pr > 0, pr * (lr - lg), 0.0), axis=-1)
            self.kl_sum += float(mx.sum(kl).item())
            self.kl_max = max(self.kl_max, float(mx.max(kl).item()))
            k = min(TOPK, lr.shape[-1])
            top = mx.argpartition(-lr, k - 1, axis=-1)[:, :k]
            tr, tg = mx.take_along_axis(lr, top, -1), mx.take_along_axis(lg, top, -1)
            d = mx.where(tr == tg, 0.0, tg - tr)
            self.topk_max = max(self.topk_max, float(mx.max(mx.abs(d)).item()))
            self.topk_signed += float(mx.sum(d).item())
            self.topk_n += d.size
        self.pos += n

    def result(self) -> LengthResult:
        n = len(self.row) - 1
        if self.pos != n:
            raise SystemExit(f"FAIL: the reference covered {self.pos} of {n} positions")
        if math.isinf(self.nll_ref) and math.isinf(self.nll_got):
            raise SystemExit("FAIL: a target token has -inf logit in BOTH passes, so both "
                             "NLLs are infinite and |dNLL| is nan; the corpus asks for a "
                             "token neither pass can produce, which no tolerance can judge")
        return LengthResult(
            tokens=n, ids_sha256=ids_sha256(self.row),
            mean_nll_reference=self.nll_ref / n, mean_nll_streamed=self.nll_got / n,
            mean_kl=self.kl_sum / n, max_kl=self.kl_max,
            max_topk_logprob_delta=self.topk_max,
            mean_topk_signed_delta=self.topk_signed / max(self.topk_n, 1),
            max_abs_logit_diff=self.abs_max,
            top1_agreement=self.top1 / n, exact=self.exact)


def compare_chunks(row: list[int], reference: Iterator[mx.array],
                   streamed: mx.array | np.ndarray) -> LengthResult:
    """Each reference chunk against the streamed logits at its positions
    (an mx array, or a spilled memory map read one slice at a time)."""
    cmp = Comparison(row)
    for part in reference:
        got = streamed[cmp.pos:cmp.pos + part.shape[0]]
        cmp.add(part, mx.array(got) if isinstance(got, np.ndarray) else got)
    return cmp.result()


def spill_path(model_type: str, tokens: int) -> pathlib.Path:
    """Where one length's streamed logits are spilled (per process, so two
    runs never share a file)."""
    return config.scratch() / SPILL_SUBDIR / f"{model_type}-{tokens}-{os.getpid()}.npy"


def require_spill_room(tokens: int, vocab: int) -> None:
    """Refuse before any weights are read when scratch cannot hold the
    longest length's spilled fp32 [tokens, vocab] logits."""
    config.require_free(config.scratch(), mem_estimate.logits_bytes(tokens, vocab),
                        "validate-scorer streamed-logits spill")


@contextlib.contextmanager
def spill_logits(logits: mx.array, path: pathlib.Path,
                 chunk: int) -> Iterator[np.ndarray]:
    """Write fp32 [S, V] `logits` to `path` `chunk` rows at a time and
    yield it memory-mapped read-only; the file is removed on exit, an
    exception included. The caller drops `logits` once inside, so only the
    map (paged by the OS) is held while the reference runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                        shape=tuple(logits.shape))
        for s in range(0, logits.shape[0], chunk):
            out[s:s + chunk] = np.array(logits[s:s + chunk].astype(mx.float32))
        out.flush()
        del out
        print(f"[validate-scorer] streamed logits spilled to {path} "
              f"({path.stat().st_size / 2**30:.2f} GiB)", flush=True)
        yield np.load(path, mmap_mode="r")
    finally:
        path.unlink(missing_ok=True)


def ids_sha256(ids: list[int]) -> str:
    """A content hash of a token row (the record's proof of which positions)."""
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def param_bytes(model) -> int:
    """Bytes of every parameter the model class holds (lazy arrays report
    their size unread): what mx.eval(model.parameters()) materialises,
    a VLM's vision tower included."""
    return sum(v.nbytes for _, v in mlx.utils.tree_flatten(model.parameters()))


def validation_need(model_dir: pathlib.Path, loaded: int, longest: int, chunk: int) -> int:
    """The larger of the two phases at the longest length: the streamed walk
    (stream_score.memory_need) and the resident reference (`loaded`
    parameter bytes, the cache, one chunk read back from the spilled
    streamed logits (spill_logits: the whole [S, V] is on scratch, not in
    RAM), one chunk's forward transients (its bf16 logits and MLP activations,
    mem_estimate.FORWARD_MLP_COPIES of mlp_width) and its float32 and
    float64 comparison copies)."""
    cfg = read_json(model_dir / "config.json")
    vocab = stream_score.runtime_load.vocab_size(cfg)
    c = min(chunk, longest)
    forward = (mem_estimate.logits_bytes(c, vocab, mem_estimate.BF16_BYTES)
               + mem_estimate.FORWARD_MLP_COPIES * c * mem_estimate.mlp_width(cfg)
               * mem_estimate.BF16_BYTES)
    resident = (loaded + mem_estimate.cache_bytes(cfg, 1, longest)
                + mem_estimate.logits_bytes(c, vocab) + forward
                + mem_estimate.logits_bytes(c, vocab, copies=COMPARE_F32_COPIES)
                + mem_estimate.logits_bytes(c, vocab, dtype_bytes=8, copies=COMPARE_F64_COPIES))
    return max(stream_score.memory_need(model_dir, longest), resident)


def check_comparison_ops() -> None:
    """Run Comparison on a few dummy positions, so an MLX build without one
    of its float64 CPU ops fails in seconds, before any weights are read."""
    lg = mx.array([[0.0, -1.0, float("-inf")], [1.0, 0.5, float("-inf")]])
    cmp = Comparison([0, 1, 0])
    cmp.add(lg, lg)
    res = cmp.result()
    if not (res.passed and res.mean_kl == 0.0):
        raise SystemExit(f"FAIL: the comparison does not pass identical logits: {res}")


def _release() -> None:
    """Hand a dropped model's buffers back before the next load."""
    gc.collect()
    mx.clear_cache()


def corpus_rows(tok, corpus: str, lengths: list[int]) -> dict[int, list[int]]:
    """{length: its n + 1 ids}, refused when the corpus is shorter than a
    length (a truncated row would be validated at a length nobody asked for)."""
    rows = {n: clamps.corpus_ids(tok, corpus, n) for n in lengths}
    short = [n for n, r in rows.items() if len(r) < n + 1]
    if short:
        raise SystemExit(f"FAIL: corpus {corpus!r} has {max(len(r) for r in rows.values()) - 1} "
                         f"positions, fewer than the requested {short}")
    return rows


def validate(a: argparse.Namespace) -> dict:
    """Both passes at every --tokens length -> the validation record."""
    from mlx_lm.utils import load_tokenizer

    from vqlab.family import version_stamp as numerics
    from vqlab.records import provenance
    mp = pathlib.Path(a.model)
    mt = stream_score.model_type_of(mp)
    entry = stream_score.SCORERS[mt]
    rows = corpus_rows(load_tokenizer(mp), a.corpus, sorted(a.tokens))
    check_comparison_ops()
    model, _ = stream_score.load_model(a, mp, entry)      # lazy: sizes, nothing read
    loaded = param_bytes(model)
    del model
    mem = stream_score.guard_memory(a, validation_need(mp, loaded, max(rows), a.chunk),
                                    "this scorer validation")
    require_spill_room(max(rows), stream_score.runtime_load.vocab_size(
        read_json(mp / "config.json")))
    results, build = [], None
    for n, row in rows.items():
        model, _ = stream_score.load_model(a, mp, entry)
        (streamed,) = stream_score.row_logits_of(entry, model, [row], a)
        mx.eval(streamed)
        del model
        with spill_logits(streamed, spill_path(mt, n), a.chunk) as spilled:
            del streamed
            _release()
            model, _ = stream_score.load_model(a, mp, entry)
            mx.eval(model.parameters())              # resident, as the runtime holds it
            if build is None:
                build = numerics.build(mt, family=entry["family"], model=model,
                                       variant=variant_for(mt))
            res = compare_chunks(row, chunked_logits(entry, model, row, a.chunk), spilled)
            del model, spilled
        _release()
        print(f"[validate-scorer] {mt} {n} tokens: |dNLL| "
              f"{abs(res.mean_nll_streamed - res.mean_nll_reference):.3g} mean KL "
              f"{res.mean_kl:.3g} max KL {res.max_kl:.3g} top-{TOPK} |dlogprob| "
              f"{res.max_topk_logprob_delta:.3g} mean {res.mean_topk_signed_delta:+.3g} "
              f"(ppl {res.ppl_reference:.6f} / "
              f"{res.ppl_streamed:.6f}, top1 {res.top1_agreement:.6f}, exact "
              f"{'yes' if res.exact else 'no'}) -> {'PASS' if res.passed else 'FAIL'}",
              flush=True)
        results.append(res)
    fn = entry["fn"]
    return {"verdict": "PASS" if all(r.passed for r in results) else "FAIL",
            "rule5": set(RULE5_LENGTHS) <= set(rows) and a.chunk == HOUSE_CHUNK,
            "criterion": {"max_mean_nll_delta": MAX_MEAN_NLL_DELTA, "max_mean_kl": MAX_MEAN_KL,
                          "max_position_kl": MAX_POSITION_KL, "topk": TOPK,
                          "max_topk_logprob_delta": MAX_TOPK_LOGPROB_DELTA,
                          "max_topk_mean_signed_delta": MAX_TOPK_MEAN_SIGNED_DELTA,
                          "units": "nats"},
            "model_type": mt, "scorer": f"{fn.__module__}.{fn.__qualname__}",
            "validated_in_scorers": bool(entry.get("validated")),
            "corpus": a.corpus, "corpus_sha256": sha256_file(_layout.corpus(a.corpus)),
            "chunk": a.chunk, "lazy_over_gb": a.lazy_over_gb,
            "streamed_logits": "spilled",
            "cpu_stream_load": bool(entry.get("cpu_stream_load", False)),
            "argv": list(a.argv),
            "lengths": [r.record() for r in results],
            "memory": mem,
            "when": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            **provenance.scorer_record(mp, build)}


def write_record(rec: dict) -> pathlib.Path:
    """The record under <records>/scorer-validations/, one file per run."""
    out = config.records() / RECORDS_SUBDIR
    out.mkdir(parents=True, exist_ok=True)
    stamp = rec["when"].replace(":", "").replace("-", "")
    path = out / f"{rec['model_type']}-{stamp}.json"
    path.write_text(json.dumps(rec, indent=2, default=str) + "\n")
    return path


def verdict_line(rec: dict, path: pathlib.Path) -> str:
    """The closing line: verdict, whether it counts as rule 5, a dirty tree."""
    code = rec.get("code") or {}
    dirty = f" DIRTY TREE ({len(code.get('dirty_files', []))} files)" if code.get("dirty") else ""
    return (f"[validate-scorer] {rec['verdict']}{dirty} rule5={str(rec['rule5']).lower()} "
            f"({'2048 and 12288 at chunk 512' if rec['rule5'] else 'a diagnostic, not rule 5'})"
            f"; record {path}")


def _lengths(text: str) -> list[int]:
    try:
        out = [int(t) for t in text.split(",") if t.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"--tokens: {e}") from e
    if not out or min(out) < 1:
        raise argparse.ArgumentTypeError("--tokens: give positive lengths, e.g. 2048,12288")
    return out


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="vqlab score validate-scorer",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True,
                    help="a real artifact of the family, small enough to load resident")
    ap.add_argument("--corpus", default="prose", help="house corpus (default prose)")
    ap.add_argument("--tokens", type=_lengths, default=list(RULE5_LENGTHS),
                    help="comma-separated lengths (default 2048,12288: rule 5's pair)")
    ap.add_argument("--chunk", type=int, default=HOUSE_CHUNK,
                    help="positions per block for both passes (default 512, the house chunk)")
    ap.add_argument("--lazy-over-gb", type=float, default=8.0,
                    help="the streamed walk's eager-eval budget, as stream-score's")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Parse, validate, write the record -> 0 on PASS, 1 on FAIL."""
    argv = sys.argv[1:] if argv is None else argv
    a = _parser().parse_args(argv)
    if a.chunk < 1:
        raise SystemExit("FAIL: --chunk must be at least 1")
    # stream_score.load_model / guard_memory / the scorer read these; nothing
    # here is tuned, PLE-streamed or forced past the memory guard.
    a.tuned, a.stream_ple, a.force_memory, a.argv = None, False, False, argv
    with memory.exit_codes():
        rec = validate(a)
    path = write_record(rec)
    print(verdict_line(rec, path), flush=True)
    return 0 if rec["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
