# VQ REFINEMENT STAGES (the accordion runtime, opt-in; config `vq_stages`).
#
# A staged expert stack serves
#
#     W = base + sum_k B_k[stage_k codes] * base_scale
#
# where B_k = alpha_k * C is stage k's FOLDED codebook, stored per module as
# {p}.stage{k}.codebook in the base codebook's dtype: C is a universal
# codebook (config `vq_stages.codebooks`, with its k, dim and seed: d8-K256
# aligned with a d8 base's subvectors, d4-K16 otherwise; each module entry
# names its own) and alpha_k one scalar per (module, stage) (`vqlab fit
# refine`'s derived scales: a stage stores codes and a k x dim table only).
# Since a linear layer is linear in W, a stage is served as its OWN
# VQSwitchLinear (codes = the stage's, packed at log2(k) bits; codebook =
# B_k; scales and skip-zero row table = the base's, the SAME arrays) and its
# output is added to the base's. Every existing kernel therefore serves a
# stage unchanged: fused decode at decode N, gemmseg2 / wdec+GEMM at prefill
# N, the skip-zero row-table kernels when the base has a row table. No new
# kernel and no edit to vq_switch.py: an artifact without `vq_stages` never
# executes this file.
#
# The stored tensors ARE the module's parameters (no load-time conversion),
# so any loader -- strict, strict=False, shard by shard -- fills them the
# way it fills the base's. A stage tensor no load replaced is still its
# build-time placeholder, and a call REFUSES rather than serve the base
# alone.
#
# ROW ALPHA (opt-in per module: its entry's `row_alpha: true`, written by
# `vqlab fit distill export` of a `--train stage-alpha --stage-alpha row`
# run). Stage k may carry {p}.stage{k}.row_alpha [E, out] in fp32 (a
# trained factor near 1.0 moves less than a 16-bit ulp): one factor per
# (expert, output row), applied to that
# stage's OUTPUT (an elementwise multiply on y in fp32, `row_scaled`), so
# no kernel changes. An all-ones row alpha is bit-identical to none.
#
# ARITHMETIC. y = base(x) + sum_k stage_k(x), the partial outputs summed in
# fp32 and rounded once to the input dtype. Each partial output is rounded
# to its kernel's output dtype first, so the result equals x @ W^T of the
# dense reconstruction to within that rounding (one rounding per term), not
# bit for bit.
#
# SPLICED, NOT IMPORTED. A staged artifact's model.py is a MoE bundle
# (vq_switch.py + its loader shim) followed by THIS file's text and one line
# `Model = staged_model(Model, _cfg, VQSwitchLinear, _reach_vq, _attach_vq)`
# (core/artifacts/staged_bundle.py, run by the MoE bundler and `fit refine
# write`). So this file imports only mlx, takes the switch class and the
# shim's path helpers as arguments, and must not carry a `from __future__`
# line (illegal mid-file).
#
# LOADED, NOT PLACEHOLDER. Each stage's tensors sit in a `StageTensors`
# dict that records which of them an assignment replaced (a load, an
# update, a page-in); a float placeholder is NaN-filled, so a dtype cast of
# one (a new array, but still NaN) is refused too. `set_stages(n)` serves a
# different prefix live: stages above n are dropped, new ones arrive as
# placeholders to load.
#
# NOT SUPPORTED, AND REFUSED: a tensor-parallel split of a staged module
# (exo's in-place shard of codes/vq_scales would cut the stage codes' words
# differently). The model refuses a base the shim built for a shard
# (`_vq_sharded`, `_vq_sz_shard_args`), and a call refuses stage codes whose
# rows no longer match the base's scales.
import mlx.core as mx

# the staged class's name (vqlab's trainers dispatch on it) and one stage's
# tensors, {p}.stage{k}.<name>; fit/refine_write.py spells the stored keys
# and tests/test_vq_stage.py holds the two spellings equal
STAGED_SWITCH = "VQStagedSwitchLinear"
STAGE_TENSORS = ("codes", "codebook")
ROW_ALPHA = "row_alpha"

# A d8 stage codebook is SERVED zero-padded to 2048 rows (in memory only;
# stored k x 8; codes unchanged; 2048 * 8 * 2 B = 32 KiB per stage).
# Measured 2026-11-09 on this runtime, packed d8 prefill (gemmseg2 with its
# threadgroup codebook) is exact for codes < K/2 and wrong (rel err 1.0) for
# codes >= K/2 at K256 and K512: the cache holds K half4, a d8 entry reads
# two of them (tests/test_vq_stage.py, xfail). And skip-zero decode refuses,
# because K * 8 * 2 < 32768 selects the d8 _tg kernel, which has no
# row-table form. Padded to 2048 rows, every stage code is < 1024 and both
# paths serve it, measured at 3e-4.
D8_SERVED_ROWS = 2048


def served_rows(k, dim):
    """Rows of a k x dim stage codebook as the kernels are given it."""
    return max(k, D8_SERVED_ROWS) if dim == 8 else k


def served_codebook(book):
    """A stored stage codebook as the kernels are given it (served_rows).
    On the CPU stream: a derived tensor left on the GPU stream pulls its
    pending disk read into the first forward's command buffer (F120)."""
    k, dim = book.shape
    pad = served_rows(k, dim) - k
    if not pad:
        return book
    with mx.stream(mx.cpu):
        return mx.concatenate([book, mx.zeros((pad, dim), dtype=book.dtype)])


def stage_code_shape(lead, in_features, dim, pack_bits):
    """Shape of a stage's packed codes over the base's rows `lead`."""
    nsub = in_features // dim
    return (*lead, (nsub + 31) // 32 * pack_bits)


def row_scaled(t, row_alpha, indices):
    """A stage's fp32 output `t` [*indices.shape, ..., out] times each
    routed expert's row alpha (`row_alpha` [E, out]) for its own rows."""
    a = row_alpha[indices].astype(mx.float32)
    lead = indices.ndim
    return t * a.reshape(*indices.shape, *([1] * (t.ndim - lead - 1)), a.shape[-1])


class StageTensors(dict):
    """One stage's tensors, recording which an assignment replaced: a load
    (or update, or page-in) assigns a new array; set_dtype re-assigns an
    integer tensor as itself, which does not count."""

    def __init__(self, placeholders):
        super().__init__(placeholders)
        self.assigned = set()

    def __setitem__(self, key, value):
        if value is not self.get(key):
            self.assigned.add(key)
        super().__setitem__(key, value)


def unloaded(st):
    """The tensors of stage dict `st` still at (or cast from) a placeholder:
    never assigned, or a float holding NaN. A plain dict (a whole stage
    assigned at once) counts as assigned."""
    never = [k for k in st if isinstance(st, StageTensors) and k not in st.assigned]
    nan = [k for k, v in st.items() if k not in never
           and mx.issubdtype(v.dtype, mx.floating) and mx.any(mx.isnan(v)).item()]
    return never + nan


def staged_switch(switch_cls):
    """The staged form of `switch_cls` (VQSwitchLinear): same base tensors at
    the same names, plus stage{k}.codes / stage{k}.codebook per stage."""

    class VQStagedSwitchLinear(switch_cls):
        @classmethod
        def from_base(cls, base, n_stages, k, dim, pack_bits, row_alpha=False):
            """A staged module over `base`'s tensors with `n_stages`
            placeholder stages of a k x dim codebook (the base codebook's
            dtype), codes packed at pack_bits; `row_alpha`: each stage also
            holds a placeholder [E, out] fp32 row alpha (ROW ALPHA)."""
            if not pack_bits:
                raise ValueError("stage codes are always packed (pack_bits > 0)")
            rt = base["row_table"] if base.skipzero else None
            m = cls(base["codes"], base["codebook"], base["vq_scales"],
                    group_size=base.group_size, pack_bits=base.pack_bits,
                    in_features=base._in_features, row_table=rt)
            m.stage_pack_bits, m.stage_k, m.stage_dim = pack_bits, k, dim
            m.stage_row_alpha = bool(row_alpha)
            # the shapes a load must keep: the base's scales and a stage's
            # codes over them (a tensor-parallel cut changes either)
            m.stage_scales_shape = tuple(base["vq_scales"].shape)
            m.stage_codes_shape = stage_code_shape(m.stage_scales_shape[:-1],
                                                   base.input_dims, dim, pack_bits)
            m.n_stages = 0
            m.freeze()
            m.set_stages(n_stages)
            return m

        def _placeholder(self):
            codes, book = STAGE_TENSORS
            nan = float("nan")
            st = {codes: mx.zeros(self.stage_codes_shape, dtype=mx.uint32),
                  book: mx.full((self.stage_k, self.stage_dim), nan,
                                dtype=self["codebook"].dtype)}
            if self.stage_row_alpha:
                st[ROW_ALPHA] = mx.full((self.num_experts, self.output_dims), nan,
                                        dtype=mx.float32)
            return StageTensors(st)

        def set_stages(self, n):
            """Serve stages 0..n-1 (always a prefix): stages above n are
            dropped, stages added arrive as frozen placeholders a load must
            fill before a call serves them."""
            if n < 0:
                raise ValueError(f"vq_stages: {n} stages")
            for s in range(n, self.n_stages):
                del self[f"stage{s}"]
            for s in range(self.n_stages, n):
                setattr(self, f"stage{s}", self._placeholder())
                self.freeze(recurse=False, keys=[f"stage{s}"])
            self.n_stages = n
            self.clear_stage_cache()

        def clear_stage_cache(self):
            """Drop the per-stage modules (and their references to every
            stage array): a paged-out layer keeps nothing resident."""
            object.__setattr__(self, "_stage_cache", None)

        def _stage_arrays(self):
            out = []
            for s in range(self.n_stages):
                out += list(self[f"stage{s}"].values())
            return out

        def _stage_modules(self):
            """One switch_cls per stage over the CURRENT arrays (rebuilt when
            a load replaces any of them); kept outside the module tree, so
            parameters() and saving see exactly the stored tensors."""
            stages = self._stage_arrays()
            arrays = [self["vq_scales"]] + ([self["row_table"]] if self.skipzero
                                            else []) + stages
            cached = getattr(self, "_stage_cache", None)
            if cached is not None and len(cached[0]) == len(arrays) and all(
                    a is b for a, b in zip(cached[0], arrays)):
                return cached[1]
            self._check_stages()
            rt = self["row_table"] if self.skipzero else None
            mods = [switch_cls(self[f"stage{s}"]["codes"],
                               served_codebook(self[f"stage{s}"]["codebook"]),
                               self["vq_scales"], group_size=self.group_size,
                               pack_bits=self.stage_pack_bits,
                               in_features=self.input_dims, row_table=rt)
                    for s in range(self.n_stages)]
            object.__setattr__(self, "_stage_cache", (arrays, mods))
            return mods

        def _check_stages(self):
            """Refuse a stage never loaded, a stage or base tensor of another
            shape than the module was built for (a tensor-parallel cut, on
            either axis), and a row alpha that is not fp32 (a cast would
            round trained factors away)."""
            if tuple(self["vq_scales"].shape) != self.stage_scales_shape:
                raise RuntimeError(
                    f"vq_stages: the base's scales are {self['vq_scales'].shape}, built "
                    f"for {self.stage_scales_shape} (a tensor-parallel split of a staged "
                    "module is not supported)")
            want = {"codes": self.stage_codes_shape,
                    "codebook": (self.stage_k, self.stage_dim),
                    ROW_ALPHA: (self.num_experts, self.output_dims)}
            for s in range(self.n_stages):
                st = self[f"stage{s}"]
                bad = unloaded(st)
                if bad:
                    raise RuntimeError(
                        f"vq_stages: stage{s}.{bad[0]} of this module was never "
                        "loaded (still its placeholder); refusing to serve the base alone")
                for k, v in st.items():
                    if tuple(v.shape) != tuple(want[k]):
                        raise RuntimeError(
                            f"vq_stages: stage{s}.{k} is {tuple(v.shape)}, built for "
                            f"{tuple(want[k])} (a tensor-parallel split of a staged module "
                            "is not supported)")
                if ROW_ALPHA in st and st[ROW_ALPHA].dtype != mx.float32:
                    raise RuntimeError(
                        f"vq_stages: stage{s}.{ROW_ALPHA} is {st[ROW_ALPHA].dtype}, not "
                        "float32 (a cast would round trained factors); load it as stored")

        def __call__(self, x, indices, sorted_indices=False):
            y = super().__call__(x, indices, sorted_indices)
            if not self.n_stages:
                return y
            acc = y.astype(mx.float32)
            for s, st in enumerate(self._stage_modules()):
                t = st(x, indices, sorted_indices).astype(mx.float32)
                ra = self[f"stage{s}"].get(ROW_ALPHA)
                acc = acc + (t if ra is None else row_scaled(t, ra, indices))
            return acc.astype(y.dtype)

    return VQStagedSwitchLinear


def staged_model(model_cls, cfg, switch_cls, reach, attach):
    """`model_cls` with every module in cfg["vq_stages"]["modules"] swapped
    for its staged form. No `vq_stages`: model_cls itself, unchanged."""
    stages = cfg.get("vq_stages")
    if not stages:
        return model_cls
    staged_cls = staged_switch(switch_cls)
    books = stages["codebooks"]

    class Model(model_cls):
        def __init__(self, args):
            super().__init__(args)
            sharded = getattr(self, "_vq_sz_shard_args", None) is not None
            for path, m in stages["modules"].items():
                obj, leaf = reach(self, path)
                base = getattr(obj, leaf)
                if not isinstance(base, switch_cls):
                    raise TypeError(f"vq_stages: {path} is a "
                                    f"{type(base).__name__}, not a VQ expert stack")
                if sharded or getattr(base, "_vq_sharded", None) is not None:
                    raise NotImplementedError(
                        f"vq_stages: {path} was built for a tensor-parallel shard; "
                        "a staged module cannot be split (serve it on one box)")
                book = books[m["codebook"]]
                attach(obj, leaf, staged_cls.from_base(
                    base, int(m["stages"]), int(book["k"]), int(book["dim"]),
                    int(m["pack_bits"]), bool(m.get(ROW_ALPHA, False))))

    return Model
