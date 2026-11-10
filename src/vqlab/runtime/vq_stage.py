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
# run). Stage k may carry {p}.stage{k}.row_alpha [E, out] in the base
# codebook's dtype: one factor per (expert, output row), applied to that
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
# NOT SUPPORTED: a tensor-parallel split of a staged module (exo's in-place
# shard of codes/vq_scales would cut the stage codes' words differently).
import mlx.core as mx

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


def staged_switch(switch_cls):
    """The staged form of `switch_cls` (VQSwitchLinear): same base tensors at
    the same names, plus stage{k}.codes / stage{k}.codebook per stage."""

    class VQStagedSwitchLinear(switch_cls):
        @classmethod
        def from_base(cls, base, n_stages, k, dim, pack_bits, row_alpha=False):
            """A staged module over `base`'s tensors with `n_stages`
            placeholder stages of a k x dim codebook (the base codebook's
            dtype), codes packed at pack_bits; `row_alpha`: each stage also
            holds a placeholder [E, out] row alpha (ROW ALPHA)."""
            if not pack_bits:
                raise ValueError("stage codes are always packed (pack_bits > 0)")
            rt = base["row_table"] if base.skipzero else None
            m = cls(base["codes"], base["codebook"], base["vq_scales"],
                    group_size=base.group_size, pack_bits=base.pack_bits,
                    in_features=base._in_features, row_table=rt)
            shape = stage_code_shape(tuple(base["vq_scales"].shape[:-1]),
                                     base.input_dims, dim, pack_bits)
            held = []
            for s in range(n_stages):
                st = {"codes": mx.zeros(shape, dtype=mx.uint32),
                      "codebook": mx.zeros((k, dim), dtype=base["codebook"].dtype)}
                if row_alpha:
                    st["row_alpha"] = mx.zeros((base.num_experts, base.output_dims),
                                               dtype=base["codebook"].dtype)
                setattr(m, f"stage{s}", st)
                held += list(st.values())
            m.stage_pack_bits = pack_bits
            m.n_stages = n_stages
            object.__setattr__(m, "_stage_placeholders", held)
            m.freeze()
            return m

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
            if any(a is b for a, b in zip(stages, self._stage_placeholders)):
                raise RuntimeError(
                    "vq_stages: a stage tensor of this module was never loaded "
                    "(still its placeholder); refusing to serve the base alone")
            arrays = [self["vq_scales"]] + ([self["row_table"]] if self.skipzero
                                            else []) + stages
            cached = getattr(self, "_stage_cache", None)
            if cached is not None and len(cached[0]) == len(arrays) and all(
                    a is b for a, b in zip(cached[0], arrays)):
                return cached[1]
            rt = self["row_table"] if self.skipzero else None
            mods = [switch_cls(self[f"stage{s}"]["codes"],
                               served_codebook(self[f"stage{s}"]["codebook"]),
                               self["vq_scales"], group_size=self.group_size,
                               pack_bits=self.stage_pack_bits,
                               in_features=self.input_dims, row_table=rt)
                    for s in range(self.n_stages)]
            object.__setattr__(self, "_stage_cache", (arrays, mods))
            return mods

        def __call__(self, x, indices, sorted_indices=False):
            y = super().__call__(x, indices, sorted_indices)
            if not self.n_stages:
                return y
            acc = y.astype(mx.float32)
            for s, st in enumerate(self._stage_modules()):
                t = st(x, indices, sorted_indices).astype(mx.float32)
                ra = self[f"stage{s}"].get("row_alpha")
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
            for path, m in stages["modules"].items():
                obj, leaf = reach(self, path)
                base = getattr(obj, leaf)
                if not isinstance(base, switch_cls):
                    raise TypeError(f"vq_stages: {path} is a "
                                    f"{type(base).__name__}, not a VQ expert stack")
                book = books[m["codebook"]]
                attach(obj, leaf, staged_cls.from_base(
                    base, int(m["stages"]), int(book["k"]), int(book["dim"]),
                    int(m["pack_bits"]), bool(m.get("row_alpha", False))))

    return Model
