"""The one place that knows how an artifact directory is laid out.

An artifact is: a config.json (with the three per-module maps vq_modules,
quantization and vq_skipzero), a model.safetensors.index.json (tensor ->
shard), shards, and other files (model.py, tokenizer, card). Every writer
used to re-derive "which tensors belong to which module, which shard holds
them, which config entries describe them" on its own, and every bug fixed on
2026-10-02 was one of those copies disagreeing with the others (a module
straddling a shard boundary, a skip-zero module refit, a group size).

This module answers those questions once. Writers read through it and write
through it; tests/test_writer_contracts.py pins what they produce.
"""
from __future__ import annotations

import collections
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
from collections.abc import Callable, Iterable
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from vqlab.util.fs import atomic_path

if TYPE_CHECKING:
    import mlx.core as mx

INDEX = "model.safetensors.index.json"
SINGLE = "model.safetensors"
CONFIG = "config.json"
RECORDS = ("vqlab_provenance.json", "vqlab_provenance.history.jsonl")
MAPS = ("vq_modules", "quantization", "vq_skipzero")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


# The tensor leaves of a VQ module: ONE home. A fitted module's triple
# (fit-store parts, artifacts), a refinement stage's two (codes and its own
# codebook, no scales: refine_write), and a skip-zero module's four, which
# replace codes and vq_scales (skipzero/skipzero_load.py keeps its own literal
# copy because it is spliced verbatim into artifacts; a test pins the two equal).
VQ_CODES, VQ_CODEBOOK, VQ_SCALES = "codes", "codebook", "vq_scales"
VQ_TRIPLE = (VQ_CODEBOOK, VQ_CODES, VQ_SCALES)
SZ_LEAVES = ("sz_shape", "sz_rowmask", "sz_codes", "sz_scales")
VQ_LEAVES = (*VQ_TRIPLE, *SZ_LEAVES)       # what only a VQ module holds


def module_of(key: str) -> str:
    """'a.b.gate_proj.codes' -> 'a.b.gate_proj'."""
    return key.rsplit(".", 1)[0]


def stage_module(module: str, s: int) -> str:
    """The module refinement stage s of `module` stores its tensors under:
    the staged format's one spelling (fit/refine_write writes it), here so
    readers below fit (artifact_size) name stages the way the writer does."""
    return f"{module}.stage{s}"


def stage_key(module: str, s: int, tensor: str) -> str:
    """Name of refinement unit (module, stage s)'s `tensor` (fit/refine_write's
    UNIT_TENSORS or ROW_ALPHA)."""
    return f"{stage_module(module, s)}.{tensor}"


def layer_of(key: str) -> int:
    """Layer number of a tensor or module name, -1 for top-level tensors."""
    m = _LAYER.search(key)
    return int(m.group(1)) if m else -1


# a safetensors header's dtype -> the mx dtype's name. THE map: other
# readers keep private numpy or byte-size tables for their own formats
SAFETENSORS_DTYPES = {"BOOL": "bool_", "U8": "uint8", "I8": "int8", "U16": "uint16",
                      "I16": "int16", "U32": "uint32", "I32": "int32", "U64": "uint64",
                      "I64": "int64", "F16": "float16", "BF16": "bfloat16", "F32": "float32",
                      "F64": "float64"}


def mx_dtype(name: str) -> mx.Dtype:
    """The mx dtype a safetensors header names (`SAFETENSORS_DTYPES`)."""
    import mlx.core as mx
    return getattr(mx, SAFETENSORS_DTYPES[name])


def read_header(path, *, with_base: bool = False, metadata: bool = False):
    """A safetensors file's header: {tensor: {dtype, shape, data_offsets}}.
    The 8-byte little-endian length, then that many bytes of JSON. With
    with_base, returns (header, base): tensor bytes start at base +
    data_offsets[0]. `__metadata__` is dropped unless metadata=True."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    if not metadata:
        h.pop("__metadata__", None)
    return (h, 8 + n) if with_base else h


def read_tensor_bytes(path, header: dict, base: int, key: str) -> bytes:
    """One tensor's raw data bytes, given its file's (header, base) from
    `read_header(with_base=True)`."""
    a, b = header[key]["data_offsets"]
    with pathlib.Path(path).open("rb") as fh:
        fh.seek(base + a)
        return fh.read(b - a)


def write_safetensors_bytes(path: str | os.PathLike,
                            tensors: dict[str, tuple[str, list[int], bytes]],
                            metadata: dict[str, str] | None = None) -> None:
    """Write a safetensors file from raw tensor bytes, {name: (dtype, shape,
    data)}, in sorted name order, atomically: the inverse of `read_header` +
    `read_tensor_bytes`, for writers that hold bytes rather than mx arrays
    (bf16 from numpy, with no mlx import)."""
    header: dict = {"__metadata__": dict(metadata)} if metadata else {}
    off = 0
    for k in sorted(tensors):
        dtype, shape, data = tensors[k]
        header[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with atomic_path(path) as tmp, pathlib.Path(tmp).open("wb") as fh:
        fh.write(struct.pack("<Q", len(blob)) + blob)
        for k in sorted(tensors):
            fh.write(tensors[k][2])


class StoredLinear(NamedTuple):
    """A linear as an artifact stores it (`Artifact.linear`)."""
    kind: str                       # "plain", "affine" or "vq"
    shape: tuple[int, int, int]     # (experts, out, in); experts 0 for a dense linear
    stored: list[str]               # the tensors holding its weight


class Artifact:
    def __init__(self, path):
        self.dir = pathlib.Path(path)

    @classmethod
    def open(cls, path) -> "Artifact":
        a = cls(path)
        if not (a.dir / CONFIG).exists():
            raise SystemExit(f"{a.dir}: no {CONFIG}")
        return a

    # ---------------------------------------------------------------- reading
    @cached_property
    def config(self) -> dict:
        return json.loads((self.dir / CONFIG).read_text())

    @cached_property
    def index(self) -> dict:
        """tensor -> shard file name. A single-file checkpoint (a lone
        model.safetensors, common for small models) has no index file: its
        header is the map."""
        if not (self.dir / INDEX).exists() and (self.dir / SINGLE).exists():
            return dict.fromkeys(read_header(self.dir / SINGLE), SINGLE)
        return json.loads((self.dir / INDEX).read_text())["weight_map"]

    def map(self, name: str) -> dict:
        """One of vq_modules / quantization / vq_skipzero; module entries only
        (quantization's top-level group_size/bits/mode are not modules)."""
        return {k: v for k, v in (self.config.get(name) or {}).items() if isinstance(v, dict)}

    @property
    def vq_modules(self) -> set:
        return set(self.map("vq_modules"))

    @property
    def vq_entries(self) -> dict:
        """Every VQ module -> its config entry, dense (`vq_linear`) and switch
        (`vq_modules`) alike."""
        return {**self.map("vq_linear"), **self.map("vq_modules")}

    @property
    def stage_modules(self) -> dict[str, str]:
        """Every refinement stage's module (config `vq_stages`: a module with
        `stages: n` serves stages 0..n-1) -> the base module it refines."""
        mods = (self.config.get("vq_stages") or {}).get("modules") or {}
        return {stage_module(m, s): m for m, e in mods.items() for s in range(int(e["stages"]))}

    def int_tensor(self, key: str) -> list[int]:
        """A small integer tensor's values (a skip-zero `sz_shape`), read from
        its shard without MLX."""
        import numpy as np
        path = self.dir / self.index[key]
        h, base = read_header(path, with_base=True)
        raw = read_tensor_bytes(path, h, base, key)
        return np.frombuffer(raw, np.dtype(SAFETENSORS_DTYPES[h[key]["dtype"]])).tolist()

    @property
    def vq_tables(self) -> dict[str, tuple[int, int]]:
        """Every VQ-coded embedding table -> its ORIGINAL (rows, cols): a
        dense build's `vq_embed` entries ({rows, in}) and the `vq_ple`
        n-gram shards (one geometry block, the shapes under `shapes`). The
        codes tensor's shape is the coded one (Flash PLE: [rows, 55] packed
        bytes for a [rows, 160] table), never the weight count."""
        out = {m: (int(e["rows"]), int(e["in"])) for m, e in self.map("vq_embed").items()}
        ple = self.config.get("vq_ple") or {}
        out.update({m: (int(s[0]), int(s[1])) for m, s in (ple.get("shapes") or {}).items()})
        return out

    @cached_property
    def shards(self) -> list:
        return sorted(set(self.index.values()))

    @cached_property
    def modules(self) -> dict:
        """module -> its tensor names."""
        out = collections.defaultdict(list)
        for k in self.index:
            out[module_of(k)].append(k)
        return dict(out)

    def shards_of(self, module: str) -> set:
        return {self.index[k] for k in self.modules.get(module, [])}

    def straddling(self) -> dict:
        """modules whose tensors sit in more than one shard -> those shards."""
        return {m: s for m in self.modules if len(s := self.shards_of(m)) > 1}

    def shard_layers(self, only: set | None = None) -> dict:
        """shard -> layers of the modules it holds (only those in `only`, when
        given; every shard is present, possibly with an empty set)."""
        out = {f: set() for f in self.shards}
        for k, f in self.index.items():
            if only is not None and module_of(k) not in only:
                continue
            out[f].add(layer_of(k))
        return out

    def header(self, shard: str) -> dict:
        return read_header(self.dir / shard)

    @cached_property
    def shapes(self) -> dict:
        """tensor -> its stored shape, from every shard's header (read once)."""
        return {k: v["shape"] for s in self.shards for k, v in self.header(s).items()
                if k in self.index}

    def linear(self, module: str) -> StoredLinear | None:
        """How the linear `module` is stored: its kind (a VQ config entry;
        affine: scales, sized by the quantization map's entry, else its
        top level; plain: a 2-D or 3-D weight), its (experts, out, in)
        shape (experts 0 for a dense one) and the tensors that hold its
        weight (all of the module's but a bias); None when it is no linear."""
        keys = self.modules.get(module, [])
        stored = sorted(k for k in keys if not k.endswith(".bias"))
        e = self.vq_entries.get(module)
        if e:
            return StoredLinear("vq", (int(e.get("experts", 0)), int(e["out"]), int(e["in"])),
                                stored)
        scales, weight = self.shapes.get(f"{module}.scales"), self.shapes.get(f"{module}.weight")
        if scales is not None:
            q = self.config.get("quantization") or {}
            group = (q[module] if isinstance(q.get(module), dict) else q)["group_size"]
            *lead, out, groups = scales
            return StoredLinear("affine", ((lead[0] if lead else 0), out, groups * group),
                                stored)
        if weight is not None and len(weight) in (2, 3):
            *lead, out, in_d = weight
            return StoredLinear("plain", ((lead[0] if lead else 0), out, in_d),
                                [f"{module}.weight"])
        return None

    def stored_bytes(self, keys: Iterable[str]) -> int:
        """The data bytes `keys` occupy in the shards as stored (packed codes
        at their pack_bits, unpacked ones at their own dtype), read from the
        headers, each shard's once. A key the index lacks raises KeyError."""
        by_shard = collections.defaultdict(list)
        for k in keys:
            by_shard[self.index[k]].append(k)
        n = 0
        for shard, ks in by_shard.items():
            h = self.header(shard)
            for k in ks:
                a, b = h[k]["data_offsets"]
                n += b - a
        return n

    def shard_path(self, shard: str) -> str:
        return os.path.realpath(self.dir / shard)

    def other_files(self):
        """Non-shard, non-index, non-config, non-record files (model.py,
        tokenizer, card, template...)."""
        skip = {CONFIG, INDEX, *RECORDS}
        return [f for f in self.dir.iterdir() if f.is_file()
                and not f.name.endswith(".safetensors") and f.name not in skip]

    def size(self) -> int:
        return sum(os.path.getsize(self.shard_path(f)) for f in self.shards)


def merge_maps(sources) -> dict:
    """[(Artifact, modules)] -> {map: {module: entry}}: each module's entries
    come from the source whose bytes it takes; a module that is VQ anywhere
    loses any affine `quantization` entry."""
    merged = {m: {} for m in MAPS}
    for art, mods in sources:
        for name in MAPS:
            for mod, e in art.map(name).items():
                if mod in mods:
                    merged[name][mod] = e
    for mod in merged["vq_modules"]:
        merged["quantization"].pop(mod, None)
    return merged


def place(src, dst, copy=False, hard=False):
    """Put a shard into an output dir: a symlink, (copy) an APFS clone with a
    plain copy as fallback, or (hard) a hard link with a plain copy across
    volumes. Never over an existing name: that could be a symlink into
    another artifact, and a copy would write through it."""
    if os.path.lexists(dst):
        raise FileExistsError(f"{dst} exists; refusing to place a shard over it")
    if hard:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    elif copy:
        if subprocess.run(["cp", "-c", src, str(dst)], capture_output=True).returncode:
            shutil.copy(src, dst)
    else:
        os.symlink(src, dst)


def tensor_bytes(out, shards) -> int:
    """metadata.total_size as HF defines it: the sum of tensor DATA bytes
    across the shards (headers excluded), read from the shards' headers."""
    out = pathlib.Path(out)
    n = 0
    for f in set(shards):
        for v in read_header(out / f).values():
            a, b = v["data_offsets"]
            n += b - a
    return n


def write_index(out, weight_map, total_size="auto", metadata=None) -> None:
    """Write model.safetensors.index.json. total_size="auto" (the default)
    measures it from the output shards' headers, so it can never describe a
    parent's bytes; None omits it."""
    out = pathlib.Path(out)
    md = dict(metadata or {})
    if total_size == "auto":
        total_size = tensor_bytes(out, weight_map.values())
    if total_size is not None:
        md["total_size"] = total_size
    (out / INDEX).write_text(json.dumps({"metadata": md, "weight_map": weight_map}, indent=1))


def write_config(out, cfg) -> None:
    (pathlib.Path(out) / CONFIG).write_text(json.dumps(cfg, indent=1))


def copy_other_files(src: Artifact, out) -> None:
    for f in src.other_files():
        shutil.copy(f, out)


def write_with_tensors(src: Artifact, out, new: dict) -> set[str]:
    """Write a NEW artifact dir `out` that is `src` with the tensors in `new`
    ({name: mx.array}) replaced, each the same shape and dtype as the one it
    replaces (`write_rewritten`). Returns the names of the shards rewritten.
    `new` is consumed: each tensor leaves it once its shard is written, so
    the writer holds one shard's replacements, not every one it has
    written (F218: the 397B's 180 re-selected expert stacks, ~85 GB, stayed
    resident through the assembly and paged the box at 11 GB/min). Every
    shape and dtype is checked against the shard headers first, so a
    refusal writes nothing and consumes nothing."""
    missing = sorted(set(new) - set(src.index))
    if missing:
        raise ValueError(f"{len(missing)} tensors not in {src.dir}, e.g. {missing[:3]}")
    touched = {src.index[k] for k in new}
    headers = {s: src.header(s) for s in touched}
    for k, v in new.items():               # refuse before a byte is written
        h = headers[src.index[k]][k]
        if list(v.shape) != list(h["shape"]) or v.dtype != mx_dtype(h["dtype"]):
            raise ValueError(f"{k}: {v.shape}/{v.dtype} would replace {h['shape']}/{h['dtype']}")

    def replace(tens: dict) -> dict:
        for k in set(tens) & set(new):
            tens[k] = new.pop(k)
        return tens
    write_rewritten(src, out, touched, replace)
    return touched


def write_rewritten(src: Artifact, out: str | os.PathLike[str], touched: set[str],
                    rewrite: Callable[[dict], dict],
                    drop: frozenset[str] = frozenset()) -> None:
    """Write a NEW artifact dir `out` from `src`: each shard named in
    `touched` is rewritten as `rewrite(its tensors)`; every other
    .safetensors file (shards and unindexed sidecars such as an MTP head) is
    symlinked to its real file; subdirectories are copied with their links
    kept; other files (config, index, model.py, tokenizer, processor
    configs) are real copies, for the caller to amend when the tensors it
    wrote need it. Build records are not carried: the caller writes its
    own. It writes into whatever dir it is given and cleans nothing up:
    a caller writing an artifact holds that dir in `building`. Files named
    in `drop` are not carried at all."""
    import mlx.core as mx
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.dir.iterdir()):
        dst = out / f.name
        if f.name == "__pycache__" or f.name in RECORDS or f.name in drop:
            continue
        if f.is_dir():
            shutil.copytree(f, dst, symlinks=True)
        elif f.name in touched:
            tens = rewrite(mx.load(str(f)))       # the link path keeps the extension
            mx.save_safetensors(str(dst), tens, metadata={"format": "mlx"})
            del tens
            mx.clear_cache()
        elif f.name.endswith(".safetensors"):
            place(os.path.realpath(f), dst)
        else:
            shutil.copy(os.path.realpath(f), dst)


# ------------------------------------------------------------------- sizes
# Which tensors are NOT the text model. This is THE classifier: every writer,
# gate and bench that asks "is this the tower / the MTP head?" calls
# tensor_class (operator notes 2026-10-03, 1.5: three bugs in one night were
# name heuristics disagreeing). Spellings per family, measured on the shipped
# fleet (2026-10-02): Qwen3.5 model.visual, Qwen3.6 vision_tower, GLM
# vision_model, gemma vision_tower + embed_vision, DeepSeek-V4-Flash-Vision-Exp
# vision/aligner plus its image tokens (image_* in the release, model.image_*
# in the runtime) and the image-routing gate bias every layer carries
# (layers.N.ffn.gate.bias_vl). Any path SEGMENT naming vision/visual is a
# tower too, so a new spelling of the tower (vision_smoke's lesson: four
# spellings already) is not silently billed as text. An MTP head is either
# indexed (397B: top-level block.* + fc.*; DeepSeek source: mtp.*; a native
# runtime layout: language_model.mtp.*; DeepSeek-V3 style nextn.*) or a sidecar file
# (mtp-head*.safetensors) that the index does not list. GLM's MTP layer is
# spelled as an ordinary layer index and cannot be told apart by name.
TOWER_PREFIXES = ("model.visual.", "visual.", "vision_tower.", "vision_model.",
                  "vision.", "aligner.", "model.vision_tower.", "model.vision_model.",
                  "model.aligner.", "embed_vision.", "model.embed_vision.",
                  "image_", "model.image_")
TOWER_SUFFIXES = (".bias_vl",)
# (the 397B's indexed head also has top-level norm_e./norm_h./norm_out.)
MTP_PREFIXES = ("block.", "fc.", "mtp.", "model.mtp.", "norm_e.", "norm_h.", "norm_out.")
MTP_SEGMENTS = ("mtp", "nextn")


# The teacher's tokenizer files, copied byte for byte over what
# load_tokenizer(...).save_pretrained writes (stream-convert). A re-serialization is not a copy:
# transformers 5 rewrote the Qwen3.5 tokenizer.json's ByteLevel pre_tokenizer
# and decoder (add_prefix_space/trim_offsets/use_regex flipped), and the
# 2026-10-13 397B preflight's check-release failed the artifact against its own
# teacher on exactly that; the published builds had needed a hand fix
# (provenance --amend tokenizer.json, 2026-10-10).
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "vocab.json", "merges.txt", "tokenizer.model",
                   "chat_template.jinja", "chat_template.json", "tekken.json")


def copy_tokenizer_files(src, dst) -> list[str]:
    """Copy every TOKENIZER_FILES entry `src` has into `dst`, verbatim
    (replacing a re-serialized one) -> the names copied."""
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    got = []
    for name in TOKENIZER_FILES:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
            got.append(name)
    return got


# The teacher's generation and processor configs. A vision model whose build
# lacks its processor config cannot serve an image request (check-release
# refuses it): GLM's struct base once copied generation_config.json alone.
# One of IMAGE_PROCESSOR_FILES is what an image request needs (check-release).
IMAGE_PROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
PROCESSOR_FILES = (*IMAGE_PROCESSOR_FILES, "video_preprocessor_config.json")
CONFIG_FILES = ("generation_config.json", *PROCESSOR_FILES)


def copy_config_files(src, dst, names: tuple[str, ...] = CONFIG_FILES,
                      overwrite: bool = True) -> list[str]:
    """Copy each of `names` that `src` has into `dst` (keeping one `dst`
    already has unless `overwrite`) -> the names copied."""
    src, dst = pathlib.Path(src), pathlib.Path(dst)
    got = [n for n in names
           if (src / n).is_file() and (overwrite or not (dst / n).exists())]
    for name in got:
        shutil.copyfile(src / name, dst / name)
    return got


def tensor_class(key: str) -> str:
    """'text', 'tower' (vision tower, projector, image tokens, image-routing
    biases) or 'mtp' (an indexed draft head)."""
    segs = key.split(".")
    if key.startswith(TOWER_PREFIXES) or key.endswith(TOWER_SUFFIXES) \
            or any("vision" in s or "visual" in s for s in segs):
        return "tower"
    if key.startswith(MTP_PREFIXES) or any(s.lower() in MTP_SEGMENTS for s in segs):
        return "mtp"
    return "text"


def _tensor_sizes(a: Artifact):
    """(tensor name, data bytes) for every tensor in `a`'s shards."""
    for f in a.shards:
        for k, v in a.header(f).items():
            s, e = v["data_offsets"]
            yield k, e - s


def text_config(cfg: dict) -> dict:
    """A config.json dict's language-model block: a VLM's `text_config`,
    else the config itself (a text-only model keeps its fields top level)."""
    return cfg.get("text_config") or cfg


def routed_experts(cfg: dict) -> tuple[int | None, int | None]:
    """(routed expert count, experts per token) from config.json, (None,
    None) for a dense model. Families spell the count three ways:
    `num_experts` (Qwen), `num_local_experts` (Mixtral-style),
    `n_routed_experts` (GLM/DeepSeek). Missing the last one once billed
    every GLM expert dense (108-254 GB/token, bench/active_bytes)."""
    text = text_config(cfg)
    n_exp = (text.get("num_experts") or text.get("num_local_experts")
             or text.get("n_routed_experts"))
    return n_exp, text.get("num_experts_per_tok")


class MoeLayout(NamedTuple):
    """A MoE layer's per-token shape: experts, how many route a token, each
    one's width, and the always-on shared experts' total width (0: none)."""
    experts: int
    top_k: int
    intermediate: int
    shared_intermediate: int


def moe_layout(cfg: dict) -> MoeLayout | None:
    """The MoE layout of a config.json dict (None: dense), every family's
    spelling: routed counts as `routed_experts`; an expert's width
    `moe_intermediate_size` (Mixtral-style: `intermediate_size`); the
    shared experts as `shared_expert_intermediate_size` (Qwen) or
    `n_shared_experts` x the expert width (GLM/DeepSeek). A MoE whose
    per-token routing or expert width it cannot read raises ValueError
    rather than pricing it as something else."""
    t = text_config(cfg)
    experts, top_k = routed_experts(t)
    if not experts:
        return None
    width = t.get("moe_intermediate_size") or (
        t.get("intermediate_size") if t.get("num_local_experts") else None)
    if not top_k or not width:
        raise ValueError(f"an unknown MoE layout: {experts} experts, top-k {top_k}, "
                         f"expert width {width}")
    shared = (t.get("shared_expert_intermediate_size")
              or (t.get("n_shared_experts") or 0) * width)
    return MoeLayout(experts, top_k, width, shared)


def text_layer_bytes(path, skip: Callable[[str], bool] | None = None) -> dict[int, int]:
    """Text-weight bytes per decoder layer (-1: the top-level tensors, the
    embedding, final norm and head): what a layer-streamed pass holds is
    the top level plus one layer. `skip` drops tensors the forward never
    holds (a streamed scorer's row-gathered PLE tables)."""
    out: dict[int, int] = collections.defaultdict(int)
    for k, n in _tensor_sizes(Artifact.open(path)):
        if tensor_class(k) == "text" and not (skip and skip(k)):
            out[layer_of(k)] += n
    return dict(out)


def sizes(path) -> dict:
    """Bytes three ways (memory note artifact-size-three-ways): text weights,
    the vision tower, an MTP head (indexed or sidecar), and the full download
    (every file in the dir). Quote TEXT as the headline or sizes never
    reconcile across cards."""
    a = Artifact.open(path)
    out = {"text": 0, "tower": 0, "mtp": 0}
    for k, n in _tensor_sizes(a):
        out[tensor_class(k)] += n
    listed = set(a.shards)
    side = [p for p in a.dir.glob("mtp-head*.safetensors") if p.name not in listed]
    out["mtp_sidecar"] = sum(p.stat().st_size for p in side)
    out["mtp_files"] = sorted(p.name for p in side)
    out["download"] = sum(p.stat().st_size for p in a.dir.iterdir()
                          if p.is_file() and not p.name.startswith("."))
    return out
