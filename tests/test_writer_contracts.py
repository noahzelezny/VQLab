"""Characterization tests: what every artifact WRITER produces today.

Step 1 of the Artifact-API work (lab/docs/DEVLIST-2026-10-02.md, structural
#1). Every writer re-implements "read index, map modules to shards, swap
tensors, rewrite vq_modules / quantization / vq_skipzero, write index". Before
any of that is unified, this file pins each writer's CURRENT output so a port
onto a shared object must reproduce it exactly.

One deterministic fixture (numpy, seed 1234): a qwen3_5-shaped MoE, 3 layers,
2 shards, with L1.gate_proj's tensors deliberately STRADDLING the shard
boundary (the case DeepSeek hit). Each writer runs through the real CLI; its
output is reduced to a snapshot:
  files (name, symlink or file), index weight_map, the config maps
  (vq_modules, quantization, vq_skipzero, model_file, pack_bits),
  every tensor's dtype + shape + shard, and -- for writers that do not fit --
  the sha256 of every tensor's bytes.
Fitting writers (fit-moe, geo-build) are pinned on STRUCTURE only: their
k-means is seeded but GPU reductions can differ in the last place.

ADVERSARIAL INPUTS (operator notes 2026-10-03, section 4): wherever a writer
chooses between inputs, the inputs DIFFER, so a golden can only pass if the
writer took the right one. The reskeleton golden once passed before AND after
a fundamental fix because the skeleton tensors were byte-identical in both
builds. So every artifact carries its OWN skeleton bytes (norms, and an
affine attention o_proj) and its own spelling of the o_proj quantization
entry (affine/vq32 say mode=affine, vq16 does not): mix, loo-bands and
reskeleton must show the bytes AND the config entry of the source they took.

Regenerate goldens deliberately:  VQLAB_UPDATE_GOLDEN=1 pytest tests/test_writer_contracts.py
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from vqlab.core.artifacts.artifact import read_header

GOLD = pathlib.Path(__file__).parent / "golden" / "writers"
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
CPU_SITE = pathlib.Path(__file__).resolve().parent / "cpu_site"
E, H, I, G, L = 2, 128, 128, 64, 3
PROJS = ("gate_proj", "up_proj", "down_proj")
MOD = "model.language_model.layers.{li}.mlp.switch_mlp.{p}"
NORM = "model.language_model.layers.{li}.input_layernorm.weight"
OPROJ = "model.language_model.layers.{li}.self_attn.o_proj"


def _skeleton(r, li, shards, q, mode):
    """One layer's non-expert tensors, bytes drawn from THIS artifact's rng:
    a norm and a 4-bit affine o_proj whose quant entry spells `mode` or not."""
    shards.setdefault(_place(li, "norm", ""), {})[NORM.format(li=li)] = \
        (1 + r.standard_normal(H) * .01).astype(np.float16)
    m = OPROJ.format(li=li)
    for suf, arr in ((".weight", r.integers(0, 2**32, (H, H * 4 // 32), dtype=np.uint64).astype(np.uint32)),
                     (".scales", (r.random((H, H // G)) * .01 + .001).astype(np.float16)),
                     (".biases", (r.standard_normal((H, H // G)) * .01).astype(np.float16))):
        shards.setdefault(_place(li, "o_proj", suf), {})[m + suf] = arr
    q[m] = {"group_size": G, "bits": 4, **({"mode": "affine"} if mode else {})}


# ----------------------------------------------------------------- fixture io
def _save(path, tensors):
    """Write a safetensors file from numpy arrays (no MLX: bytes are exact)."""
    dt = {np.dtype("uint8"): "U8", np.dtype("uint16"): "U16", np.dtype("uint32"): "U32",
          np.dtype("float16"): "F16", np.dtype("float32"): "F32"}
    hdr, off, blobs = {}, 0, []
    for k in sorted(tensors):
        a = np.ascontiguousarray(tensors[k])
        b = a.tobytes()
        hdr[k] = {"dtype": dt[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _bf16(a):
    """float32 -> bf16 bit pattern stored as a 'BF16' tensor."""
    return (np.asarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _save_bf16(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k in sorted(tensors):
        b = _bf16(tensors[k]).tobytes()
        hdr[k] = {"dtype": "BF16", "shape": list(tensors[k].shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def _art(d, shards, cfg):
    d.mkdir(parents=True)
    wm = {}
    for f, t in shards.items():
        _save(d / f, t)
        wm.update({k: f for k in t})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg, indent=1))


def _place(li, p, suffix):
    """Shard of a tensor: L0 -> s1, L2 -> s2, L1 splits: gate_proj's FIRST
    tensor in s1 and the rest in s2 (the straddle)."""
    if li == 0:
        return "model-00001-of-00002.safetensors"
    if li == 2:
        return "model-00002-of-00002.safetensors"
    first = suffix in (".codes", ".weight")
    return "model-00001-of-00002.safetensors" if (p == "gate_proj" and first) or p == "norm" \
        else "model-00002-of-00002.safetensors"


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    r = np.random.default_rng(1234)
    root = tmp_path_factory.mktemp("writers")
    # teacher: HF-layout bf16, fused gate_up [E, 2I, H] + down [E, H, I]
    centres = r.standard_normal((32, 4)).astype(np.float32) * 0.05
    def wgt(o, i):
        pick = r.integers(0, 32, (E, o, i // 4))
        return (centres[pick] + r.standard_normal((E, o, i // 4, 4)) * 0.002).reshape(E, o, i)
    teacher = root / "teacher"; teacher.mkdir()
    tt = {}
    for li in range(L):
        tt[f"model.language_model.layers.{li}.mlp.experts.gate_up_proj"] = wgt(2 * I, H)
        tt[f"model.language_model.layers.{li}.mlp.experts.down_proj"] = wgt(H, I)
    _save_bf16(teacher / "t.safetensors", tt)
    (teacher / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "t.safetensors" for k in tt}}))
    (teacher / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))

    # affine base (2-bit group 64, uint32 words), the fit-moe / reskeleton skeleton
    shards, q = {}, {"group_size": G, "bits": 4}
    rs = np.random.default_rng(99)       # skeleton bytes: own stream, experts unchanged
    for li in range(L):
        for p in PROJS:
            m = MOD.format(li=li, p=p)
            ins = I if p == "down_proj" else H
            outs = H if p == "down_proj" else I
            for suf, arr in ((".weight", r.integers(0, 2**32, (E, outs, ins * 2 // 32), dtype=np.uint64).astype(np.uint32)),
                             (".scales", (r.random((E, outs, ins // G)) * .01 + .001).astype(np.float16)),
                             (".biases", (r.standard_normal((E, outs, ins // G)) * .01).astype(np.float16))):
                shards.setdefault(_place(li, p, suf), {})[m + suf] = arr
            q[m] = {"group_size": G, "bits": 2}
        _skeleton(rs, li, shards, q, mode=True)
    base = root / "affine"
    _art(base, shards, {"model_type": "qwen3_5_moe", "quantization": q})

    # VQ artifact (unpacked d4/K16), built directly: deterministic bytes
    def vq(K, seed, mode):
        rr = np.random.default_rng(seed)
        sh, vqm, qv = {}, {}, {"group_size": G, "bits": 4}
        rs = np.random.default_rng(seed + 100)
        for li in range(L):
            for p in PROJS:
                m = MOD.format(li=li, p=p)
                ins = I if p == "down_proj" else H
                outs = H if p == "down_proj" else I
                sc = (rr.random((E, outs, ins // G)) + .5).astype(np.float16)
                if li == 0 and p == "up_proj":
                    sc[0, :5] = 0          # dead rows for sz-pack
                for suf, arr in ((".codes", rr.integers(0, K, (E, outs, ins // 4)).astype(np.uint8 if K <= 256 else np.uint16)),
                                 (".codebook", (rr.standard_normal((K, 4)) * .05).astype(np.float16)),
                                 (".vq_scales", sc)):
                    sh.setdefault(_place(li, p, suf), {})[m + suf] = arr
                vqm[m] = {"experts": E, "out": outs, "in": ins, "k": K, "dim": 4, "group": G}
            _skeleton(rs, li, sh, qv, mode)
        return sh, vqm, qv
    sh, vqm, qv = vq(16, 1, mode=False)
    vqa = root / "vq16"
    _art(vqa, sh, {"model_type": "qwen3_5_moe", "model_file": "model.py",
                   "quantization": qv, "vq_modules": vqm})
    (vqa / "model.py").write_text("# fixture runtime\n")
    sh, vqm, qv = vq(32, 2, mode=True)
    vqb = root / "vq32"
    _art(vqb, sh, {"model_type": "qwen3_5_moe", "model_file": "model.py",
                   "quantization": qv, "vq_modules": vqm})
    (vqb / "model.py").write_text("# fixture runtime\n")
    return {"root": root, "teacher": teacher, "affine": base, "vq16": vqa, "vq32": vqb}


# ------------------------------------------------------------------ snapshot

def snapshot(d, values=True):
    d = pathlib.Path(d)
    cfg = json.loads((d / "config.json").read_text())
    idx = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for f in sorted(set(idx.values())):
        h, start = read_header(d / f, with_base=True)
        data = (d / f).read_bytes() if values else b""
        for k, v in h.items():
            e = {"shard": f, "dtype": v["dtype"], "shape": v["shape"]}
            if values:
                a, b = v["data_offsets"]
                e["sha"] = hashlib.sha256(data[start + a:start + b]).hexdigest()[:16]
            tensors[k] = e
    files = sorted(f"{p.name}{' ->' if p.is_symlink() else ''}" for p in d.iterdir()
                   if p.name not in ("vqlab_provenance.json", "vqlab_provenance.history.jsonl")
                   and not p.name.startswith("."))
    keep = {k: cfg.get(k) for k in ("model_file", "vq_modules", "quantization", "vq_skipzero") if k in cfg}
    return {"files": files, "index": dict(sorted(idx.items())), "config": keep, "tensors": tensors}


def check(name, snap, root=None):
    GOLD.mkdir(parents=True, exist_ok=True)
    g = GOLD / f"{name}.json"
    text = json.dumps(snap, indent=1, sort_keys=True) + "\n"
    if root is not None:                       # recorded source paths are per-run
        text = text.replace(str(root), "<fixture>")
    if os.environ.get("VQLAB_UPDATE_GOLDEN") == "1" or not g.exists():
        g.write_text(text)
        if os.environ.get("VQLAB_UPDATE_GOLDEN") != "1":
            pytest.fail(f"golden {g.name} was missing and has been written; review and commit it")
        return
    assert json.loads(text) == json.loads(g.read_text()), f"{name}: output differs from golden {g}"


def cli(*args, ok=True):
    # cpu_site/sitecustomize.py pins MLX to the CPU in the child: no GPU use
    env = {**os.environ, "PYTHONPATH": f"{CPU_SITE}{os.pathsep}{SRC}",
           "VQLAB_SKIP_DISK_CHECK": "1"}
    p = subprocess.run([sys.executable, "-m", "vqlab.cli", *map(str, args)],
                       capture_output=True, text=True, env=env)
    if ok:
        assert p.returncode == 0, f"{args[0]} failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}"
    return p


def _shas(snap):
    return {k: v["sha"] for k, v in snap["tensors"].items()}


# ------------------------------------------------------------------- writers
def test_mix(fx):
    # L1.gate_proj straddles both shards, so both hold layer 1: the only legal
    # band covering any VQ layer of shard 2 is the whole model.
    out = fx["root"] / "mix"
    cli("mix", "--out", out, "--base", fx["vq16"], "--band", f"{fx['vq32']}:0-2")
    snap = snapshot(out)
    check("mix", snap)
    # adversarial: vq16 and vq32 differ in EVERY tensor and in the o_proj
    # quant spelling, so these hold only if the bytes and maps came from vq32
    got, want, other = _shas(snap), _shas(snapshot(fx["vq32"])), _shas(snapshot(fx["vq16"]))
    assert got == want and all(got[k] != other[k] for k in got)
    assert snap["config"]["quantization"][OPROJ.format(li=0)].get("mode") == "affine"


@pytest.mark.parametrize("band", ["1-2", "2-2", "1-1"])
def test_mix_straddle_refused(fx, band):
    """Current behavior, pinned: a band is whole shards, and a module split
    across shards ties both shards to its layer. A port may LIFT this (move
    the module's tensors as a unit) but must then say so here."""
    p = cli("mix", "--out", fx["root"] / f"mix-bad-{band}", "--base", fx["vq16"],
            "--band", f"{fx['vq32']}:{band}", ok=False)
    assert p.returncode != 0 and "straddles" in (p.stderr + p.stdout)


def test_loo_bands(fx):
    od = fx["root"] / "loo"
    cli("loo-bands", "--vq", fx["vq16"], "--exact", fx["affine"], "--bands", "0-2", "--out-dir", od)
    check("loo_bands", snapshot(od / "loo-L0-2"))


def test_minibase(fx):
    # Pinned as-is: a band-2 minibase takes shard 2 whole, so its index also
    # carries HALF of L1.gate_proj (.scales/.biases, not .weight, which is in
    # shard 1). fit-moe passes non-band modules through, so a band-2 fit is
    # unaffected, but the minibase is not a loadable model on its own.
    out = fx["root"] / "minibase"
    cli("minibase", "--base", fx["affine"], "--layers", "2-2", "--out", out)
    check("minibase", snapshot(out))


def test_pack_straddle(fx):
    # Was a KeyError on .codebook until the Artifact port (2026-10-02): pack now
    # takes K/dim from vq_modules, so a straddling module packs in place.
    out = fx["root"] / "packed-straddle"
    cli("pack", "--src", fx["vq16"], "--out", out)
    s = snapshot(out)
    s["files"] = [f for f in s["files"] if f != "model.py"]
    check("pack_straddle", s)


def test_pack(fx, tmp_path):
    # pack on the same artifact WITHOUT the straddle (L1.gate_proj whole in s2)
    src = tmp_path / "vq16-whole"
    src.mkdir()
    for f in fx["vq16"].iterdir():
        if f.suffix != ".safetensors" and f.name != "model.safetensors.index.json":
            (src / f.name).write_bytes(f.read_bytes())
    idx = json.loads((fx["vq16"] / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for k, f in idx.items():
        h, start = read_header(fx["vq16"] / f, with_base=True)
        a, b = h[k]["data_offsets"]
        raw = (fx["vq16"] / f).read_bytes()[start + a:start + b]
        np_dt = {"U8": np.uint8, "U16": np.uint16, "U32": np.uint32,
                 "F16": np.float16}[h[k]["dtype"]]
        arr = np.frombuffer(raw, np_dt).reshape(h[k]["shape"])
        tgt = "model-00002-of-00002.safetensors" if ".layers.1.mlp.switch_mlp.gate_proj" in k else f
        shards.setdefault(tgt, {})[k] = arr
    wm = {}
    for f, t in shards.items():
        _save(src / f, t)
        wm.update({k: f for k in t})
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    out = fx["root"] / "packed"
    cli("pack", "--src", src, "--out", out)
    s = snapshot(out)
    s["files"] = [f for f in s["files"] if f != "model.py"]   # pack writes the live runtime
    check("pack", s)


def test_sz_pack(fx):
    out = fx["root"] / "sz"
    p = cli("sz-pack", fx["vq16"], "--out", out, "--allow-any-out")
    # the straddling L1.gate_proj is left unpacked, and said so (not silently)
    assert "straddle a shard boundary" in p.stdout + p.stderr
    s = snapshot(out)
    s["files"] = [f for f in s["files"] if f != "model.py"]
    check("sz_pack", s, fx["root"])


def test_reskeleton(fx):
    out = fx["root"] / "resk"
    cli("reskeleton", "--vq", fx["vq16"], "--skeleton", fx["affine"], "--out", out)
    snap = snapshot(out)
    check("reskeleton", snap)
    # adversarial: the two builds' skeletons differ byte for byte and in the
    # o_proj quant spelling; experts come from the VQ build, everything else
    # from the skeleton build, and the config entry follows the bytes
    got = _shas(snap)
    vq, sk = _shas(snapshot(fx["vq16"])), _shas(snapshot(fx["affine"]))
    experts = {k for k in got if ".switch_mlp." in k}
    assert experts and all(got[k] == vq[k] for k in experts)
    skel = set(got) - experts
    assert skel and all(got[k] == sk[k] != vq[k] for k in skel)
    for li in range(L):
        assert snap["config"]["quantization"][OPROJ.format(li=li)].get("mode") == "affine"


def test_fit_moe(fx):
    out = fx["root"] / "fitmoe"
    cli("fit-moe", "--base", fx["affine"], "--src", fx["teacher"], "--out", out,
        "--vq-layers", "0-2", "--k", "16", "--dim", "4", "--iters", "2", "--sample", "2000",
        "--family", "qwen3_5", "--relerr-abort", "1.0")
    s = snapshot(out, values=False)
    s["files"] = [f for f in s["files"] if f != "model.py"]
    check("fit_moe", s)


def test_geo_build(fx):
    gm = fx["root"] / "geomap.json"
    m = MOD.format(li=2, p="down_proj")
    gm.write_text(json.dumps({m: {"dim": 4, "k": 32}}))
    out = fx["root"] / "geo"
    cli("geo-build", "--artifact", fx["vq16"], "--teacher", fx["teacher"], "--family", "qwen3_5",
        "--geomap", gm, "--out", out)
    s = snapshot(out, values=False)
    s["files"] = [f for f in s["files"] if f != "model.py"]
    check("geo_build", s)


def test_sizes_three_ways(fx, tmp_path):
    from vqlab.core.artifacts.artifact import sizes
    d = tmp_path / "sized"
    _art(d, {"a.safetensors": {"model.layers.0.w": np.zeros(256, np.uint8),
                               "model.visual.blocks.0.w": np.zeros(64, np.uint8),
                               "block.mlp.w": np.zeros(32, np.uint8)}}, {"model_type": "x"})
    _save(d / "mtp-head-q6.safetensors", {"x": np.zeros(16, np.uint8)})
    s = sizes(d)
    assert (s["text"], s["tower"], s["mtp"]) == (256, 64, 32)
    assert s["mtp_files"] == ["mtp-head-q6.safetensors"] and s["mtp_sidecar"] > 16


def test_ple_swap(fx):
    """Two rungs whose PLE tables live in PLE-only shards: the swap links the
    base's other shards and the donor's PLE shard, and takes its vq_ple."""
    ple = "model.layers.{}.ple.ngram_embedding.codes"
    root = fx["root"]
    for name, n in (("ple-base", 16), ("ple-donor", 48)):
        _art(root / name, {"model-00001.safetensors": {"model.norm.weight": np.ones(8, np.uint8)},
                           "model-ple.safetensors": {ple.format(i): np.zeros(n, np.uint8)
                                                     for i in range(2)}},
             {"model_type": "qwen4_exp",
              "vq_ple": {"geometry": {"dim": 2, "k": 256, "row_bytes": n}}})
    out = root / "ple"
    cli("ple-swap", "--artifact", root / "ple-base", "--donor", root / "ple-donor", "--out", out)
    idx = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
    assert (out / idx[ple.format(0)]).resolve() == (root / "ple-donor" / "model-ple.safetensors").resolve()
    assert json.loads((out / "config.json").read_text())["vq_ple"]["geometry"]["row_bytes"] == 48


@pytest.mark.parametrize("name", ["mix", "pack", "reskeleton", "geo", "fitmoe", "sz", "ple"])
def test_total_size_is_tensor_bytes(fx, name):
    """Every writer's index total_size is the sum of its shards' tensor bytes
    (HF's definition), measured from the output, never copied from a parent."""
    from vqlab.core.artifacts.artifact import Artifact, tensor_bytes
    d = {"mix": "mix", "pack": "packed", "reskeleton": "resk", "geo": "geo", "fitmoe": "fitmoe",
         "sz": "sz", "ple": "ple"}[name]
    out = fx["root"] / d
    if not out.exists():
        pytest.skip(f"{d} not built in this session (run the whole file)")
    a = Artifact.open(out)
    md = json.loads((out / "model.safetensors.index.json").read_text()).get("metadata", {})
    assert md.get("total_size") == tensor_bytes(out, a.shards)


def test_size_fix_index(fx, tmp_path):
    import shutil
    from vqlab.ship import size as size_cmd
    d = tmp_path / "stale"
    shutil.copytree(fx["vq16"], d)
    p = d / "model.safetensors.index.json"
    doc = json.loads(p.read_text())
    doc["metadata"] = {"total_size": 10 ** 12}
    p.write_text(json.dumps(doc))
    assert size_cmd.main([str(d), "--check-index"]) == 1
    assert size_cmd.main([str(d), "--fix-index"]) == 0
    assert size_cmd.main([str(d), "--check-index"]) == 0
    assert json.loads(p.read_text())["weight_map"] == doc["weight_map"]
    # a second --fix-index has nothing to fix: a no-op writer exits non-zero
    before = p.read_bytes()
    assert size_cmd.main([str(d), "--fix-index"]) == 1
    assert p.read_bytes() == before


@pytest.mark.parametrize("key,cls", [
    ("model.language_model.layers.0.mlp.switch_mlp.gate_proj.codes", "text"),
    ("language_model.model.layers.1.self_attn.q_proj.weight", "text"),
    ("model.layers.3.ffn.experts.w1.codes", "text"),
    ("lm_head.weight", "text"),
    ("model.visual.blocks.0.attn.qkv.weight", "tower"),         # Qwen3.5 HF
    ("vision_tower.blocks.0.attn.qkv.weight", "tower"),         # Qwen3.6 / gemma
    ("embed_vision.embedding_projection.weight", "tower"),      # gemma's 2nd half
    ("model.vision_model.encoder.layers.0.w", "tower"),         # GLM
    ("vision.blocks.0.w", "tower"),                             # DeepSeek release
    ("aligner.layers.0.weight", "tower"),
    ("image_newline", "tower"),                                 # release name
    ("model.image_newline", "tower"),                           # runtime name
    ("model.layers.7.ffn.gate.bias_vl", "tower"),               # image routing bias
    ("block.mlp.switch_mlp.up_proj.weight", "mtp"),             # 397B indexed head
    ("fc.weight", "mtp"),
    ("norm_e.weight", "mtp"),                                   # 397B indexed head
    ("norm_h.weight", "mtp"),                                   # 397B indexed head
    ("norm_out.weight", "mtp"),                                 # 397B indexed head
    ("model.norm.weight", "text"),
    ("mtp.0.attn.wq_a.weight", "mtp"),                          # DeepSeek source
    ("language_model.mtp.layers.0.mlp.gate.weight", "mtp"),     # native runtime layout
])
def test_tensor_class(key, cls):
    """The one classifier (operator notes 2026-10-03, 1.5): every spelling the
    fleet uses, including DeepSeek Vision-Exp's tower, image tokens and the
    per-layer image-routing bias."""
    from vqlab.core.artifacts.artifact import tensor_class
    assert tensor_class(key) == cls


# ---------------------------------------------------- no-op writers refuse
# Operator notes 2026-10-03, 1.6: a writer prints what it changed and exits
# non-zero when it changed nothing it was asked to change -- and a refused
# run never leaves an output behind or a build record.
def _copy(src, d):
    import shutil
    shutil.copytree(src, d, symlinks=False)
    return d


def _refused(p, *words):
    out = p.stdout + p.stderr
    assert p.returncode != 0, out[-2000:]
    for w in words:
        assert w in out, out[-2000:]


def test_noop_pack_twice_refused(fx, tmp_path):
    once = tmp_path / "once"
    cli("pack", "--src", fx["vq16"], "--out", once)
    p = cli("pack", "--src", once, "--out", tmp_path / "twice", ok=False)
    _refused(p, "nothing in")
    assert not (tmp_path / "twice").exists()


@pytest.mark.parametrize("bands,why", [
    (["{vq32}:7-9"], "selects no shard"),
    (["{vq16}:0-2"], "is --base itself"),
    ([], "nothing to mix"),
])
def test_noop_mix_refused(fx, tmp_path, bands, why):
    args = []
    for b in bands:
        args += ["--band", b.format(vq16=fx["vq16"], vq32=fx["vq32"])]
    p = cli("mix", "--out", tmp_path / "m", "--base", fx["vq16"], *args, ok=False)
    _refused(p, why)
    assert not (tmp_path / "m").exists()


@pytest.mark.parametrize("geomap,why", [
    ({}, "names no module"),
    ({"model.language_model.layers.9.mlp.switch_mlp.up_proj": {"dim": 4, "k": 32}},
     "not in"),
])
def test_noop_geo_build_refused(fx, tmp_path, geomap, why):
    gm = tmp_path / "g.json"
    gm.write_text(json.dumps(geomap))
    p = cli("geo-build", "--artifact", fx["vq16"], "--teacher", fx["teacher"], "--family",
            "qwen3_5", "--geomap", gm, "--out", tmp_path / "geo", ok=False)
    _refused(p, why)
    assert not (tmp_path / "geo").exists()


def test_noop_vision_layout_fix_refused_and_unrecorded(fx, tmp_path):
    d = _copy(fx["vq16"], tmp_path / "a")
    p = cli("vision-layout", d, "--fix", ok=False)
    _refused(p, "nothing written")
    assert not (d / "vqlab_provenance.json").exists()


def test_noop_pack_dense_refused(fx, tmp_path):
    p = cli("pack-dense", "--src", fx["vq16"], "--out", tmp_path / "pd", ok=False)
    _refused(p, "nothing in")
    assert not (tmp_path / "pd").exists()


def test_noop_pack_ple_refused(tmp_path):
    d = tmp_path / "ple"
    m = "model.layers.0.ngram_embedding.0"
    _art(d, {"model.safetensors": {m + ".codes": np.zeros((4, 8), np.uint8),
                                   m + ".codebook": np.zeros((16, 4), np.float16)}},
         {"model_type": "x", "vq_ple": {"geometry": {"k": 16, "dim": 4}, "keys": [m]}})
    before = (d / "config.json").read_bytes()
    p = cli("pack-ple", "--artifact", d, ok=False)
    _refused(p, "nothing written")
    assert (d / "config.json").read_bytes() == before


def test_noop_splice_ple_refused(fx, tmp_path):
    d = _copy(fx["vq16"], tmp_path / "a")
    fit = tmp_path / "fit"
    fit.mkdir()
    (fit / "ple_manifest.json").write_text(json.dumps({"geometry": {}, "tensors": {}}))
    before = (d / "model.safetensors.index.json").read_bytes()
    p = cli("splice-ple", "--artifact", d, "--ple-fit", fit, ok=False)
    _refused(p, "nothing to splice")
    assert (d / "model.safetensors.index.json").read_bytes() == before


def test_noop_ple_swap_refused(fx, tmp_path):
    p = cli("ple-swap", "--artifact", fx["vq16"], "--donor", fx["vq32"],
            "--out", tmp_path / "o", ok=False)
    _refused(p, "change nothing")
    assert not (tmp_path / "o").exists()


def test_noop_harvest_refused(fx, tmp_path):
    p = cli("harvest-parts", "--artifact", fx["vq16"], "--out", tmp_path / "parts",
            "--geometry", "d4-K9999", ok=False)
    _refused(p, "nothing harvested")


def test_bundle_refuses_empty_and_says_unchanged(fx, tmp_path):
    p = cli("bundle", "--artifact", _copy(fx["affine"], tmp_path / "aff"), ok=False)
    _refused(p, "no VQ expert modules")
    d = _copy(fx["vq16"], tmp_path / "a")
    first = cli("bundle", "--artifact", d)
    assert "changed: model.py" in first.stdout
    again = cli("bundle", "--artifact", d)     # idempotent: rc 0, but SAID
    assert "UNCHANGED" in again.stdout


# ------------------------------------------- read-only modes never record
@pytest.mark.parametrize("cmd,flag", [
    ("bundle", "--artifact"), ("pack-ple", "--artifact"), ("graft", "--artifact"),
    ("graft-extras", "--artifact")])
def test_help_never_records(fx, tmp_path, cmd, flag):
    """--help exits 0, and the CLI's automatic build record fired on any clean
    exit of a build command: `vqlab bundle --artifact X --help` stamped X."""
    d = _copy(fx["vq16"], tmp_path / "a")
    for h in ("--help", "-h"):
        p = cli(cmd, flag, d, h)
        assert p.returncode == 0
    assert not (d / "vqlab_provenance.json").exists()


def test_read_only_flags_cover_the_cli():
    from vqlab import cli as vcli
    assert {"--dry-run", "--plan", "-h", "--help"} <= vcli.READ_ONLY_FLAGS


PLE_T = "ngram_embedding.shard_0"


def _ple_artifact(d):
    """Two affine n-gram tables in the sanitized layout, as a struct base has them."""
    import mlx.core as mx
    d.mkdir()
    one = np.ones((2, 4), np.float32)
    keys = {f"model.layers.{i}.ple.ple_embedding.{PLE_T}.{s}": one
            for i in (0, 1) for s in ("weight", "scales", "biases")}
    keys["model.embed_tokens.weight"] = one
    mx.save_safetensors(str(d / "model-00001.safetensors"),
                        {k: mx.array(v) for k, v in keys.items()})
    (d / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {}, "weight_map": dict.fromkeys(keys, "model-00001.safetensors")}))
    q = {f"model.layers.{i}.ple.ple_embedding.{PLE_T}": {"bits": 8, "group_size": 32}
         for i in (0, 1)}
    (d / "config.json").write_text(json.dumps({"quantization": q}))
    return d


def _ple_fit(d, layers):
    import mlx.core as mx
    d.mkdir()
    t = [f"model.language_model.layers.{i}.ple.ple_embedding.{PLE_T}.weight"
         for i in layers]
    parts = ("codes", "codebook", "vq_scales")
    mx.save_safetensors(str(d / "ple-00001.safetensors"),
                        {f"{k}.{s}": mx.zeros((2, 1)) for k in t for s in parts})
    shard = {"shard": "ple-00001.safetensors", "shape": [2, 4]}
    man = {"geometry": {"d": 4, "K": 2048}, "tensors": dict.fromkeys(t, shard)}
    (d / "ple_manifest.json").write_text(json.dumps(man))
    return d


def test_a_partial_ple_fit_splices_only_its_tables(tmp_path):
    """A preflight's one-table fit replaces that table alone: the others stay
    affine, with their quantization entries, so the build still loads."""
    from vqlab.build import splice_ple
    d = _ple_artifact(tmp_path / "a")
    fit = _ple_fit(tmp_path / "f", [0])
    assert splice_ple.main(["--artifact", str(d), "--ple-fit", str(fit)]) == 0
    wm = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    t0, t1 = (f"model.layers.{i}.ple.ple_embedding.{PLE_T}" for i in (0, 1))
    assert f"{t0}.codes" in wm and f"{t0}.weight" not in wm
    assert f"{t1}.weight" in wm and f"{t1}.codes" not in wm
    cfg = json.loads((d / "config.json").read_text())
    assert list(cfg["quantization"]) == [t1] and cfg["vq_ple"]["keys"] == [t0]


def test_a_ple_fit_that_names_no_tensor_is_refused(tmp_path):
    from vqlab.build import splice_ple
    d = _ple_artifact(tmp_path / "a")
    before = (d / "model.safetensors.index.json").read_bytes()
    fit = _ple_fit(tmp_path / "f", [7])
    with pytest.raises(SystemExit, match="name no tensor"):
        splice_ple.main(["--artifact", str(d), "--ple-fit", str(fit)])
    assert (d / "model.safetensors.index.json").read_bytes() == before


# --------------------------------------------------------- geo-build, dense
DMOD = "language_model.model.layers.0.mlp.{p}"          # runtime (artifact) name
DSRC = "model.language_model.layers.0.mlp.{p}"          # teacher / dense fitter name
DO, DI = 64, 128                                        # d4 -> nsub 32, packs exactly


@pytest.fixture(scope="module")
def dense_fx(tmp_path_factory):
    """A one-layer qwen3_8_dense artifact: 2-D [OUT, *] VQ tensors at d4-K16
    (unpacked uint8, as build_dense writes K<=256), and a 2-D bf16 teacher."""
    r = np.random.default_rng(1234)
    root = tmp_path_factory.mktemp("dense")
    teacher = root / "teacher"
    teacher.mkdir()
    tt = {DSRC.format(p=p) + ".weight": r.standard_normal((DO, DI)).astype(np.float32) * .05
          for p in ("gate_proj", "up_proj", "down_proj")}
    _save_bf16(teacher / "t.safetensors", tt)
    (teacher / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tt, "t.safetensors")}))
    (teacher / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    tens, vm = {}, {}
    for p in ("gate_proj", "up_proj"):
        m = DMOD.format(p=p)
        tens[m + ".codes"] = r.integers(0, 16, (DO, DI // 4)).astype(np.uint8)
        tens[m + ".codebook"] = r.standard_normal((16, 4)).astype(np.float16)
        tens[m + ".vq_scales"] = (r.random((DO, DI // G)) + .1).astype(np.float16)
        vm[m] = {"experts": 1, "out": DO, "in": DI, "k": 16, "dim": 4, "group": G}
    dm = DMOD.format(p="down_proj")           # shipped affine: the restore case
    tens[dm + ".weight"] = r.integers(0, 2**31, (DO, DI * 4 // 32)).astype(np.uint32)
    tens[dm + ".scales"] = np.ones((DO, DI // 64), np.float16)
    tens[dm + ".biases"] = np.zeros((DO, DI // 64), np.float16)
    tens["language_model.model.norm.weight"] = np.ones(8, np.float16)
    _art(root / "art", {"model-00001.safetensors": tens},
         {"model_type": "qwen3_5", "vq_linear": vm,
          "quantization": {"group_size": 64, "bits": 4, dm: {"group_size": 64, "bits": 4}}})
    return {"root": root, "teacher": teacher, "art": root / "art"}


def _geo_dense(dense_fx, p, out, *extra, k=32):
    """Run geo-build on one dense module at d4-K`k`; its written tensors and
    vq_linear entry."""
    import mlx.core as mx

    from vqlab.core.artifacts.artifact import Artifact
    gm = dense_fx["root"] / f"geomap-{p}-{out.name}.json"
    gm.write_text(json.dumps({DMOD.format(p=p): {"dim": 4, "k": k}}))
    cli("geo-build", "--artifact", dense_fx["art"], "--teacher", dense_fx["teacher"],
        "--family", "qwen3_8_dense", "--geomap", gm, "--out", out, *extra)
    idx, m = Artifact.open(out).index, DMOD.format(p=p)
    t = {s: mx.load(str(out / idx[m + s]))[m + s] for s in (".codes", ".codebook", ".vq_scales")}
    return t, json.loads((out / "config.json").read_text())["vq_linear"][m]


def test_geo_build_dense_fit(dense_fx):
    """A dense module refit from its 2-D teacher weight lands in the shipped
    2-D layout, packed, with pack_bits and E=1 in its vq_linear entry."""
    import mlx.core as mx
    t, ent = _geo_dense(dense_fx, "gate_proj", dense_fx["root"] / "geo-fit")
    assert t[".codes"].shape == (DO, 32 * 5 // 32) and t[".codes"].dtype == mx.uint32
    assert t[".codebook"].shape == (32, 4)
    assert t[".vq_scales"].shape == (DO, DI // G)
    assert ent == {"experts": 1, "out": DO, "in": DI, "k": 32, "dim": 4, "group": G,
                   "pack_bits": 5}


def test_geo_build_dense_pool(dense_fx):
    """A store fit filed the dense fitter's way -- source-spelled keys, [1, OUT,
    *] unpacked codes -- is pooled for the runtime name and written in the
    shipped 2-D layout: scales and codebook byte-exact, and its raw K32 codes
    packed (codepack's rule), with pack_bits."""
    import mlx.core as mx

    from vqlab.core.source import fit_store
    from vqlab.runtime.vq_pack import unpack
    r = np.random.default_rng(7)
    src = DSRC.format(p="up_proj")
    fit = {src + ".codes": r.integers(0, 32, (1, DO, DI // 4)).astype(np.uint8),
           src + ".codebook": r.standard_normal((32, 4)).astype(np.float16),
           src + ".vq_scales": (r.random((1, DO, DI // G)) + .1).astype(np.float16)}
    part = dense_fx["root"] / "store-fit.safetensors"
    _save(part, fit)
    fit_store.put(part, src, "qwen3_8_dense", fit_store.teacher_slug(dense_fx["teacher"]))
    t, ent = _geo_dense(dense_fx, "up_proj", dense_fx["root"] / "geo-pool",
                        "--pool", "--pool-unknown-recipe")
    assert np.array_equal(np.array(t[".vq_scales"]), fit[src + ".vq_scales"][0])
    assert np.array_equal(np.array(t[".codebook"]), fit[src + ".codebook"])
    assert t[".codes"].dtype == mx.uint32 and ent["pack_bits"] == 5
    assert np.array_equal(unpack(np.array(t[".codes"])[None], DI // 4, 5)[0],
                          fit[src + ".codes"][0])
    assert (ent["experts"], ent["out"], ent["in"], ent["k"], ent["dim"]) == (1, DO, DI, 32, 4)


def test_geo_build_dense_restore(dense_fx):
    """A dense module that shipped affine and is given a VQ fit: its affine
    tensors go, its VQ tensors land 2-D in the host shard, it leaves the
    quantization map, and its vq_linear entry carries the schema the dense
    runtime builds a VQLinear from (as the shipped dense artifacts do)."""
    import mlx.core as mx

    from vqlab.core.artifacts.artifact import Artifact
    out = dense_fx["root"] / "geo-restore"
    t, ent = _geo_dense(dense_fx, "down_proj", out)
    dm = DMOD.format(p="down_proj")
    assert t[".codes"].shape == (DO, 5) and t[".codes"].dtype == mx.uint32
    assert t[".vq_scales"].shape == (DO, DI // G)
    assert ent == {"experts": 1, "out": DO, "in": DI, "k": 32, "dim": 4, "group": G,
                   "pack_bits": 5}
    assert not any(k.startswith(dm + ".") and k.split(".")[-1] in ("weight", "scales", "biases")
                   for k in Artifact.open(out).index)
    assert dm not in json.loads((out / "config.json").read_text())["quantization"]


def _reuse_dir(dense_fx, name, extra=None):
    """A --reuse dir holding one source-spelled dense fit of up_proj at d4-K32,
    with safetensors metadata, plus any `extra` tensors."""
    import mlx.core as mx

    from vqlab.fit.geo_build import part_name
    r = np.random.default_rng(11)
    src = DSRC.format(p="up_proj")
    fit = {src + ".codes": mx.array(r.integers(0, 32, (1, DO, DI // 4)).astype(np.uint8)),
           src + ".codebook": mx.array(r.standard_normal((32, 4)).astype(np.float16)),
           src + ".vq_scales": mx.array((r.random((1, DO, DI // G)) + .1).astype(np.float16)),
           **(extra or {})}
    d = dense_fx["root"] / name
    d.mkdir()
    mx.save_safetensors(str(d / part_name(DMOD.format(p="up_proj"), 4, 32)), fit,
                        metadata={"fitter": "test"})
    return d


def test_geo_build_dense_reuse_rekey_keeps_metadata(dense_fx):
    """A source-spelled reused fit is re-keyed to the runtime name with its
    safetensors metadata carried over."""
    import mlx.core as mx
    d = _reuse_dir(dense_fx, "reuse-meta")
    _geo_dense(dense_fx, "up_proj", dense_fx["root"] / "geo-reuse", "--reuse", d)
    part = dense_fx["root"] / "geo-reuse_parts" / next(d.iterdir()).name
    tens, meta = mx.load(str(part), return_metadata=True)
    assert meta.get("fitter") == "test"
    assert all(k.startswith(DMOD.format(p="up_proj") + ".") for k in tens)


def test_geo_build_dense_reuse_refuses_extra_keys(dense_fx):
    """A reused fit holding keys outside the module is refused, not trimmed."""
    import mlx.core as mx
    d = _reuse_dir(dense_fx, "reuse-extra", {"stray.tensor": mx.zeros((2,), mx.float16)})
    gm = dense_fx["root"] / "geomap-extra.json"
    gm.write_text(json.dumps({DMOD.format(p="up_proj"): {"dim": 4, "k": 32}}))
    p = cli("geo-build", "--artifact", dense_fx["art"], "--teacher", dense_fx["teacher"],
            "--family", "qwen3_8_dense", "--geomap", gm, "--out",
            dense_fx["root"] / "geo-extra", "--reuse", d, ok=False)
    assert p.returncode != 0 and "outside" in p.stdout + p.stderr


def _file_fit(dense_fx, p, k, recipe, seed):
    """File a source-spelled dense fit of `p` at d4-K`k` with `recipe`."""
    from vqlab.core.source import fit_store
    r = np.random.default_rng(seed)
    src = DSRC.format(p=p)
    code_t = np.uint16 if k > 256 else np.uint8
    fit = {src + ".codes": r.integers(0, k, (1, DO, DI // 4)).astype(code_t),
           src + ".codebook": r.standard_normal((k, 4)).astype(np.float16),
           src + ".vq_scales": (r.random((1, DO, DI // G)) + .1).astype(np.float16)}
    part = dense_fx["root"] / f"store-{p}-K{k}-{seed}.safetensors"
    _save(part, fit)
    fit_store.put(part, src, "qwen3_8_dense", fit_store.teacher_slug(dense_fx["teacher"]),
                  recipe=recipe)
    return fit


def _fit_dense_recipe():
    """The recipe fit-dense files a fit with (its defaults)."""
    from vqlab.fit.recipe import fitter_recipe
    return {"origin": "fit", "tool": "fit-dense",
            "fitter": fitter_recipe(init="kmeans++ (cap 200000)", lloyd_iters=10,
                                    sample_groups="all", group=G, alternation_rounds=0,
                                    scales="max-abs", seed=1234,
                                    rng="mx.random, process-global")}


def test_geo_build_dense_pool_refits_beside_a_fit_dense_recipe_loudly(dense_fx):
    """A fit filed with fit-dense's recipe is not this build's: --pool refits
    the module, logs it with the keys the recipes differ on and records that
    in the build record; --pool-strict refuses; --pool-other-recipe pools it
    (K512: raw uint16 codes, packed on assembly) with its recipe recorded."""
    import mlx.core as mx

    from vqlab.runtime.vq_pack import unpack
    src, mod = DSRC.format(p="up_proj"), DMOD.format(p="up_proj")
    fit = _file_fit(dense_fx, "up_proj", 512, _fit_dense_recipe(), 3)
    gm = dense_fx["root"] / "geomap-fitdense.json"
    gm.write_text(json.dumps({mod: {"dim": 4, "k": 512}}))
    args = ("geo-build", "--artifact", dense_fx["art"], "--teacher", dense_fx["teacher"],
            "--family", "qwen3_8_dense", "--geomap", gm, "--pool")
    # the default refit runs last: it files its own fit, which a later build
    # would pool
    p = cli(*args, "--pool-strict", "--out", dense_fx["root"] / "geo-fd-strict", ok=False)
    assert p.returncode != 0 and "--pool-other-recipe" in p.stdout + p.stderr
    out = dense_fx["root"] / "geo-fd"
    t, ent = _geo_dense(dense_fx, "up_proj", out, "--pool", "--pool-other-recipe", k=512)
    assert t[".codes"].dtype == mx.uint32 and ent["pack_bits"] == 9
    assert np.array_equal(unpack(np.array(t[".codes"])[None], DI // 4, 9)[0],
                          fit[src + ".codes"][0])
    pooled = json.loads((out / "vqlab_provenance.json").read_text())["modules"][mod]
    assert pooled["origin"] == "reuse"
    assert pooled["source_origin"]["recipe"]["tool"] == "fit-dense"
    refit = dense_fx["root"] / "geo-fd-refit"
    p = cli(*args, "--out", refit)
    assert "REFITTING 1 module" in p.stdout + p.stderr
    m = json.loads((refit / "vqlab_provenance.json").read_text())["modules"][mod]
    assert m["origin"] == "fit"
    (differs,) = m["refit_beside_other_recipe"].values()      # one fit_id, its keys
    assert {"sample_groups", "alternation"} <= set(differs)


def test_geo_build_dense_k256_refit_stays_raw(dense_fx):
    """A dense module refit at a byte-aligned K is written raw uint8, without
    pack_bits, by codepack's rule (FINDINGS II): one geometry, one layout.
    Its fit is filed under the source spelling, as fit-dense files."""
    import mlx.core as mx

    from vqlab.core.source import fit_store
    t, ent = _geo_dense(dense_fx, "gate_proj", dense_fx["root"] / "geo-k256", k=256)
    assert t[".codes"].dtype == mx.uint8 and t[".codes"].shape == (DO, DI // 4)
    assert "pack_bits" not in ent and ent["k"] == 256
    filed = {r["module"] for root in fit_store.roots()
             for r in fit_store.read_index(root).values() if r["K"] == 256}
    assert DSRC.format(p="gate_proj") in filed and DMOD.format(p="gate_proj") not in filed


def test_geo_build_dense_restore_from_a_2d_reuse_part(dense_fx):
    """A 2-D [OUT, *] reuse part given to a module that shipped affine is
    identified by the affine weight's (experts, out) and restored with a
    full vq_linear entry, its codes packed."""
    import mlx.core as mx

    from vqlab.fit.geo_build import part_name
    r = np.random.default_rng(5)
    dm = DMOD.format(p="down_proj")
    d = dense_fx["root"] / "reuse-2d"
    d.mkdir()
    fit = {dm + ".codes": r.integers(0, 64, (DO, DI // 4)).astype(np.uint8),
           dm + ".codebook": r.standard_normal((64, 4)).astype(np.float16),
           dm + ".vq_scales": (r.random((DO, DI // G)) + .1).astype(np.float16)}
    _save(d / part_name(dm, 4, 64), fit)
    t, ent = _geo_dense(dense_fx, "down_proj", dense_fx["root"] / "geo-restore-2d",
                        "--reuse", d, k=64)
    assert ent == {"experts": 1, "out": DO, "in": DI, "k": 64, "dim": 4, "group": G,
                   "pack_bits": 6}
    assert t[".codes"].dtype == mx.uint32 and t[".codes"].shape == (DO, 6)
    assert np.array_equal(np.array(t[".vq_scales"]), fit[dm + ".vq_scales"])


def test_geo_build_dense_output_builds_the_runtime_module(dense_fx, monkeypatch):
    """Every vq_linear entry geo-build wrote builds the dense runtime's
    VQLinear the way runtime/dense_shim.py does: its placeholders take the
    written tensors' shapes and dtypes, and its (prefill-shaped) forward is
    x @ decode(part)."""
    import mlx.core as mx

    from vqlab.core.artifacts.artifact import Artifact
    from vqlab.runtime.vq_dense import VQLinear
    from vqlab.runtime.vq_pack import unpack
    outs = [dense_fx["root"] / n for n in ("geo-fit", "geo-pool", "geo-restore",
                                           "geo-k256", "geo-restore-2d")]
    if not all(o.is_dir() for o in outs):
        _geo_dense(dense_fx, "gate_proj", outs[0])
        _geo_dense(dense_fx, "down_proj", outs[2])
        _geo_dense(dense_fx, "gate_proj", outs[3], k=256)
        outs = [outs[0], outs[2], outs[3]]
    from vqlab.runtime import vq_switch
    # 128 rows: above every fused-kernel cutoff (vq_dense._fused_max_n), so the
    # forward takes the decode-matmul path; with the wdec kernel off it is the
    # graph arm (bit-identical to it, tests/test_vq_wdec.py), which runs on CPU
    monkeypatch.setattr(vq_switch, "_WDEC_FUSE", False)
    x = mx.array(np.random.default_rng(2).standard_normal((128, DI)).astype(np.float32))
    seen = 0
    for out in outs:
        if not out.is_dir():
            continue
        idx = Artifact.open(out).index
        for m, e in json.loads((out / "config.json").read_text())["vq_linear"].items():
            pb = e.get("pack_bits", 0)                     # dense_shim.Model.__init__
            ct = mx.uint32 if pb else (mx.uint8 if e["k"] <= 256 else mx.uint16)
            cols = (e["in"] // e["dim"] // 32 * pb) if pb else e["in"] // e["dim"]
            ph = {".codes": ((e["out"], cols), ct), ".codebook": ((e["k"], e["dim"]), mx.float16),
                  ".vq_scales": ((e["out"], e["in"] // e["group"]), mx.float16)}
            t = {s: mx.load(str(out / idx[m + s]))[m + s] for s in ph}
            for s, (shape, dt) in ph.items():
                assert (tuple(t[s].shape), t[s].dtype) == (shape, dt), (out.name, m, s)
            lin = VQLinear(t[".codes"], t[".codebook"], t[".vq_scales"], group_size=e["group"],
                           pack_bits=pb, in_features=e["in"] if pb else None)
            c = np.array(t[".codes"])
            c = unpack(c[None], e["in"] // e["dim"], pb)[0] if pb else c
            w = (np.array(t[".codebook"], np.float32)[c.astype(np.int64)]
                 .reshape(e["out"], e["in"] // e["group"], e["group"])
                 * np.array(t[".vq_scales"], np.float32)[..., None]).reshape(e["out"], e["in"])
            np.testing.assert_allclose(np.array(lin(x), np.float32), np.array(x) @ w.T,
                                       rtol=2e-2, atol=2e-2)
            seen += 1
    assert seen >= 3


def test_geo_build_refuses_a_ragged_reuse(tmp_path):
    """A reused part at a ragged geometry is refused like a refit would be:
    IN=192 at d4 is nsub 48, not a multiple of 32. Its packed K16 codes are 8
    words wide, which read back as IN 256: the wrong in/group a swap wrote
    before geo-build checked reused modules too."""
    from vqlab.fit.geo_build import part_name
    from vqlab.runtime.vq_pack import pack
    r = np.random.default_rng(3)
    m, IN = MOD.format(li=0, p="gate_proj"), 192
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    (teacher / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    (teacher / "config.json").write_text(json.dumps({"model_type": "qwen3_5_moe"}))
    shipped = {m + ".codes": r.integers(0, 16, (E, I, IN // 4)).astype(np.uint8),
               m + ".codebook": r.standard_normal((16, 4)).astype(np.float16),
               m + ".vq_scales": np.ones((E, I, IN // G), np.float16)}
    _art(tmp_path / "art", {"model-00001.safetensors": shipped},
         {"model_type": "qwen3_5_moe", "vq_modules": {
             m: {"experts": E, "out": I, "in": IN, "k": 16, "dim": 4, "group": G}}})
    reuse = tmp_path / "reuse"
    reuse.mkdir()
    _save(reuse / part_name(m, 4, 16),
          {m + ".codes": pack(shipped[m + ".codes"].astype(np.uint16), 4),
           m + ".codebook": shipped[m + ".codebook"], m + ".vq_scales": shipped[m + ".vq_scales"]})
    gm = tmp_path / "g.json"
    gm.write_text(json.dumps({m: {"dim": 4, "k": 16}}))
    p = cli("geo-build", "--artifact", tmp_path / "art", "--teacher", teacher, "--family",
            "qwen3_5", "--geomap", gm, "--out", tmp_path / "out", "--reuse", reuse, ok=False)
    assert p.returncode != 0 and "nsub=48" in p.stdout + p.stderr
    assert not (tmp_path / "out").exists() and not (tmp_path / "out_parts").exists()


@pytest.mark.parametrize("flag", ["--pool-strict", "--pool-other-recipe", "--pool-unknown-recipe"])
def test_geo_build_pool_flags_need_pool(fx, tmp_path, flag):
    gm = tmp_path / "g.json"
    gm.write_text(json.dumps({MOD.format(li=0, p="up_proj"): {"dim": 4, "k": 32}}))
    p = cli("geo-build", "--artifact", fx["vq16"], "--teacher", fx["teacher"], "--family",
            "qwen3_5", "--geomap", gm, "--out", tmp_path / "geo", flag, ok=False)
    assert p.returncode == 2 and "needs --pool" in p.stderr
    assert not (tmp_path / "geo_parts").exists()


def test_geo_build_restore_needs_the_affine_bits(dense_fx, tmp_path):
    """A module shipped as a packed affine weight with no bits in the config
    is refused by name, not with a TypeError."""
    art = tmp_path / "art"
    shutil.copytree(dense_fx["art"], art)
    cfg = json.loads((art / "config.json").read_text())
    cfg["quantization"] = {}
    (art / "config.json").write_text(json.dumps(cfg))
    dm = DMOD.format(p="down_proj")
    gm = tmp_path / "g.json"
    gm.write_text(json.dumps({dm: {"dim": 4, "k": 32}}))
    p = cli("geo-build", "--artifact", art, "--teacher", dense_fx["teacher"], "--family",
            "qwen3_8_dense", "--geomap", gm, "--out", tmp_path / "geo", ok=False)
    assert p.returncode != 0 and dm in p.stdout + p.stderr and "no bits" in p.stdout + p.stderr


def test_pack_dense_refuses_a_k_that_is_not_a_power_of_two(tmp_path):
    m = "language_model.model.layers.0.mlp.gate_proj"
    _art(tmp_path / "src", {"model.safetensors": {
        m + ".codes": np.zeros((4, 32), np.uint8), m + ".codebook": np.zeros((48, 4), np.float16),
        m + ".vq_scales": np.ones((4, 2), np.float16)}},
        {"model_type": "x", "vq_linear": {m: {"out": 4, "in": 128, "k": 48, "dim": 4,
                                               "group": 64}}})
    p = cli("pack-dense", "--src", tmp_path / "src", "--out", tmp_path / "pd", ok=False)
    _refused(p, "power of two")
    assert not (tmp_path / "pd").exists()
