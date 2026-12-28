"""The fit store: every fitted VQ module, filed by WHAT it is, not which run made it.

A k-means fit is the expensive thing in this lab (~20 GPU-min per 397B
layer), and mixed-codebook builds are assembled from fits at DIFFERENT
geometries per module. So fits are organized broad -> specific:

    <root>/fits/<family>/<teacher>/L<layer>/<proj>/d<D>-K<K>/<fit_id>.safetensors
                                                             <fit_id>.json   recipe + identity
    <root>/index.jsonl                                       one line per fit

The same layout on every root (e.g. a fast hot copy and a cold archive).
Roots come from `vqlab.config.fit_store` (first = write target). One fit = ONE module's codebook + codes +
vq_scales; files that held several modules are split when filed.

Identity. `fit_id` hashes the codebook tensor bytes plus every tensor's
shape and dtype -- a few KB read per fit, where a full hash of a
half-terabyte store takes about an hour on slow storage. Two stochastic fits of the same
module never share a codebook, so this separates them; `sha256` of the full
file is recorded whenever a fit is written.

Attribution. A part's (E, OUT, IN) comes from its tensor shapes; the
teacher is the one whose family profile (families/*/teachers/*/profile.json)
has that projection signature. A fit from ANOTHER model at the same (d, K)
-- the 240 35B parts sitting in the 2026-09-15 Flash pool -- therefore files
under its own teacher, not Flash's.

Recipe. How a fit was made (fitter, init, seed, alternation, commit) comes
from geo-build's origins.json when the fit has one; older fits are filed
with `recipe: null` and the name of the run dir they came from, rather than
a guess.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import struct

# read_tensor_bytes is used here and read by other modules as fit_store's
from vqlab.core.artifacts.artifact import VQ_TRIPLE, read_tensor_bytes
from vqlab.core.artifacts.artifact import read_header as _read_header
from vqlab.core.source.teacher_profiles import profiles_in
from vqlab.util.fs import atomic_path, copy_atomic, write_text_atomic
from vqlab.util.geo import geo_key

GSZ = 64
_MOD_RX = re.compile(r"layers\.(\d+)\..*?([A-Za-z0-9_]+)$")
VQ_SUFFIXES = tuple(f".{leaf}" for leaf in VQ_TRIPLE)   # (codebook, codes, vq_scales)


def roots():
    """Configured store roots (`vqlab.config.fit_store`); the first is where
    new fits are written. Fits are the archive of record, so no k-means is
    paid twice: point the first root at durable storage."""
    from vqlab import config
    return config.fit_store()


def _profile_dirs(families_dir=None) -> list[pathlib.Path]:
    """The folders profiles are read from: `families_dir` alone when given
    (a test or a one-off), else every family folder (config.family_dirs).
    Reading only the user's folder left every fit unattributed and every
    teacher copy named by its directory, since the profiles are checked in."""
    from vqlab import config
    return [pathlib.Path(families_dir)] if families_dir else config.family_dirs()


# A family profile's teacher-weights hash, under its `identity`. It is NOT
# records/provenance.shard_fingerprint (the artifact identity every scorer
# stamps): a sha256 over util.hashing.fingerprint's per-shard records. Profiles
# written before the rename carry it as "shard_fingerprint".
PROFILE_HASH_KEY = "profile_shard_hash"
_LEGACY_PROFILE_HASH_KEY = "shard_fingerprint"


def profile_shard_hash(shards: dict) -> str:
    """The profile hash of util.hashing.fingerprint(...)["shards"]."""
    return hashlib.sha256(json.dumps(shards, sort_keys=True).encode()).hexdigest()


def profile_hash_of(identity: dict) -> str | None:
    """A profile identity's teacher-weights hash, either spelling."""
    return identity.get(PROFILE_HASH_KEY) or identity.get(_LEGACY_PROFILE_HASH_KEY)


def teacher_identity(teacher_dir):
    """(config_sha256, profile_shard_hash) -- the same two hashes a family
    profile records under `identity` (per-shard bytes + first-MiB sha256)."""
    from vqlab.util.hashing import fingerprint
    rp = pathlib.Path(os.path.realpath(teacher_dir))
    return (hashlib.sha256((rp / "config.json").read_bytes()).hexdigest(),
            profile_shard_hash(fingerprint(rp).get("shards", {})))


_SLUGS = {}


def teacher_slug(teacher_dir, families_dir=None) -> str:
    """The teacher's name in the store and in families/*/teachers/.

    By CONTENT first: a teacher whose config + shard fingerprint match a
    profiled teacher gets that teacher's name, whatever directory it sits in
    (a scratch copy `paper_rev/teacher_35b_bf16`, byte-identical to the 35B
    teacher, filed 602 fits under its dir name on 2026-09-26 -- VL4.11).
    Else its HF repo when it is a hub snapshot, else its directory name."""
    rp = pathlib.Path(os.path.realpath(teacher_dir))
    dirs = _profile_dirs(families_dir)
    cst = (rp / "config.json").stat() if (rp / "config.json").is_file() else None
    key = (str(rp), tuple(map(str, dirs)), cst and (cst.st_mtime_ns, cst.st_size))
    if key in _SLUGS:
        return _SLUGS[key]
    parts = rp.parts
    if "snapshots" in parts:
        name = parts[parts.index("snapshots") - 1].removeprefix("models--")
    else:
        name = re.sub(r"[^A-Za-z0-9._-]+", "-", rp.name)
    cfg = rp / "config.json"
    if cfg.is_file():
        csha = hashlib.sha256(cfg.read_bytes()).hexdigest()
        cands = []
        for (_, teacher), prof in sorted(profiles_in(dirs).items()):
            ident = prof.get("identity") or {}
            if ident.get("config_sha256") == csha and profile_hash_of(ident):
                cands.append((teacher, profile_hash_of(ident)))
        if cands:                                   # config matches: prove the weights
            shard_fp = teacher_identity(rp)[1]
            hits = sorted({t for t, f in cands if f == shard_fp})
            if len(hits) == 1:
                name = hits[0]
    _SLUGS[key] = name
    return name


def retag(root, old, new, family=None, apply=False):
    """Move every fit filed under teacher `old` to teacher `new` (files,
    sidecars, index). Dry run unless apply. Returns [(src, dst)]."""
    root = pathlib.Path(root)
    recs = read_index(root)
    todo = [r for r in recs.values()
            if r["teacher"] == old and (not family or r["family"] == family)]
    clash = [root / rel_path(dict(r, teacher=new)) for r in todo
             if (root / rel_path(dict(r, teacher=new))).with_suffix(".safetensors").exists()]
    if clash:                                     # checked BEFORE the first move
        raise SystemExit(f"refusing: {len(clash)} destinations already exist, e.g. {clash[0]}")
    moves = []
    for r in todo:
        src = root / rel_path(r)
        r2 = dict(r, teacher=new)
        dst = root / rel_path(r2)
        moves.append((src, dst))
        if not apply:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        for ext in (".safetensors", ".json"):
            s_, d_ = src.with_suffix(ext), dst.with_suffix(ext)
            if d_.exists():
                raise SystemExit(f"refusing to overwrite {d_}")
            if s_.exists():
                os.replace(s_, d_)
        if r.get("location") == str(src.with_suffix(".safetensors")):
            r2["location"] = str(dst.with_suffix(".safetensors"))
        r2.setdefault("retagged", []).append(
            {"from": old, "at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
        write_text_atomic(dst.with_suffix(".json"), json.dumps(r2, indent=1, sort_keys=True))
        recs[r["fit_id"]] = r2
    if apply and moves:
        write_index(root, recs)
        for src, _ in moves:                          # prune emptied dirs
            d = src.parent
            while d != root and d.is_dir() and not any(d.iterdir()):
                d.rmdir()
                d = d.parent
    return moves


# ------------------------------------------------------------ safetensors I/O
def read_header(p, metadata: bool = False):
    """(header, base) of a fit-store part; see artifact.read_header. With
    metadata, the header keeps the file's `__metadata__`."""
    return _read_header(p, with_base=True, metadata=metadata)


def modules_in(h):
    """Module names that carry a full (codebook, codes, vq_scales) triple."""
    mods = {k[: -len(s)] for k in h for s in VQ_SUFFIXES if k.endswith(s)}
    return sorted(m for m in mods if all(m + s in h for s in VQ_SUFFIXES))


# ---------------------------------------------------------------- identity
def module_name(module: str) -> tuple[int | None, str]:
    """(layer, proj) of a module: the name the store files it under and a
    profile signs it with. A table's module ends in `.weight`
    (…ngram_embedding.shard_0.weight): its name is the part before it."""
    m = _MOD_RX.search(module.removesuffix(".weight"))
    if m:
        return int(m.group(1)), m.group(2)
    return None, module.removesuffix(".weight").rsplit(".", 1)[-1]


def experts_out(shape) -> tuple[int, int]:
    """(experts, out) of a VQ codes or scales shape, or of an affine weight's:
    an expert stack is [E, OUT, *], a dense module (and a dense table, the
    n-gram PLE tables) [OUT, *] -- one expert, the axis the dense fitter
    writes as [1, OUT, *]."""
    shape = tuple(int(x) for x in shape)
    return (1, shape[0]) if len(shape) == 2 else shape[:2]


def describe(p, h, base, module):
    """Everything provable about one module's fit from its header + codebook."""
    cb, codes, sc = (h[module + s] for s in VQ_SUFFIXES)
    K, d = cb["shape"]
    packed = codes["dtype"] == "U32"
    # Unpacked codes give IN exactly (one code per d inputs); packed ones
    # only through the scales' groups.
    E, OUT = experts_out(codes["shape"])
    IN = codes["shape"][-1] * d if not packed else sc["shape"][-1] * GSZ
    bits = math.ceil(math.log2(K))
    ident = hashlib.sha256()
    ident.update(read_tensor_bytes(p, h, base, module + ".codebook"))
    ident.update(json.dumps({s: [h[module + s]["shape"], h[module + s]["dtype"]]
                             for s in VQ_SUFFIXES}, sort_keys=True).encode())
    layer, proj = module_name(module)
    return {"fit_id": ident.hexdigest()[:16], "module": module,
            "layer": layer, "proj": proj,
            "d": int(d), "K": int(K), "E": int(E), "OUT": int(OUT), "IN": int(IN),
            "pack_bits": bits if packed else None,
            "bytes": sum(h[module + s]["data_offsets"][1] - h[module + s]["data_offsets"][0]
                         for s in VQ_SUFFIXES)}


# ------------------------------------------------------------- code usage
def code_usage(rec, max_experts=None):
    """How a fit USES its codebook, read exactly from its codes: per-entry
    counts -> dead entries (never referenced), normalised entropy, and the
    share of lookups taken by the top 1% of entries. A dead entry is codebook
    bytes that buy nothing -- the census that decides whether re-seeding
    dead centroids (data-free, like F80's alternation) is worth a fitter
    change. max_experts reads an evenly spaced subset (then `dead` is an
    UPPER bound: an entry unused in the sample may be used elsewhere)."""
    import numpy as np
    p = rec["location"].split("#", 1)[0]
    h, base = read_header(p)
    t = h[rec["module"] + ".codes"]
    E, OUT, W = t["shape"] if len(t["shape"]) == 3 else (1, *t["shape"])   # a table: one "expert"
    dt = {"U8": np.uint8, "U16": np.uint16, "U32": np.uint32}[t["dtype"]]
    per = OUT * W * np.dtype(dt).itemsize
    pick = range(E) if not max_experts or max_experts >= E else \
        sorted({int(round(i * (E - 1) / (max_experts - 1))) for i in range(max_experts)})
    K = rec["K"]
    counts = np.zeros(K, dtype=np.int64)
    a0 = t["data_offsets"][0]
    ts = h[rec["module"] + ".vq_scales"]
    sper = int(np.prod(ts["shape"][-2:])) * 2       # one expert's (or the table's) scales
    zero = groups = 0
    with open(p, "rb") as f:
        for e in pick:
            f.seek(base + ts["data_offsets"][0] + e * sper)
            sc = np.frombuffer(f.read(sper), dtype=np.float16)
            zero += int((sc == 0).sum())
            groups += sc.size
            f.seek(base + a0 + e * per)
            blk = np.frombuffer(f.read(per), dtype=dt).reshape(1, OUT, W)
            if rec.get("pack_bits"):
                from vqlab.runtime import vq_pack
                blk = vq_pack.table_indices(blk, rec["IN"] // rec["d"], rec["pack_bits"], K)
            counts += np.bincount(blk.ravel(), minlength=K)[:K]
    n = int(counts.sum())
    pr = counts[counts > 0] / n
    ent = float(-(pr * np.log2(pr)).sum())
    top = np.sort(counts)[::-1][:max(1, K // 100)].sum() / n
    return {"fit_id": rec["fit_id"], "K": K, "d": rec["d"], "experts_read": len(pick),
            "experts": E, "exact": len(pick) == E, "lookups": n,
            "dead": int((counts == 0).sum()), "dead_frac": round(float((counts == 0).mean()), 5),
            # groups whose scale is 0: the TEACHER's near-zero rows (397B L0:
            # 86% of groups have max|w| ~1e-29). Their codes are bytes that
            # encode nothing; they also skew the usage stats toward one entry.
            "zero_scale_frac": round(zero / max(groups, 1), 5),
            "entropy_bits": round(ent, 4), "entropy_norm": round(ent / np.log2(K), 5),
            "top1pct_share": round(float(top), 5)}


def census_path(root):
    return pathlib.Path(root) / "census.jsonl"


def read_census(root):
    p = census_path(root)
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["fit_id"]] = r
    return out


# ------------------------------------------------------------- attribution
def load_signatures(families_dir=None):
    """{(proj, E, OUT, IN): [(family, teacher), ...]} from every profile."""
    sig = {}
    for pj in profiles_in(_profile_dirs(families_dir)).values():
        for proj, ss in (pj.get("modules", {}).get("signatures") or {}).items():
            for E, OUT, IN in ss:
                sig.setdefault((proj, E, OUT, IN), []).append(
                    (pj["family"], pj["teacher"]))
    return sig


def attribute(rec, sig):
    hits = sig.get((rec["proj"], rec["E"], rec["OUT"], rec["IN"]), [])
    if len(hits) == 1:
        return hits[0]
    return ("_unattributed", "ambiguous" if hits else "no-matching-profile")


def rel_path(rec):
    L = f"L{rec['layer']:03d}" if rec.get("layer") is not None else "L___"
    return pathlib.Path("fits", rec["family"], rec["teacher"], L, rec["proj"],
                        geo_key(rec['d'], rec['K']), rec["fit_id"])


# ------------------------------------------------------------------- index
def index_path(root):
    return pathlib.Path(root) / "index.jsonl"


def append_index(root, rec):
    """One O_APPEND write: concurrent writers never interleave a line. Later
    lines win in read_index, so an append is also an update."""
    append_line(index_path(root), rec)


def append_line(path, rec):
    line = (json.dumps(rec, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, line)
    finally:
        os.close(fd)


def reindex(root):
    """Rebuild the index from the per-fit .json sidecars, which are the
    source of truth for FILED fits (in-place entries are kept as they are)."""
    recs = {r["fit_id"]: r for r in read_index(root).values() if not r.get("sha256")}
    for j in (pathlib.Path(root) / "fits").rglob("*.json"):
        r = json.loads(j.read_text())
        recs[r["fit_id"]] = r
    write_index(root, recs)
    return recs


def put(part_file, module, family, teacher, recipe=None, root=None, store_as=None):
    """File one module's fit from `part_file` into the store and index it.
    Called by every fitter right after it saves a fit. `store_as` files it
    under another name than the part keys it by (a dense family's fits are
    filed under the source checkpoint's spelling, whichever tool made them);
    the bytes are the part's. Returns the record."""
    root = pathlib.Path(root) if root else roots()[0]
    root.mkdir(parents=True, exist_ok=True)
    h, base = read_header(part_file)
    rec = describe(part_file, h, base, module)
    if store_as and store_as != module:
        rec.update(module=store_as, source_module=module)
    rec.update(family=family, teacher=teacher, recipe=recipe,
               source={"file": str(part_file), "run_dir": pathlib.Path(part_file).parent.name,
                       "multi_module": len(modules_in(h)) > 1},
               location=str(part_file))
    rec = file_fit(root, rec)
    append_index(root, rec)
    return rec


def read_index(root):
    p = index_path(root)
    out = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["fit_id"]] = r
    return out


def write_index(root, recs):
    write_text_atomic(index_path(root), "".join(
        json.dumps(r, sort_keys=True) + "\n"
        for r in sorted(recs.values(), key=lambda r: (
            r["family"], r["teacher"], r.get("layer") or -1,
            r["proj"], r["d"], r["K"], r["fit_id"]))))


def recipe_for(part_file, module):
    """geo-build's origins.json ledger, if the part's dir kept one."""
    op = pathlib.Path(part_file).parent / "origins.json"
    if op.exists():
        rec = json.loads(op.read_text()).get(pathlib.Path(part_file).name)
        if rec:
            return rec
    return None


def scan(paths, sig):
    """Yield one record per module fit found under `paths` (read-only)."""
    for top in paths:
        top = pathlib.Path(top)
        files = [top] if top.is_file() else sorted(top.rglob("*.safetensors"))
        for f in files:
            try:
                h, base = read_header(f)
            except Exception as e:                   # truncated / not safetensors
                yield {"_error": f"{f}: {e}"}
                continue
            for mod in modules_in(h):
                rec = describe(f, h, base, mod)
                rec["family"], rec["teacher"] = attribute(rec, sig)
                rec["recipe"] = recipe_for(f, mod)
                rec["source"] = {"file": str(f), "run_dir": f.parent.name,
                                 "multi_module": len(modules_in(h)) > 1}
                rec["location"] = str(f)
                yield rec


def file_fit(root, rec, move=False):
    """Write ONE module's fit into <root>'s canonical layout (split from a
    multi-module file if needed). Returns the updated record. Idempotent:
    an existing fit_id is verified, not rewritten."""
    root = pathlib.Path(root)
    rp = root / rel_path(rec)
    dst = rp.with_suffix(".safetensors")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src = pathlib.Path(rec["location"].split("#", 1)[0])
    if not dst.exists():
        h, base = read_header(src)
        # a fresh put() names the part's own key; a filed record's file is
        # keyed as the record (re-filing into another root)
        src_module = rec.get("source_module", rec["module"])
        if src_module + ".codebook" not in h:
            src_module = rec["module"]
        if src_module == rec["module"] and len(modules_in(h)) == 1 and \
                set(h) == {rec["module"] + s for s in VQ_SUFFIXES}:
            copy_atomic(src, dst)
        else:
            with atomic_path(dst) as tmp:     # the store is shared between boxes
                extract(src, h, base, src_module, tmp, as_module=rec["module"])
    h2, base2 = read_header(dst)
    again = describe(dst, h2, base2, rec["module"])
    if again["fit_id"] != rec["fit_id"]:
        raise RuntimeError(f"filed copy of {rec['module']} does not match its "
                           f"fit_id ({again['fit_id']} != {rec['fit_id']})")
    full = hashlib.sha256()
    with open(dst, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            full.update(blk)
    rec = {k: v for k, v in rec.items() if k != "source_module"}   # dst is keyed as rec
    rec = {**rec, "location": str(dst), "sha256": full.hexdigest(),
           "filed": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    write_text_atomic(rp.with_suffix(".json"), json.dumps(rec, indent=1, sort_keys=True))
    return rec


def extract(src, h, base, module, out, as_module=None):
    """Byte-exact slice of one module's three tensors into a new file, keyed
    `as_module` when given: a rename edits the header, never the tensor
    bytes, so nothing is evaluated (no lazy read to land on a GPU stream).
    A `__metadata__` in `h` (read_header(metadata=True)) is carried over."""
    new = as_module or module
    hdr, off, blobs = {}, 0, []
    if "__metadata__" in h:
        hdr["__metadata__"] = h["__metadata__"]
    with open(src, "rb") as f:
        for s in VQ_SUFFIXES:
            k = module + s
            a, b = h[k]["data_offsets"]
            f.seek(base + a)
            blobs.append(f.read(b - a))
            hdr[new + s] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"],
                      "data_offsets": [off, off + (b - a)]}
            off += b - a
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(out, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for bl in blobs:
            f.write(bl)


def query(recs, family=None, teacher=None, layers=None, proj=None,
          d=None, K=None, recipe_known=None):
    out = []
    for r in recs.values():
        if family and r["family"] != family:
            continue
        if teacher and teacher not in r["teacher"]:
            continue
        if layers is not None and r.get("layer") not in layers:
            continue
        if proj and r["proj"] != proj:
            continue
        if d and r["d"] != d or K and r["K"] != K:
            continue
        if recipe_known is not None and bool(r.get("recipe")) != recipe_known:
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r["family"], r["teacher"], r.get("layer") or -1,
                                      r["proj"], r["d"], r["K"]))
