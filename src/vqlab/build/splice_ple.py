"""Splice VQ PLE codes into the packed artifact.

Removes each ngram module's affine tensors (weight/scales/biases) from the
artifact, copies the PLE fit shards in ({key}.codes/.codebook/.vq_scales),
rewrites the index, and updates config: the per-path affine quantization
entries for those modules are DELETED (the loader must not construct
QuantizedEmbedding for weights that no longer exist) and a "vq_ple" block
records geometry + keys for the runtime patch to consume.
"""
import argparse
import json, pathlib, shutil
import sys
import mlx.core as mx

from vqlab.util.fs import GIB, read_json, write_json
from vqlab.core.artifacts.artifact import tensor_bytes, write_index


def main(argv=None) -> int:
    # Splicing is pure IO: lazy loads must never evaluate on the GPU stream —
    # over a network share that lands storage reads inside a Metal command buffer and the
    # watchdog kills it (a peer box, d8/K4096 assembly, 2026-08-29; fourth instance of
    # the class). The whole script runs on CPU.
    mx.set_default_device(mx.cpu)

    _ap = argparse.ArgumentParser()
    _ap.add_argument("--artifact", required=True)
    _ap.add_argument("--ple-fit", required=True)
    _a = _ap.parse_args(argv)
    ART = pathlib.Path(_a.artifact); PLE = pathlib.Path(_a.ple_fit)
    idx_p = ART / "model.safetensors.index.json"
    idx = read_json(idx_p); wm = idx["weight_map"]
    man = read_json(PLE / "ple_manifest.json")
    if not man.get("tensors"):
        raise SystemExit(f"REFUSED: {PLE / 'ple_manifest.json'} lists no tensors; "
                         "nothing to splice, nothing written")

    ngram_mods = {k.rsplit(".weight", 1)[0].replace("model.language_model.", "model.")
                  for k in man["tensors"]}
    # artifact keys use the sanitized mlx layout (model.layers...). Only the
    # tables this fit holds are dropped, so a partial fit (fit-ple --limit, a
    # queue preflight) leaves the rest affine and the build still loads; a
    # fitted table that names no artifact tensor is a mapping bug, refused.
    drop = [k for k in wm if any(k.startswith(m + ".") for m in ngram_mods)]
    unmatched = sorted(m for m in ngram_mods
                       if not any(k.startswith(m + ".") for k in drop))
    if unmatched:
        raise SystemExit(f"REFUSED: {len(unmatched)} fitted tables name no tensor in "
                         f"{idx_p}, e.g. {unmatched[0]}; nothing written")
    shards = sorted({wm[k] for k in drop})
    print(f"{len(drop)} affine tensors to remove across {len(shards)} shards")

    for sh in shards:
        data = mx.load(str(ART / sh))
        keep = {k: v for k, v in data.items() if k not in drop}
        if keep:
            # mx.load is LAZY: writing over the file the kept arrays still read
            # from corrupts both. Write a temp file, then swap.
            tmp = ART / sh.replace(".safetensors", ".tmp.safetensors")
            mx.save_safetensors(str(tmp), keep, metadata={"format": "mlx"})
            tmp.replace(ART / sh)
        else:
            (ART / sh).unlink()
        print(f"  {sh}: kept {len(keep)}/{len(data)}")
    for k in drop:
        del wm[k]

    added = 0
    for t, meta in man["tensors"].items():
        src_shard = meta["shard"]
        dst = ART / ("model-" + src_shard)
        if not dst.exists():
            shutil.copy(PLE / src_shard, dst)
        art_key = t.replace("model.language_model.", "model.")
        if art_key.endswith(".weight"):
            art_key = art_key[: -len(".weight")]   # module path, not tensor path
        for suf in (".codes", ".codebook", ".vq_scales"):
            wm[art_key + suf] = "model-" + src_shard
            added += 1
    # the fit shards carry keys under the SOURCE naming; rewrite them to match
    for src_shard in sorted({m["shard"] for m in man["tensors"].values()}):
        data = mx.load(str(ART / ("model-" + src_shard)))
        fixed = {k.replace("model.language_model.", "model.")
                  .replace(".weight.codes", ".codes")
                  .replace(".weight.codebook", ".codebook")
                  .replace(".weight.vq_scales", ".vq_scales"): v
                 for k, v in data.items()}
        if list(fixed) != list(data):
            tmp = ART / ("model-" + src_shard).replace(".safetensors", ".tmp.safetensors")
            mx.save_safetensors(str(tmp), fixed, metadata={"format": "mlx"})
            tmp.replace(ART / ("model-" + src_shard))
    print(f"added {added} vq tensors from {len(set(m['shard'] for m in man['tensors'].values()))} ple shards")

    tot = tensor_bytes(ART, wm.values())
    write_index(ART, wm, total_size=tot, metadata=idx.get("metadata"))

    cfg_p = ART / "config.json"; cfg = read_json(cfg_p)
    q = cfg.get("quantization", {})
    removed = [m for m in list(q) if m in ngram_mods]      # the fitted tables only
    for m in removed:
        del q[m]
    qc = cfg.get("quantization_config", {})
    for m in removed:
        qc.pop(m, None)
    cfg["vq_ple"] = {"geometry": man["geometry"],
                     "keys": sorted(k.replace("model.language_model.", "model.")
                                     .removesuffix(".weight")
                                    for k in man["tensors"]),
                     "shapes": {k.replace("model.language_model.", "model.")
                                 .removesuffix(".weight"): v["shape"]
                                for k, v in man["tensors"].items()}}
    write_json(cfg_p, cfg, indent=1)
    print(f"config: removed {len(removed)} affine entries, added vq_ple "
          f"({len(cfg['vq_ple']['keys'])} keys)")
    print(f"artifact now {tot / GIB:.1f} GiB of tensors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
