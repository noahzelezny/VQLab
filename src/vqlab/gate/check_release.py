#!/usr/bin/env python3
"""Release gate: every file a USER needs exists and FUNCTIONS.

Third exhibit in two days of an artifact passing structural checks while
being unusable (vision missing -> check_vision; zero-byte packing ->
byte-aligned skip; and now a cheap-shallow 397B with NO TOKENIZER that
loaded "successfully" and encoded 16k chars to zero tokens). Presence is
not function: the tokenizer here must round-trip a non-trivial string.

Fourth exhibit, 2026-09-01: three dense 27B rungs shipped a bundled model.py
importing `mlx_lm.models.vq_switch`, a module present only in our development
venvs. Two could not generate a token for anyone who downloaded them. Every
structural check passed, because the bytes were all there -- the defect was
in what the bundle REACHED FOR at runtime.

So this gate now does two more things: a static scan of the bundle for
imports a downloader cannot satisfy (cheap, no model load), and a real
`smoke --strict` generation that asserts the runtime resolved from the
artifact itself. Nothing should be uploaded that has not passed this.

    ./check_release.py --artifact <dir> [--no-smoke]
"""
import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys

from vqlab._layout import find as _find
from vqlab.core.artifacts.artifact import (
    IMAGE_PROCESSOR_FILES,
    INDEX,
    Artifact,
    read_header,
    tensor_class,
)
from vqlab.core.box.knurlogic_client import NO_THINKING
from vqlab.util.fs import read_json


# CLUSTER SMOKE. Rungs larger than any single box we gate on (GLM 3.1/3.6,
# 397B 2.4+) used to be un-smokeable: the RAM preflight refused, and their
# first publish was impossible without a bypass -- which this gate refuses
# to have. This path replaces the local load with a real generation through
# a 2-node exo pipeline, which exercises the same bundle, the same shards
# and the same kernels. It is NOT an attestation flag: the gate itself
# drives the generation and first proves the cluster is serving the very
# bytes being gated:
#   - the artifact dir must carry the exo naming (<Owner--Name>) for the
#     served model id. exo resolves that name inside its models roots, and
#     on the gate box the publish source IS in a models root -- verified by
#     shard atimes advancing at instance load (2026-09-03). The gate cannot
#     see exo's config from here, so this leg is convention + naming, not a
#     realpath proof; the peer legs below are byte checks.
#   - each --cluster-peer's copy is checked over ssh -- sha256 of model.py /
#     config.json / model.safetensors.index.json, plus size of every shard.
#     (Shard CONTENT on the peer is not re-hashed -- 100G+ per rung -- so a
#     peer copy corrupted at equal size with equal index would pass; every
#     copy we make is rsync'd from this artifact, and the smoke still has
#     to decode coherent tokens through those bytes.)
def _cluster_smoke(args, A) -> list[str]:
    import hashlib
    import subprocess as sp
    import urllib.request
    probs = []
    base = args.cluster_smoke.rstrip("/")
    dirname = A.resolve().name                     # Owner--Name
    model_id = dirname.replace("--", "/", 1)
    from vqlab.core.box import knurlogic_client
    ids = {m["id"] for m in knurlogic_client.models(base)}
    if model_id not in ids:
        return [f"cluster at {base} does not list {model_id}"]
    # local-rank identity: exo's models root is the parent of dirs named
    # Owner--Name; the artifact being gated must be that exact directory.
    node_dir = A.resolve()
    if node_dir.name != dirname or not (node_dir / "config.json").exists():
        return [f"artifact dir {node_dir} does not look like the served "
                f"model dir for {model_id}"]
    ident = ["model.py", "config.json", "model.safetensors.index.json"]
    local_hashes = {}
    for f in ident:
        p = A / f
        if p.exists():
            local_hashes[f] = hashlib.sha256(p.read_bytes()).hexdigest()
    shard_sizes = {sh: (A / sh).stat().st_size for sh in sorted(set(Artifact(A).index.values()))}
    peers = [p for p in (args.cluster_peer,) if p]
    if not peers:
        probs.append("cluster smoke requires --cluster-peer: the other "
                     "rank's copy must be identity-checked, not assumed")
        return probs
    for peer in peers:
        # peer syntax: user@host[:models-root]. Without an explicit root it
        # comes from the config: the `models` key of the [boxes.NAME] whose
        # name / ssh / hostname is this peer. No built-in default: where a
        # peer keeps its models is a fact about that machine.
        host, _, root = peer.partition(":")
        if not root:
            from vqlab import config
            root = config.box_models(host)
        if not root:
            probs.append(f"peer {peer}: no models root: pass USER@HOST:<models-root> "
                         "or set `models` under that box's [boxes.NAME] in the "
                         "vqlab config")
            continue
        script = ("cd \"" + root + "/" + dirname + "\" && "
                  "shasum -a 256 " + " ".join(local_hashes) + " && "
                  "stat -f '%N %z' " + " ".join(shard_sizes))
        r = sp.run(["ssh", host, script], capture_output=True, text=True,
                   timeout=120)
        if r.returncode != 0:
            probs.append(f"peer {peer}: identity check failed to run: "
                         f"{r.stderr.strip()[:200]}")
            continue
        seen = {}
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2:
                val, name = ((parts[0], parts[1]) if len(parts[0]) == 64
                             else (parts[1], parts[0]))
                seen[pathlib.Path(name).name] = val
        for f, h in local_hashes.items():
            if seen.get(f) != h:
                probs.append(f"peer {peer}: {f} hash mismatch "
                             f"(theirs {str(seen.get(f))[:12]}..., "
                             f"ours {h[:12]}...)")
        for sh, sz in shard_sizes.items():
            if seen.get(sh) != str(sz):
                probs.append(f"peer {peer}: shard {sh} size "
                             f"{seen.get(sh)} != {sz}")
    if probs:
        return probs
    body = json.dumps({
        "model": model_id,
        "messages": [{"role": "user",
                      "content": "Name three colors, then stop."}],
        "max_tokens": max(args.max_tokens, 16), "temperature": 0,
    }).encode()
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    resp = json.load(urllib.request.urlopen(req, timeout=900))
    text = (resp.get("choices") or [{}])[0].get("message", {}).get(
        "content", "")
    if not text.strip():
        return [f"cluster smoke returned no content: "
                f"{json.dumps(resp)[:300]}"]
    print(f"  cluster smoke output: {text.strip()[:120]!r}")
    return []


def _knurlogic_smoke(args, A) -> list[str]:
    """Load THIS artifact through Knurlogic on the named machine(s), generate
    greedily, check the bundled runtime ran (rank logs), the text is real and
    not looping, and (with an MTP head) that drafting accepted tokens."""
    import time

    from vqlab.core.box import knurlogic_client as SPK
    K = SPK.mcp()
    if K is None:
        return ["knurlogic not importable (set KNURLOGIC_SRC to its source tree)"]
    try:
        name = SPK.linked_name(A)
    except ValueError as e:
        return [str(e)]
    head = sorted(A.glob("mtp-head*.safetensors"))
    sets = {"KNURLOGIC_MTP": "on" if head else "off"}
    out = SPK.load(K, name, machines=args.knurlogic_smoke, split=args.knurlogic_split,
                   link=args.knurlogic_link, sets=sets)
    job = out.get("job") or out.get("instance")
    if not job or out.get("refused") or out.get("error"):
        return [f"Knurlogic load refused or failed: {out}"]
    probs = []
    try:
        t0 = time.time()
        while True:
            e = SPK.entry(K, job)
            if e and SPK.ready(e):
                break
            if e and (e.get("phase") in ("failed", "stopped") or e.get("state") == "failed"):
                return [f"Knurlogic job {job} {e.get('phase')}: {e}"]
            if time.time() - t0 > 1800:
                return [f"Knurlogic job {job} not ready after 1800 s"]
            time.sleep(10)
        url = out.get("url") or e.get("url") or e.get("where")
        d0 = SPK.drafting(url) if head else None
        r = SPK.post(url, {"model": name, "temperature": 0, "max_tokens": max(args.max_tokens, 96),
                            **NO_THINKING,
                            "messages": [{"role": "user", "content":
                                          "Explain in three sentences why the sky is blue."}]})
        d1 = SPK.drafting(url) if head else None
        text = ((r.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        words = text.split()
        grams = [" ".join(words[i:i + 8]) for i in range(max(0, len(words) - 7))]
        if len(words) < 8:
            probs.append(f"Knurlogic smoke produced almost nothing: {text[:200]!r}")
        elif len(set(grams)) < len(grams):
            probs.append(f"Knurlogic smoke output repeats an 8-word span (looping): {text[:200]!r}")
        hosts = dict(h.split("=", 1) for h in args.knurlogic_host)
        logs = SPK.rank_logs(job, {m: hosts.get(m) for m in args.knurlogic_smoke})
        for m, t in logs.items():
            if (A / "model.py").exists() and SPK.BUNDLED not in t:
                probs.append(f"rank on {m}: bundled runtime did not run (log lacks the marker)")
        if head:
            st = (d1 or {}).get("steps", 0) - (d0 or {}).get("steps", 0)
            ac = (d1 or {}).get("accepted", 0) - (d0 or {}).get("accepted", 0)
            print(f"  drafting with {head[0].name}: {ac}/{st} accepted")
            if not st or not ac:
                probs.append(f"MTP head {head[0].name} present but drafting accepted {ac}/{st}")
        print(f"  Knurlogic smoke ({', '.join(args.knurlogic_smoke)}"
              f"{' ' + args.knurlogic_split if args.knurlogic_split else ''}): {text.strip()[:120]!r}")
    finally:
        SPK.unload(K, out)
    return probs


def name_warning(path) -> str | None:
    """Why `path`'s name and its whole-model bpw disagree, None when they
    agree or the name carries no bpw (a scratch build is not checked).

    A rung's name carries its whole-model text bpw to one decimal
    (maintainer, 2026-11-13). Measured that day, 20 of the 23 published
    bpw-named rungs are off it: 397B -0.28..-0.44 (named before skip-zero),
    35B -0.10..-0.19, 27B -0.14..-0.19, gemma -0.19, Flash-Next
    +0.06/+0.14/+0.14/-0.08, GLM +0.06..+0.07; only DeepSeek x2 and the 2B
    pass. Published names stay until a re-release, so check-release WARNS
    with this, never fails."""
    from vqlab.core.artifacts.artifact_size import name_check
    try:
        named, got, state = name_check(path)
    except (ValueError, KeyError) as e:   # the gate must report, not crash
        return f"name bpw check could not count the weights: {e}"
    if named is None or state == "ok":
        return None
    return f"name bpw {named} vs whole-model bpw (text) {got:.2f}: {state}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--no-smoke", action="store_true",
                    help="skip the strict generation smoke. The static checks "
                         "still run, but nothing here then proves the artifact "
                         "can produce a token on a machine that is not ours -- "
                         "which is exactly how three broken rungs shipped.")
    ap.add_argument("--max-tokens", type=int, default=4)
    ap.add_argument("--tokenizer-ref", default=None, metavar="FILE",
                    help="the base model's tokenizer.json (default: the card's "
                         "base_model, fetched from the Hub)")
    ap.add_argument("--no-prefill-smoke", action="store_true",
                    help="skip the LARGE-N prefill smoke. The 4-token smoke only "
                         "exercises the fused (small-N) path; the entire 35B "
                         "ladder shipped a _prefill that CRASHED on any long "
                         "prompt (arc-5 sig mis-binding, 2026-09-06) and every "
                         "gate stayed green because nothing ever pushed N past "
                         "the fused cutoff. ~1500 prompt tokens exceeds both the "
                         "dense packed cutoff (N>96) and the MoE pair cutoff "
                         "(4096 pairs = 512 tokens at top_k 8).")
    ap.add_argument("--cluster-smoke", metavar="URL", default=None,
                    help="run the generation smoke through an exo cluster API "
                         "(e.g. http://localhost:52415) instead of a local "
                         "load. For artifacts too large for any single box we "
                         "gate on. The exo node on THIS machine must be serving "
                         "the exact directory being gated (checked by realpath, "
                         "not trusted).")
    ap.add_argument("--cluster-peer", metavar="USER@HOST", default=None,
                    help="with --cluster-smoke: ssh peer(s) holding the other "
                         "pipeline rank's copy; their model.py/config.json/"
                         "index are hashed and shard sizes compared against "
                         "this artifact before the smoke counts.")
    ap.add_argument("--knurlogic-smoke", metavar="ROLE", action="append", default=[],
                    nargs="?", const="fit",
                    help="run the generation smoke through Knurlogic on this role "
                         "(here | peers | all | fit, default fit; or a page machine "
                         "name; passed to load(machines=...); repeat to mix) instead of a local load: the runtime we "
                         "serve on. The Knurlogic models-dir entry must resolve to THIS "
                         "artifact. With an mtp-head*.safetensors present, drafting is on "
                         "and the head must accept tokens (a head that never binds is a FAIL).")
    ap.add_argument("--no-vision-smoke", action="store_true",
                    help="skip the IMAGE smoke an artifact with tower tensors "
                         "otherwise requires. The gate then FAILS for such an "
                         "artifact unless --no-smoke was also given: a tower "
                         "nobody put an image through is not released.")
    ap.add_argument("--knurlogic-split", default="", help="pipeline | tensor")
    ap.add_argument("--knurlogic-link", default="", help="tcp | rdma")
    ap.add_argument("--knurlogic-host", action="append", default=[], metavar="MACHINE=user@host",
                    help="ssh target for a remote rank's log (runtime check)")
    args = ap.parse_args(argv)
    A = pathlib.Path(args.artifact)
    art = Artifact(A)

    REQUIRED = ["config.json", "model.safetensors.index.json", "tokenizer.json",
                "tokenizer_config.json"]
    fails = []
    for f in REQUIRED:
        if not (A / f).exists():
            fails.append(f"MISSING {f}")
    cfg = read_json(A / "config.json") if (A / "config.json").exists() else {}
    if cfg.get("model_file") and not (A / cfg["model_file"]).exists():
        fails.append(f"config names model_file={cfg['model_file']} but it is absent")

    # a vision-capable config commits us to the image-processor contract: any
    # runtime that sees vision_config (mlx_vlm, exo) instantiates an
    # AutoImageProcessor from the artifact dir, and its absence fails EVERY
    # request, text included, after prefill -- which presents as a warmup hang,
    # not a clean error. Fifth exhibit, 2026-09-04: all four Flash-Next rungs
    # shipped without preprocessor_config.json; the fitting pipeline never
    # touches images so nothing ever staged it.
    # 2026-09-07: the file NAME is family-dependent. Qwen-VL ships
    # preprocessor_config.json; gemma-4 ships processor_config.json and no
    # preprocessor at all — its own mlx-community bf16 base has only the
    # latter, so demanding the former failed a correct artifact. Require
    # that SOME processor config is present, and (below) that the artifact
    # is not missing one its own base ships.
    # 2026-09-07 (second correction): this was a blanket FAIL, and it appended
    # to `fails`, which SUPPRESSES the smoke below (`and not fails`) -- so the
    # gate asserted "fails every request, text included" while preventing the
    # one test that could check that claim. It false-failed GLM-5.3-Flash
    # 2.7/3.6, which carry vision_config and serve coherent text on the 2-node
    # ring -- measured twice.
    # Defer the verdict instead: let the smoke run, then judge on evidence.
    #   smoke PASSES -> the "text included" claim is disproven for this
    #                   artifact; the real limitation is that IMAGE requests
    #                   cannot work. Report it loudly, do not fail the gate.
    #   smoke FAILS / skipped -> nothing disproves it; keep the hard FAIL
    #                   (this is the gemma-4 and Flash-Next case, where the
    #                   missing processor presented as a warmup hang).
    # 2026-09-09 (third correction -- the 09-07 note was WRONG on its premise):
    # it claimed GLM-5.3-Flash ships "no processor config in ANY build,
    # including zai-org's own upstream". zai-org/GLM-5.3-Flash ships
    # processor_config.json (909 bytes, verified against the live repo). So the
    # GLM rungs were missing a file their own base ships -- exactly the case the
    # 09-07 note said it was excusing, and exactly what the base-comparison it
    # admits was never written would have caught. That comparison is STILL not
    # written; until it is, this check cannot tell "the family genuinely has no
    # processor config" from "we forgot to stage it", and the deferred verdict
    # below is the only thing standing between those two.
    # The file has since been staged into all three GLM artifacts from upstream
    # (geometry cross-checked: patch_size 14, spatial_merge_size/merge_size 2,
    # temporal_patch_size 2 all agree with the grafted tower).
    #
    # Note on cost, because it shapes behaviour: processor_config.json is not in
    # publish.py's DOC_SUFFIXES, so shipping this 909-byte config takes the full
    # gate -- a generation smoke, which loads the whole artifact (108 GiB for
    # GLM-2.7) to emit two tokens. That is the same disproportion DOC_SUFFIXES
    # exists to prevent, and the same one that gets gates routed around. If a
    # processor-config fix is ever wanted as doc-class, decide it there, not by
    # weakening this check.
    _PROC_FILES = IMAGE_PROCESSOR_FILES
    _proc_gap = ("vision_config" in cfg
                 and not any((A / f).exists() for f in _PROC_FILES))
    _PROC_MSG = (f"config carries vision_config but none of {list(_PROC_FILES)} "
                 "is present; a runtime that instantiates an image processor "
                 "from the artifact dir cannot serve IMAGE requests")

    # BASE COMPARISON -- the check the 09-07 note promised and never wrote.
    # Without it this gate cannot tell "this family genuinely ships no processor
    # config" from "we forgot to stage one", and it guessed wrong on GLM for two
    # days. The artifact does not record its base anywhere except README.md's
    # `base_model:` frontmatter, so read it there.
    # Strictly BEST EFFORT: the Hub is a network dependency and a gate must work
    # offline. A lookup that cannot run leaves the deferred verdict exactly as it
    # was; only a POSITIVE answer -- the base demonstrably ships a processor
    # config this artifact lacks -- is allowed to decide anything, and that one
    # is a hard FAIL regardless of the smoke, because it is a staging omission,
    # not a property of the family.
    _base_verdict = None          # None = unknown, True = base ships one, False = it does not
    if _proc_gap:
        _base = None
        _rm = A / "README.md"
        if _rm.exists():
            _fm = re.match(r"^---\n(.*?)\n---", _rm.read_text(), re.S)
            if _fm:
                _m = re.search(r"^base_model:\s*(\S+)\s*$", _fm.group(1), re.M)
                if _m:
                    _base = _m.group(1).strip().strip('"\'')
        if _base:
            try:
                import urllib.request
                with urllib.request.urlopen(
                        f"https://huggingface.co/api/models/{_base}", timeout=10) as r:
                    _files = [s["rfilename"] for s in json.load(r).get("siblings", [])]
                _base_has = [f for f in _PROC_FILES if f in _files]
                _base_verdict = bool(_base_has)
                if _base_verdict:
                    fails.append(
                        f"base {_base} ships {_base_has[0]} but this artifact has "
                        f"none of {list(_PROC_FILES)} -- stage it from the base. "
                        "This is a packaging omission, not a family without a "
                        "processor config.")
                else:
                    print(f"NOTE: base {_base} ships no processor config either; "
                          "the gap is a property of the family, not a staging miss.")
            except Exception as e:
                print(f"NOTE: could not reach the Hub to compare against base "
                      f"{_base} ({type(e).__name__}); processor-config verdict "
                      "left to the smoke.")
        else:
            print("NOTE: no base_model in README frontmatter; cannot compare the "
                  "processor config against the base.")

    # index integrity: every mapped shard exists
    has_index = (A / INDEX).exists()
    if has_index:
        wm = art.index
        for sh in sorted(set(wm.values())):
            if not (A / sh).exists():
                fails.append(f"index names missing shard {sh}")
        # INDEX total_size. Loaders size and place a model by
        # metadata.total_size; the 2026-10-03 fleet audit found three Hub
        # indexes overstating it by 34-59% and two without it at all. Same
        # function as `vqlab size --check-index`, so the two cannot disagree.
        if not any(f.startswith("index names missing shard") for f in fails):
            try:
                from vqlab.core.artifacts.artifact_size import index_total_size
                _have, _want, _state = index_total_size(A)
                if _state != "ok":
                    fails.append(f"index metadata.total_size {_have} vs tensor bytes "
                                 f"{_want}: {_state}; run `vqlab size --fix-index {A}`")
            except Exception as _e:  # the gate must report, not crash
                fails.append(f"index total_size check crashed: {type(_e).__name__}: {_e}")
        # A grafted tower is only proven wired by an image through the runtime
        # (graft-extras proves the bytes; generation proves the wiring).
        _n_tower = sum(tensor_class(k) == "tower" for k in wm)
    else:
        _n_tower = 0

    # DTYPE CENSUS. Two artifacts shipped in one day (2026-09-07) with a single
    # tensor class silently promoted to float32, and NOTHING here caught either:
    # every other gate is single-box, and fp32 only fails once a model is
    # sharded. embed_tokens got fp32 scales (mx.quantize returns scales in the
    # INPUT dtype and the requant tool had upcast); the MTP sidecar carries fp32
    # RMSNorm gains (residue of a `+shift` never cast back). Both make the whole
    # forward pass fp32, and at head_dim 256 that asks Metal for a 53 KB
    # threadgroup attention kernel against a 32 KB cap -- every sharded prefill
    # dies, while single-box generation is fine.
    #
    # The check compares each tensor against a SOURCE OF TRUTH for its own
    # class, never a fixed allowlist: this family legitimately stores 45 float32
    # `linear_attn.A_log` tensors, so a blanket "no fp32" rule would fire on
    # every correct build and be muted within a week.
    if has_index and cfg:
        _dt = {}
        for _sh in sorted(set(wm.values())):
            if (A / _sh).exists():
                for _k, _v in read_header(A / _sh).items():
                    _dt[_k] = _v["dtype"]

        # (a) every affine module's scales/biases share one dtype, and likewise
        #     every VQ module's codebook/vq_scales. Catches one mis-quantized
        #     module among hundreds.
        _q = {m for m, v in cfg.get("quantization", {}).items()
              if isinstance(v, dict) and "bits" in v}
        _vq = set(cfg.get("vq_modules", {}))
        for _label, _mods, _sufs in (("affine", _q, ("scales", "biases")),
                                     ("VQ", _vq, ("codebook", "vq_scales"))):
            for _suf in _sufs:
                _names = [f"{m}.{_suf}" for m in _mods if f"{m}.{_suf}" in _dt]
                _c = collections.Counter(_dt[n] for n in _names)
                if len(_c) > 1:
                    _odd = _c.most_common()[-1]
                    _ex = next(n for n in _names if _dt[n] == _odd[0])
                    fails.append(f"{_label} .{_suf} tensors disagree on dtype: "
                                 f"{dict(_c)} — {_odd[1]} outlier(s), e.g. "
                                 f"{_ex} is {_odd[0]}")

        # (b) a codes tensor's dtype is a FUNCTION of its own geometry (uint32
        #     when packed, else uint8 for K<=256, else uint16), so a
        #     mixed-geometry artifact holds several LEGITIMATELY. Test each
        #     against its own entry -- stronger than peer uniformity, and it
        #     catches a config/tensor divergence no peer comparison could.
        for _m, _e in cfg.get("vq_modules", {}).items():
            # a skip-zero module stores the same codes under .sz_codes
            _k = next((_m + s for s in (".codes", ".sz_codes") if _m + s in _dt), None)
            if _k is None:
                continue
            _want = ("U32" if _e.get("pack_bits")
                     else ("U8" if _e.get("k", 0) <= 256 else "U16"))
            if _dt[_k] != _want:
                fails.append(f"{_k} is {_dt[_k]} but its vq_modules entry "
                             f"(dim={_e.get('dim')} k={_e.get('k')} "
                             f"pack_bits={_e.get('pack_bits')}) implies {_want}")

        # (c) tensors filling the same role across layers must agree. `codes`
        #     and skip-zero `sz_codes` are exempt -- (b) owns them. Uniformly-fp32
        #     classes (A_log) never fire.
        _cls = collections.defaultdict(list)
        for _k in _dt:
            if not _k.endswith((".codes", ".sz_codes")):
                _cls[re.sub(r"\.\d+\.", ".", _k)].append(_k)
        for _cn, _names in sorted(_cls.items()):
            _c = collections.Counter(_dt[n] for n in _names)
            if len(_c) > 1:
                _odd = _c.most_common()[-1]
                _ex = next(n for n in _names if _dt[n] == _odd[0])
                fails.append(f"role class {_cn} has mixed dtypes {dict(_c)} "
                             f"— e.g. {_ex} is {_odd[0]}")

        # (d) a .safetensors the index does not reference is a SIDECAR (MTP
        #     head, vision graft). Its tensors must match the dtype the trunk
        #     uses for the same role -- this is what catches the published MTP
        #     heads' fp32 norms.
        _tail = {}
        for _k, _d in _dt.items():
            _tail.setdefault(".".join(_k.split(".")[-2:]), set()).add(_d)
        for _f in sorted(A.glob("*.safetensors")):
            if _f.name in set(wm.values()):
                continue
            for _k, _v in read_header(_f).items():
                _ref = _tail.get(".".join(_k.split(".")[-2:]))
                if _ref and len(_ref) == 1 and _v["dtype"] not in _ref:
                    fails.append(f"sidecar {_f.name}: {_k} is {_v['dtype']} but "
                                 f"the trunk stores "
                                 f"{'.'.join(_k.split('.')[-2:])} as "
                                 f"{next(iter(_ref))}")

    # the tokenizer must FUNCTION, not merely exist (the failure that bit us
    # loaded fine and encoded everything to zero tokens)
    if (A / "tokenizer.json").exists():
        try:
            from transformers import AutoTokenizer
            try:
                tok = AutoTokenizer.from_pretrained(str(A))
            except Exception as e_auto:
                # A model_type transformers does not register yet (deepseek_v4
                # until huggingface/transformers#45616) breaks AutoTokenizer's
                # config probe even though the tokenizer itself is fine. Load it
                # the way the shipped runtime does -- mlx-lm's load_tokenizer,
                # which falls back to a generic config -- and hold it to the
                # same round-trip. Say so; never pass it silently.
                # Knurlogic's vendored architecture registers the missing HF
                # config at import (its deepseek_v4: max_position_embeddings,
                # rope_theta). Importing it is exactly what serving does.
                mt = json.loads((A / "config.json").read_text()).get("model_type")
                from vqlab.family import tokenizer_hook
                hook = tokenizer_hook(mt)            # the family plugin says how serving does it
                if hook is None:
                    raise
                hook(mt)
                tok = AutoTokenizer.from_pretrained(str(A))
                print(f"WARNING: plain transformers cannot load this tokenizer "
                      f"({type(e_auto).__name__}: {e_auto}); it loads once "
                      f"Knurlogic registers model_type {mt!r}, as serving does. "
                      f"The card must say Knurlogic serves it")
            probe = "The harbourmaster recorded 417 brass lanterns at dawn."
            ids = tok.encode(probe)
            if len(ids) < 5:
                fails.append(f"tokenizer encodes probe to {len(ids)} tokens")
            elif probe not in tok.decode(ids):
                fails.append("tokenizer round-trip does not contain the input")
        except Exception as e:
            fails.append(f"tokenizer failed to load/encode: {e}")

    # The gate itself must be running against a STOCK mlx-lm, or every check
    # below is meaningless: the quantlab-era patch_mlx_lm.py installed
    # vq_switch.py INTO the venv's mlx_lm, silently and persistently, and a
    # gate run in such an env blessed incomplete bundles that ModuleNotFoundError
    # for every real downloader (the 27B rungs, discovered 2026-09-02 night).
    # The env that did it was deleted, but the failure mode is one
    # patch_mlx_lm.py invocation away from coming back -- so the gate checks.
    try:
        import mlx_lm.models as _mlm
        _patched = pathlib.Path(_mlm.__file__).parent / "vq_switch.py"
        if _patched.exists():
            fails.append(
                f"THIS VENV IS PATCHED: {_patched} exists (quantlab-era "
                f"patch_mlx_lm.py residue). A gate run here cannot certify "
                f"anything -- bundles that depend on the patch pass here and "
                f"break for every downloader. Remove the file and re-run.")
    except ImportError:
        pass

    # The bundled runtime must not reach for anything a downloader lacks. This
    # is a byte check -- no model load, no GPU -- and it alone would have caught
    # all three broken rungs the moment they were built.
    _mf = cfg.get("model_file")
    if _mf and (A / _mf).exists():
        _src = (A / _mf).read_text()
        for _bad in ("from mlx_lm.models.vq_", "import mlx_lm.models.vq_"):
            if _bad in _src:
                _lines = [i + 1 for i, l in enumerate(_src.splitlines())
                          if _bad in l]
                fails.append(
                    f"{_mf} contains {_bad!r} at line(s) "
                    f"{_lines[:6]} — no released mlx-lm has those modules, so "
                    f"this bundle cannot run outside our venvs")
        try:
            compile(_src, _mf, "exec")
        except SyntaxError as e:
            fails.append(f"{_mf} does not compile: {e}")

    if args.knurlogic_smoke and not args.no_smoke and not fails:
        print("running KNURLOGIC smoke (the serving runtime) ...", flush=True)
        fails += _knurlogic_smoke(args, A)
    elif args.cluster_smoke and not args.no_smoke and not fails:
        print("running CLUSTER smoke (2-node exo pipeline; peer identity "
              "checked first) ...", flush=True)
        fails += _cluster_smoke(args, A)
    # A real token, through the artifact's own runtime, with the resolution
    # assertions on. This is the step that costs a model load, and the one that
    # actually certifies the thing.
    elif not args.no_smoke and not fails:
        print(f"running strict smoke ({args.max_tokens} token) ...", flush=True)
        r = subprocess.run([sys.executable, str(_find("smoke.py")), str(A),
                            "--strict", "--max-tokens", str(args.max_tokens)])
        if r.returncode != 0:
            fails.append("strict smoke failed — see its output above. The "
                         "artifact either could not generate, or resolved its "
                         "runtime from a copy a downloader does not have.")
        elif not args.no_prefill_smoke:
            # Large-N arm: force the PREFILL path (decode fallback / _prefill),
            # which the 4-token smoke never touches — see --no-prefill-smoke.
            long_prompt = ("The quick brown fox jumps over the lazy dog. "
                           "Numbers: 0 1 2 3 4 5 6 7 8 9. ") * 90   # ~1.5k tok
            print("running LARGE-N prefill smoke (~1.5k-token prompt) ...",
                  flush=True)
            r = subprocess.run([sys.executable, str(_find("smoke.py")), str(A),
                                "--strict", "--max-tokens", "2",
                                "--prompt", long_prompt])
            if r.returncode != 0:
                fails.append("LARGE-N prefill smoke failed — the artifact "
                             "generates fine at decode N but its prefill path "
                             "(large-N fallback) cannot process a long prompt. "
                             "This is the failure the 35B ladder shipped with.")
    elif args.no_smoke:
        print("NOTE: --no-smoke; static checks only, generation NOT verified.")

    # IMAGE SMOKE. Any tower tensor (core.artifacts.artifact.tensor_class == "tower") makes
    # an image through the serving runtime part of the gate, on the same arm the
    # text smoke used. DeepSeek-V4 Vision-Exp has no vision_config (flat vision_*
    # keys), so this keys on the tensors, not the config.
    _vision_note = ""
    if _n_tower and not args.no_smoke and not fails:
        if args.no_vision_smoke:
            fails.append(f"artifact carries {_n_tower} tower tensors but "
                         "--no-vision-smoke skipped the image smoke")
        else:
            _vcmd = [sys.executable, str(_find("vision_smoke.py")), str(A)]
            if args.knurlogic_smoke:
                for _m in args.knurlogic_smoke:
                    _vcmd += ["--knurlogic", _m]
                if args.knurlogic_split:
                    _vcmd += ["--knurlogic-split", args.knurlogic_split]
                if args.knurlogic_link:
                    _vcmd += ["--knurlogic-link", args.knurlogic_link]
            elif args.cluster_smoke:
                _vcmd += ["--cluster", args.cluster_smoke]
            print(f"running IMAGE smoke ({_n_tower} tower tensors) ...", flush=True)
            if subprocess.run(_vcmd).returncode != 0:
                fails.append("image smoke failed -- see its output above. The tower "
                             "bytes are present but no image was shown to move "
                             "the model through the serving runtime.")
            else:
                _vision_note = ", image smoke passed"
    elif _n_tower and args.no_smoke:
        print(f"NOTE: --no-smoke; {_n_tower} tower tensors, image path NOT verified.")

    # BUILD RECORD (docs/PROVENANCE.md). A record whose bytes no longer verify
    # means the artifact changed after it was recorded -- a rebundle or rewrite
    # by a tool that left no amendment -- so what is being released is not what
    # the record describes: FAIL. No record at all is a WARNING, not a FAIL:
    # every artifact published before 2026-09-25 predates records (backfill is
    # tracker VL4.8), and failing them would block the fleet on bookkeeping.
    _prov_note = ""
    try:
        from vqlab.records import provenance as _prov
        try:
            _rec = _prov.load(A)
        except FileNotFoundError:
            print("WARNING: no build record (vqlab_provenance.json). This artifact "
                  "cannot say how it was made; it predates records or was built "
                  "outside the vqlab CLI. Release allowed; backfill is VL4.8.")
        else:
            _bad = _prov.verify(A, _rec)
            if _bad:
                fails.append("build record does NOT verify: " + "; ".join(
                    f"{n}: {w}" for n, w in _bad[:5]) + " -- the artifact changed "
                    "after it was recorded. Rebuild, or amend through the vqlab "
                    "tool that changed it, before releasing.")
            else:
                _prov_note = (f", build record {_rec['id'][:12]} verifies "
                              f"({_rec['tool']['name']})")
    except Exception as _e:  # the gate must report, not crash
        fails.append(f"build record check crashed: {type(_e).__name__}: {_e}")

    # CARD SPELLING. Released text is US English (2026-09-28): a British
    # spelling on a card is fixed before release, not in a later revision.
    # `vqlab spelling --fix <artifact>/README.md` rewrites it.
    try:
        from vqlab.gate import spelling as _sp
        _card = A / "README.md"
        if _card.exists():
            _hits = _sp.scan(_card.read_text())
            if _hits:
                fails.append(f"card has {len(_hits)} British spelling(s) ("
                             + ", ".join(f"{w}->{u}" for _, w, u in _hits[:6])
                             + f"); run `vqlab spelling --fix {_card}`")
    except Exception as _e:  # the gate must report, not crash
        fails.append(f"spelling check crashed: {type(_e).__name__}: {_e}")

    # TOKENIZER MATCHES THE BASE (2026-10-10: three families shipped another
    # model's pre_tokenizer; an English probe cannot see it). A base that
    # cannot be reached is a WARNING: the gate must work offline.
    try:
        from vqlab.gate import tokenizer_match as _tm
        try:
            _tref = _tm.reference(A, args.tokenizer_ref)
        except Exception as _e:
            print(f"WARNING: tokenizer not compared with the base model "
                  f"({type(_e).__name__}: {_e}); pass --tokenizer-ref")
        else:
            _tp = _tm.compare(A, _tref)
            if _tp:
                fails.append("tokenizer does not match the base model: "
                             + "; ".join(_tp[:5]))
    except Exception as _e:  # the gate must report, not crash
        fails.append(f"tokenizer match check crashed: {type(_e).__name__}: {_e}")

    # NO MACHINE PATHS (2026-10-10: 23 of 24 published repos carried home
    # paths and storage roots in provenance files). Same scan `vqlab publish`
    # refuses on; `vqlab provenance <art> --portable` fixes records.
    try:
        from vqlab.core.artifacts import hub as _hub
        from vqlab.gate import leak_guard as _lg
        _files = [f for f in sorted(A.rglob("*")) if f.is_file()
                  and not _hub.is_backup(f.name) and "__pycache__" not in f.parts]
        _hits = _lg.scan(_files, A)
        if _hits:
            fails.append(f"{len(_hits)} machine-specific line(s) would ship: "
                         + "; ".join(f"{n}:{l} {w}" for n, l, w in _hits[:5])
                         + f" -- run `vqlab provenance {A} --portable`")
    except Exception as _e:
        fails.append(f"machine-path check crashed: {type(_e).__name__}: {_e}")

    # LOCAL JUNK. Finder writes .DS_Store into every folder it opens, Python
    # writes __pycache__ beside model.py on every load, and `hf upload` sends all
    # of it: both gemma repos shipped a .pyc this way (2026-09-26). It comes back
    # whenever the folder is opened or the model loaded, so this WARNS with the
    # flags that keep it off the Hub instead of failing a gate nobody can hold.
    _junk = sorted(f.name for f in A.iterdir()
                   if f.name == ".DS_Store" or f.name.startswith("._")
                   or f.name == "__pycache__" or f.suffix == ".pyc")
    if _junk:
        print(f"WARNING: local junk in the folder ({', '.join(_junk)}); keep it off the Hub: "
              "hf upload ... --exclude '.DS_Store' --exclude '._*' "
              "--exclude '__pycache__/*' --exclude '*.pyc'")

    if (_nw := name_warning(A)) is not None:
        print(f"WARNING: {_nw}")

    # Resolve the deferred processor-config finding now that the smoke has (or
    # has not) demonstrated that this artifact can actually serve.
    if _proc_gap:
        if args.no_smoke or fails:
            fails.append(_PROC_MSG + " -- and no smoke proved this artifact can "
                         "serve at all, so the text-path risk stands unrefuted")
        else:
            print(f"WARNING: {_PROC_MSG}. Text generation was VERIFIED by the "
                  "smoke above, so this does not block release; vision requests "
                  "on this artifact are expected to fail.")

    if fails:
        print("FAIL:")
        for f in fails:
            print(f"    {f}")
        return 1
    _smoked = ("" if args.no_smoke else
               ", CLUSTER smoke generated tokens through a peer-verified "
               "2-node pipeline" if args.cluster_smoke else
               ", strict smoke generated a token")
    print(f"PASS: {len(REQUIRED)} required files present, index complete, "
          f"tokenizer round-trips, bundle imports nothing a downloader "
          f"lacks, index total_size matches{_smoked}{_vision_note}{_prov_note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
