# FINDINGS — settled laws, dead ends, and design rules

**Read this BEFORE proposing an experiment.** If your idea re-tests a law or
re-opens a retraction, cite new evidence or drop it. EXPERIMENTS.md is the
chronological lab notebook (E-numbers); this file is the distillation. Keep it
under ~150 lines; when you add a law, delete anything it supersedes.
Last updated: 2026-12-02 (through E147, plus F-entries to F252 from the
lab's findings log; each added item cites its F-number). The F-numbered
record behind it is kept outside this repo; this file carries its
conclusions only.

## I. Settled laws (each has survived at least one attempt to kill it)

1. **Quality tracks total bytes; packaging washes across K at d4.**
   Measured within the d4 family (E84, one instrument): KL 214.5 -> 85.5 ->
   68.5 -> 56.4 as bpw rises 2.00 -> 3.25, with the expected flattening at
   high K. Whether it also washes ACROSS d is UNSETTLED — the evidence that
   said otherwise was contaminated (E85). Rate (log2(K)/d) prices the bytes;
   whether it predicts the damage across d is untested.
   [E45, E50, E78, E84; E82 void]

2. **Position law: early layers tolerate cheap bits; enrichment pays only in
   the back of the network; knee ≈ layer 30 (of 60, affine) / L10 (VQ
   shallow-harvest).** Established in the affine era (tail30), re-confirmed in
   VQ clothing (cheap-shallow). It TRANSFERS across quantization families.
   Do not rediscover it a third time. [E12, E25, tail-ladder, E74/E78/E79]

3. **Escape the cheapest width broadly before enriching narrowly.** Under a
   byte budget, maximize non-cheapest layers; never buy the expensive width
   while any layer sits at the floor. Flat allocation at the target width is
   provably optimal at its size for 2/3/4-bit affine. [tail-ladder E-record]

4. **Harvest cost falls ~10x as base richness rises.** Taking shallow bits
   back costs 0.03 ppl/GiB off a K128 base, 0.003 off K256. It is NEVER free
   and never a quality win at a flat rung's own size — its value is hitting
   sizes BETWEEN flat rungs at ~2x the byte-efficiency of stepping down.
   [E78, E79 addendum; E80 tests the K2048 end tonight]

5. **Size model (6 hits + 1 in-band, 0 misses; stamped through E92/E93 post-graft, 08-21):**
   STAMP EVERY DATA POINT pre-graft or post-graft — the vision tower is a
   fixed 912,020,960 bytes (0.849 GiB, byte-identical across grafted
   artifacts) and historic points are all POST-graft; mixing the two is a
   units mismatch that briefly presented as a "flat-geometry bias" (n=2,
   killed by a 2-minute header read). Original form:
   `new_size = base_size − 1.87 GiB × shallow_bits_harvested` (397B; shallow
   region L0-9 = 1.87 GiB/bit, body L10-56 = 8.81 GiB/bit). Price a rung
   before fitting it. [E74 addendum, E78]

6. **Fit error ≠ output damage.** Weight-space relerr does not rank output
   quality across geometries or surfaces (e4b MLPs had excellent relerr and
   failed; embeddings the reverse). Only KL/ppl on the assembled model counts.
   [E55, E69, E76]

7. **Data-free k-means VQ is competitive with calibrated affine at matched
   size on MoE experts** — the core method claim, held on two families, and
   the reason our 100.9 GiB beats spicy2.6's larger artifact. [shipped rungs]

8. **Operational sweet spot: d4/K256.** NOTE: healthy relerr ranges SCALE
   WITH K — K2048-class fits sit ~0.19, K256-class ~0.31, K128 ~0.46. An
   abort threshold tuned at one K is wrong at another (0.35 would have
   killed the healthy E92 K256 refit; peer near-miss 08-21). Set
   --relerr-abort per geometry, not from this file's K2048-era numbers. Byte-aligned uint8 codes (zero unpack
   tax — the only rung that pays none), threadgroup-sized codebook, ~40 min
   fits at 397B, won both corpora at its size. Leave it only when the size
   budget forces you. K>256 costs uint16 + pack tax + ~6x fit time. [E71-79]

9. **Decode speed is a wash across all measured geometries; prefill is where
   geometry shows** (non-byte-aligned code widths pay bit-extraction: −8%
   measured at 6-bit). [E70, E71 speed rows — artifact-vs-artifact, unaffected
   by the E79 retraction]

10. **d4 beats d2 at matched information rate — measured, modest.** Clean
    pair (E87), both arms fit on the 96 GB box from one bf16 source, both outlier-gated
    before scoring, same instrument: at 2.00 bpw, d4-K256 = KL 210.7 /
    80.05% top-1 vs d2-K16 = 239.9 / 78.43%. **d4 wins by ~12% KL, NOT the
    3.3x that E82's corrupt arm produced (overstated ~25x).** Scope: one
    pair, at a bpw that forces d2 to a coarse K16 — a 2.5 bpw pair would
    test generality. Sizes are IDENTICAL when packed (13.83 GiB both); the
    21.3 GiB d2 figure is uint8 padding only. "Raise K first" = a measured
    preference, not a landslide. [E87 + correction; E82 void per E85]
    **SECOND PAIR, 08-22 (E130) — the scope note above is SATISFIED and d4
    wins again.** An exact rate twin at 3.00 bpw, both packed and measured,
    5 MB apart:

        arm            size GiB    KL mnats    ppl      top-1
        d2/K64          11.604      93.887    5.3494   85.73%
        d4/K4096        11.609      85.823    5.2292   86.05%

    d4 by 8.6% KL and CONSISTENTLY — no 6c inversion, all three metrics agree.
    Both margins clear the floor (KL 3.9x, ppl 2.7x), which is INHERITED from
    d2/K256 and labelled so per III.12. Two independent bands (2.00, 3.00),
    same direction, ~12% and ~8.6%. Still a preference, not a landslide —
    **and now BOUNDED: d4's rate CEILING is 4.00 bpw even at K65536 (16-bit
    index over 4 weights), so a d4 advantage is an R1/R2 lever and can NEVER
    be an R3 one.** [E130]

11. **At LOW K, a better-fitting codebook can be a WORSE model — because
    k-means trades the tail for the bulk.** Measured on a matched K256 pair
    (identical size, identical geometry, only the fitter differs): the newer
    fit has lower mean relerr on all three projections and scores WORSE
    end-to-end (2.8057 vs 2.7655). Bucketing error by |w| percentile shows a
    monotonic crossover — better on the bottom 90% of weights, worse on the
    top 1%, consistent across layers:

        |w| 0-50  -0.0115 | 50-90 -0.0011 | 90-99 +0.0001 | 99-99.9 +0.0057 | 99.9-100 +0.0112

    k-means minimizes AVERAGE distortion, so when centroids are scarce it packs
    them into the dense middle and abandons the rare large-magnitude weights
    that dominate output. At K=2048/K=8192 there are enough centroids for both,
    so the same fitter change is a clean WIN. **This is why the 08-18 fitter
    change helps at large K and hurts at small K** — it is not a bug, it is the
    stated objective meeting a metric that weights the tail far more heavily.
    [E101, E102]

12. **Mean relerr is a BULK statistic and is the wrong gate at low K.** It is
    dominated by the 90% of weights that do not matter much, so it reports the
    bulk/tail trade above as an improvement. At low K it is not merely blind to
    output damage (E98: identical relerr, 6% KL apart) — it is
    ANTI-CORRELATED (E101). A tail-aware statistic (normalized error in the
    99-100th |w| percentile) would have flagged the bad artifact before
    scoring. Any fitter-tuning loop that reads reconstruction error will pick
    the worse artifact, confidently. [E98, E101, E102]

13. **The ++ SEEDING PENALTY IS DEPTH-STRUCTURED, and profiling it is a
    first-pass job for any new family.** 36 tensors on the 397B, init as the
    only variable: below L15 k-means++ is uniformly BETTER (L00 gate/up by
    -0.11/-0.13); from L20 on it sells the tail on 18 of 24 body tensors and
    is better on zero. Body `down_proj` is 8/8. Because the body is
    8.81 GiB/bit against shallow's 1.87, a body-only penalty IS an artifact
    penalty — which is why the K256 refit lost while K2048/K8192 won. Mean
    relerr across those body tensors moves -0.00033, so the gate sees nothing.
    **Run `vqlab probe-init`, `plan/init_sweep.py` on a new family BEFORE fitting anything** —
    see PROCESS.md. [E107, E108, E109]

14. **THE AFFINE FRONTIER PASSES ABOVE THE VQ FRONTIER BY 6.0 bpw — the
    crossover is bracketed 4.5-6.0 ON THE DENSE 27B, and 5.0-6.0 ON THE 35B
    MoE.** Below 4.5 the VQ win is measured on three families. **UPDATED
    2026-08-25:** the original text said "the upper bracket is one model and
    the MoEs have not been tested there." E141 (128 GB box) bracketed the 35B MoE at
    5.0-6.0 — the same band, both architectures — so this law is no longer
    dense-only. One instrument, all sizes MEASURED PACKED and **PRE-GRAFT
    (text-only)**; LEDGER's 08-24 entry restates every 27B size +0.8582 GiB
    on the with-tower basis the paper uses. The table below is internally
    consistent on ONE basis; do not compare its numbers against with-tower
    sizes without adding the offset.

        rung             size GiB   bpw    KL mnats    ppl      top-1
        q3                10.963      -    187.765       -         -
        E130 d2/K64       11.604    3.00     93.887   5.3494   85.73%
        E124 d2/K256      13.596    4.00     40.327       -     90.10%
        q4                14.094    4.00     45.842   5.2055   89.82%
        E142-27B d2/K512  14.592    4.50     32.810   5.1617   90.84%
        E128C d2/K4096    17.583    6.00     26.709   5.2417   91.66%
        q6                20.355    6.00      3.710   5.2603   96.75%
        q8  (RETRACTED)   26.341    8.00      1.641       -         -
        q8  (E144 rebuild) 26.617    8.00      1.254       -     98.54%

    BELOW: E124 beats q4 on KL at LESS than q4's size; E126 beats q4;
    d2/K64 halves q3's KL for +0.64 GiB.

    **TWO ROWS CORRECTED 2026-08-25.** (a) The original q8 row was NOT an
    8-bit build — E144 found a 4-bit base with 402 overrides, so 26.341/1.641
    measured something else and is kept only to mark the retraction; use the
    E144 rebuild. The bracket itself is derived from q4 and q6, both clean,
    so it is UNAFFECTED. (b) The d2/K512 row was E126's unseeded draw; the
    adopted artifact is E142-27B arm 2 (seeded, seed 1234, identical size).
    ABOVE: **q6 beats the best VQ rung by 7.2x on KL and 5.1 points on top-1
    FOR 2.77 GiB MORE.** Keep that size clause welded to the headline
    wherever this law is quoted: E128C is NOT dominated — it is smaller. The
    precise form is that the affine FRONTIER passes above the VQ frontier,
    not that q6 beats E128C outright. E128C's nominal 0.0186 ppl edge is
    inside an inherited 0.0447 floor and cannot offset a 7.2x KL gap.
    **Consequence: this method's regime is the LOW-bpw end and it ends before
    6 bpw.** It is also why R3 was unreachable (E128 run C): at 6.0 bpw affine
    is already within 2.07 mnats of q8 while VQ sits at 26.709, and the
    measured d2 slope FLATTENS (x0.673/bpw over 4.00-4.50, only x0.868 over
    4.50-6.00). Two independent routes to the same wall. [E133, E126, E124,
    E128C]

### Added 2026-11-10 (findings log F95-F223)

- **Allocation is ranked by the trajectory JUMP, and single-layer KL deltas
  compose.** `layer-leverage`'s jump column beat both analogy and
  `local_rel` at matched bytes (prose -2.11%, literary -2.87%) [F95].
  Leave-one-out / add-one KL arms predict a composition to ~1 mnat, so a
  rung's mix is chosen in hours with no new fits [F118].
- **Allocation is RUNG-local as well as family-local.** On Flash-Next the
  3.2's best layer is the 4.4's worst and the top-5 sets do not overlap; a
  seed-2 refit confirms it is the layer, not the fit [F119]. Never carry a
  measured mix from one rung to another.
- **Codebook ENTRY precision is not expressiveness.** int8 entries halve the
  table and move KL 0.08-0.32 mnats (|t| <= 1.0); q4 is detectable [F123].
  One codebook shared across experts is right: expert subvector
  distributions are homogeneous [F65].
- **Doubling K is not a uniform buy per corpus** (27B d2 K256 vs K512:
  literary -27.9%, code -20.3%, prose +10.4%), so I.1 holds in aggregate, not
  per corpus [F141].
- **Measured v2 mixes beat the uniform rung at equal bytes.** 397B mix
  (d4-K128 L0-21, d4-K256 L22-59, 8-bit non-experts) vs the published
  VQ-2.4 at 95.7 GiB: code -5.7%, literary -17.1%, prose no difference [F208].
- **Against a GRADIENT-TUNED affine comparator the 35B VQ rungs lose.**
  mlx-community's 4-bit DWQ beats the same-size VQ-4.6 on every corpus (KL
  +26..+59% for VQ) [F210]; on an 8-bit skeleton a d2-K512 rung beats it at
  23 vs 19 GiB [F212]. So "VQ beats affine at matched bytes" is a claim
  about the comparators measured, not about gradient-tuned affine. (On the
  397B every uniform VQ rung beats a 2.6-bit affine comparator on KL and
  top-1, on our instrument [F170].)
- **Rotation (randomized Hadamard, QuaRot R1) hurts d4-K256 experts** on
  every corpus (+3.9..+29.9% KL), as E32 found for affine [F211].
- **Distillation: the affine SKELETON is the lever, not the codebooks.**
  Training codebooks+scales recovers 1-13% of KL on the 35B; training only
  the skeleton recovers 13-28% [F214]. On the 397B VQ-2.2 skeleton-only
  training is the most stable gain measured (-9.3..-12.9% KL, |t| >= 9, same
  bytes) but recovers a smaller share than on the 35B [F219]. Held-out KL to
  a teacher is not the stop rule for behaviour distillation: snapshots that
  cut KL 40-49% lost task ability until the student adopted the teacher's
  register [F217].
- **Active-expert count is a speed dial, downward only.** 397B 2.2:
  top_k 12-14 buys nothing measurable and costs 5-8% decode; top_k 8 is
  1.09x decode at no measurable task cost; top_k 6 is 1.18x but +12..+39% KL
  [F222].
- **Speed vs affine (latest runtime):** VQ beats 8-bit affine decode on the
  dense 27B (x1.23-1.31) and decodes at 0.64-0.89x of affine on every MoE
  family [F190]. Decode is not bandwidth-bound: ~44% of a fatter rung's
  marginal cost is bytes [F152], and Flash's hyper-connections are 44% of
  its decode for 13% of the bytes [F131].
- **Dead-row skip (skip-zero) is free where the teacher has dead rows**:
  397B 2.4 -10.8% on disk, -11.1% resident, KL SAME on all corpora; on the
  35B it is bit-identical [F175, F176, F178].

### Added 2026-11-25 (findings log F229-F251)

These extend laws above with new cases; none is a new law.

- **Distillation: codebooks stay the weak lever.** VQCD of the 27B VQ-3.9
  (codebooks + scales) took five chained runs, about 1,500 steps, to cut KL
  10.9 / 5.1 / 6.1% (code / literary / prose), and the exported artifact
  re-scores to the same numbers [F235, F244]. On Flash-Next VQ-2.1's experts
  120 steps moved one corpus (prose -0.45%, t -2.9) and nothing else [F237].
  It does not rescue a rung that is too small: 200 steps took 9 / 3 / 9% off
  a 27B with every MLP at d4-K256, which sits 91 / 714 / 212 mnats above
  the 3.9 [F234]. One seed each.
- **Allocation does not transfer to a fine-tune either.** Ornith-1.5-397B's
  jump-ranked layers differ from Qwen3.5-397B's promoted set in 8 of 14, on
  the same architecture and recipe (prediction: at least a quarter) [F247].
- **Dead rows survive a fine-tune.** Skip-zero packing removes 11.3% and
  11.1% of text bytes from two Ornith-1.5-397B VQ-2.2 builds, against 10.8%
  on Qwen's 2.4; the packed builds are byte-checked against the unpacked
  ones (`sz-check`), not re-scored [F245, F248].

## II. Retracted / false leads — do NOT re-chase without new evidence

- **"Cheap-shallow beats the rung above it" — FALSE.** Root cause: E71 used a
  PROXY score (2.8197) as the shipped-2.4 column; the real 2.4 wins both
  corpora. The ladder is monotone in size. Every mechanism built on the
  anomaly (low-bit lever, floors, "shallow bits are wasted") is retracted
  with it. [E79]
- **"VQ beats 8-bit affine on embeddings" (e4b) — CONFOUNDED.** The KL win
  came from an accidental fp32 path (missing dtype cast), not the codebook.
  Fair test (affine given the same path) not yet run. [E76]
- **Fused row-gather GEMM prefill lever — DOES NOT EXIST.** MLX already fuses
  it; recoverable ≈ 0. The stale header note is the trap. [E52]
- **Byte-aligned packing — pure loss.** bits%8==0 saves 0 bytes, cost 37%
  decode. Packers now skip it. [E70]
- **The published e4b prefill −21% — instrument artifact** (21-token prompt,
  n=1). Real: −11% prefill, −17% decode. [E76]
- **Additive VQ (2×K128 expanded to K16384) — FALSIFIED.** Worse than a true
  K16384 rung (code +2% KL) and it would need a new kernel. [F172]
- **G-aware code re-selection under the KL gate — FALSIFIED.** Looked like a
  win on a lab rung (F171); the pre-registered repeat on the published 35B-3.4
  made code worse. F78 stands. [F174, corrects F171]
- **Kernel arms measured dead (2026-09-29, all bit-exact, all removed):**
  subgroup-per-row walk decode (−16%: the shuffles that keep the fma chain
  exact cost more than coalescing buys), gemmseg2 phase-1 walker, wtT bank
  padding, 2×2 simdgroup tiling, double-buffered tiles (prefill 0.978).
  Fused dequant-in-GEMM prefill is not a lead: gemmseg2 already is one.
  [F179, F181, F182]
- **Hot-prefix threadgroup codebook for big K — DEAD.** Code usage is near
  flat (top entries that fit cover 56–68% at d4 K8192, 32–37% at K16384,
  7–33% at d8 K16384), so most reads stay in device memory. The big-K lever
  was code extraction (the bit-walker), not codebook placement. [F182]
- **simd_shuffle-resident codebook — ceiling ~0.** F58 arm 2 already deleted
  the gather at no gain. [F58, F179]

- **Activation-aware code re-selection — closed on the 397B too.** An
  independent replication of F174 on the 397B VQ-2.2: lower weight-space
  objective, higher KL (pooled Grams code +4.2%, per-expert +8.9..+20.6%).
  Law I.6 again; do not re-chase without a held-out objective that tracks KL
  [F218].
- **Straight-through code switching (`vq-latent`)** learns faster but
  plateaus and regresses on prose while frozen codes keep improving [F216].
- **"ppl is junk" — overstated.** ppl ranks correctly unless the rungs
  undershoot the teacher's own perplexity, where it inverts [F125]. KL stays
  the gate (F118); ppl is printed with its sign.

- **DSpark block drafting on the 35B (qwen3_5_moe) loses to its own
  one-token MTP head, and to plain decoding when forced.** 12 held-out agent
  requests, sampled, 3 repeats: plain 50.9 tok/s, MTP 62.3-63.2, block
  drafting as served 50.1 (it barely drafts), forced 8-wide 13.4. A drafter
  trained on 6.6M tokens accepts 1.07 per step live; matching MTP at this
  trunk's step cost needs about 3. Do not re-chase without a verify forward
  that is cheap at 5 tokens and wider (IV) AND a head near 3 accepted per
  step
  [F251].
- **ARM ASTC texture compression for weights.** On one 2B MLP layer, weight
  error 0.19 at 3.8 bpw against VQ d2-K256's 0.085 at 4.25, and 0.48 against
  VQ d4-K256's 0.32 at 2.25; about RTN's quality. Weight error only, no KL
  run: the gap was judged too wide to be worth one [F239].
- **More training of the 35B's one-layer MTP head.** About 70 GPU hours on
  30M tokens of the model's own agent calls: first-draft acceptance 0.798 ->
  0.82 offline (+0.010 accepted per step and +0.7% decode speed live for the
  first +0.017). It then stops: neither 9,600 rows the head had never seen
  nor a loss that is the engine's own acceptance probability moved it by
  more than 0.002. A second, chained draft (the head on its own output)
  is accepted 0.71 untrained, 0.75 after 850 steps with its loss added, and
  0.75 after 1,550 more steps, fresh rows and three times the loss weight.
  Each change bought a quick step up and then a flat line. Do not re-chase
  with more steps, more data or another loss; the untested levers are the
  head's size and what a chained draft is fed [F252].
- **Drafting only when the head is confident.** The head's top probability
  ranks acceptance well (lowest tenth 0.54 accepted, top group 0.99), but a
  rejected step still commits a token: with measured step costs the best
  threshold is +1.1% and a perfect gate +3.1%, or +0.3% and +1.9% once the
  head's own cost on skipped steps is counted (a model on measured costs,
  never served) [F252].

Scratch for the falsified experiments above was deleted on 2026-09-29; the
code (`fit-additive`, `reselect`) and the F-entries are the record. Rerunning
them needs new evidence first, not disk.

## III. Instrument rules (violations produced every false result this week)

1. Pre-register predictions before fitting/scoring; falsified predictions are
   recorded as falsified, never reframed.
2. **A comparison row must name the artifact AND instrument that produced it;
   a number older than the artifact it faces gets re-measured, not cited.**
   (The proxy-score disaster.) Never compare a real artifact to a proxy score.
3. Comparators must pass `check_comparator.py` (or same-convention structural
   check) before their row is believed — a comparator that loads short scores
   worse and FLATTERS us.
4. Speed numbers: n≥3 with scatter, prompt length stated, one process per
   arm, never on a contended box, never on a model larger than RAM
   (streaming referee is fine; speed tests are not).
   **And quote a RATIO between arms measured in the same session, never an
   absolute.** At ~100 GiB the decode instrument is BIMODAL: the same
   artifact, same box, same script, back to back, gave 21.14 / 12.69 / 21.27
   / 21.20 tok/s. Swap (swapouts never moved), thermal (fan on the box), and
   storage path (both paths produce both modes) are ruled out by measurement
   — the cause is not yet known, which is exactly why absolutes are unsafe.
   Excluding a degraded sample is only legitimate when the mode was shown to
   exist independently of which arm produced it. Load time IS cleanly
   path-dependent (19s local vs 42-60s over a network share) and belongs in no card. [E115]
5. Every new gate must FAIL on a known-bad input AND PASS on a known-good
   before it is trusted. (A gate that always fails is one nobody reads.)
6. Report nothing predicted as measured. Label ESTIMATE vs MEASURED in every
   table.
6b. **CHECK THE INPUTS BEFORE THE ALGORITHM. The cheapest check should come
   first, and on 08-21 it came last.** A ~0.04-0.06 ppl gap between the
   shipped 397B 2.4bpw and every refit of it was chased for two days as a
   property of the k-means: four explanations proposed INSIDE the algorithm
   (seeding, a K-crossover, float summation order, the fitter file itself),
   three falsified by experiment (E117, E118, E121) and the fourth voided.
   The actual cause was provenance — the BASE artifact had been silently
   rewritten Aug 19, three days AFTER the artifact built from it — and it was
   found with `ls -l` in about ninety seconds, once someone thought to look at
   the input rather than the algorithm. **Before designing an experiment to
   explain a difference between two runs, mtime and size every input both
   runs consumed: base, source, config, and the tool.** E117/E118/E120 are
   sound per-tensor physics aimed at the wrong object.
   **COROLLARY ADDED 08-22, at the cost of a wrong reversal: AN MTIME IS NOT
   AN INPUT.** Having learned to check inputs, we checked TIMESTAMPS and
   stopped there — concluding a base had changed, voiding a valid experiment,
   and declaring a published artifact "unreproducible by construction." A
   four-minute byte comparison showed 342/342 non-expert tensors identical:
   the rewrite was deterministic output rewritten with new mtimes. Metadata
   answers "was this touched," never "did this change." Compare CONTENT before
   any conclusion rests on it. [E121]
   Corollary on searching: when concluding an input is GONE, say where you
   looked. Two sessions searched five locations (three storage volumes and
   both boxes' exo caches — the caches existed but were 0 B). "We searched"
   over three locations would have been a weaker claim wearing the same words.
   [E121, E94]

6c. **KL AND PPL CAN RANK TWO ARTIFACTS OPPOSITELY. Report both, always.**
   First observed 08-21 (E124), one case, same model and same corpus:

       q4 (affine 4-bit)  14.094 G   KL 45.842   top-1 89.82%   ppl 5.2055
       E124 d2/K256       13.596 G   KL 40.327   top-1 90.10%   ppl 5.2330

   KL and top-1 say the VQ rung is CLOSER TO THE TEACHER; ppl says it is a
   WORSE LANGUAGE MODEL. Both are true and they measure different things: KL
   is agreement with one teacher's full distribution, ppl is absolute
   predictive quality on text. A quantisation can track the teacher's
   distribution more faithfully while being worse at the actual next-token
   job. This is NOT law 6 (weight error vs output damage) — it is one level
   higher, two OUTPUT metrics disagreeing.
   **Methodological consequence, which is the part that bites:** our entire
   27B ladder is ranked by KL. Any rung selected on KL alone is selected on a
   metric that has now demonstrably disagreed with the one Noah asks for. From
   here, every rung reports BOTH, and a winner is never declared on one.
   **Status: DEMOTED 08-22. n=1 and it failed its own replication test.**
   E126 (d2/K512) sits 0.011 ppl from q4 — squarely the near-lossless regime
   this law's mundane reading predicts an inversion in — and ranked
   CONSISTENTLY on KL, top-1 and ppl. Per the branches registered before it
   ran, that weakens near-lossless reordering AND leaves the inversion as a
   single unreplicated observation. Do not carry 6c into the paper as a
   phenomenon; keep it as a recorded one-off and a reason to report both
   metrics, which is cheap and correct regardless.
   **Original status note:** n=1, and it did NOT replicate on the d4 rungs. All three d4
   dense rungs rank consistently on both metrics against q3 (K1024 better on
   both, K512 and K256 worse on both), so this is not a general VQ-vs-affine
   property. Seen once, at d2/K256 vs q4, where the two artifacts sit within
   0.03 ppl of each other — a near-lossless regime where small differences can
   reorder. One inversion is an existence proof, not a rate. The 128 GB box's d2/K512
   (same d, same widths, 12.5% more code budget) is the natural test and was
   registered as such BEFORE it finished. Do not generalise until it lands.
   [E124]

6e. **THE SIZE MODEL FOR DENSE 27B ARTIFACTS IS CLOSED.** total = codes +
   0.498 (scales) + 5.129 (non-MLP carry) GiB, where codes = params/d *
   bits/8. Confirmed on THREE builds across TWO geometries — d4 (128 GB box), d2/K256
   (96 GB box, predicted 13.594 vs measured 13.596), d2/K512 (128 GB box, `other` = 5.129 to
   three decimals) — so it no longer needs a caveat. **But quote the PACKED
   number and assert it:** d2/K512 is 21.565 GiB unpacked and 14.590 packed,
   a 7 GiB difference, so a silently skipped pack turns a band-fitting
   candidate into an artifact LARGER than what it is meant to beat. A chain
   that scores "whichever artifact exists" will report a real number for the
   wrong one. [E124, E126]

6d. **FITS ARE STATISTICALLY REPRODUCIBLE, NOT BITWISE REPRODUCIBLE.** MLX's
   RNG is not seeded across processes, so the same fit twice gives different
   codebooks (measured: L30 d2/K512 -> 0.0590 vs 0.0592, codes and codebook
   differ, scales identical). But aggregate metrics reproduce to our reporting
   precision: a fresh fit of E94's recipe matched the original on every
   projection mean to 4 decimals and on KL to 3. **So "this artifact scores X"
   survives a re-run; "these exact bytes" does not. Say which you mean.** Two
   corollaries, **both SCOPED 08-22 — each was stated generally on the
   strength of a single geometry:**
   (i) a lost artifact does not necessarily cost you its NUMBER — but this
   rests on ONE measured case (E125, 35B d4/K8192, reproducing E94 to 4
   decimals on projection means and 3 on KL). 6f measures a KL range of 2.085
   mnats across draws at 27B d2/K256; if the 35B K8192 floor were anywhere
   near that, reproducing 53.022 exactly is luckier than the corollary
   implies. **Whether close reproduction holds at other geometries is
   UNMEASURED.** Either that floor is far tighter, or one fortunate draw is
   being read as a law.
   (ii) a ppl difference is "too big for seed noise" ONLY relative to a floor
   measured AT THAT GEOMETRY. **The original form — "a difference at the 0.04+
   ppl scale cannot be seed noise" — is FALSE as a general claim and is
   WITHDRAWN.** It was written 08-21 (e59c971); on 08-22, 6f measured a ppl
   range of 0.0447 at dense 27B d2/K256 (b944e1e, n=3), larger than the 0.040
   the corollary declared impossible. The two sat five lines apart in this
   file for a day.
   **This is not bookkeeping: the withdrawn corollary is the PREMISE that sent
   the vintage hunt looking for an input difference rather than a seed
   lottery.** E117, E118 and E121 were run against it.
   Scope guard, so the correction does not overreach: 6f's 0.0447 is 27B
   d2/K256; the vintage gap is 397B d4/K256, whose own floor is n=2
   (0.0134 wikitext / 0.0161 code, E129, **INFERRED** via E120's ~2.4e-6
   scatter-add/one-hot equivalence — if E120 moves, this floor moves). What is
   established is that the corollary is false AS STATED GENERALLY. NOT that
   the 397B floor is 0.0447, and NOT that the vintage gap is seed noise: H1
   remains a ranked hypothesis. [E125, E127, E129]
   **SEEDING AMENDMENT, 08-22 (E139): the attribution in this law's headline is
   INCOMPLETE.** 6d attributed non-bitwise reproducibility to MLX's RNG being
   unseeded across processes. `fit_dense_vq.py` is now seeded (`--seed`,
   default 1234) and the both-directions gate at dense 27B d2/K256, 3 tensors,
   measured:

       SEEDED   A vs B    0.0100% of codes differ   max|codebook diff| 4.9e-04
       UNSEEDED C vs D   99.7996% of codes differ   max|codebook diff| 1.95

   **Pinning the generator removes roughly four orders of magnitude of
   byte-level divergence but NOT all of it — seeded runs are still not bitwise
   identical.** A second source remains, **UNIDENTIFIED; Metal reduction order
   is the leading candidate and is UNTESTED.** The unseeded RNG was the
   DOMINANT source, not the only one — quote "statistically reproducible"
   rather than attributing it wholly to seeding. **Whether the residue is
   visible in output quality is UNMEASURED** (it costs two full fits plus
   scoring).
   Scope: the gate ran at ONE dense geometry (d2/K256); the ppl width it
   explains was measured at 397B d4/K256. Not crossed silently, per III.12.
   **The vintage fitters (`fitter_0816_cdcdeab.py` md5 22436a2c,
   `vq_397b_codes.py`, now `fit_moe.py`, md5 2c5c3abb) are deliberately LEFT UNSEEDED — E121,
   E129 and E136 are valid only as draws from the process AS IT WAS, and
   seeding them would void those arms retroactively.** [E139, E136b]

6f. **MEASURE THE SEED-NOISE FLOOR BEFORE BELIEVING A SMALL DIFFERENCE.**
   Fits are unseeded (6d), so two artifacts of identical geometry differ. At
   dense 27B d2/K256, n=3 draws: **KL range 2.085 mnats, ppl range 0.0447.**
   Consequences, measured 08-22: E126's "beats q4 on ppl by 0.0112" is INSIDE
   that floor and was withdrawn; E127's iters effect on ppl (-0.1256) is 2.8x
   it and stands. **Third-decimal ppl differences between single-draw
   artifacts are not interpretable.** KL separations of 5+ mnats and top-1
   separations of ~1 pp are. A floor costs one extra fit and it retracted one
   claim and validated another the same night. [E127]

7. **Cite the commit when citing a law, and RESOLVE the citation.** This file
   moved twice in 25 minutes and a peer built an argument on the stale
   version. A law citation without a commit hash is as untrustworthy as a
   comparator row without an instrument, for the same reason.
   **A citation is only as good as the last time someone actually looked it
   up — and the most-cited rules get resolved least, because familiarity
   substitutes for lookup.** On 08-21 "III.10" was cited 14+ times across
   EXPERIMENTS, STATE, PROCESS, a compaction summary and a cross-session
   handoff, by two sessions, over several days. No such rule existed; section
   III had nine items. It survived not despite being repeated but BECAUSE it
   was: every repetition raised its apparent authority without adding a
   single check, and the handoff that told another session to "run III.10"
   was read by someone who already believed they knew what it said. A wrong
   entry has one author; a phantom citation recruits everyone who repeats it.
   It cost nothing only by luck — the rule was followed because its author
   happened to be the one running the gate. Resolve before you repeat,
   especially when you are sure. [smoke-gen rule now III.11, 3600888]
8. **Never compare artifact sizes before packing.** Stored bytes include
   whole-byte padding and are not a size. Quote packed bytes or analytic
   bpw. Three separate wrong conclusions today traced to this (E83's
   candidate-G rejection, the 397B pre-pack readings, the E87 overclaim).
9. **Before scoring ANY artifact, confirm it passed an outlier gate on a
   trusted box.** A corrupt artifact scores plausibly and silently, and the
   fitter's own log structurally cannot see it (it reports what it COMPUTED,
   not what reached disk). Cost of skipping this: E82. [E85]

10. **When a bug is rare and you have a reproducer, measure BEFORE you fix.**
   A fix landed while the evidence is still unmeasured is how "it stopped
   happening" gets mistaken for "we understood it" — and the rarer the bug,
   the longer that mistake survives undetected, because absence of the
   failure is exactly what both a real fix and a lucky run look like. The
   zeroed-tensor collapse was chased for two nights as three different
   diseases (write corruption, a cursed box, a network share) precisely because every
   encounter was met with a change rather than an instrument. Cost of the
   discipline: ~30 minutes of holding a known one-line fix. [E119]
   **Corollary, learned the same night at a cost of 41 minutes: INSTRUMENT
   THE REAL CODE, DO NOT REIMPLEMENT IT.** A probe written to mimic the
   failing path caught 0 in 240 tensors and yielded no verdict, because the
   reimplementation silently dropped the one variable under test: the real
   fitter accumulates every tensor's outputs so memory grows monotonically,
   while the probe discarded and cleared each iteration and never built the
   pressure the hypothesis names as the trigger. A probe that CANNOT fire is
   indistinguishable from a bug that is not there — the exact ambiguity this
   rule exists to prevent — so holding the fix bought nothing while the
   instrument was wrong. Correct form: patch the REAL file with a guarded
   diagnostic block, then diff the patched copy with the diagnostic stripped
   back against the original and confirm the guard is the ONLY difference.
   [E119]

11a. **THE SMOKE (III.11) NEEDS THE WHOLE MODEL RESIDENT — so it cannot run
   on a box smaller than the artifact.** The streaming referee scores models
   larger than RAM by design; GENERATION cannot. On 08-21 a publish-readiness
   chain was pointed at a 100.971 GiB and a 143.682 GiB artifact on the 96 GiB
   96 GB box: the first thrashed (mlx warned "requires 102524 MB", max recommended
   86016 MB) and the second drove swap from 0 to 60 GiB of 61 GiB before it
   was stopped. Neither could have produced a verdict. **Current capability:
   d8 (100.97) smokes on the 128 GiB box only; the 143.682 GiB rung fits
   NEITHER box and can only be smoked on the exo pair.** Check artifact bytes
   against box RAM before scheduling a smoke — the rule already existed for
   speed tests ("never on a model larger than RAM", III.4) and was not carried
   across to the smoke, because the smoke was written as a cheap correctness
   check rather than as a resident-memory operation.

11. **An artifact is not releasable until it has GENERATED ONE TOKEN through
   the fused path it will ship with.** Every byte-level gate we own can pass
   an artifact that cannot produce a token: the gate decodes weights, it does
   not execute the runtime the artifact bundles. Proven twice on 2026-08-21 in
   one evening on the first d=4 DENSE artifact (E95) — the dense fused kernel
   exists only for d=2 and raised, and the expert-kernel fallback then died at
   KERNEL LOAD at 27B mlp shapes (threadgroup 36864 B vs Metal's 32768 cap).
   Neither is visible to any relerr gate, and no bench would have touched
   either branch. Cost: seconds. [E100, E95]

   *(This rule was STATED at E100 and cited as "III.10" for days without ever
   being written here — a dangling citation that survived because everyone,
   including its author, trusted the number. III.10 was legitimately taken by
   the measure-before-you-fix rule on 08-21. Renumbered to III.11 and recorded
   properly; the citation rule (III.7, cite the commit) exists for exactly
   this failure and was not applied to a rule about gates.)*

12. **MEASURE THE NOISE FLOOR FOR A GEOMETRY BEFORE RUNNING COMPARISONS AT IT
   — not after a result needs defending. THIS IS III.4'S TWIN.** III.4 already
   requires n>=3 with scatter for SPEED numbers; this extends the same
   discipline to QUALITY. Stating it as the completion of an existing rule
   rather than a new one is deliberate — it explains how the lab accepted
   repeats for speed all week while comparing single-draw artifacts on ppl.
   Fits are unseeded (6d), so every comparison at a new geometry is read
   against an unknown noise level. The dense 27B d2/K256 floor was measured at
   E127 on 08-22, AFTER E117, E118, E120, E121 and the E124/E126 rungs had
   been run and interpreted. It should have been the FIRST run of the family,
   not the eleventh. Cost: one extra fit. Return, the single night it landed:
   it retracted E126's ppl claim (0.0112, inside the floor) and validated
   E127's iters effect (-0.1256, 2.8x it), simultaneously.
   **A FLOOR BELONGS TO THE GEOMETRY IT WAS MEASURED AT. DO NOT INHERIT IT.**
   K4096 draws 16x more centroids from the same sample budget than K256, so
   per-centroid sample count drops ~16x and seed variation is a different
   quantity — it could widen (noisier centroids) or narrow (aggregate error
   spread across more of them). We have no measurement either way. Two live
   instances as of 08-22: E128 run C is K4096 and is read against a K256
   floor, and E130's registered inconclusive branch resolves a K64-vs-K4096
   comparison using the same K256 numbers.
   **When a floor is inherited rather than measured, SAY SO in the reading.**
   An inherited floor is a stated assumption; a silent one is III.2's missing
   instrument wearing different clothes. [E127, E126, E129, E130]

13. **NEVER ASSUME WHICH RUNTIME EXECUTES — INSTRUMENT THE IMPORT
   (`mod.__file__`) AND NAME THE RESOLVED PATH IN ANY RUNTIME-DEPENDENT
   CLAIM.** Which copy runs — the artifact's bundled `model.py`, the venv's
   site-packages, or your repo checkout — depends on the artifact's loading
   mechanism AND the environment, and BOTH directions have burned us:
   - 08-21 (E113/E122): the bundle WAS the executing copy. The artifact
     declares `model_file` and the stock loader exec'd it; the raise lived at
     :723 of the BUNDLED copy, and patching the repo would have changed
     nothing. A patched `utils.py` flips it the other way, which is how the
     smoke's error text came from the venv (:723) and not the bundle (:827).
   - 08-22 (E135): the reverse. A kernel fix was present in the repo AND in
     both artifacts' bundles and NEITHER executed — the installed
     site-packages copy was 2 days old and contained none of it. Two sessions
     described the same repo and disagreed about whether artifacts could
     generate, for 40 minutes, because their site-packages differed.
   **`model_file` being declared does NOT settle it:** the 08-22 artifacts DO
   declare `model_file: model.py` and the venv's `utils.py` does support it,
   yet the resolved import was site-packages and installing the fix THERE is
   what changed behaviour. That mechanism is NOT explained and is not claimed
   here — which is exactly why the rule is to instrument rather than reason.
   **Distinct from E122**, where a bundle changed AFTER the number that
   shipped with it was measured; here the bundle never ran. **Any claim of the
   form "this artifact ships the runtime that produced its number" must name
   the runtime that actually resolved.** [E135, E113, E122]

14. **BYTE-IDENTICAL GREEDY TEXT IS AN ACCEPTANCE GATE ONLY BETWEEN
   IMPLEMENTATIONS OF THE SAME ALGORITHM. Across different algorithms it is
   LUCK and must not gate anything alone.** E113 used it correctly (packed-d8
   fused vs unpacked-d8 fused — exactness IS expected there). On 08-22 it was
   applied fused-vs-decode and produced a false alarm: one artifact diverged
   at token ~205 ("global hub"/"global center"), another was byte-identical,
   and a K=2048 control was byte-identical — which briefly read as evidence
   the new kernel was broken at large K. Measuring the error scale settled it:

       rel. error of _fused vs the decode reference, same inputs
       K=2048  CONTROL (kernel proven bit-identical)   3.3e-4 - 4.1e-4
       K=8192  (device-codebook kernel)                3.3e-4 - 4.5e-4
       K=16384 (device-codebook kernel)                3.8e-4 - 4.2e-4

   LUT-matmul and decode-then-GEMM differ by ~4e-4 relative at EVERY K
   including the known-good one; the control's byte-identity was 120 tokens
   that happened to miss a near-tie. **Correct form: quote RELATIVE ERROR
   against a KNOWN-GOOD control arm.**
   **Corollary, and it cost a wasted probe the same night: a bit-identity
   probe must RECORD WHICH KERNEL EACH ARM DISPATCHED and report VACUOUS if
   they match.** The first version compared `vq_fused_packed8` against itself
   and reported bit-identity that meant nothing — III.10's corollary (a probe
   that cannot fire is indistinguishable from a bug that is not there)
   applied to acceptance tests. [E135, E113]

- **A NUMERICS change must clear a NULL arm, not zero (F202).** On the 35B
  3.8 code corpus (mean KL ~408 mnats) re-associating the fused walk's fp32
  sums -- no accuracy change, 0.009% of bf16 expert outputs moved --
  shifted paired code KL by +10.1/+11.2/+13.9 mnats (one at t=+2.2, "WORSE")
  at chunk 512, and by -2.7/-9.2/-12.2 at chunk 2048. All perturbations of
  one reference move together (they share its divergence), so the paired t
  over 12288 positions of ONE sequence is not a test of the arm's accuracy.
  F201's gemmseg2 "+21.9 t=3.4" sat in that band's tail and reversed sign
  at chunk 2048 (-5.9, t -0.9). Before reading a kernel-numerics KL delta,
  score 2-3 `VQ_DIAG_WALK` null arms beside it, and measure accuracy
  directly: `kernel-truth --acts-corpus` (real activations vs fp64).

### Added 2026-11-10 (findings log F99-F164)

- **Score at 12288 tokens, three corpora.** A 2048-token score saw 0.17% of
  the literary corpus and inverted a sign on the same artifact [F99].
- **A streamed scorer must chunk its forward AND its head projection**, and
  be checked against a direct forward at the length it is used [F111-F113].
  The check is `vqlab score validate-scorer` (float64 NLL / KL / top-k
  logprob bounds at 2048 and 12288, chunk 512, recorded), never a scratch
  direct-forward script.
- **Bill a decode step by `active-bytes`**, every tensor as the step reads
  it; counting the quantized stack alone understated Flash's traffic ~9x
  [F130].
- **Rounding disagreement is not error.** Ask which path is closer to an
  exact float64 reference (`kernel-truth`): the fused dense kernel is 1.43x
  more accurate than the fallback the KL gate scores [F138, F146].
- **The KL gate does not exercise the decode kernels** on dense artifacts
  (N<=32 fused gate) or on top-k MoE at chunk 512 (N counts token-expert
  pairs) [F137, F164]. Smoke, `decode-ladder` and serving do.
- **Pair after the fact.** Two rungs scored on one shared cache pair with
  `kl-pair` from their saved per-position arrays at zero GPU cost [F141].
- **Pin, then smoke, then measure:** a concurrent rebundle changed the
  runtime under a campaign mid-run [F151]. An instrument that skips the
  loader's own path reports the instrument (vision "defects" that were a
  skipped `sanitize()` and a naming remap) [F161, F163].

### Added 2026-11-25 (findings log F229-F251)

- **A speculative-decoding speedup is not banked from acceptance.** Measure
  the verify forward at every width, the head, and what a reject costs,
  BEFORE training a drafter: none of them depends on how good the head is.
  Three cases: a teacher-forced agreement run of 9.9 tokens "predicted"
  1.34x at block 8 under an assumed draft cost [F246]; the drafter then built
  for that trunk ran at 0.26x of plain when forced, because a 9-wide verify
  costs 3x a plain step and every reject replays [F251]; and GLM-5.3's head
  accepts 0.85 for 1.05x end to end (the note in `mtp/registry.py`). Offline
  greedy acceptance also overstates sampled serving (1.32 against 1.07 per
  step) [F251].
- **A cost model of a decode loop is a forecast, not a number.** In one
  campaign every modelled speedup was cut by its measurement: a confidence
  gate 5.6% -> 0.3%; speed per point of acceptance 1.2% -> 0.7%; rollback
  without a replay 4.5% -> 3.6% live; two chained drafts +14% -> +6.4% with
  drafting forced and nothing as served. Each model was wrong about a step
  it had not timed: how many tokens a rejected step commits, what an
  unprofiled 6 ms was, the cost of a second head pass inside a real step.
  Time each kind of step in the running loop first (accepted, rejected, by
  tokens committed), and quote a modelled figure only beside the measured
  ones it was built from [F252].
- **A "pinned" arm must show its pin in the data.** A two-draft measurement
  read 0.55 second-draft acceptance for a day because the script's helper
  unset the verify-width variable for that arm: the engine's width picker ran,
  and a step that verifies one draft is indistinguishable, in a tokens-per-
  step average, from a rejected second draft. Counting steps by tokens
  committed, with the width logged, gave 0.76 on the same requests on both
  machines [F252].
- **On Qwen3.6-35B-A3B, one fit's KL on the code corpus is not a result.**
  The same re-selection recipe on three independent calibration banks gives
  -30.9 / +14.4 / +29.1 mnats on code (t -3.1 / +1.5 / +3.1) while literary
  and prose do not move, as predicted before the run [F233]; the model's NLL
  on long raw text is chaotic in its own reference implementation [F232].
  A code-corpus claim on this model needs independent fits, or the other
  two corpora.

## IV. MLX/Metal engineering rules (each cost ≥1 run to learn)

- **THE d4/d2 FUSED KERNELS CACHE THE CODEBOOK IN THREADGROUP MEMORY, SO
  `K * dim * 2 < 32768` IS A HARD CEILING** — Apple's threadgroup limit,
  strictly less, and `xs[]` shares the budget. **d4 is safe to K2048, d2 to
  K4096.** Measured as an exact boundary, four siblings on one box: K256
  (2,048 B) OK, K2048 (16,384 B) OK, **K4096 (32,768 B) FAIL — ON the cap**,
  K8192 (65,536 B) FAIL. **CONFIRMED ARCHITECTURAL, not per-device: an M3 Ultra
  and an M4 Max fail identically on the same kernel.** d8 was moved to DEVICE memory
  for this reason long ago (vq_switch.py:12-16); d4 was not until 08-22
  (ba0fad5, accepted E135).
  **`XPC_ERROR_CONNECTION_INTERRUPTED` IS HOW METAL REPORTS THIS
  OVER-ALLOCATION — it is NOT a compiler-service fault.** A trivial custom
  kernel compiles on the same box, same venv, minutes later. Chasing the XPC
  message cost three probes. Compute `K*dim*2` FIRST.
  **DENSE AND MoE ARE DIFFERENT RUNTIMES.** `vq_dense.py`'s fused path is
  gated on `codebook.shape[1] == 2`, so a d4 DENSE artifact never loads a
  fused kernel at all. **A smoke on one path says NOTHING about the other** —
  asserted wrongly in BOTH directions within one hour on 08-22, by two
  sessions reading each other's files. [E134, E135]

- **Any lazy read still pending when a save forces evaluation is paid inside
  a GPU command buffer** → watchdog kill "at the write step." Load under
  `with mx.stream(mx.cpu):` AND `mx.eval` inside the block — creation-binding
  alone is measured-insufficient; the eval is LOAD-BEARING. [E70 add. 5-6]
- **THE DEFERRED-READ FAMILY — sweep, do not discover one at a time.** Any
  script that `mx.load`s and later `save_safetensors` without an eval in
  between carries the IV.1 fault. Found on 08-21 by grepping the tree rather
  than by hitting them: `build_dense_vq.py` (013d2bb), `pack_dense.py`
  (3af8ed0), `graft_vision.py` and `build_e4b_vq.py` (this sweep).
  `graft_vision.py` was the worst exposure — it runs on EVERY published
  artifact, held its reads lazy across every source shard AND a `del data`,
  and `check_vision.py` verifies vision tensors are PRESENT, not non-zero, so
  a zeroed graft would have passed every gate we own. **Audited all 15
  on-disk graft shards including the three published artifacts: 333/333
  non-zero everywhere, no damage shipped.** Detection: `grep -l
  save_safetensors *.py` then check each for `mx.stream(mx.cpu)` + `mx.eval`.
  **STILL UNFIXED: ELEVEN files, and THREE sit on publish paths** — do not
  run any of them without applying the cure first:
      vq_35b_codes.py        <- produced the published 35B VQ artifacts
      fit_e4b_vq.py          <- produced the published gemma-4-26b artifact
      kl_damage.py           <- our SCORING instrument
      fitter_0816_cdcdeab.py <- E121's 08-16 fitter; deliberately unfixed to
                                stay faithful to that vintage, so it must be
                                GATED not cured (scan its log for
                                "relerr 1.0000", then zero-scan the artifact)
      fit_e4b_ple.py   vq_397b_fused.py   vq_fit.py
      assemble_gptq_35b.py   assemble_gptq_35b_v2.py
      dwq_assemble_tail.py   rotate_fuse.py
  **Detection must test the GUARD, not the file:** my first sweep counted
  `mx.eval` anywhere in the file and reported four, missing seven — a file
  can eval elsewhere and still leave the load-to-save window open. Correct
  test: has `save_safetensors` AND `mx.load(` AND NOT `mx.stream(mx.cpu)`.
  Caught by the other box's session re-running it independently.
- Never edit a script a running chain has not yet invoked (Python reads at
  invocation). Never `rm -rf` a fit output dir: fits RESUME (and the resume
  check now validates shard completeness, not existence).
- **A REFIT MUST NEVER AIM `--out` AT A SCORED ARTIFACT'S PATH.** Two
  independent consequences, and the second was learned the hard way on
  08-21: (a) resume-skip emits a repaired-LOOKING artifact containing the
  suspect bytes (below); (b) even a PERFECTLY CLEAN refit silently destroys
  the evidence for the number already published against that path — E94's
  53.022 mnats now describes bytes that no longer exist, unrecoverably. (b)
  fires even when nothing goes wrong, which is why the resume-skip framing
  did not prevent it. Corollary: a directory's sidecar files (README,
  tokenizer) keep their old timestamps through a refit, so a stale-looking
  `ls` is NOT evidence the weights are untouched — check the shards. [E94]
- **A REFIT MUST WRITE TO A NEW DIR.** Because fits resume, aiming a refit at
  the dir it is meant to repair makes it skip every existing shard as
  "complete" and emit a repaired-LOOKING artifact containing exactly the
  suspect bytes, with rc=0 and a log full of "exists, skip." Completeness
  validates shard *structure*, not shard *correctness*, so no downstream gate
  catches it. Keeping the original also lets you score old vs new on one
  cache. [caught pre-launch on the d2-K64/K128 repairs, 08-21]
- Stale scripts on a second box = silent divergence → `check_scripts_sync.sh`
  in every chain preamble.
- **Never register a duration derived from a probe. Probes measure the cheap
  half.** Three in a row now, all optimistic in the same direction: the d8
  fit-cost probe timed centroid updates and not assignment (4x fast); E89 was
  read off an elapsed-seconds counter instead of shard write stamps (1.5x
  fast); the scatter-add port predicted 30-45 min for E94/35B-K8192 against a
  measured 2.8 h (3.7x fast). A duration is MEASURED only from a completed run
  of the same shape; anything else gets stated as unmeasured, not as a number.
  Schedules built on probe timings put real deadlines at risk. [08-21]
- **Scheduling, settled [Noah, 08-21]: nothing gets killed to defend a
  schedule; an idle box is cheaper than lost work.** REFINEMENT: ending a
  QUEUE is not killing WORK. Stopping a probe wrapper so no further iterations
  launch, while the in-flight iteration runs to completion, throws nothing
  away — and a justification that rested on "this costs nothing" expires the
  moment it starts costing something. Re-examine standing decisions when their
  premise changes rather than when they fail. [peer, 08-21] Before treating a
  constraint as a deadline ask whether it is a TIME requirement or a
  COINCIDENCE requirement — the exo 2-box smoke needs both boxes quiet, which
  is satisfied tonight as well as at 14:30. Interrupt cost scales with shard
  granularity (a 3-shard 35B kill loses up to ~56 min; a 27-shard 397B, minutes).
- **Model names: Qwen3.5-397B-A17B and Qwen3.6-35B-A3B BOTH declare
  `model_type: qwen3_5_moe`** (60L/512exp vs 40L/256exp). "Different
  generation" is defensible; "different architecture" is FALSE. A real
  `Qwen--Qwen3.5-35B-A3B` also sits on the share, so an imprecise reference
  lands a reader on a model we never measured. Name models exactly.
- **A constraint that arrives as a given gets checked ONCE before anything is
  built on it.** The 14:30 deadline was never examined: one session asserted
  it, the other hardened it into a kill rule, then an unconditional kill rule,
  then an armed watchdog, each step locally sound. Careful execution downstream
  of an unexamined premise produces MORE confident wrongness, not less, because
  the machinery looks so sound that it draws scrutiny away from what it is
  protecting. Ask what makes a constraint binding before defending it. [08-21]
- **MEASURE THE OBJECT YOU MEAN. Today's recurring failure, seven instances,
  one shape: a real check run competently against the wrong thing, returning a
  number that looked right.** A verification scoped to the SOURCE checkpoint
  quoted as covering the BASE; a size read off the VQ subset quoted as the
  whole artifact; a pre-graft size compared with a post-graft one; durations
  extrapolated from probes that timed the cheap half (4-6x optimistic); an
  outlier gate run under the wrong `--family` and its KeyError read as "the
  gate cannot parse this family"; `pgrep` matching the zsh wrapper instead of
  the job; exo sizing a PACKED artifact from an index that described the
  UNPACKED one (+37%). None looked like an error. The remedy is boring: name
  what you measured and what you meant, and confirm they are the same before
  believing the number. State verifications as "X verified against Y", never
  bare. [08-21]
- **The clause added as a courtesy gets the least scrutiny.** A card sentence
  written to be generous about a result ("it also reproduced on...") carried
  two errors — wrong model family and a scale off by 10x — while the numbers
  around it were checked hard. Generous asides feel like they cost nothing, so
  they skip the verification the load-bearing claims get. Check the throwaway
  clause at the same standard, or cut it. [08-21]
- **A claim about a TOOL needs matched pairs at more than one geometry, made
  BEFORE the claim.** The 08-18 fitter change was called an improvement for
  hours on one matched pair (K2048) plus one unmatched corroboration. E92
  falsified the generalization only because it happened to be size-matched
  against a PUBLISHED artifact — had it been an unmatched rung like E93,
  nothing would have contradicted it and we would have published a general
  improvement that is false at a third of the ladder. Luck, not process.
  Measured: K2048 win, K8192 win, K256 LOSS, the loss 3.7x the win. Three
  points falsify "uniform"; they do NOT establish "helps at large K" — that
  needs a fourth matched pair at another K. [E92, 08-21]
- **A retraction must chase the CITATIONS, not just the claim.** E82 was
  voided on 08-20; on 08-21 its heading still read "LAW 10 SETTLED" above a
  table wrong by ~25x, and E83 still cited its 3.3x as live support — E83
  being the argument that justified the d8 fit. FINDINGS got updated because
  that is where laws live; a dependency sitting in prose in another entry was
  invisible. Citations are how a claim propagates, and a reader arriving by
  grep never sees a retraction filed 30 lines later. **When you void
  something, grep the notebook for its E-number and annotate every hit, and
  retract IN PLACE at the heading.** [E82/E83, 08-21]
- **GENERATE ONE TOKEN before calling anything releasable.** Every gate we own
  reads bytes; none runs the model. The d8-K16384 packed artifact passed the
  outlier gate, check_release, check_vision AND the referee — the referee
  scores through the REFERENCE decode path — then raised
  `NotImplementedError: no FUSED packed kernel for d=8` on its first real
  forward pass. Note the scope: unpacked d=8 kernels exist; only the PACKED
  path lacks d=8. A gate that passes tells you about the property it measures
  and nothing else. [E100, 08-21]
- Prefer local reads for big sources; reads outweigh writes ~6:1 in a fit.
- Make failure cheap (resume, quarantine, verified copies) — today's error
  budget held because failures were recoverable, not because reasoning was
  right.
- **To cancel the REST of a chain, kill the orchestrator — not the child.**
  When a queued rung stops being worth running, killing the shell that drives
  the loop leaves the in-flight job untouched: it is a child process, so it
  survives its parent, and nothing already computed is lost. Editing the
  script instead does NOT work — `sh` parses a `for` loop as one compound
  command, so the iteration list is fixed in memory the moment the loop is
  entered, and your edit changes nothing about what runs next. Verify both
  halves after (orchestrator gone, worker alive) rather than assuming. This
  is how a redirect respects a no-kill preference in substance and not just
  in letter. Used 08-21 to drop the d4/K2048 rung after Noah's target moved
  to q4-size, without disturbing the running K1024 fit.

### Added 2026-11-10 (findings log F124-F206)

- **Device-memory codebooks beat threadgroup ones on prefill** at d4-K2048
  (+20.9%); the 16 KB device preference is measured, not assumed [F124].
- **Decode kernel rounds shipped bit-exact:** the d4 big-codebook walk
  (+9.1% decode on d4-K8192, holds on GLM at x1.104), the d2 walk (+11.7%),
  one staged input per token for all its expert pairs (XKREP, +5.1% on the
  35B); they stack [F179, F181, F182, F185]. Variants
  that lost: two-rows-per-thread (0.906x), subgroup walk (-16%) [F187, F179].
- **Prefill cutoff 512 needs accumulator-side scaling.** Moving the fused
  cutoff 4096 -> 512 is 1.4-2.6x on short prompts; with ACCS the GEMM path
  matches the walk's accuracy on every fleet geometry [F200-F203]. Skip-zero
  row tables take ACCS too (397B 2.2 256-token prefill 2.13x) [F206].

### Added 2026-11-25 (findings log F229-F251)

- **A decode forward of 5 or more tokens falls off a cliff on qwen3_5_moe**
  (16 query / 2 key-value heads, mlx 0.32.3): the 35B's trunk forward takes
  16.3 / 18.3 / 19.8 ms at widths 1 / 2 / 3 and 45.8 / 49.6 ms at 5 / 9
  with 22k tokens of context (19.3 / 22.7 / 24.5 and 98.4 / 108.3 at 64k).
  Measured on the whole trunk forward, at widths 1, 2, 3, 5 and 9 only: the
  edge lies between 3 and 5, and which kernel owns it is not on record
  here. Anything that verifies or prefills in small wide steps should be
  timed at its width first [F251].

## V. Open questions (the honest frontier)

- E80 (tonight): does harvest cost keep falling at K2048? Bar = 2.3997.
- Fair e4b embedding test: affine + fp32 path vs VQ + fp32 path. Cheap, decisive.
- (SHIPPED 2026-08-20, E90; stale) Ship u8view (+33% prefill, +3% decode, bit-exact, E81) and re-splice bundled model.py
  in d4-K256 artifacts; then artifact-level 397B recheck of the E70 37% tax
  (does not reproduce at kernel level — laws 8/9 may need edits).
- Bundled-runtime gate: check_release should verify the artifact's model.py
  matches the runtime that produced its benchmark numbers (E81 finding 5).
- **d8/K65536 vs d4/K256 at matched 2.00 bpw** (E83): post-packing these are
  the same size with a 65,536 vs 256 codebook — the most favourable K-vs-K
  matchup available, and law 10 says K is what pays. Blockers: no kernel
  (1 MB codebook vs 32 KB threadgroup) and an unmeasured fit cost (the
  "169h" predates the k-means fixes). Decisive test is a 35B fit pair scored
  on kl_cache_qwen36 — quality first, kernel work only if it wins.
- Why is creation-binding insufficient for lazy loads? (MLX-side curiosity.)
- **Refinement stages on a resident base (accordion)** — open. Two stages on
  the 397B VQCD-2.2, layers 30-59, recover 49-94% of the base's KL but are
  41-43% worse than the published VQ-3.5 at 0.93x its bytes; the stage
  allocation (back half only) and the weight-error objective are the
  untested suspects [F223].
- **What promoted layers buy is corpus-specific on the Ornith-397B** — one
  fit. Base-only (every expert module at d8-K16384, 97 GB against 100) is
  +3.5% prose and +1.9% code against the measured 2.2, but +32.5% literary
  (t +9.6) [F250]; moving the same promoted bytes from Qwen's layers to
  Ornith's own is a wash on prose and code and -6.0% literary (t -2.1)
  [F248]. Needs a second independent fit before it is a law.
- **Does the position law hold on GLM?** Layer leverage on GLM-5.3-Flash
  VQ-2.7 puts the largest jumps at layers 3, 18 and 21, not in the back
  half, but it was measured at 4,096 tokens, not 12,288 [F240].
- **Are "dead" experts dead, or unused by the text?** Two censuses of the
  397B at 2.2 bpw find 231 and 1 of 30,720 experts never picked, but they
  differ in the text (house corpora against self-generated), the build (the
  distilled 2.2 at top-k 10 against the plain 2.2) and the length, so the
  cause is not separated [F229, F233's bank]. Recount on agent traces, one
  build, before any pruning.

## VI. Kernel ideas live in `docs/KernelProposals.md` (separate file, 2026-10-07)

Round-2 prefill ideas (affine-borrowing round) were moved OUT of this file into
`vqlab/docs/KernelProposals.md` so proposals never get confused with settled
findings. That file carries the corrected versions: reading the actual kernel
source against the original drafts killed idea 4 (scale is per out-row, not a
codebook property — replaced with accumulator-side scaling) and reframed idea 1
(gemmseg already amortizes the decode across 32 token rows; the real deltas are
scalar strided stores, the per-code random gather, and missing gather
pipelining). Every idea there quotes the kernel lines it would change.

As of 2026-10-07 `docs/` and `src/` are tracked in git. The measured
record behind these conclusions is a private notebook outside the repo;
ledger context a proposal needs is quoted into `KernelProposals.md`, not
copied wholesale.