# core/source/ — reading teachers and fits

Everything that reads the inputs a fit or a probe starts from: MoE source
weights in every layout, the fit store, the per-block eval budget for
streamed reads, qwen4_exp's streamed PLE tables, and the house-corpus clamp
counting act-stats runs over a teacher.

## Rules that bite
- Part of the core layer (L1): imports nothing from `vqlab.family` or above.
- `expert_src.py`'s loader checks are `tests/test_expert_src_loader.py`.

## Files
- `expert_src.py`: every reader of MoE source weights: the expert-stack loader, all layouts
- `fit_store.py`: the fit store: layout, index, census, content-based teacher naming (`vqlab fits` is its CLI)
- `teacher_profiles.py`: reading teacher profiles (`read_profile`, `profiles_in`), shared by the fit store and family/registry.py
- `mem_budget.py`: per-block eager-eval budget for the streamed probes, their layer walk (`stream_layers`) and the qwen3_5 family's per-chunk layer call (`qwen3_5_chunks`: the streamed scorer and `reselect calibrate --stream`)
- `mem_estimate.py`: the memory pricing primitives every stage's estimate composes (logits, the top-k forward, KV cache and recurrent state per token / sequence, mlx-lm's padded batch cache); `core/box/memory.guard` refuses what does not fit
- `ple_stream.py`: make qwen4_exp's PLE n-gram tables stream instead of going resident (`install_ple_stream()`)
- `topk_cache.py`: the teacher top-k cache (dwq_cache_teacher format): writer, reader and the truncated KL that `score kl` and `fit distill` share
- `clamps.py`: clamp counting for act-stats: `ClampCounter`, house-corpus ids (family/deepseek_v4's hook uses them)
