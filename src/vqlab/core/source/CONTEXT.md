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
- `mem_budget.py`: per-block eager-eval budget for the streamed probes, minus the tensors a `streamed` matcher names (the --stream-ple PLE shards, `stream_score.streamed_tables`: never read by the forward, so they neither take the budget nor push the expert stacks lazy into its GPU command buffer, F200), their layer walk (`stream_layers`) and the qwen3_5 family's per-chunk layer call (`qwen3_5_chunks`: the streamed scorer, `reselect calibrate --stream` and `layer-leverage`); `stream_rows`: the same walk over several rows, every row through a layer before the next loads, each row's input and layer cache dropped once it has passed (one weight read for N rows, each row's arithmetic its one-row walk's); `row_logits`: each row's head in chunks, one row's logits at a time
- `mem_estimate.py`: the memory pricing primitives every stage's estimate composes (logits, the top-k forward, KV cache and recurrent state per token / sequence, mlx-lm's padded batch cache); `core/box/memory.guard` refuses what does not fit; `hidden_bytes_per_token`: one position of the residual stream between layers (hidden size x hyper-connection streams, bf16), what a multi-row streamed pass holds per row; `row_ids_bytes_per_token`: the ids a row keeps through the walk (qwen4_exp's PLE lookup, deepseek_v4's hash-routed layers)
- `ple_stream.py`: make qwen4_exp's PLE n-gram tables stream instead of going resident (`install_ple_stream()`; each table is bound to its own layer's shard keys, `_same_table`, since every PLE layer has a shard_0)
- `topk_cache.py`: the teacher top-k cache (dwq_cache_teacher format): writer, reader and the truncated KL that `score kl` and `fit distill` share; `BatchTopK`: a teacher batch's top-k from something other than a resident forward (stream-score's scored rows), taken by `score_batches` / `write_sharded`; `save_safetensors_atomic`: a safetensors file whole or not at all
- `clamps.py`: clamp counting for act-stats: `ClampCounter`, house-corpus ids (family/deepseek_v4's hook uses them)
- `chat_spans.py`: the span type of every token of a rendered Qwen3.5 / 3.6 conversation (`Span`, `classify`, `token_spans`) and the one Chuck-message -> chat-template converter (`chat_messages`, `tool_schema`), shared by `score agreement` and `fit dspark data`
