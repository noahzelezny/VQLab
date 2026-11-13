# core/artifacts/ — an artifact on disk

What an artifact directory holds and how it is read: its layout, its size
check, the MoE code packing, the pin record every scorer reads, the numerics
stamp fields, and comparisons against its Hugging Face repo.

## Rules that bite
- Part of the core layer (L1): imports nothing from `vqlab.family` or above.
- Machine-specific values (storage roots) come from `vqlab.config`, never from code.
- Artifact writers build through `util.fs.building`: `write_with_tensors` / `write_rewritten` write into the dir they are given and clean nothing up, so a killed or refused write leaves only `<out>.partial`, which the next run replaces. `write_with_tensors` checks every shape and dtype against the shard headers before writing.

## Files
- `artifact.py`: the one place that knows how an artifact directory is laid out (incl. `vq_tables`, every VQ table's original shape from vq_embed / vq_ple; `stage_modules` over `stage_module` / `stage_key`, the staged format's spelling; `int_tensor`, a small integer tensor read without MLX), and `text_config(cfg)`, the one reading of a config.json's language-model block (a VLM's `text_config`, else the config), and `SAFETENSORS_DTYPES` / `mx_dtype`, the one safetensors-dtype -> mx dtype map
- `artifact_size.py`: an artifact's index total_size checked against its shards' tensor bytes, and `text_bpw` (THE whole-model bpw: text bytes x 8 over text weights at their original shapes, plus the VQ-surface rate; `name_check` holds it against the bpw in the directory name) -- the library half of `vqlab size`; the command is `ship/size.py`
- `codepack.py`: the one packing decision for MoE expert codes, shared by `vqlab pack` and `fit-moe --pack`
- `pin_record.py`: the pin record (`vqlab_pin.json`) and the check every scorer runs on it
- `stamp_fields.py`: what a numerics build stamp holds, and how two are compared and printed
- `hub.py`: Hugging Face Hub comparisons: what a local artifact holds vs its repo
- `staged_bundle.py`: the ONE composition of a staged model.py (config `vq_stages`): a MoE bundle + `runtime/vq_stage.py` + its install line (`compose`), and the check that a bundle ends with the current text (`split`). The MoE bundler, `fit refine write` and `mask` (via `refine_write.write_staged_files`) and `gate check-bundle` all go through it
