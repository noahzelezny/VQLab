# core/box/ — this machine and its services

This machine's memory (available, holders, pressure, the MLX limit), its die
temperature and thermal limits, and
the operator's alert command, the GPU lease every GPU tenant takes in turn, the exo cluster's API as the
GPU gate reads it, the Knurlogic HTTP/job client, and the Knurlogic
architecture finder behind `vqlab.use_knurlogic_arch()`.

## Rules that bite
- Part of the core layer (L1): imports nothing from `vqlab.family` or above.
- Machine-specific values (lease path, hosts) come from `vqlab.config`, never from code.

## Files
- `gpu_lease.py`: the GPU lease file every GPU tenant flocks in turn (`lease_path`, `lease_holder`; box_quiet, ops/, queue/ and the MCP server)
- `exo.py`: the exo cluster's HTTP API as the GPU gate reads it: is an instance placed?
- `knurlogic_client.py`: Knurlogic HTTP/job client helpers (`post`, `models` (GET /v1/models), `entry`, `ready`, ...; bench and gate arms, gen-evals' served identity)
- `arch_finder.py`: the Knurlogic architecture meta-path finder behind `vqlab.use_knurlogic_arch()` (`install_arch_finder()`)
- `memory.py`: this machine's memory: `available_bytes` (vm_stat / MemAvailable), `top_holders`, `pressure`, `require_bytes` (refuse with `TooLargeForMachine` when larger than this machine's RAM outright, or pause with `MemoryPressure` when it would fit an idle machine), `guard` (a job's preflight: require_bytes then the MLX limit; its record says `limit_applied`; `--force-memory` skips it), `watchdog` and `step_watchdog` (the check a job calls between steps / layers / batches: the pressure check, the swap protection, then the thermal pause, which `--force-memory` leaves on; pass the job's memory record and its `thermal_pauses` land beside the estimate in state.json / the results), `apply_limit` (the MLX cap: a last stop, not swap protection), `cap_cache` (MLX's freed-buffer cache held at `CACHE_LIMIT_BYTES`, 8 GiB: the cache sits outside the active peak a job measures and otherwise grows to the memory limit; `guard` applies it even under `--force-memory`, and the scorers / fit-moe that run without `guard` call it themselves), `wait_for_room`; exit 75 (`PAUSED_EXIT`) means paused, resume later; `exit_codes()` turns them into a job's exit (`TooLargeForMachine` a REFUSED line, `MemoryPressure` its report and exit 75), the one place every CLI does it
- `device.py`: `default_device(name)`, MLX's default device set for a block and restored after it (a command's `--device cpu`, a selftest fixture): never a bare `mx.set_default_device` in code another caller shares a process with
- `alerts.py`: the `[alerts] command` of vqlab.config, run with the step name and a memory report when a step pauses or fails
- `thermal.py`: this machine's die temperature (`die_temp`: the PMU tdie sensors over IOKit HID via ctypes, no root; None where unsupported, and every consumer then does nothing), `Limits` (the `[thermal]` table of vqlab.config: `hot_c` 80, `cool_c` 70, `max_pause_s` 600, `poll_s` 15; each box's config file sets its own; why those defaults is in the module; a bad table is `BadLimits`, refused at `memory.guard` before the load), `wait_until_cool`, the pause log (`log_pause` / `paused_seconds`: <records>/thermal-pauses.jsonl, every pause on this box with the pids it held, which the queue runner reads to leave pause time out of a step's timeout; `held_now(pid)` says a pause has begun and not yet ended: the in-process `pausing` marker, the guard's `guard_paused_path` list, or a stopped process), and `ThermalWatch` (the in-process pause a job's step watchdog runs: sleeps while hot, logs, appends each pause to the job's record as `thermal_pauses`)
