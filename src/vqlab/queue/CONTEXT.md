# queue/ — Queue: run lists of commands, overnight, from pinned code

Layer L11 (tests/test_layering.py). It launches commands BY NAME through
`vqlab.commands` (`python -m vqlab.cli <cmd>`) and never imports a tool
module, agents/, selftest or cli. The GPU lease and the exo check it shares
with the MCP server live below it, in `core/box/gpu_lease.py` and `core/box/exo.py`.

## Inputs
A queue file (JSON: `name`, `commit`, `python`, `steps` of `cmd`|`script`,
`args`, `expect`, `preflight`, ...; full format in `runner.py`'s docstring);
`validate`'s artifact list (`caches/validate/queue.jsonl`).

## Process
- `runner.py` — `vqlab queue run|status|list|wait|stop` (CLI `main`); `run()` is
  the runner process: take the GPU lease, drain the steps, tidy preflight
  outputs and the pinned worktree. `run_step()` checks then runs one step
  with retries. A step's `timeout_s` counts ACTIVE time: the thermal pauses
  that held its pid (in-process or by `lab thermal-guard`, both in
  `core/box/thermal`'s pause log) are left out, logged, and recorded as the
  step's `thermal_pause_s`; a pause still in progress at the deadline (`thermal.held_now`) keeps it waiting. The credit is by pid: `cmd` steps get it, a `script` step whose vqlab runs in a child times out on wall time.
  A runner claims its queue (status running) before it waits on anything.
  A queue's `after` is resolved at launch (`_pin_after`, before `--detach`)
  into state's `after_resolved`, then waited on without the GPU lease
  (`after.wait`); the pin and the reservation are re-checked after it, and a deferral
  then alerts. `waiting_on` (only while the runner lives) and `note` show in
  `queue status`, MCP `queue_status` and Jobs; the ETA is unknown while waiting.
- `after.py` — a queue's `after`: `resolve` (dirs or names; a name is the
  newest full run; a dir must be absolute and is stored resolved), `pin`
  (once, at launch; refuses a name that had already ended, and a dir that
  ended other than passed), `cycle`, `wait` (a stop ends it within a second). What fails a wait, exactly: an upstream whose
  `live_status` is failed/stopped/deferred/died; a cycle through upstreams'
  `waiting_on`; an upstream `created` with no live runner for
  CREATED_GRACE_S; an upstream whose state.json is gone; an upstream on
  another box whose `queue wait` there (`remote.status_on`, every
  REMOTE_CHECK_S, via `vqlab.queue.runner` so the peer's run log stays
  clean) reports it ended; the queue's `after_timeout_s` (a positive number;
  absent: unbounded). NOT detected: a dead runner on a box that cannot be
  asked -- ssh unreachable (exit 255) or the check failing there -- which is
  printed once, then bounded only by `after_timeout_s`. A refused queue
  keeps no `after_resolved`, so resuming it resolves, and refuses, again.
- `steps.py` — the step schema (`validate`), the args a step runs with
  (`preflight_args`, `redirect_outs`), the checks before it may run
  (`static_check`: input paths exist IN THE PINNED TREE; `pin_check`:
  scoring steps refuse an unsmoked pin), its argv and env. A step may
  declare an `env` map (string keys to strings; not one the runner owns:
  PYTHONPATH, VQLAB_QUEUE*, PREFLIGHT_OUTS_ENV); `env()` applies it, then the
  runner's keys win. A preflight inherits the step's env unless `preflight.env`
  sets its own (validated the same way). The map a run applied is written as
  `KEY=value` lines above the command in `cmd` and as `env` in the verdict.
- `files.py` — queue dirs (`queues_dir()` = `config.queues_dir()`),
  state.json (`load_state`, `save_state`), `create()` (pin a worktree, or
  an installed package by version + hash). Schema string `"vqlab.queue/1"`
  is data in every state.json: never rename it.
- `report.py` — `status` (with ETA), `list_queues`, `wait` (judged from
  state.json; a dead runner is terminal).
- `remote.py` — `queue run --on BOX` (a box NAME or its hostname):
  reservation, remote path READ check over ssh (an input an earlier step
  writes is not probed: `steps.earlier_output`, the rule preflight chains by), fast-forward the box's clone,
  launch detached there; `resume_on` resumes a queue dir there the same way
  (`--on BOX --resume QDIR`); `stop_on` stops such a queue over the same ssh path,
  and `status_on` asks that box's `queue wait` how it judges one (after.py).
- `eta.py` — ETAs from progress lines or past runs of the same step.
- `reserve.py` — `vqlab reserve`: who has a box until when; `queue run`
  refuses a box reserved for someone else.
- `validate.py` — `vqlab validate`: the overnight validation queue that
  drains artifacts through the gates (by command name), never publishes.

## Outputs
`<records>/queues/<stamp>-<name>/` (queue.json, state.json,
steps/NN-name/{cmd,stdout,stderr,verdict.json}, tree/ while running).

## Rules that bite
- Never a bare `queue` alias, and no bare alias for queue/'s generic
  stems (`_layout` asserts it): `import queue` is the stdlib's in every vqlab process
  (tests/test_queue_package.py). Always `vqlab.queue.<module>`.

## Files
- `after.py`: a queue's `after`: resolve it once, then wait until its upstreams pass or cannot
- `eta.py`: ETAs for `queue status` / MCP queue_status, from the data
- `files.py`: queue files on disk: where queues live, state.json, creating one
- `remote.py`: `queue run --on BOX`: launch or resume on another box after checking every path reads there; stop it there; `status_on` asks it how it judges a queue
- `report.py`: `queue status | list | wait`: read queue state, never change it
- `reserve.py`: `lab reserve`: who has a box until when, visible to every box
- `runner.py`: `lab queue`: run a list of steps from pinned code, under the GPU lease, failing loudly; a memory pause (exit 75) backs off and relaunches without spending a retry, and a pause or failure runs the `[alerts] command`
- `steps.py`: queue steps: the schema, the arguments a step really runs with, pre-run checks
- `validate.py`: `gate validate`: drain artifacts through the release gates overnight; never publish
