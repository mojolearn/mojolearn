# Running the IDENTICAL switch grid over lq

`tools/six_lane_grid_lq.py` turns a grid plan into `lq add` lines, one file per box. After the runs it turns the
lq results and job logs into the three inputs that `tools/six_lane_grid_decide.py` reads. It never builds, races
or connects to a box. Lanes queue nothing. The orchestrator feeds the lines and copies the results back.

## Commands

```bash
# 0. Freeze one commit for the round and push it. Both arms build from this branch.
#    A moving main mixes heads; collect then reports INCOMPLETE identity.
git push origin <sha>:refs/heads/grid/freeze-<date>
python3 tools/six_lane_grid.py --crosses auto --cap 0 --out ~/mojolearn-evidence/grid-lq/plan

# 1. Render one lines file per box (laptop, metadata only)
for v in nvidia amd; do
  python3 tools/six_lane_grid_lq.py render --plan-dir ~/mojolearn-evidence/grid-lq/plan --vendor $v \
    --branch grid/freeze-<date> --b-repeats 3 --out ~/mojolearn-evidence/grid-lq/$v.lines
done

# 2. Feed each box (orchestrator; one loop per box, resumable).
#    Waits while the box has >= 4 unfinished jobs; checks every 300 s.
bash tools/six_lane_grid_lq_feed.sh nv  ~/mojolearn-evidence/grid-lq/nvidia.lines 4 300 > ~/mojolearn-evidence/grid-lq/feed-nv.log 2>&1 &
bash tools/six_lane_grid_lq_feed.sh amd ~/mojolearn-evidence/grid-lq/amd.lines    4 300 > ~/mojolearn-evidence/grid-lq/feed-amd.log 2>&1 &

# 3. Progress (grep-sized): the run id is in <lines>.json totals.run_id
lq results nv  '<run_id>' | tail -5
lq results amd 'NO-RESULT|CMD .* rc=[1-9]' | tail -5

# 4. Collect. The orchestrator copies two files per box:
#      /root/lq/results.txt
#      a dump made ON the box: grep -H -E '^(ALGOS|GRIDBB)' /root/lq/out/*/*.log > /root/lq/grid-logs.txt
python3 tools/six_lane_grid_lq.py collect --plan-dir ~/mojolearn-evidence/grid-lq/plan \
  --results ~/mojolearn-evidence/grid-lq/nv-results.txt ~/mojolearn-evidence/grid-lq/amd-results.txt \
  --logs ~/mojolearn-evidence/grid-lq/nv-grid-logs.txt ~/mojolearn-evidence/grid-lq/amd-grid-logs.txt \
  --out ~/mojolearn-evidence/grid-lq/collected

# 5. Decide (unchanged tool; pass the plan's matrix, not the committed default)
python3 tools/six_lane_grid_decide.py --matrix ~/mojolearn-evidence/grid-lq/plan/grid-matrix.json.gz \
  --verdicts ~/mojolearn-evidence/grid-lq/collected/grid-verdicts.json \
  --identity ~/mojolearn-evidence/grid-lq/collected/summary.json \
  --quality  ~/mojolearn-evidence/grid-lq/collected/quality.json \
  --out ~/mojolearn-evidence/grid-lq/decide
```

`render` options: `--only-lanes`, `--phase factorial|pairwise`, `--budget-hours H`, `--b-group-size N`
(default 8 workloads per incumbent line), and `--lanes-json`/`--board-json` (registries for tests).

`--budget-hours H` keeps A lines in order while their races plus the new workloads' B repeats fit in H hours.
Each race is costed at half the plan's pair time: nvidia 38 s, amd 24 s per pair.

`collect` options: `--min-samples` (default 2 incumbent repeats for a floor) and `--run-id` (one run, or several passes: `--run-id R1 R2` or `--runs R1,R2`).

## Second pass over the undecided configurations

Most first-pass cells sit inside the noise floor. `render --rerun-undecided <decide dir>` gives those a second data
point without re-running what is decided:

- **Selected:** configurations whose measured cells are all NO_VERDICT/INCOMPLETE in `grid-decisions.json`
  (`configurations[*].rows[*].timing` is the case verdict over both vendors, so NO_VERDICT/INCOMPLETE means undecided
  on at least one vendor). Only those NO_VERDICT/INCOMPLETE cells are re-run. An UNMEASURED cell is first-pass work
  still owed (or a refused route), so it is not re-run.
- **Skipped:** any configuration with a FASTER/SLOWER cell (timeouts count as SLOWER), a BROKEN cell (the candidate
  race failed), a quality WORSE cell or an identity MISMATCH cell. Also skipped: any configuration whose assignment
  touches a final control (PROMOTE, SPLIT, DELETE, HOLD_IDENTITY, HOLD_QUALITY, meaning already flipped or acted on)
  or a control named in `--skip-controls`. HOLD_BROKEN waits for a fix, so it is not final. `--skip-broken-controls`
  skips those configurations too.
- **Lines:** same format and pack ids. The run id is new (default `<plan run id>r2`, or `--rerun-id`), so the
  collector keeps the passes apart. Each workload group the selection touches gets `--b-repeats` incumbent lines
  (default 1 here).
- **Totals:** configurations, lines and races per box. `projected_race_hours` uses the plan default per race.
  `measured_race_hours` (`--first-pass <collect dir>`) uses the first pass' timed medians where they exist. Those
  medians are the timed fit only, so this figure is a lower bound on box time.

`collect` over several passes:

- **Ratio:** each pass' A is divided by the median of the same pass' B. The cell's log ratio is the mean over its
  passes. `passes`, `pass_runs` and `pass_log_ratios` are recorded per vendor. If a pass has no incumbent of its own,
  it falls back to the other passes and is listed in `b_from_other_pass`.
- **Floors:** the incumbent repeats of every pass are pooled at one head.
- **Quality:** each pass is judged against its own incumbent. A pass that is WORSE outranks FAIL, which outranks
  TIMEOUT, then SAME, then BETTER. `pass_verdicts` is recorded.
- **Identity:** NVIDIA vs AMD, judged as before on the last pass. If the candidate digest changes between passes on
  one vendor at one head, arm A is `MISMATCH_RUN`: a run-to-run bits bug, like the RidgeCV warm/cold one. It is
  listed in `collect-report.json` `mismatch_run` and printed as a `MISMATCH-RUN` line. Decide counts it as
  identity not established (not MATCH). An incumbent digest that changes run to run stays MISMATCH, as before, and
  is also listed in `mismatch_run`.

```
G=~/mojolearn-evidence/grid-lq
# once pass one is complete (collect + decide as above): render pass two per box
for v in nvidia amd; do
  python3 tools/six_lane_grid_lq.py render --plan-dir $G/plan --vendor $v --branch <frozen branch> \
    --prebuilt /root/grid-prebuilt --rerun-undecided $G/decide --first-pass $G/collected --out $G/$v.rerun.lines
done
bash tools/six_lane_grid_lq_feed.sh nv  $G/nvidia.rerun.lines 4 300 > $G/feed_nv_rerun.log 2>&1 &
bash tools/six_lane_grid_lq_feed.sh amd $G/amd.rerun.lines    4 300 > $G/feed_amd_rerun.log 2>&1 &
# collect both passes into a new dir, then decide from it
python3 tools/six_lane_grid_lq.py collect --plan-dir $G/plan --run-id <run> <run>r2 \
  --results $G/nv-results.txt $G/amd-results.txt --logs $G/nv-grid-logs.txt $G/amd-grid-logs.txt --out $G/collected2
python3 tools/six_lane_grid_decide.py --matrix $G/plan/grid-matrix.json.gz --verdicts $G/collected2/grid-verdicts.json \
  --identity $G/collected2/summary.json --quality $G/collected2/quality.json --out $G/decide2
```

## Repair pass for cells that failed on tooling (`--only-workloads`, `--repair-runs`)

A race that failed for a tooling reason (a missing pip package or binding on the box, a missing runtime env) is not a
measurement. Render only the affected workloads under a new run id (new tags, so the fed-tags ledger skips none), then
collect with that run as a repair pass: where it measured a cell, the earlier passes' FAIL verdicts for the cell are
superseded (kept in `pass_verdicts` and `superseded_fail_passes`); a FAIL in the repair pass, or any WORSE, still stands.

```bash
# grid ge123e6f9 neural redo: torch for the Mamba conductors, _mojolearn_linalg for mlp-train-step, the expected
# GEMM profile env for MOJOLEARN_IDN_GEMM_LEAF=3 (all three are on the line, so the frozen branch's runner serves them)
for v in nvidia amd; do python3 tools/six_lane_grid_lq.py render --plan-dir $G/plan --vendor $v --branch grid/freeze-20261007 \
  --run-id ge123e6f9r1n --only-workloads neural:mamba1-forward,neural:mamba2-forward,neural:mamba3-forward,neural:mlp-train-step,neural:gemm \
  --prebuilt /root/grid-prebuilt --out $G/$v.cmd.neural-redo.pb.lines; done
python3 tools/six_lane_grid_lq.py collect --plan-dir $G/plan --run-id ge123e6f9 --repair-runs ge123e6f9r1n \
  --results $G/nv-results.txt $G/amd-results.txt --logs $G/nv-grid-logs.txt $G/amd-grid-logs.txt --out $G/collected
```
`--only-workloads` takes workload ids or family prefixes ending in `:` (`neural:` = every neural workload). A neural
workload carries no dataset in the plan: the line races the dataset bench_board plans for the lane
(bench_board_neural DATA_OF: `bytes` for lm-*, `gaussian` for the rest).

## Two routes, one line per build

Every line carries `MOJOLEARN_GRID_TAG=<run>.<...>`. The run id is a hash of the plan files, so collect ignores
lines from another campaign.

A lines carry `MOJOLEARN_BUILD_DEFINES=<D1=1,D2=3>` with the pack's define set. A pack is the planner's set of
configurations that share one define set (`grid-plan.json` `builds.packs`), so one build covers them all. B lines
(the incumbent) carry no defines. Each workload's B is repeated `--b-repeats` times, spread evenly through the
file; the repeats are the noise floor.

**RACE: `expanded:` workloads** (tools/bench_board_algos.py lanes)

```
lq add nv RACE <branch> <lane[,lane]> <ds[,ds]> MOJOLEARN_GRID_TAG=<run>.<pack> MOJOLEARN_BUILD_DEFINES=...
lq add nv RACE <branch> <lane@ds,...> PAIRS MOJOLEARN_GRID_TAG=<run>.B<grp>r<k>
```

- box_job.sh runs overlay_race_job2.sh and prints one `ALGOS ... median_ms= quality={json} digest=<16 hex>` line
  per race.
- THE ARM IS THE CORE C LIBRARY (2026-12-08). No line carries `BUILDS=` any more: the old binding shards
  (`bindings/build_<x>.sh`) went with the old package. The arm is the core library of the box's column (sm_89 /
  gfx942, identical) built with the line's `MOJOLEARN_BUILD_DEFINES` by `tools/ops/capi_arms.sh` (which calls
  `tools/ops/capi_build.sh --define ... --out-dir`) and loaded by the shipped adapter through the arm's
  `MOJOLEARN_LIB_DIR` / `MOJOLEARN_LIB_NAME`. On a RACE line box_job.sh must do that build itself (box-side change,
  owed: see the lane's WIRING note); CMD lines build it in tools/six_lane_grid_bb.py.

**CMD: every other family**, through tools/bench_board.py

```
lq add nv CMD <branch> <run>.<pack>.bb MOJOLEARN_GRID_TAG=<run>.<pack>.bb MOJOLEARN_BUILD_DEFINES=... \
   $PWD/.pixi/envs/default/bin/python tools/six_lane_grid_bb.py --tag <run>.<pack>.bb --vendor nvidia \
   --race classical:kmeans:taxi --race trees:rf:istella ...
```

- The B lines use the tag `<run>.C<grp>r<k>`.
- The mapping:
  - `classical:L@dataset=D` -> `classical/L/D`
  - `more:L@dataset=D` -> `classical2/L/D`
  - `neural:L` -> `neural/L/<its data>`
  - tree `L:D` -> `trees/L/<board dataset>`. Task lanes map their driver dataset back through
    `TREE_TASK_DATASETS`: `gbdt-multiclass:taximc` -> taxi, `gbdt-rank-*:istellarank` -> istella,
    `gbdt-categorical:taxicat` -> taxi.

  Each (family, lane, dataset) must be a race that `bench_board.plan_races` plans in IDENTICAL on the vendor.
- box_job.sh (CMD) makes a detached worktree of the branch, with every `MOJOLEARN_*` token exported (the box
  delegate's change of 2026-10-07; the tokens also sit before the interpreter as an environment prefix), and runs the
  command in the worktree.
- tools/six_lane_grid_bb.py:
  0. Gets the arm: the prebuilt one in `<tree>/build/grid-arm` (installed from a `PREBUILT=` store), else
     `tools/ops/capi_arms.sh --target sm_89|gfx942 --mode identical --out-root <job dir>/arm A=<defines>` (B: no
     defines); exports its `arm.env` to every bench_board child and prints `GRIDBB-ARM ...`. A failed build ends
     the line with `GRIDBB-DONE ... arm=BUILD-FAILED`.
  1. Puts the tree's shipped adapter (`python_capi`) on the pixi interpreter with a `.pth` file (bench_board drops
     `PYTHONPATH`). It also installs scikit-learn if it is missing.
  2. Runs `bench_board.py --modes identical --rows full --rounds 1 --no-infer --skip-install --python-env
     <that python> --cache /root/board-0833/cache --no-smoke-gate`. Our arm only, since the opponent store at
     `<job dir>/opponent-store.jsonl` is empty. Output goes to `--out /root/lq/out/<id>/bb` (the job dir outlives
     the worktree). It runs once per (family, dataset set), so only the requested cells race.
  3. Prints one `GRIDBB tag= vendor= head= family= lane= dataset= status= median_ms= hash=<16 hex> quality={json}`
     line per requested race, from `bb/board.json`, and then `GRIDBB-DONE`. results.txt gets only the CMD log's
     last line, so collect reads the GRIDBB lines from the log dump.

**Output digests.** Every bench_board cell carries `hash`:
- trees: the FSPEED prediction hash.
- classical, classical2, algos: the last round digest.
- neural: the last round digest. The training lanes (lm-train-step, samba-train-step) had none, so
  `bench_board_neural.outputs_digest` now hashes the race's saved outputs (sha256, 16 hex). It is recorded as
  `outputs_digest`, printed as `NEURAL-DIGEST`, and used by `bench_board.classical_cells` when the rounds carry
  no digest.

**Box prerequisites for CMD lines.**
- The board caches under `/root/board-0833/cache`: ctd-data, more-data and algos-data blocks. bench_board preps a
  missing block itself, untimed, once.
- The taxi/Istella npz under bench_board's `--data-root` default (`$GBM_BENCH_DATA` or `~/datasets/gbm-bench`).
- pip in the pixi env. The script bootstraps it with ensurepip, as overlay_race_job2.sh does.

## Prebuilt arms (build once on a CPU box, race on the GPU boxes)

(The per-binding prebuild of `tools/six_lane_grid_prebuild.py` went with the old binding shards, 2026-12-08.) An
arm is one core C library per (vendor, define set). `tools/six_lane_ab.py compile` builds the grid's arms on a
CPU-only Linux x86_64 box (cross compiles: the target is explicit), all arms of one column in ONE
`tools/ops/capi_arms.sh` call: arms side by side, one compiler thread each, as many as the box's memory admits
(`tools/ops/box_mem_sched.sh`; estimate the box's measured peak of the column, else 100 GiB: a full library peaked at
93 GiB), and writes the store `<output>/<vendor>/lookup.tsv`.

```
python3 tools/six_lane_ab.py compile --plan experiments/six_lane_integration/grid/grid-build-plan.json \
  --vendor nvidia --nvidia-target native --nvidia-arch sm_89 --output /root/grid-prebuilt
python3 tools/six_lane_ab.py compile --plan ... --vendor amd --accelerator gfx942 --output /root/grid-prebuilt
python3 tools/six_lane_grid_lq.py render ... --prebuilt /root/grid-prebuilt --out ~/mojolearn-evidence/grid-lq/nv.txt
```

- Store layout: `<store>/arms/<target>-identical/<key>/libmojolearn_core_<target>_identical.so` (+ build.log,
  arm.env, arms.tsv), `<store>/<key>/receipt.json` (defines, source closure sha, compiler, source sha, host),
  `<store>/<vendor>/lookup.tsv` (first line `# source_sha=...`; rows `defines_sha  library path  sha256  name`, the
  define-set key `six_lane_ab.defines_sha`: NAME alone = NAME=1, the mode define dropped, sorted unique).
- Install (`tools/six_lane_grid_install_prebuilt.sh <tree> <vendor> <defines-csv|-> <builds-csv|-> [store]`): exit 0
  when the arm was copied to `<tree>/build/grid-arm` with its `arm.env` and sha-verified; exit 2 when the store is
  missing, was built from another commit than the tree's HEAD, the define set is absent or the file is corrupt:
  tools/six_lane_grid_bb.py then builds the arm itself.

## Collect outputs (`--out`)

| file | schema | read by |
| --- | --- | --- |
| `grid-verdicts.json` | `mojolearn.six-lane-timing-verdicts/1` | decide `--verdicts` |
| `summary.json` | `mojolearn.six-lane-comparison/1` | decide `--identity` |
| `quality.json` | rows | decide `--quality` |
| `floors.json` | `mojolearn.six-lane-aa-floors/1` | the floors from the B repeats |
| `collect-report.json` | | coverage and job health |

**`grid-verdicts.json`.**
- scored = A_ms / median(B_ms), with B from the same head when it exists.
- floor = log(p90/p10) of the B repeats with 4 or more samples, else log(max/min) (`six_lane_timing._spread`).
- The verdict comes from `six_lane_timing.judge`: FASTER or SLOWER only beyond the floor on both NVIDIA and AMD,
  in the same direction. Only the scored phase is judged.

**`summary.json`.** `arms.A` and `arms.B` compare the NVIDIA digest with the AMD digest. Each arm is one of:
- MATCH: the digests are equal.
- MISMATCH: same head, different digests. Also used when the incumbent's digest changes from run to run on one
  vendor.
- INCOMPLETE: a digest is missing or the race failed. Also used when the digests differ and the heads differ.

**`quality.json`.** One row per configuration, workload and vendor. The A quality JSON is compared with B's,
metric by metric:
- WORSE or BETTER: a metric moves beyond 1e-6 relative.
  - Lower is better: rmse, logloss, inertia, error, residual, diff, ...
  - Higher is better: accuracy, auc, r2, trustworthiness, recall, silhouette, ...
- SAME: every judged metric is within that tolerance.
- FAIL: the A race failed.
- PENDING: there is no incumbent.

Keys with no known direction are listed in `unjudged`.

**`collect-report.json`.** Coverage per vendor (MEASURED/FAILED/MISSING/REFUSED), plus these job-health lists,
which should all be empty:
- `no_result`: RACE jobs that reported no result.
- `jobs_without_algos`: a RACE job whose results line lost its ALGOS text to the cut, with no logs to fill it.
- `truncated_without_log`.
- `cmd_jobs_without_gridbb`: a CMD job with no GRIDBB lines in the dump.

## Totals at this branch (`--crosses auto --cap 0`, after the planner dataset fix; nvidia and amd identical)

| | per box |
| --- | --- |
| plan cells | 3,354 |
| cells raced (A) | 2,361 (70%) |
| RACE A cells (expanded) | 535 |
| CMD A cells: neural / trees / classical / classical2 | 932 / 670 / 174 / 50 |
| lines (= builds) | 1,285 |
| A lines: RACE / CMD | 145 / 1,038 (factorial 252, pairwise 931) |
| B lines: RACE / CMD | 36 / 66 (3 repeats; 186 + 201 races) |
| configurations / workloads | 1,707 / 129 |
| projected race hours | nvidia 14.5, amd 9.2 |

The projected hours count only the races, at the plan's median pair time. Build time is not counted: each of
the 1,285 lines is a fresh worktree, pixi install, libMojolearnMath and its bindings. Tree and neural races also
run longer than the median.

**Refused cells: 993 per vendor (28 workloads), each named with its reason in `<lines>.json`.**

| refused | cells | reason |
| --- | --- | --- |
| rf, et: `istellamc`, `istellareg`, `taximc`, `taxireg`, `year` | 480 | tree driver datasets with no board race (the board races these lanes on taxi/istella only) |
| gbdt-symmetric(-1000), gbdt-depthwise, gbdt-lossguide: `istellareg`, `taxireg`, `year` | 336 | same |
| gbdt-ordered: `istellareg`, `taxireg` | 94 | no board dataset in `TREE_TASK_DATASETS` |
| `iforest:anomaly` | 47 | the board races iforest on taxi/istella |
| `gbdt-categorical:criteo` | 32 | criteo is not a board dataset |
| `expanded:sgd-reg@regression_report` | 4 | lane variant; no race form |

**Fixed in the planner** (`tools/six_lane_grid.py map_workloads`). `expanded:` and `more:` workloads now keep only
the datasets their board lane races:
- the time-series lanes race `taxi-hourly` and `synthetic`;
- `lu-solve`, `more:arima` and `more:ets` race `synthetic`.

**Accepted with a note.** 22 `@input=` variant workloads (classification-full-v1, tsvd-full-v1) race the board's
own full-row block, not the registered variant input.
