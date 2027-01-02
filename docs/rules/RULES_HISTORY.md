# Rules history (verbatim)

This file is HISTORY, not rules. It holds the complete text of `AGENTS.md` and `CLAUDE.md` as they stood at commit
2c1b720133 (2026-11-09), before the consolidation, so that no dated statement, rationale or finished campaign
instruction is lost. The current rules are in [AGENTS.md](../../AGENTS.md). The map from each passage below to its
current place is in [RULES_CONSOLIDATION_2026-11-09.md](RULES_CONSOLIDATION_2026-11-09.md). Never edit the quoted text;
append new dated history below it.

## AGENTS.md at 2c1b720133

### Agent working rules

#### The name is Mojolearn, with a capital M (Andrew, 2026-11-02)

- In prose (docs, docstrings, README, site, paper, emails, release notes, commit
  messages and replies) write **Mojolearn**: capital M, the rest lower case.
  Never "mojolearn", "MojoLearn" or "MOJOLEARN" as the name.
- Code stays lower case: the package, module and command names (`pip install
  mojolearn`, `import mojolearn`, `python -m mojolearn verify`), paths, URLs and
  domains (mojolearn.org). Put them in backticks when they appear in prose.

#### Bits may change between versions (Andrew, 2026-11-05)

- Breaking bitwise identity across versions is OK. We only need to maintain
  bitwise identity across GPU vendors (Apple, NVIDIA and AMD) within one
  version.
- Never hold a performance fix, a correctness fix, a smaller verification
  fixture or a better fold order because it changes the bits an older version
  produced. Change every vendor column and the host column together, then
  record the new reference in the release's one verification round.
- Restated (Andrew, 2026-11-08): it is OK to change bits between versions.
  Bits must match across GPU vendors within one version, and that is the only
  bits requirement. A refactor, consolidation or cleanup lane takes the faster
  or simpler path even when it changes bits; "keeps the old bits" is never a
  reason to keep a duplicate path, a slower kernel or a serial fold.

#### Fix everything before a release (Andrew, 2026-11-08)

- We fix everything we can before a release. We do not release while there is
  more work to incorporate: known regressions, planned refactors, owed fixes
  and owed deletions all go in first.
- No piecemeal releases. A release is never cut to ship part of a program
  (for example a few regression fixes ahead of the executor consolidation)
  while the rest is still open.
- Measure before the release: time the candidate build on NVIDIA and AMD
  against the last release and the paper baseline, fix every regression found,
  and measure again. Only a candidate with no open regression is frozen.
- Order: all code in, one compile, measure, fix, measure again until clean,
  freeze, the one verification, publish.

#### Mojo rules that cost a build round (Andrew, 2026-11-09)

Each of these compiled badly or hung during the pre-0.8.67 integration. Follow
them when writing Mojo; lanes do not compile, so the compiler will not catch
them for you.

- Never name a parameter `out`. It is a reserved word (an argument
  convention), and the compiler reports "expected argument name". Use `dst`
  or `y_out`.
- A function launched as a kernel must not also be called from another
  kernel. The build fails with "compile offload result missing kernelId" and
  no source location. Put the body in an `@always_inline` helper and have
  both kernels call it.
- No mutual recursion across admission helpers (or any helpers on the host
  bindings' import path). The compiler deadlocks at 0% CPU instead of
  reporting it.
- Hold a device buffer or view in a `var` before taking a pointer for a
  kernel. A pointer from a temporary or an immutable borrow is not mutable
  and the launch is refused.
- No call as a default argument value (for example
  `binding: PythonObject = PythonObject(None)`). Defaults are evaluated at
  compile time. Pass the value at the call site.

#### Verify once, before the release, at the very end (Andrew, 2026-11-05)

- Verification happens before a release only, once: one global verify of
  every lane on every device, from the built wheels. Nothing is verified after
  a release.
- No same-bits checks during development. Do not queue or run identity (ID)
  checks per lane, per fix or per merge. Fix everything in code first; the one
  global verify at the very end is the only same-bits check.
- A cross-vendor mismatch found by that verify is a bug to fix in code, then
  the affected lanes run again. It is never a reason to add checks earlier.
- This supersedes older instructions that ask a lane to queue ID checks.

#### Peer communication only for execution (Andrew, 2026-10-29)

- Contact peers or other agent threads only when necessary to execute the
  authorized work, such as resolving ownership, coordinating a dependency,
  handing off required work, or preventing conflicting changes.
- Do not contact peers merely for advice, a second opinion, reassurance, or
  status to support a conversational answer. Use existing retained evidence
  and state uncertainty when that evidence is insufficient.
- This applies to messages, follow-up prompts and status requests; it does not
  authorize additional delegation or expand the task scope.

#### Within-release identity and fresh reference hashes (Andrew, 2026-10-29)

- Bitwise identity is required across supported GPU vendors (Apple, NVIDIA and
  AMD) within the same release. It is NOT required across versions. Do not block
  a correct implementation or sampling arithmetic change merely because it
  changes an older release's hashes or seeded output. Document numerical policy
  changes; preserve supported API semantics, correctness and sampling quality.
- After the current sampler change and remaining release fixes are settled,
  freeze the selected source/configuration and regenerate reference hashes for
  EVERY algorithm. Andrew explicitly requests this fresh reference campaign;
  it supersedes compile-only/no-campaign instructions for that subsequent work.
  Do not start it against a moving sampler implementation.
- Apple or NVIDIA may generate the first candidate hashes. Those hashes are
  provisional until corresponding supported vendor executions agree under the
  same release policy, inputs and configuration. Never accept vendor-specific
  reference columns to hide a disagreement, or regenerate expected hashes from
  a failing vendor merely to make that failure pass.
- Preserve historical tables, raw failures and provenance. Replace the active
  release reference through the supported verifier/ledger tools with complete
  algorithm coverage and explicit failed, skipped and missing cells. Fresh
  reference hashes are not independent correctness evidence or a speed claim.
- Reuse unchanged compiled artifacts when their source closure, compiler,
  flags, target and dependencies match; refreshing all hashes does not itself
  require rebuilding all binaries.
- Keep complete logs on disk. Inspect exit/status summaries, then targeted
  rg/grep (normally at most 20 matches with 2-3 surrounding lines) or short
  tails. Aggregate large JSON/status/worktree outputs before returning them;
  keep routine diagnostic responses around 2,000 tokens or less.

#### Use incremental development compilation (Andrew, 2026-10-29)

- Use `tools/development_build.py` and the smallest supported affected groups
  in `bindings/development_groups.json` for development repairs. Inspect the
  source-closure plan first; select groups with repeated `--group` arguments.
  For example, the shared attribute repair selects `--sets host
  --group host:tokenizer --group host:runtime_classical`, not all host/GPU sets.
- Reuse unchanged compiled groups when their source closure, compiler, flags,
  target and dependencies match. A changed file requires rebuilding its actual
  dependent groups, not the entire library. A commit, merge, documentation
  update or reference-hash refresh alone is not a reason to rebuild them.
- The current supported unit is a registered development group, which may
  contain a large extension. Do not claim function-level incremental linking
  exists. Prefer supported finer groups where available; do not interrupt an
  active valid build or introduce a new loader/build scheme merely to make a
  small repair's compilation smaller.
- Keep standard optimized compiler settings and the existing Mac compile-slot
  and resource admission rules. Do not use reduced optimization to shorten a
  build. Record selected-group compile success separately from an incomplete
  full-set result (the development builder may return exit 3 for the latter).
- Assemble a complete current install from changed and proven unchanged
  groups, then run the affected installed runtime checks and verifier. Separate
  development groups are valid evidence for the paths actually executed; do
  not require a monolithic rebuild merely to count that evidence. Test changed
  loading/linking boundaries when assembling the release artifact.

#### Direct CPython is allowed during execution (Andrew, 2026-10-28)

- Direct CPython C-API calls are allowed throughout native product execution,
  including execution loops, not only at entry and exit. This supersedes earlier
  boundary-only or blanket CPython/import prohibitions. A Mojo import providing
  native CPython access is not, by itself, Python code execution.
- Python computation and callbacks into Python/user-object hooks remain
  prohibited, subject to the explicitly documented exceptions below. A C-API
  call can invoke such hooks; audit the operation and admitted types rather than
  assuming a native entry point cannot call Python. Preserve exact-type checks,
  reference lifetimes, error propagation and required GIL/thread safety.
- Optimize repeated work: hoist invariant admission and metadata, reuse plans
  and buffers, and remove redundant lookups, conversions and allocations.
  Removing a useful CPython call or import solely to satisfy a purity count is
  not a goal. Do not add complexity or weaken correctness to avoid CPython.
- Providers/adapters serve ecosystem integration (including Python and MAX).
  Do not relocate algorithm work into provider directories to evade checks or
  claim Python removal. Assess the actual transitive execution path; a file
  move alone is not a performance improvement.

#### Compile and merge; no verification campaign (Andrew, 2026-10-27)

- Continue the migration with small affected compilations, then merge and push
  successful coherent batches into main. Local or authorized CPU RunPod builds
  qualify the paths actually compiled; keep their scope explicit.
- Do not run runtime, identity or cross-vendor verification campaigns for this
  work. This supersedes the earlier instruction to run a final verification
  pass in this session. Required source/push guards still apply; compilation
  must never be described as verified runtime behavior or bitwise identity.

#### Provider migration CPU builds and peer autonomy (Andrew, 2026-10-27)

- Any peer or subagent may rent a RunPod CPU box when useful for this migration.
  Use all allocated CPU cores for compiler workers or bounded build concurrency;
  determine the allocation from affinity/cgroup limits, not the host CPU count.
  Do not inherit one- or two-core development caps. Record the actual allocation
  and settings; configured parallelism does not prove every phase saturates CPUs.
- Arm a 60-minute deadman. A box may remain available for reuse within its
  protected lease. Record ownership and state so other sessions do not delete
  it. Preserve complete run outputs and required binaries on the Mac and in R2
  before teardown. Existing disabled watcher services remain disabled.
- This authorizes focused CPU compilation by peers/subagents, superseding the
  older lane-never-compiles restriction for this migration. Avoid duplicate
  same-source builds; a small successful compile remains required before merge.
- Mac compiles hold one of 4 machine-wide slots: `bash tools/compile_slot.sh <command>`
  (`~/mojolearn-evidence/compile_slot.sh` remains as a shim that execs the main checkout's copy).
- Peers may fan out and resolve routine implementation and merge decisions
  autonomously. Report completed coherent batches, genuine blockers/ownership
  conflicts, and rented-box ownership. Put routine findings in handoff files
  rather than sending repeated coordination messages. Main integration remains
  serialized; do not mutate another agent's worktree.

#### Provider migration delivery (Andrew, 2026-10-27)

- Move the whole public operation into native code: validation, fitted-state
  checks, argument preparation, execution and finished-result conversion. A
  native numerical call surrounded by Python work is an incomplete migration.
- Merge completed provider repairs incrementally into main after a successful
  small local compile of the affected code. Do not require broad runtime or
  cross-vendor verification before these development merges; perform the
  focused final verification after integration. Keep pending coverage explicit.
- The initial provider integration was merged locally with a tokenizer compile
  failure; that exception is not permission to merge future compile failures.

#### Exported graph boundary (Andrew, 2026-10-27)

- The provider migration may change the API to require an already exported
  graph. Do not execute a user's Python `forward`, exporter or serialization
  callback inside product execution. Mojo owns admission and execution, with
  stable input metadata captured once per public operation.
- Cross-version output changes are allowed. Preserve bitwise identity across
  supported GPU vendors within the new version. If arithmetic changes, limit
  additional vendor verification to the affected algorithms and invalidated
  evidence; adapters do not gain duplicate arithmetic identity lanes.

#### Focus on identical; stop Apple fast investment (Andrew, 2026-10-22)

- `deterministic` is retired, with no separate mode, build, evidence campaign
  or public documentation offering. `identical` is the library's focus;
  existing Apple-only `fast` may remain opt-in. The research paper and its
  generated evidence cover only our `identical` mode. Preserve historical raw
  records and rejection tests for retired mode values.
- Direct development and performance work to `identical` mode. Stop investing
  time specifically in Apple `fast`: no dedicated features, fixes, optimization,
  tuning, builds, validation or benchmark campaigns unless Andrew explicitly
  reopens that work.
- This supersedes earlier directions to pursue Apple `fast` experiments or
  improvements. Existing fast code and retained evidence stay in place; this
  direction does not request their removal.
- Apple `identical` remains part of the shared Apple/NVIDIA/AMD bitwise contract
  and its required verification. Work needed for `identical` may touch shared
  code; that does not authorize a separate `fast` workstream.
- The current underoptimized `fast` implementation is not a baseline for claiming
  the isolated performance cost of bitwise identity.

#### Logs and context

- Save complete build, test, and GPU logs to files. Inspect the exit status and
  structured summary first; do not stream or paste entire logs into context.
- Prefer targeted `rg` searches (or `grep` when unavailable), bounded context,
  and short tails. For example:
  `rg -n -i -m 20 -C 3 --max-columns 240 --max-columns-preview 'error|fail|refused|divergent|summary' run.log`
  or `tail -n 20 run.log`. Narrow to relevant files before searching directories.
- Parse large JSON reports for selected fields, counts, and failures rather
  than printing whole documents. Keep full evidence on disk and report its path.
- Expand the relevant excerpt when needed to establish the cause. A filtered
  excerpt or a few passing lines never proves the whole run passed: preserve
  exit codes, expected coverage, failures, and incomplete or skipped work.
- Never read whole subagent transcripts or `tasks/*.output` files. Request a
  concise status or inspect the specific retained artifact instead.

#### No background watchers (Andrew, 2026-10-23)

- Background watcher, monitoring, polling, mirror and periodic collection services
  are disabled at Andrew's request. Do not install, restart or replace them unless
  Andrew explicitly asks. This includes the periodic box archiver.
- Keep explicit per-run result retention and archive-before-teardown checks.
  Active build and measurement controllers are not background watcher services.

#### Lightweight release verification and incremental builds (Andrew, 2026-10-25)

- Bitwise identity is required across supported devices within one release,
  never against a previous release's outputs. Comparing source fingerprints
  with an older build decides which evidence can be reused; it is not a
  requirement to keep the implementation or its results unchanged.
- Development builds and separately compiled groups are valid for runtime and
  identity verification of the paths they actually execute. A monolithic or
  production-layout rebuild is not required merely to count that verification.
  Retain source closures, compiler, flags, dependencies, target, binary hashes,
  actual coverage and results. Do not promote source checks or compilation to
  runtime success, or extend a partial result to untested paths or devices.
- No re-verification of green work (Andrew, 2026-11-02): the gates install the
  exact wheel bytes and run the records on every vendor; nothing reinstalls them
  from PyPI to run the verifier again, and a ledger waiver never triggers a rerun.
- Reuse those results during release. Require an explicit relevant input change
  or observed failure for each rerun; a version, commit name, packaging step or
  unchanged group assembled beside a changed one is not sufficient by itself.
  If assembly changes linking, loading or dispatch, test that affected boundary.
- Release verification uses bounded correctness fixtures and focused installed
  artifact, loader, dependency and adapter smokes. Full-dataset performance
  measurements, opponent races and repeated broad qualification are separate
  campaigns, not automatic publication prerequisites. Preserve required
  within-release identity evidence and negative controls; run missing or
  invalidated checks only. Full-workload evidence remains required to promote
  performance defaults or make performance claims.
- NVIDIA PTX verification may run on a suitable RunPod NVIDIA GPU with a
  compatible driver. Record actual GPU/driver and the selected PTX route;
  executing a native architecture image does not qualify the PTX route.

#### Reuse good old runs, automatically (Andrew, 2026-10-31)

"RE USE GOOD OLD RUNS. The CODE should be structured so good old runs are not
rerun; it should be AUTO in the code, NOT MANUAL."

- `tools/record_identity_column.sh` reuses by default. With no `LANES`, `SHARD`,
  `ONLY_CHANGED` or `FULL`, it records only the lanes whose source closure
  (`tools/lane_select.py`, the column's backend) changed since the newest good
  evidence of the column's own device class: the admitted table's rows, every
  admissible record under `bench/results/identity_break/` (including
  `retained/`), the output directory, and `MOJOLEARN_IDENTITY_REUSE_RECORDS=dir1:dir2`.
  It prints `REUSED n / RECORD m`, or `NOTHING-CHANGED` and exits 0.
- `FULL=1` is the only way to re-record lanes whose closure did not change. Do
  not pass it, or an explicit full `LANES` list, to get around reuse; name the
  invalidated evidence when you do use it.
- A lane whose newest result is not good and whose closure has not changed is
  reported `KNOWN-BAD` and not re-run: fix the code, then it is recorded.
- Admission (`tools/admit_identity_columns.sh`) accepts a table assembled from
  reused older records plus new records of the changed lanes. Every lane an
  older incoming record carries is superseded by a newer record of its class or
  has an unchanged closure (`identity_columns.py reuse-check`). Cross-vendor bit
  agreement is still checked in full.
- Ledger launches (`tools/release_identity_run.py`, `tools/release.py`) reuse
  unchanged PASS units on their own. A forced rerun needs `--redo --rerun-reason`.
- New tools that launch identity work reuse by default in the same way. A full
  rerun must be explicit in code (a named flag), never the silent default.

#### Results leave the box (Andrew, 2026-10-18)

Every run on a rented box keeps its logs and results on the Mac and in R2, not only on the box.

- Write run output under `/root/lq`, `/root/live-*`, `/root/measure-*`, `/root/race-*` or `/root/results*` on the box.
  `tools/box_archive.sh` copies their logs and results, with the box's hardware and software snapshot, home to
  `~/mojolearn-evidence/box-archive/<box>-<stamp>/` and to R2 at `measurements/box-archive/<box>/`. It skips caches,
  venvs, `.so`/`.whl` files and anything over 50 MB: those are rebuilt or already in R2.
- The periodic launchd archiver is disabled (2026-10-23). Retain results explicitly during each run;
  `tools/dev_pod.sh down` and `tools/do_amd_steward.sh down` still archive before the delete. They refuse to delete a reachable
  box whose archive fails. `MOJOLEARN_DOWN_NO_ARCHIVE=1` skips the archive, only when the results are already home.
- A box rented any other way must get a state file in `~/mojolearn-evidence/devpods/<key>/state.env`
  or `do-amd-steward/state.env` so explicit retention and teardown can find it.
- Before taking a box down, check who owns it: `ListAgents`, then the box's keeper or brief. Never take down another
  session's box.
- A run's key results also go to the repo or to `~/mojolearn-evidence/<run>/` as soon as they land. The archive is the
  safety net, not the record.

#### Lane and subagent prompts

Include this reminder in every lane brief, spawn prompt, and resumed assignment,
and ask delegated agents to propagate it to their own subagents:

> Keep logs out of context: save complete output to files, use targeted rg/grep
> with bounded surrounding lines and short tails, and summarize exit status,
> coverage, failures, and evidence paths. Expand only relevant diagnostic blocks;
> never hide failures or infer full success from filtered output.

Final handoffs should give the branch/commit, changes, validation status,
remaining work, and evidence paths without pasting full logs or diffs.

#### Wait for Mojo and Modular

If Mojo or Modular does not support something yet, do not build a workaround for it; wait for their support.
Examples: an AMD portable kernel path needs Mojo to keep kernel IR (or bitcode) and to accept generic gfx targets;
until Modular ships that, we do not pursue it (decided 2026-10-04; the parked prototype is on `lane/amd-portable`,
with the evidence in `docs/AMD_PORTABLE_PATH.md` on that branch). Do not hand-rewrite compiler output, patch
toolchain internals, or ship unsupported build modes. Record the ask for Modular instead and move on.

Owner exception (2026-10-25): use the documented native CPython dictionary API
for the reproduced instance-field lookup failure in native `get_params` and
public attribute access. The standard-library-only reproduction points to a
Mojo/Modular interoperability bug; its exact internal cause is unconfirmed.
`bindings/native_instance_item.mojo` records the failure, API ownership contract,
retained evidence and Codex Daybreak screening interruptions inline. This
specific repair is authorized; do not reopen its permission question. Preserve
exact dictionary/string admission, object identity, descriptor precedence and
lifetimes. This specific native API repair needs no Python fallback or callback.
Other explicitly authorized Python exceptions are recorded under "No Python in
the runtime" below. Validate the affected public runtime before broad qualification.

#### No dimension targeting, in any mode

No dispatch, tile, threshold, cap or route rule may key on an exact benchmark dimension, a size chosen to sit just above or
below a board row (rows, features, classes, k, vocabulary), or a board dataset name. This applies to FAST and to IDENTICAL on
every vendor. A rule must come from size, hardware or cost reasoning that covers neighboring shapes, stated in a comment.
In IDENTICAL, removing such a rule may change bits: that is allowed, because bits must match across Apple, NVIDIA and
AMD within one version, never across versions (Andrew, 2026-10-13, supersedes the 2026-10-07 vendor exception). Change all columns together. Each removal gets an
A/B with the old rule as the B arm, timed on neighboring shapes and one non-board dataset.

#### Measurement process (owner, 2026-10-05)

##### Full-dataset candidate evaluation (owner clarification, 2026-10-06)

- ALWAYS evaluate performance candidates with end-to-end A/B measurements on the full dataset for each affected
  estimator. This applies to AMD, NVIDIA default, NVIDIA architecture-specific, and applicable Apple FAST candidates.
  Component timings, synthetic substitutes, tiny public-caller fixtures, and opponent-only runs do not complete this work.
- Before timing, map each candidate to its affected estimators and saved full-workload recipes: dataset/version/hash,
  actual rows/features/classes or sequence dimensions, estimator settings, numeric mode, A/B toggles, and timed boundary.
  See `experiments/performance_ideas/README.md` for the recipe locations. Audit intrinsic lane caps: `--rows full` alone
  does not prove the full intended dataset was measured. Missing or ambiguous coverage stays pending; do not silently
  substitute a smaller case and report completion.
- Include preparation, fit/training, required synchronization, and consumed outputs in the declared whole-operation
  boundary; report fit, inference, cold and repeated use separately where applicable. Measure relevant toggle combinations
  and the proposed complete default configuration: independent component wins can interact and regress a full workload.
- Do not promote a default from component or reduced-workload gains. Require the full-dataset evidence above and the
  existing vendor/quality acceptance rules. Record winners AND losers beside switches and in the boards, with scope,
  sample counts and pending coverage. Say "component screening complete" when only screening is complete, never
  "measurement campaign complete" or "full board complete".
- Reuse accepted compilation and identity evidence. Do not repeat compilation/identity validation merely to evaluate
  performance; repair only actual measurement failures, preserving completed cells and original failure evidence.


1. Freeze one commit per A/B round. Compile it once on cheap boxes (Apple on the M2; NVIDIA/AMD on cheap fast-CPU boxes).
   Only a green frozen build goes to the timing GPUs. New code waits for the next freeze.
2. IDENTICAL switches are decided by NVIDIA and AMD together: the verdict is the AVERAGE of the two vendors' ratios against the
   average noise floor (Andrew, 2026-10-08: "the average of the two must be better"); a vendor pulling the other way is flagged
   on the cell (vendor split) but does not block the average. Apple never votes on IDENTICAL switches and IDENTICAL is never
   tuned for Apple. This performance voting rule does not relax correctness: Apple IDENTICAL hashes MUST match
   NVIDIA and AMD within the same release (Andrew, 2026-10-13). Apple FAST has no cross-vendor identity promise.
   Never accept a separate Apple reference to turn an IDENTICAL mismatch into a pass.
3. Measure IDENTICAL on NVIDIA, AMD and Apple and update every board (main board included) as results land, through the
   board tools only. A full-board run is IDENTICAL on the three; FAST is not rerun.
4. Standing order: when a problem is found, fix it. Do not just comment on it or defer it.
5. Read logs with grep and short tails; never paste whole logs. Tell every subagent the same.
6. OPPONENT CLOCKS (Andrew, 2026-10-07/08; audit tools/board_clock_audit.py): every stored opponent cell carries a comparability span (input_home, inside_clock, upload_ms_untimed). Our board fit clock includes the host-to-device copy of X. The neural torch twins move inputs inside their clock too (whole/whole, comparable as is). The classical torch-gpu columns and the algos torch/cupy/gpytorch GPU arms time with inputs already on the device (kernel-only); cuML/cuVS/cuGraph record their copy separately. The board shows both clocks per cell where derivable (whole = kernel + copy): torch-GPU ratios kernel/kernel, every other opponent whole/whole, never an invented copy time. NO opponent re-score. Our arm records its copy separately (upload_ms_separate; classical since freeze-20261007; algos driver owes the probe), then only OUR cells on the MIXED lanes are re-raced.

#### Race fairness: what the measurements are for (Andrew, 2026-10-13)

The boards measure the cost of bitwise identity: mojolearn's IDENTICAL mode against the best real library
implementation of the same algorithm, on the same kind of hardware, with the same settings. Every supported result is
shown, wins and losses alike. Owner clarification later on 2026-10-13: keep measurements with sufficient
evidence; exclude pairings with missing, suspect or bad evidence. Do not rerun everything.

A race is GOOD when both arms run the same algorithm with the same settings on the same kind of box. These do
not make a race bad:
- random seeds or random starts (initial weights, k-means++ draws, sampling): ideally both arms use the same
  seed, but different or random seeds are acceptable;
- anything mojolearn does because bitwise identity requires it and the opponent does not: FP32 instead of TF32
  or bf16, fixed reduction order, exact instead of approximate kernels, extra deterministic work, its
  host-to-device copy inside its clock. That is the identity penalty the boards exist to measure;
- the opponent's own fast settings and modes (bf16 or TF32 arms, torch.compile, its GPU defaults);
- the library version or host the opponent was measured on, when the settings match (no host is ever excluded
  for being slow; the slow-host rule was removed 2026-10-14);
- a tie (ours/theirs between 0.95 and 1.05): it is shown like any other result.

A race is BROKEN, marked rerace "x" and omitted from the paper and mojolearn.org, when:
- a setting that changes the work differs between the arms (tolerance, solver, algorithm, model, precision, a
  cache or precompute one arm uses and the other is told not to), unless the difference is required by bitwise
  identity on our side;
- the opponent is code our harness wrote rather than a library's own implementation.

FAIRNESS IS ABOUT THE PARAMETERS (Andrew, 2026-10-14): every work-changing parameter is set explicitly and the
same on both arms, never left to each library's default. Effective settings are read back to prove it.

QUALITY IS ALWAYS SHOWN, NEVER A GATE (Andrew, 2026-10-14; supersedes "compare quality first"): quality never
decides whether a race is shown. Both arms' quality is recorded and shown beside every time, whoever is better;
it is fine for us to be better. Quality is for judging changes to our own algorithms: speed is good, but never at
the expense of quality. `tools/board_quality.py` margins only annotate the comparison.

Different executed iteration counts do NOT make a race unfair. Retain counts, limits, tolerances and seeds as
evidence; never pad work to equalize counts. Existing supported evidence is reused; rerun only missing or bad
evidence. This campaign covers all NVIDIA/AMD GPU-opponent recipes; no Apple runs are authorized.

When only one opponent arm of a race is broken (for example harness-written), that arm is excluded
(race["opponents_excluded"]) and the race is shown against its remaining opponents; the whole race is hidden
only when no valid opponent is left.

THE RULE IS CODE: tools/race_fairness.py (tests: tools/test_race_fairness.py) applies it to any board.json, and
tools/main_board_ingest.py calls it on every rebuild; `python3 tools/race_fairness.py --check <board.json>...` shows
what it would change and `--review` lists warning signs on rows still shown. Its registry HARNESS_ARMS
is where a new harness-written arm is recorded. The paper (mlsys) and mojolearn.org only read its marks.

Every (mode, phase) row of a race in board.json carries an entry in race["audit"] (verdict, reason, evidence,
opponent, ratio, date, pairing fingerprint); an entry with rerace "x" is broken, and race["rerace"] is "x" when
any of its entries is. tools/main_board_ingest.py (apply_fairness) keeps an entry only while the measurements it
judged are unchanged; missing or unresolved evidence excludes the pairing. Each row lists its `admitted_opponents`;
the paper and website publish only those arms for that mode and phase.

New measurements retain actual source bytes before execution and full logs afterwards using
`tools/bench_board_evidence.py`. Each cell's `measurement` includes versions, open-ended raw and canonical
parameters, data identity and actual shape, worker resources, timing boundaries and content-hashed R2 references.
The board checks effective parameters before timing, preserves records when reusing opponents or importing
cells, and binds audit decisions to the full evidence rather than just median times. Retention failures stop
the next race; retry uploads without rerunning completed measurements. Timing ratios alone never establish
a slow-host exclusion; record a supported audit finding first.

Fix the race code rather than dropping an opponent; drop an opponent only when no real library implementation
exists for that vendor. Every race-code fix from an audit carries a `FAIRNESS FIX (2026-10-13 audit)` comment
saying what was wrong before; results raced before such a change get extra scrutiny. Audits never rerun anything.

#### Incremental experiment delivery (owner, 2026-10-05)

- Keep experiment code, the selectable runner, decisions and retained result summaries in `main`.
  Experimental code may merge after existing compile evidence on one device, with untested targets and measurements
  explicitly marked pending and unproven defaults disabled. Do not rebuild merely to merge already compiled code.
  Lane agents never compile (owner, 2026-10-07): they write, commit and push code only. The orchestrator merges finished
  lanes into one integration branch, compiles it once (all switches on and off, NVIDIA and AMD targets, on cheap build
  boxes), fixes what breaks, and only then merges to main.
  A compile pass on one target is not a claim that every target works.
- Run selected A/B candidates through the actual full-size measurement harness in IDENTICAL mode on NVIDIA and AMD,
  using one excluded warmup and one scored sample. Reuse verified frozen binaries when numerical source, flags,
  compiler and target match. Run the vendors in parallel on separate owned boxes and cells serially within each GPU.
  Capture correctness/identity evidence from the scored execution. Apple identity matters; Apple timing does not vote.
- As each cell lands, retain its source, binary, hardware and harness provenance, timing, correctness and failure status.
  Update the experiment board and applicable main/vendor boards through board tools immediately. Pending, unsupported,
  failed or unqualified cells must remain visibly separate from admitted measurements; preserve the original evidence.
  Do not invent opponent ratios from own-only A/B runs or overwrite incomparable historical opponent measurements.
- Evaluate each candidate as soon as its required full-dataset, end-to-end baseline/candidate measurements and accepted
  quality evidence are available on BOTH NVIDIA and AMD for all affected estimator workloads and relevant combinations.
  Do not wait for unrelated candidates or the entire
  campaign to finish. Apply the existing rule: combined improvement, neither vendor materially slower, required identity
  and quality preserved. A single partial cell, compile pass or synthetic-only gain is not enough to flip a default.
- When that evidence supports a change, flip the applicable switch promptly and commit/push it to `main`. Put the reason
  INSIDE the source file beside the switch: experiment/source IDs, cases, timing ratios for both vendors, identity/quality
  outcome, sample count and limitations. Record failed, neutral and rejected candidates there too, including why they stay
  off. Also commit the corresponding machine-readable results and board-tool updates. Do this as decisions become ready.
- A promoted source change starts a new freeze; never mutate binaries or settings inside an active frozen run. Repair and
  rerun only affected cells, preserving valid completed evidence. Do not repeat already decided experiments unchanged.

#### Full-machine CPU race resources (owner, 2026-10-05)

- Every CPU race arm gets the full machine allocation: opponents and our CPU arms wherever measured.
  No inherited laptop/test caps or `MOJOLEARN_BENCH_THREADS=1` overrides in a race. Use all-core
  estimator settings where supported and run measurement arms serially; do not introduce competing jobs.
- On dedicated Apple machines, leave CPU libraries unrestricted. On rented Linux machines respect the
  actual cgroup allocation, not the host's larger visible CPU count. Do not claim all cores are busy:
  serial algorithms, library defaults and nested parallelism may legitimately use fewer threads.
- Preserve algorithm semantics (including seeded UMAP) and documented nested-pool settings (implicit's
  BLAS=1 inside its parallel solver). Do not remove correctness settings just to raise utilization.
- Record worker resource policy, thread environment and effective pools with measurement evidence.
  A controller's environment alone does not prove an old worker's thread count. Keep unproven historical
  resource claims explicit; do not label every previous CPU result as one-core without worker evidence.
- These resource rules do not expand the selected race arms or alter another session's active frozen run.

#### Measurement artifact retention before teardown

Before terminating a measurement machine, prove where every required output,
model-state artifact, accepted binary and unique input is stored. An attached EBS
volume with DeleteOnTermination=false does not prove that a workspace is on it.
Map the actual filesystem through its physical device to the provider volume ID;
directory names and mount labels are not evidence. For instance-local storage,
verify the retained bytes off the machine before termination. Metadata and hashes
alone are not retained array/model/binary bytes. Keep any incomplete retention
explicit and stop teardown until the required evidence is durably preserved.

#### Framework adapters are the same API in another format (Andrew, 2026-10-24)

The Torch and MAX adapters (`adapters/`, `python/mojolearn/adapters/`, shipped as `_adapters/` in the
wheels) are front-ends over the same compiled kernels the Python API calls. They compute nothing of
their own. So they are NOT a new surface for the identity table, the verifier or the fault-injection
arms: the Python API lanes already record and sabotage that arithmetic, and a second column for the
same bits is the double work the release cost rules forbid. Treat them differently from an estimator:

- What qualifies an adapter is what is specific to it: the shipped files build in every release leg,
  survive the wheel audits, and load and run from the INSTALLED wheel on each vendor
  (`tools/release_wheel_smoke.sh --adapters --adapter-install torch,max` on NVIDIA and AMD,
  `tools/adapter_wheel_smoke.py --device mps` on Apple). That smoke is part of the release gate.
- Do not add identity lanes, verifier rows or sabotage arms for an adapter. If an adapter needs a value
  the kernels do not provide, add it to the Mojo kernel, where the existing lanes cover it.
- Adapter bugs are glue bugs (loading, dispatch registration, dtype and layout at the boundary); fix
  them in the adapter, never by changing kernel bits for one front-end.
- Whole-model only: the per-operation surfaces (`torch.ops.mojolearn.operation`, the MAX `mojolearn_matmul`,
  `mojolearn_relu` and `mojolearn_operation0..3` ops, the native `mojolearn_adapter_operation*` entries) were removed on
  2026-10-24 (docs/TOMBSTONES.md) and must not come back; the public adapter surface is
  `torch.compile(model, backend="mojolearn")`, `mojolearn.import_model`, `torch.ops.mojolearn.train` and the MAX
  `mojolearn_train` / `mojolearn_train_resume` ops.

#### No Python in the runtime

Owner exception (2026-10-25, reaffirmed): Mojo/Modular bugs can require Python
in product execution. A narrowly scoped Python runtime implementation is allowed
where such a bug blocks a correct supported native implementation, including
calling Python from Mojo/native code. Preserve supported behavior. Document
INLINE the affected operation, the specific bug or suspected failure, the Python
work required, and the retained reproduction/upstream issue. Distinguish a
suspected bug from a confirmed diagnosis. Test the actual public operation and
record the exception explicitly in release evidence; never call it Python-free.
Use a working supported native repair when available. No additional permission
is required for a fallback within this authorized scope.

Previously approved, documented fallbacks after Codex cybersecurity/Daybreak
interruptions also remain authorized. Record those interruptions accurately;
screening alone is not evidence of a Mojo bug. This exception supersedes older
absolute no-Python/no-callback/no-fallback and wait-for-Modular wording only for
these documented paths. It does not authorize toolchain patches or silently
exempt unrelated runtime work.

Owner clarification (2026-10-24): scikit-learn tag metadata is a narrow
compatibility-layer exception to the rules below.

- `__sklearn_tags__` and helpers used solely to construct and return its tag
  metadata may run in Python, including loading the optional scikit-learn tag
  classes. They do not need to be migrated to Mojo solely to satisfy the
  one-native-call rule. Preserve the supported scikit-learn tag contract.
- Mojo/native product operations must not call back into Python tag handling.
  This exception does not permit Python in input validation or preparation,
  binding selection, computation, training loops, batching, backward, optimizers,
  worker orchestration or consumed-output processing. It does not exempt other
  metadata protocols or public methods.
- Audits must distinguish this allowed Python compatibility metadata from
  computational runtime violations. Do not count a tag method as a runtime
  violation solely because its metadata implementation is Python; still check
  its protocol correctness and reject callbacks to it from native operations.

This clarification supersedes the absolute public-method wording below only
for this tag-metadata boundary; the no-callback rule remains in force.

Owner clarification (2026-10-06, supersedes earlier Python API/glue exceptions):
Python is ONLY for PyPI packaging/distribution and testing. NEVER USE PYTHON IN
PRODUCT EXECUTION. This includes public API wrappers, argument/data preparation,
binding selection/orchestration, fit, transform, predict, score, training and
consumed-output processing. Product execution belongs in compiled Mojo/native
bindings; no Python loops, callbacks, worker threads or NumPy/SciPy/scikit-learn
computation, conversions or fallbacks may execute on a product path, in any mode
or on any vendor. Preserve supported interfaces and semantics through native
implementation; do not remove features to claim compliance.
Product orchestration is runtime work: batch/epoch loops, kernel launch sequences,
buffer/workspace management, synchronization and stopping decisions must also run
in Mojo. Moving arithmetic to Mojo while Python still drives these operations is
only a partial repair, not compliance. Measure performance gains; do not assume
that removing Python makes every full workload faster.

Andrew, 2026-10-19 (restated): the ONLY job of the Python package is to connect users to the compiled Mojo through PyPI.
A public method is one binding call that hands over buffers and returns the result; nothing else runs in Python.
This applies to the autograd surface too: `Sequential.fit` is one call and the whole training loop (epochs, batches,
launches, the tape, the backward walk, the optimizer) runs in Mojo; `ops.Session` records in Mojo and `backward` is one
call that walks the tape in Mojo. A user composing operations one call at a time is the API, not a runtime loop; a
Python loop inside the package that walks a tape, a batch or a model is a violation.

Andrew, 2026-10-20 (explicit clarification): NO CALLS BACK INTO PYTHON FROM
MOJO OR ANY OTHER NATIVE PRODUCT CODE. "No Python in runtime" is transitive:
it forbids invoking Python functions, methods, callbacks, property/descriptor
hooks and input protocols during a product operation. This includes custom
trainers, learning-rate functions, batch suppliers, commit/step hooks and
Python orchestration reached through a native extension. Putting a PythonObject
inside a Mojo struct, or moving the call site into Mojo, does not compile its
Python methods. No compatibility branch, callback exception or Python fallback
is permitted. Use native implementations, explicit native configuration/data
objects and native event/checkpoint mechanisms instead.

Holding buffer references or invoking a verified native extension entry point
can be binding work; audit its transitive callees rather than assuming that a
C/native entry point cannot call Python. Ordinary supported buffers and native
interfaces must retain their semantics. Refuse unsupported Python callback or
protocol objects before invoking their hooks, with a clear native alternative.
Python application code may call the API and consume a completed result; do not
move required product execution into caller callbacks to evade this rule.
Audit the actual public operation, including constructors, input preparation,
workers, callbacks and output handling. A passing private native helper does
not qualify an unchanged Python public wrapper. Retained checker debt is never
an exception to these requirements.

Python test/benchmark controllers, test-data preparation and independent test
oracles remain allowed as testing tools. Keep their work explicitly distinguished
from product execution and accurately included in or excluded from declared timing
boundaries. Do not move product work outside a timer or relabel it as testing to
hide a violation. Installing a missing Python package is not a runtime repair.

Audit transitive callees and the actual whole-operation boundary; a helper's old
"outside the clock" comment is not evidence. Existing checker baseline entries
are debt to remove, never exemptions, and an empty baseline is not proof that
all product paths are native. Repair in separate source freezes, preserving
original measurement/failure evidence and valid completed cells. If supported
Mojo/Modular functionality is missing, record the blocker and wait for support;
do not invent a Python fallback or unsupported toolchain workaround.

#### Public docs and docstrings (Andrew, 2026-10-12, additions 2026-10-13)

- Docstrings of public names are user documentation (docs.mojolearn.org): what it does, parameters, returns, a short
  example. Engineering notes belong in `#` comments.
- Public docs state the contract in one sentence, verbatim: "In `identical` mode, Mojolearn returns the same bits on Apple,
  NVIDIA and AMD GPUs." Every `numeric_mode` doc that lists `'fast'` says Apple only.
- Omit, never caveat: no "Known defect" or other status notes, no all-caps IDENTICAL/FAST asides (write `identical`/`fast`),
  no "NOT IMPLEMENTED" in docstrings. Excluded or unverified names (`docs-site/api_exclude.txt`) and unverified features
  never appear in public docs, the README or the site.
- We are alpha: no enterprise-grade checks. The docs, mojolearn.org and the measurements are generated from the latest
  origin/main by one publish command, run only when Andrew says so. Old URLs may break; no redirects.
- `fast` is Apple only. The 162M two-route model never appears in docs-site or the library docs.

## CLAUDE.md at 2c1b720133

### Working rules for Claude sessions and subagents

Every Claude session and subagent in this repo reads this file. Lane briefs add to it; they don't repeat it.

#### The name is Mojolearn, with a capital M (Andrew, 2026-11-02)

- In prose (docs, docstrings, README, site, paper, emails, release notes, commit
  messages and replies) write **Mojolearn**: capital M, the rest lower case.
  Never "mojolearn", "MojoLearn" or "MOJOLEARN" as the name.
- Code stays lower case: the package, module and command names (`pip install
  mojolearn`, `import mojolearn`, `python -m mojolearn verify`), paths, URLs and
  domains (mojolearn.org). Put them in backticks when they appear in prose.

#### Logs and output

- These context rules also apply to Codex and all delegated lanes; see `AGENTS.md`.
- Include the log/context reminder from `AGENTS.md` in every lane brief, spawn prompt and resumed assignment, and propagate it to nested subagents.
- Prefer targeted `rg` searches with bounded context and line lengths (`-m 20 -C 3 --max-columns 240 --max-columns-preview`); use `grep` when `rg` is unavailable. Narrow to relevant files first, and parse large JSON reports for selected fields instead of dumping them.
- Never print a whole log, race output or build output. Use `tail -n 20`, `grep -m 20`, or `grep -E 'error|FAIL|DISAGREE|status='`.
- For a build, read only its exit code and the first error: `... > build.log 2>&1; echo rc=$?; grep -m 5 -B 2 -A 8 'error' build.log`.
- For a race directory, read the one-line summary (`ALGOS lane=... status=... median_ms=...`), not the race log.
- Never read a subagent transcript or a `tasks/*.output` file.
- Put long results in a file under `~/mojolearn-evidence/` and report the path plus a few lines.
- Keep the original exit status and expected coverage. Filtered output is not proof of success; report failures, skipped/incomplete work, and expand the relevant diagnostic block when necessary.

#### Lane subagents

- **Code, then queue.** A lane subagent writes code, commits and pushes, then queues its own GPU runs with `~/mojolearn-ops/lq` (run it with no arguments for usage). It never runs tests, timing, identity runs or Metal jobs on the laptop, and never ssh-es to, rents, extends or releases a box. `lq` is the only way a lane reaches a box:
  - `lq add nv|amd RACE <branch> <lane[,lane]> <ds[,ds]> [ARMS=..] [BUILDS=..] [ENV=V]`: one build covers every lane x dataset, so batch them.
  - Apple (the M2 Pro) is for same-bits ID checks only: no Apple timing for IDENTICAL. The M3 Ultra belongs to the Apple FAST peer (lane/apple-fast only). One lane and one dataset per line. Never RACE with `MOJOLEARN_VENDOR=cpu`: our CPU is never raced or timed; the host digest comes from the ID check.
  - **Same-bits checks use `lq add <box> ID <branch> <lane[,lane]> <ds[,ds]>`, never full board races.** It races the lane once on the device and once on the host column, over a 50k-row copy of the board data (identical on every box). It prints `IDCHECK <lane> <ds> <device>=<d> host=<d> MATCH|DIFFER`. Queue it on nv and amd; identity is the nv device digest equal to the amd device digest (the host digest is a convenience, not a requirement). Apple ID checks are optional. `lq` refuses it when the branch changes no `.mojo` or `bindings/` file: then the kernels are main's and no check is needed.
  - Full-size RACE lines are for speed and quality only: NVIDIA and AMD timing and opponent comparisons. IDENTICAL speed work targets NVIDIA and AMD.
  - `lq add <box> CMD <branch> <tag> '<command>'`: runs in the branch tree. Scripts it calls must be committed in the branch.
  - `lq results <box> [pattern]` and `lq log <box> <id|tag> [pattern]`: grep-sized output only.
  - **Box jobs persist from the box (Andrew, 2026-10-26).** Outside `lq`, a job on a rented RunPod or DigitalOcean box starts only through `tools/nvidia_central.sh submit`, `tools/do_amd_steward.sh run` or `tools/dev_pod.sh run`; each wraps it in `tools/box_persist_run.sh`, which uploads its results dir to R2 from the box every few minutes, on any exit and before the box self-destructs, so nothing depends on the Mac staying connected. `--no-persist` is refused unless `MOJOLEARN_ALLOW_UNPERSISTED=1`; read results with `tools/box_persist.py fetch --tag <tag>`.

  Boxes: nv is the RunPod L40S, amd the DO MI325X, and apple is the M2 Pro (the M3 Ultra is the Apple FAST peer's). Each runs one job at a time. The orchestrator watches the queues and sends results back. After queuing, the lane ends with a reply listing what it queued (box, id), so the orchestrator can match the results.
- **Lanes never compile (Andrew, 2026-10-07).** No `mojo build`, binding build or compile check in a lane, on the laptop or
  through `lq`. Per-lane compiles rebuilt the same bindings many times over on one loaded Mac. The orchestrator merges the
  finished lanes into one integration branch, compiles it ONCE (every switch on and every switch off, NVIDIA and AMD
  targets, on the cheap fast-CPU build boxes), fixes what breaks, then merges to main. A lane makes its code easy to
  compile instead: read the call path and Mojo syntax carefully, keep each switch's code self-contained, and list in its
  final reply every binding the orchestrator must build.
- **Orchestrator compiles go through the slot semaphore:** `bash tools/compile_slot.sh <command>` (versioned in the repo; `~/mojolearn-evidence/compile_slot.sh` is a shim that execs the main checkout's copy). It allows 4 compiles machine-wide at `nice -n 19`. Use `-j 1` and `MOJOLEARN_COMPILE_JOBS=1`.
- **Never `git push --no-verify`.** The pre-push host-route fence judges a branch push only on what the branch adds over
  its merge-base with main (`--branch` mode); main's own findings are main's to fix and never block a lane. A push to main
  is judged on the whole tree. If main itself is red, fix main first (Andrew, 2026-10-07).
- **One worktree per lane:** `~/mojolearn-wt/<lane>` on branch `lane/<lane>`. Commit after every edit and push often, because a crash or reboot loses anything uncommitted. Never `git stash`, rebase, `reset --hard` or `checkout --` someone else's edits.
  - A lane that doesn't read old evidence can use `tools/lean_worktree.sh ~/mojolearn-wt/<lane> lane/<lane>`: a sparse worktree without `bench/results/` except the canonical board dir.
- **Nothing in `/private/tmp`.** It's wiped on reboot. Keep briefs, notes and scripts in the worktree or `~/mojolearn-evidence/`.
- **Use bash, not zsh, for loops and variable expansion.** zsh doesn't word-split `$FLAGS`, so defines get dropped silently.
- **Final reply format, short:**
  - branch and head;
  - one line per change, with the cause as `file:line`;
  - bit changes, if any;
  - the A/B define, if any;
  - what it queued (box and id), plus any RUN OWED that `lq` can't express.

  No narrative, no pasted diffs.

#### Experiments (Apple FAST and every speed lane)

- Every experiment is a `-D MOJOLEARN_<AREA>_FAST_<NAME>` define, default off, measured by an A/B on the box.
- A winner (faster, quality equal) becomes the FAST default with a `_OFF` define and a code comment citing the A/B numbers.
- A loser (slower, noise, quality or semantics change) never reaches main: delete its code from the lane before merging. It stays recoverable at the lane's recorded sha.
- Every experiment, kept or dropped, gets one row in `docs/apple-fast/EXPERIMENTS.md` (define, algorithm/dataset, branch@sha, A/B tag, before -> after ms, verdict, reason). Search it before writing a new experiment.

##### Deleting an experiment

**PERMANENT RECORD (Andrew, 2026-10-28): `docs/TOMBSTONES.md` entries, their patches under experiments/removed/ and the inline TOMBSTONE markers are never deleted, rewritten or squashed; deletions of experiments are only ever ADDED to `docs/TOMBSTONES.md`.**

Andrew, 2026-10-10: a deleted experiment is documented both inline and centrally. The deletion commit (or its lane) leaves all four:

1. **Inline tombstone** at every deletion site: `# TOMBSTONE: MOJOLEARN_<DEFINE> (<verdict>) deleted <date> by <sha>; code recoverable at <sha>^.` plus a `# Restore:` line naming the patch.
2. **`docs/TOMBSTONES.md` entry**: an index row and a section with what it tried, the files, the verdict with NV/AMD ratios per dataset and the quality change, run ids, the recoverable sha and the patch path.
3. **`experiments/removed/<DEFINE>.patch`**: the reverse of the deletion restricted to code files (`git diff <sha> <sha>^ -- <files>`), so `git apply` restores the code. Code that never reached main gets no patch; record the lane branch@sha instead.
4. **Refusal and records**: a `removed` refusal in the define's family module `core/experiment_guards_<family>.mojo` (`core/six_lane_experiment_guards.mojo` only for guards shared across families; see `docs/build/HOT_GROUPS.md`), the entry moved to `removed` in its `grid_controls/*.json`, and the `docs/apple-fast/EXPERIMENTS.md` row.

- Measurements run ONE run per arm (Andrew, Oct 3). tools/aft_ab.sh, afc_ab.sh and afc_ab_def.sh force it; AB_MULTI_RUN=1 is the only override. Queue A/B lines with reps 1, rounds 1, pairs 1.

#### Briefs

The orchestrator saves every lane brief as `~/mojolearn-evidence/briefs-<date>/<lane>.md` before launching the lane. After a crash, a lane is relaunched from that file plus `git status` and `git log origin/main..HEAD` in its worktree.

#### GPU rules (summary; the plans in docs/plans/ have the details)

- The GPU path is GPU only and parallel. No host steps inside a GPU fit, transform or predict, and no serial one-thread, one-block or per-sample default.
- (IDENTICAL) Same bits on Apple, NVIDIA and AMD, within one version (Andrew, 2026-10-13: Apple IDENTICAL works and must match NVIDIA and AMD; this replaces the 2026-10-07 two-vendor rule). Identity is decided by the output hash each measurement run already stores: equal on Apple, NVIDIA and AMD means identical. Host digests are recorded, not required. Bits may change between versions: when a parallel kernel needs a different fold order, change the order on every vendor and in the host column together. Never keep a serial chain to preserve old bits.
- **FAST mode needs no identical anything.** Not the same bits across vendors, not the same bits as arm A, not the same digests run to run, not an exact match with IDENTICAL. FAST is judged on two things only: speed, and quality that does not go down. The board's quality metric (AUC, recall, error, trustworthiness, inertia, p-value, ...) must show no material drop against FAST main (arm A), and must be at least as good as the best opponent's. A FAST candidate is never held for a noise-level metric change, a different fold order or different bits. It is held for any real quality loss against FAST main or the opponent. The same-bits rules above apply to IDENTICAL only.
- **NO PYTHON COMPUTE IN THE RUNTIME, EVER.** Python is only the public API surface: argument checks, routing, and calling compiled Mojo. No arithmetic on data, no loops or comprehensions over values, no NumPy math, no per-element work in Python at runtime, not even for a handful of values. Every computed number (including small ones like criteria, penalties and statistics) comes from Mojo, on the GPU for GPU paths. If a value is missing, add it to the Mojo kernel; never patch it in Python. The no-host-routes push hook enforces this.
- Host loops on the GPU path: only driver loops over model structure, tagged `# driver-loop: over <what>`; never over rows, elements or a downloaded buffer. The rule is `docs/plans/GPU_PATH_HOST_LOOPS.md` (Andrew, 2026-10-17).
- Never time a CPU or host route. The CPU is for verification digests, CPU-only installs and inference.
- Never add, rent, extend or release an Apple machine.
- Race and measure tools default to our GPU arm only; opponents are scored once, stored, and run only by an explicit opponent job.

#### Wait for Mojo and Modular

If Mojo or Modular does not support something yet, do not build a workaround for it; wait for their support.
Examples: an AMD portable kernel path needs Mojo to keep kernel IR (or bitcode) and to accept generic gfx targets;
until Modular ships that, we do not pursue it (decided 2026-10-04; the parked prototype is on `lane/amd-portable`,
with the evidence in `docs/AMD_PORTABLE_PATH.md` on that branch). Do not hand-rewrite compiler output, patch
toolchain internals, or ship unsupported build modes. Record the ask for Modular instead and move on.

#### No dimension targeting, in any mode

No dispatch, tile, threshold, cap or route rule may key on an exact benchmark dimension, a size chosen to sit just above or
below a board row (rows, features, classes, k, vocabulary), or a board dataset name. This applies to FAST and to IDENTICAL on
every vendor. A rule must come from size, hardware or cost reasoning that covers neighboring shapes, stated in a comment.
In IDENTICAL, removing such a rule may change bits: that is allowed, because bits only have to match across NVIDIA and
AMD within one version, never across versions. Change all columns together. Each removal gets an
A/B with the old rule as the B arm, timed on neighboring shapes and one non-board dataset.

#### Measurement process (owner, 2026-10-05)

1. Freeze one commit per A/B round. Compile it once on cheap boxes (Apple on the M2; NVIDIA/AMD on cheap fast-CPU boxes).
   Only a green frozen build goes to the timing GPUs. New code waits for the next freeze.
2. IDENTICAL switches are decided by NVIDIA and AMD together: the verdict is the AVERAGE of the two vendors' ratios against the
   average noise floor (Andrew, 2026-10-08: "the average of the two must be better"); a vendor pulling the other way is flagged
   on the cell (vendor split) but does not block the average. Apple never votes on IDENTICAL switches and IDENTICAL is never
   tuned for Apple; Apple IDENTICAL digests must still match NVIDIA and AMD (correctness, not a vote; 2026-10-13).
3. Measure IDENTICAL on NVIDIA, AMD and Apple and update every board (main board included) as results land, through the
   board tools only. A full-board run is IDENTICAL on the three; FAST is not rerun.
4. Standing order: when a problem is found, fix it. Do not just comment on it or defer it.
5. Read logs with grep and short tails; never paste whole logs. Tell every subagent the same.
6. OPPONENT CLOCKS (Andrew, 2026-10-07/08; audit tools/board_clock_audit.py): every stored opponent cell carries a comparability span (input_home, inside_clock, upload_ms_untimed). Our board fit clock includes the host-to-device copy of X. The neural torch twins move inputs inside their clock too (whole/whole, comparable as is). The classical torch-gpu columns and the algos torch/cupy/gpytorch GPU arms time with inputs already on the device (kernel-only); cuML/cuVS/cuGraph record their copy separately. The board shows both clocks per cell where derivable (whole = kernel + copy): torch-GPU ratios kernel/kernel, every other opponent whole/whole, never an invented copy time. NO opponent re-score. Our arm records its copy separately (upload_ms_separate; classical since freeze-20261007; algos driver owes the probe), then only OUR cells on the MIXED lanes are re-raced.

#### No Python in the runtime

Follow the current owner contract in [AGENTS.md](AGENTS.md#no-python-in-the-runtime).
Public runtime methods hand buffers to one compiled Mojo/native call, which owns input validation and preparation,
binding selection, computation, training loops, batching, backward, optimizers, workers and output processing.
Native product operations must not call back into Python. Python remains available for the thin binding connection,
packaging/distribution and testing; checker baseline entries are debt, not exemptions.

Owner clarification (2026-10-24): `__sklearn_tags__` and helpers used solely to construct and return scikit-learn tag
metadata may run in Python in the compatibility layer, including loading the optional tag classes. Preserve the tag
contract; there is no requirement to move this metadata into Mojo. This is a narrow exception, not permission for
Python in the runtime work listed above or in other metadata protocols. Native operations must not call back into
Python tag handling. Audit allowed tag metadata separately from computational runtime violations, while retaining
protocol-correctness checks and the no-callback requirement.

#### Release cost rules (Andrew, 2026-10-10)

- Identity records and checks run ONCE (`REPEATS=1`); a mismatch is a bug to fix, never a reason to rerun.
- Re-record only the lanes whose bits can have changed. This is the default of `tools/record_identity_column.sh` (2026-10-31); every other table row is kept.
- One identity check per release: the table admit. No release step re-fits or re-diffs identity after it.
- No re-verification of green work, ever (Andrew, 2026-11-02). The gates install the exact wheel bytes and run the
  records on NVIDIA, AMD and Apple; nothing reinstalls those bytes from PyPI to run the verifier again, and a ledger
  waiver never triggers a rerun. A verdict is reused automatically for the same bytes (gate adoption, build reuse);
  only a changed input reruns, and only the units it reaches.

#### Verification is pre-release only (Andrew, 2026-11-05)

- The identity reference tables are run and checked BEFORE the release, once: freeze the source first, run identity
  once, see the columns match across the GPUs and the CPU, publish. Nothing verifies after a release by default: no
  step after the first publish runs a lane on any device.
- Never plan a second identity run for one release. If a plan would run identity twice, say so up front and fix the
  order or the tool instead.
- No same-bits checks during development (Andrew, 2026-11-05): no `lq add ... ID` per lane, per fix or per merge.
  Fix everything in code first; ONE global verify of every lane on every device at the very end is the only
  same-bits check. This supersedes the "Same-bits checks use `lq add <box> ID`" instruction in the lane section.
- Bits may change between versions; identity is only across GPU vendors within one version (see `AGENTS.md`).
- Every release runs everything; reuse of old runs is an opt-in bonus, not the default
  (`docs/plans/PERFORMANCE_THEN_ONE_VERIFICATION.md`).

#### Reuse good old runs, automatically (Andrew, 2026-10-31)

- Reuse is the default in code. `tools/record_identity_column.sh` with no lane
  options records only the lanes whose closure changed since the newest good
  evidence of the column's device class. That evidence is the table, the
  committed and retained records, the output dir and `MOJOLEARN_IDENTITY_REUSE_RECORDS`.
  It prints `REUSED n / RECORD m` or `NOTHING-CHANGED`.
- `FULL=1` is the only way to re-record unchanged lanes. Ledger launches rerun
  only with `--redo --rerun-reason`.
- Admission accepts reused older records next to new ones when each older lane
  is superseded or its closure is unchanged. See `AGENTS.md` for the details.

#### Public docs and docstrings (Andrew, 2026-10-12)

- Docstrings of public names are user documentation: they render on docs.mojolearn.org. Write them for users:
  what it does, parameters, returns, a short example. No status notes, no internal file paths, no dates, no
  lane or run names, no all-caps asides, no "NO NVIDIA LEG HAS RUN", "NOT CERTIFIED YET", "NO REAL CHECKPOINT
  HAS BEEN LOADED" or anything like them. Engineering notes belong in `#` comments next to the code.
- If something is broken, unverified or unfinished, it is NOT documented: leave it out of docs-site and list it in
  `docs-site/api_exclude.txt` (name and reason) so the API reference skips it. Never document a caveat in its place.
- `fast` is Apple only. Docs never offer `fast` on NVIDIA, AMD or the CPU.
- The 162M two-route model is research and marketing material (mlsys paper, mojolearn.org), not library
  documentation: it never appears in docs-site or the library docs.

Additions (Andrew, 2026-10-13):
- Public docs state the contract in one sentence, verbatim: "In `identical` mode, Mojolearn returns the same bits on Apple,
  NVIDIA and AMD GPUs." Every `numeric_mode` doc that lists `'fast'` says Apple only.
- Omit, never caveat: no "Known defect" or other status notes, no all-caps IDENTICAL/FAST asides (write `identical`/`fast`),
  no "NOT IMPLEMENTED" in docstrings. Excluded or unverified names (`docs-site/api_exclude.txt`) and unverified features
  never appear in public docs, the README or the site.
- We are alpha: no enterprise-grade checks. The docs, mojolearn.org and the measurements are generated from the latest
  origin/main by one publish command, run only when Andrew says so. Old URLs may break; no redirects.

## Decisions of 2026-11-09 (Andrew): texts retired from the rules

Each retired text is quoted in full in the file copies above; the pointers give its place there.

1. **Compiling and build boxes.** Retired: `AGENTS.md` "Provider migration CPU builds and peer autonomy (Andrew,
   2026-10-27)" ("Any peer or subagent may rent a RunPod CPU box when useful for this migration ... superseding the
   older lane-never-compiles restriction for this migration") and "Provider migration delivery (Andrew, 2026-10-27)"
   ("Merge completed provider repairs incrementally into main after a successful small local compile"). Current rule:
   only the orchestrator compiles, plus one designated integration compile-fix lane per integration branch.
2. **Reuse by default.** Retired: `AGENTS.md` and `CLAUDE.md` "Reuse good old runs, automatically (Andrew, 2026-10-31)"
   ("`tools/record_identity_column.sh` reuses by default ... `FULL=1` is the only way to re-record lanes whose closure
   did not change ... New tools that launch identity work reuse by default") and `CLAUDE.md` "Release cost rules"
   bullet "Re-record only the lanes whose bits can have changed. This is the default of
   `tools/record_identity_column.sh`". Current rule: reuse is opt-in everywhere, behind an explicit flag.
3. **Python fallback.** Retired from `AGENTS.md` "No Python in the runtime": the open-ended owner exception of
   2026-10-25 ("A narrowly scoped Python runtime implementation is allowed where such a bug blocks a correct supported
   native implementation ... No additional permission is required for a fallback within this authorized scope") and
   "Previously approved, documented fallbacks after Codex cybersecurity/Daybreak interruptions also remain authorized".
   Current rule: `python/mojolearn/_runtime_fallbacks.py` is the complete, frozen list.
4. **Host column.** Retired: `CLAUDE.md` GPU rules "Host digests are recorded, not required" and the lane section's
   "the host digest is a convenience, not a requirement". Current rule: the CPU column is required and recorded first.
5. **AMD box.** Retired: `CLAUDE.md` "amd the DO MI325X". Current rule: the DigitalOcean AMD GPU droplet, MI300X by
   default.
6. **Hard rules.** Replaced by the verbatim hard rules: `CLAUDE.md` "Never add, rent, extend or release an Apple
   machine" and `AGENTS.md` "Use all allocated CPU cores for compiler workers or bounded build concurrency".


## Wait for Mojo and Modular before the 2026-11-10 IPCA test-storage exception

Preserved verbatim before Andrew approved the specific six-field native IPCA test-storage refactor.

If Mojo or Modular does not support something yet, do not build a workaround for it; wait for their support (decided
2026-10-04; the parked AMD portable prototype is on `lane/amd-portable`). Do not hand-rewrite compiler output, patch
toolchain internals or ship unsupported build modes. Record the ask for Modular and move on. One authorized repair
(owner, 2026-10-25): the native CPython dictionary API for instance-field lookup in `get_params` and public
attribute access, recorded in `bindings/native_instance_item.mojo`; do not reopen it.


## 2026-11-12: measurement timing (replaced in AGENTS.md "Fix everything before a release")

Previous wording (Andrew, 2026-11-08): "Measure before the release: time the measurement build on NVIDIA and AMD
against the last release and the paper baseline, fix every regression found, and measure again. Only a candidate
with no open regression is frozen. Order: all code in, one compile, measure, fix, measure again until clean,
freeze, the one verification, publish." Replaced by: measure before the release only when the release is about
speed; otherwise measure the published wheel after the release, and broadcast only published-wheel numbers.
Same day the bits rule was restated: bits must be consistent across vendors within one version; bits may change
between versions.

## 2026-11-19: `fast` reopened on every vendor (replaces "Focus on identical; Apple fast investment is stopped")

Andrew, 2026-11-19: "i am OK reopening the standing rule on nvidia and amd. i think we initially measure only nvidia
for fast and identical... hope the others ride along. tune later if need be." The text it replaces, verbatim:

> - **Focus on `identical`; Apple `fast` investment is stopped (Andrew, 2026-10-22).** `deterministic` is retired. No
>   dedicated `fast` features, fixes, tuning, builds, validation or benchmark campaigns unless Andrew reopens it.
>   Existing `fast` code may stay opt-in, Apple only; keep historical records and the rejection tests for retired
>   mode values. Apple `identical` stays in the three-vendor contract. The
>   current `fast` implementation is not a baseline for the cost of identity. The paper covers `identical` only.

What did not change: the identical contract; `fast` needs no identical anything; `fast` is judged on speed and on
quality that does not go down; the docs rule (part 7) keeps `fast` listed as Apple only until it is qualified on
another vendor.

## Replaced 2026-11-19 (Andrew: time ourselves against ourselves; 0.8.55 retired as a yardstick)

### TEMPORARY: time our latest against the stored 0.8.55 board, approximately; fix wide gaps; no haste (Andrew, 2026-11-18)

Ends when Andrew says. It narrows the NVIDIA-only direction above while it runs.

- Our latest build is TIMED, all of it: every round ends with our own arm timed on the L40S, the whole board, not only
  the rows a fix changed. A round with rows not timed on the latest build is not finished.
- The yardstick is the STORED 0.8.55 board (the 2026-11-17 L40S full board). 0.8.55 is never installed, timed or
  profiled again. The comparison is approximate on purpose: a different host or a 15 percent box difference does not
  exclude a row from the comparison or from the counts; it is a note on the cell. Every timed row gets a ratio and is
  counted.
- Work is opened for WIDE gaps only: rows well beyond host noise (about 1.5x and over, or many milliseconds on a large
  input), worst first. No lane, profile or rerun is opened to explain a gap of 10 to 30 percent between two hosts.
- Opponents are set aside for now: no opponent job, no opponent re-score, and no work is opened, held or ranked because
  of an opponent cell.
- Order, without haste: this round is finished and timed in full; wide gaps fixed and timed again; then the boundary
  cleanup (typed tables, decided by its pilot A/B); then the shared test kit and the rule for new checks; then the
  other owed cleanups; and only then the release, when Andrew says. Nothing is skipped or shortened to reach it sooner.

## Replaced 2026-11-20 (Andrew: only the measurements are kept; the tools stop archiving our own runs)

Old text of AGENTS.md "Race fairness", verbatim:

- New measurements keep source bytes before execution and full logs after (`tools/bench_board_evidence.py`). A
  retention failure stops the next race; retry the upload without rerunning completed measurements.

Why it changed: on 2026-11-20 the Mac held 110 GB under `~/mojolearn-evidence/measure-candidate` and
`release-candidates`, of which about 400 MB per large job was results; the rest was `run.tar.gz` per race (34 GB),
model, input and output arrays (14 GB) and old builds. Nearly every job since 2026-11-17 times our own arms only.


## 2026-11-25: where the restore patches live (superseded wording)

Replaced in AGENTS.md "Deleting an experiment" on Andrew's word (2026-11-25). The earlier text:

> **PERMANENT RECORD (Andrew, 2026-10-28): `docs/TOMBSTONES.md` entries, their patches under experiments/removed/ and the inline TOMBSTONE markers are never deleted, rewritten or squashed; deletions of experiments are only ever ADDED to `docs/TOMBSTONES.md`.**
> 
> **Protected on disk too (Andrew, 2026-11-14): `experiments/removed/`, `docs/TOMBSTONES.md` and `docs/apple-fast/EXPERIMENTS.md` are never pruned, trimmed, moved out of the repo or excluded from a wheel-size, disk-space or dead-code cleanup, whatever their size; a cleanup lane lists them as kept. A decided A/B whose losing arm (or superseded old path) is still in the code is an owed deletion: the deletion carries the four tombstone parts above.**

> 3. `experiments/removed/<DEFINE>.patch`: the reverse of the deletion restricted to code files, so `git apply` restores the code.

## 2026-11-22: fast is active again; concise outreach contract

Superseded wording (preserved verbatim):

- **Focus on `identical`; Apple `fast` investment is stopped (Andrew, 2026-10-22).** `deterministic` is retired. No
  dedicated `fast` features, fixes, tuning, builds, validation or benchmark campaigns unless Andrew reopens it.
  Existing `fast` code may stay opt-in, Apple only; keep historical records and the rejection tests for retired
  mode values. Apple `identical` stays in the three-vendor contract. The
  current `fast` implementation is not a baseline for the cost of identity. The paper covers `identical` only.

   through the board tools only. A full-board run is `identical` on the three; `fast` is not rerun.

- **A paused programme's arms are not unmeasured (Andrew, 2026-11-15).** The four-week clock does not run for a
  programme Andrew has paused: while Apple `fast` investment is stopped, its opt-in arms and its never-run experiment
  cards stay in the code, opt-in and default off, to be run when he reopens it. Deleting on a calendar rule is for
  arms that could have been run and were not; nothing is classed as waste because its programme is paused.

- Public docs state the contract in one sentence, verbatim: "In `identical` mode, Mojolearn returns the same bits on Apple,
  NVIDIA and AMD GPUs." Every `numeric_mode` doc that lists `'fast'` says Apple only. Docs never offer `fast` on
  NVIDIA, AMD or the CPU.


## 2026-11-22: "A measured winner is never deleted on reasoning" relaxed

Andrew, 2026-11-22: "WHY DO WE NEED TO MEASURE MEASURE MEASURE? change the rule so it is more relaxed." Replaced by
"When a removal needs a measurement, and when it does not". The text it replaces, verbatim:

> ### A measured winner is never deleted on reasoning (Andrew, 2026-11-09)
> 
> - Code that won a measurement (a hand-tuned kernel, a fused path, a switch whose
>   A/B it won) is deleted only after a measurement on NVIDIA and AMD shows its
>   replacement is at least as fast with quality equal. "The new path subsumes it"
>   is a claim to measure, never a reason to delete.
> - A refactor that moves a family onto a shared runtime keeps the tuned kernel as
>   an op of that runtime (one runtime path, tuned kernels inside it). It does not
>   replace the kernel with the generic op.
> - Hand-tuned kernels are not touched by a refactor. What a refactor may change
>   is the plumbing around them: per-call weight uploads, per-token doors, host
>   reads per iteration, duplicate forwards for train and predict.
> - Until the measurement exists, the old code stays behind its switch, default
>   unchanged. This narrows "remove what a change made unnecessary": unnecessary
>   means measured, not argued.


## 2026-11-23: measurement is ad hoc

Andrew, 2026-11-23: "I don't want to measure every release for anything. I only want to measure ad hoc."
Replaces the 2026-11-12 "When to measure" bullet of part 4, verbatim:

> - When to measure (Andrew, 2026-11-12): measure BEFORE the release only when the release's purpose is improving
>   speed; then time the measurement build on NVIDIA and AMD against the last release and the paper baseline, fix
>   every regression found, and measure again before freezing. Otherwise measure AFTER the release, on the
>   published PyPI wheel, and those numbers are what the boards, the paper and the site broadcast. A claim about
>   speed is only ever made from a published wheel's measurement.


## 2026-11-23: the 0.8.55 baseline is gone from the rules

Andrew, 2026-11-23: "change the 8.55 rule. get rid of that, deprecate it, delete it. it is no longer relevant.
FORGET ABOUT IT." Removed from AGENTS.md (parts 3 and 8), verbatim:

> - Every paper or full-board job therefore re-times OUR prior wheels (the paper baseline 0.8.55 and the last release,
>   installed from PyPI, our arms only) on the same box in the same job, and the compare's columns are those on-box
>   timings. A stored column from another run is reference only and carries the host it was taken on; it never makes a
>   REGRESSION or FASTER flag. Opponents are still never rerun: their stored cells keep their host and are shown as such.

> - Order: fix everything known (every regression row, every audit finding, every leftover a lane reported) -> one
>   GitHub build -> the PAPER board (the 108 recipes of the 0.8.55 comparison) against 0.8.55 alone ->
>   read every flag -> for each regressed row look back through 0.8.55, the earlier releases and every stored
>   measurement run (best-ever table, boards in `bench/results/` and R2) at what the BEST run of that row was doing,
>   and restore that behaviour or beat it -> fix wave -> one build -> measure again. Repeat until every paper row is
>   at least as fast as 0.8.55 with quality equal.
> - Only then the FULL board, NVIDIA only, against best-ever; then the same fix loop on its regressions. The full board
>   times one prior on the same box, 0.8.55 (Andrew, 2026-11-15).
> - One prior only, on every board (Andrew, 2026-11-16): a measurement job times the candidate and 0.8.55 on the same box
>   and nothing else. 0.8.66 is not timed on the paper rows or anywhere; this overrides "and the last release" in part 3.
> - 0.8.55 is not timed again (Andrew, 2026-11-17): the 0.8.55 times taken on the L40S on 2026-11-17 (full board, host
>   26ee0a3b0f86, driver 595.112.07) are the stored baseline for this campaign. A measurement job times OUR new wheel
>   only, on the same or a similar L40S, and only the rows a change touched plus the owed A/B switches; nothing already
>   known is measured again. This overrides "re-times OUR prior wheels on the same box in the same job" in part 3 while
>   it runs: the compare shows the stored 0.8.55 time with its host, driver and date beside each row and says in its
>   first line that the baseline is stored. A/B switches are still decided back to back in one job (base and arm).

> ### TEMPORARY: we time ourselves against ourselves, on the same pod; 0.8.55 is retired as a yardstick (Andrew, 2026-11-19)
> 
> Ends when Andrew says. It narrows the NVIDIA-only direction above while it runs and replaces the 2026-11-18 direction
> "time our latest against the stored 0.8.55 board" (verbatim in `docs/rules/RULES_HISTORY.md`).

> - The reference is rolling: each green measurement build is timed against the previous green build that was timed.
>   Nothing has to be at least as fast as 0.8.55; what must not happen is our latest being slower than our previous
>   build, at equal quality, beyond the pair's noise.
> - 0.8.55 is never installed, timed, profiled or compared again. Its stored board (the 2026-11-17 L40S full board) stays
>   in the evidence as history; it makes no flag, opens no lane and ranks no work. Reason (2026-11-19): against it, the
>   2026-11-19 full board showed 178 entries at 1.2x or slower; the same-pod pair job showed all but one of the rows
>   examined were the host or the unbound workers, and the one "regression" (cagra taxi) was NUMA placement.
> - Our latest build is still TIMED in full: every round ends with the whole board timed on the L40S for the candidate
>   and its prior, not only the rows a fix changed.

> of an opponent cell. (The paper's 0.8.55 comparison and the opponent boards are a release-time question for Andrew.)

- 2026-11-23 (Andrew): "Nothing piecemeal" gains "One merge, one gate, per wave": lanes fix outside integration, all merge at once, one gate, integration to main, then A/B, verification, release. Reason: on 2026-11-23 the orchestrator fed the integrator branches one at a time and the gated run was repeated four times on one wave.


## Candidate evaluation, 2026-10-06 wording (replaced 2026-11-24 by Andrew: decide on loop time per iteration, full-size data, capped iterations, several conditions, no end-to-end confirmation run)

Candidate evaluation (owner, 2026-10-06):
- Evaluate a performance candidate with end-to-end A/B runs on the full dataset of every affected estimator, with
  the whole operation inside the clock (preparation, fit, required synchronization, consumed outputs). Component
  timings, synthetic substitutes and reduced workloads are screening only: say "component screening complete".
- Map each candidate to its affected estimators and saved recipes before timing. `--rows full` alone does not prove
  the full dataset ran. Missing coverage stays pending; never substitute a smaller case and report completion.
- Do not promote a default from component gains. Record winners AND losers beside the switch and on the boards.


## Removed from AGENTS.md on 2026-11-26 (Andrew: stale; "Measurement is ad hoc", 2026-11-23, supersedes both)

Part 4 section, verbatim:

### Fix everything first, then one compile, then one measurement (Andrew, 2026-11-13: "fix fix fix")

- A measurement is taken only when nothing known is left to fix. Before any box is rented or any GitHub build is
  started for measurement, the orchestrator lists every open fix (FOLLOWUPS, lane reports, audit findings, owed
  deletions) and either lands it in the same integration branch or writes, beside the list, why it cannot be
  known without the measurement. A fix that lands within the hour after a measurement starts is evidence the
  list was not read.
- Work moves in waves: fix wave (every lane the findings call for, at once) -> one integration branch -> one
  GitHub build -> one measurement on NVIDIA and AMD together -> read every flag -> the next fix wave. Never a
  box run for one lane, one row or one family; never a second measurement of the same sha for rows that a later
  sha changes. Between waves the boxes come down.
- The only measurement that may run with known fixes outstanding is a discovery screen whose purpose is to find
  unknown regressions (the full-board run against best-ever), and only when the outstanding fixes do not touch
  the rows it is for; its result opens the next fix wave, not a release decision.
- Owed A/B arms are built and timed with the wave's sha, never a sha behind it, unless the switch they decide is
  untouched by the later sha (say so in the owed row).
- A "measurement build" (`tools/release.py candidate`) is wheels built from a commit to measure them. It is NOT a
  release candidate: it never touches main, tags or PyPI, and no release happens until everything is fixed and
  measured clean (Andrew, 2026-11-09).

Part 8 temporary direction, verbatim:

### TEMPORARY: measure on NVIDIA only, small board first (Andrew, 2026-11-14; restated 2026-11-15)

Ends when Andrew says. It is not the product direction: AMD and Apple remain in the contract and return to measurement.

- Until Andrew says otherwise, measurement builds are timed on the NVIDIA L40S only: no MI300X leg, no AMD rent, no
  Apple timing, no verify at the end of a measurement. The cross-vendor verification happens once, at the release.
- While this campaign runs it overrides every "NVIDIA and AMD" in the measurement and release rules (restated
  2026-11-15: "forget about AMD for now"): a switch is decided, a measured winner is replaced, a fix wave is measured
  and an owed A/B arm is timed on the NVIDIA L40S alone. No AMD box is rented and no AMD build is waited on. The
  two-vendor average, the AMD and Apple timing columns and the vendor-split flag return when Andrew reopens them.
  Bits across vendors are unaffected: the release's one verification still covers every vendor.
- ONE integration branch for the whole campaign (Andrew, 2026-11-14: "everything, everything, everything"): every fix
  lane, every audit fix and every leftover is merged into the same integration branch (`preinteg/wave2-20261113` until
  it lands), which is the only branch compiled. main receives that branch whole, never a piece of it; no lane and no
  tooling fix merges to main on its own. Fix as we go: a defect found while a build or a measurement runs gets its
  lane at once on the integration branch, and no measurement is repeated for it alone.
- Carefully, never narrowly: quality is never traded for speed (both arms' quality beside every time; a quality drop
  is a regression), no rule may key on a benchmark shape or dataset ("No dimension targeting"), and no row is
  "fixed" by measuring it on a smaller case. Not piecemeal: one wave fixes everything the last measurement showed.

## Replaced 2026-11-27: Move native correctness tests to Mojo (Andrew, 2026-11-10)

Replaced by "Testing is in Mojo (Andrew, 2026-11-27)" in AGENTS.md part 2. The text it had:

- **Move native correctness tests to Mojo (Andrew, 2026-11-10).** Kernel, numerical and native state/lifetime tests
  belong in Mojo. Retain Python tests for the actual Python API boundary and framework interoperability, including
  buffer admission, exceptions, returned objects and refusal of callbacks. Python test/benchmark controllers and
  boundary fixtures or independent external oracles are testing tools, never product execution or a fallback.
  Keep timing boundaries honest. Installing a Python package is not a runtime repair.

## 2026-11-27: Lanes wording replaced (no subagent on the local machine; no per-lane compiles)

Replaced in AGENTS.md "Lanes" on Andrew's order of 2026-11-27, after the laptop's window server hung under lane
jobs running beside the release's Apple record and every session was killed. Previous text, verbatim:

> - **Code, then queue.** A lane writes code, commits and pushes. It never runs tests, timing, identity or Metal jobs
>   on the laptop, and never ssh-es to, rents, extends or releases a box.
> - **Only the orchestrator compiles (Andrew, 2026-10-07, decided 2026-11-09),** plus ONE designated integration
>   compile-fix lane per integration branch that the orchestrator names in its brief. No other lane compiles, on
>   the laptop or through `lq`. The orchestrator merges finished lanes into one integration branch, compiles it once
>   (every switch on and off, NVIDIA and AMD targets), fixes what breaks, then merges to main. Lanes never touch main.

## 2026-11-28: "Reuse of old runs is opt-in" replaced by the family rule

Replaced in AGENTS.md part 4 on Andrew's order of 2026-11-28 ("change it so we rebuild only if the split by family
changed"). The first bullet of "Verify once" was narrowed to changed families in the same commit. Previous text,
verbatim:

> ### Reuse of old runs is opt-in (was: Reuse good old runs, automatically)
> 
> - Reuse of old identity records is opt-in everywhere (Andrew, 2026-11-05, decided 2026-11-09): every release
>   records every lane on every device once, and a reused older record is accepted only when the operator passes the
>   explicit reuse flag (`tools/release.py --reuse-unchanged`). `tools/record_identity_column.sh` must default to a
>   full record with reuse behind a flag.

## 2026-11-30 (Andrew): the small-rows median was removed and restored the same day

"Every row is one call" replaced the median-of-20 rule for a few hours; it was reverted when the cost of the 20 calls was read (under 0.2 s a row). The rule text is back in AGENTS.md part 3, unchanged, with the end-to-end rule beside it.

## 2026-11-30 (Andrew): Apple compiles move to the laptop; the laptop NLME ban ends

"IF WE CANT GET RUNNERS FOR HOURS WE NEED TO DO IT LOCALLY"; "use local for laplace and nlme issues if needed don't
send to cloud"; a Fable lane may use the laptop "with maybe 2-3 cores not more than 25% of the machine". Before:
the Apple wheel was compiled once, at the release (laptop or hosted macOS runners), and the orchestrator's working
note said never to compile NLME on the 16 GB laptop (an unsplit NLME group at -O0 had filled 8.8 GB of swap on
2026-11-29). After the NLME split each unit compiles in 1 to 2.5 minutes with no swap growth. The new text is in
AGENTS.md part 5 "Compiles" and three rules in part 6.

## 2026-12-01 (Andrew): every check runs once per content; columns may be recorded in advance; the CPU column is not tied to GitHub

"CHANGE RULES. we need to be less rigid. if we run things once and things don't change, and we enforce with code
that things haven't changed, WE DO NOT NEED TO RUN AGAIN ... we check once, period." Before: "Verify once" read as
one run inside the release run after the freeze ("freeze the source, run one verify ... from the built wheels"),
and the CPU column was "recorded first, on GitHub runners (free)". On 2026-12-01 the Apple laptop and the L40S had
already run every lane clean on the release's binaries, and the release run would have recorded them again, and
waited for an AMD droplet before recording anything. The new text is in AGENTS.md part 2 "Identity and bits" (the
CPU column) and part 4 "Verify once".

## Care: "A change without a row does not merge" removed (Andrew, 2026-12-04)

Andrew kept the report row ("THAT IS GOOD") and dropped its last sentence ("maybe that is too cautious"). The old
text, verbatim:

- **One report row for every changed function:** who calls it, how often, what the old code did, and what an
  existing caller now pays. A change without a row does not merge.

## 2026-12-05 (Andrew): only the orchestrator runs anything on the local machine, one job at a time

The laptop crashed again on 2026-12-05 (window server watchdog, 16 GB exhausted): the Python suite was running on
every core while lanes ran `tools/ops/merge_checks.sh` and generators, which their briefs allowed, and earlier briefs
had allowed lanes single-process pytest. The rule now names scripts and checks, forbids exceptions by brief and
limits the orchestrator to one job at a time. The old text, verbatim:

- **No subagent ever uses the local machine (Andrew, 2026-11-27).** Only the orchestrator runs jobs on the laptop,
  one at a time, so the laptop is never overwhelmed. A lane or any other subagent edits files and runs git in its
  own worktree and nothing else there: no compile, build, test, verify, identity or Metal job, no timing, no
  benchmark, data or docs-build script, no long-running or memory-heavy process, on any core count. Work that
  needs a machine is queued for a box (`lq`) or handed to the orchestrator as RUN OWED. A brief never asks a
  subagent for local execution and no subagent is given that ability. Cause: on 2026-11-27 lanes ran local jobs
  beside the release's Apple record on the 16 GB laptop; the window server hung and every session and the
  release run were killed.


## 2026-12-06 (Andrew): "No Python in the runtime" replaced by "The core is Mojo only"

Andrew: "get rid of the no python in the runtime rule ... new rule is mojo core has no python no foreign languages
period." Everything goes through the C interface and every language, Python included, is an adapter over it. The
old section, verbatim:

### No Python in the runtime

- **The rule (Andrew, 2026-10-06, restated 2026-10-19).** The only job of the Python package is to connect users to
  the compiled Mojo through PyPI. A public method is one binding call that hands over buffers and returns the
  result. Validation, fitted-state checks, argument and data preparation, binding selection, computation, training
  loops, batching, backward, optimizers, workers, synchronization, stopping decisions and output processing run in
  Mojo, in every mode, on every vendor. No arithmetic on data, no loops or comprehensions over values, no NumPy
  math in Python, not even for a handful of values. A missing value is added to the Mojo kernel, never patched in
  Python. A native call surrounded by Python work is an incomplete migration.
- **No calls back into Python (Andrew, 2026-10-20).** The rule is transitive: no Python functions, methods,
  callbacks, property or descriptor hooks, input protocols, custom trainers, schedules, batch suppliers or step
  hooks during a product operation. Holding a PythonObject in a Mojo struct does not compile its methods. Refuse
  unsupported callback or protocol objects before invoking them, with a clear native alternative.
- **Data-interchange protocols at the boundary (Andrew, 2026-11-25).** "Python boundary stuff is ok; we shouldn't be
  refusing that." A standard data-interchange protocol of the INPUT object (the buffer protocol, the array
  interface, the Arrow C data interface, a pandas column's storage) is called in UNPACK, once per input (or per
  column), to obtain plain buffers that Mojo then reads natively; input in a common library's default format is
  admitted, never refused for its container. This narrows "input protocols" in the rule above to RUN: nothing is
  called back during the computation, there is no Python loop over values, the library is never imported by the
  runtime, admission is by exact type before the call, and a protocol error is propagated as the Python error it
  is. Callbacks, custom trainers, schedules, batch suppliers and step hooks stay refused.
- **Exported graph boundary (Andrew, 2026-10-27).** Never execute a user's Python `forward`, exporter or
  serialization callback inside product execution; the API may require an already exported graph.
- **Python objects only at the public boundary (Andrew, 2026-11-10).** Python objects, Python library imports and
  CPython interaction belong only in the actual UNPACK/PACK functions of each public operation. RUN uses typed
  Mojo values for requests, options, dimensions, model and optimizer state, buffers and results, and native calls
  between compiled modules. A Mojo wrapper around a PythonObject is not a migration. Preserve the public API and
  borrowed-buffer lifetimes through explicit native ownership; do not hide Python work in provider directories.
  Direct C-API calls within UNPACK/PACK may still invoke Python hooks: retain exact-type admission, error
  propagation and GIL safety, and hoist invariant admission. The 2026-10-28 permission for native C-API calls does
  not authorize Python objects or Python support inside RUN.
- **scikit-learn tags (owner, 2026-10-24).** `__sklearn_tags__` and helpers used solely to build its tag metadata
  may run in Python. Native operations must not call back into tag handling. Audit it separately from runtime
  violations. No other metadata protocol is exempt.
- **Python fallbacks for a Mojo or Modular bug are a frozen list (Andrew, 2026-11-09).**
  `bindings/mojolearn/_runtime_fallbacks.py` is the COMPLETE list of authorized fallbacks (empty today).
  Nothing is added without Andrew's explicit word. An agent that believes it has found a Mojo bug stops, writes
  the smallest reproducer and the ask for Modular, and reports; it does not write Python. Each entry keeps its reproduction and upstream ask; a native fix removes the entry. A path that
  uses an entry is recorded in release evidence and is never called Python-free.
- **Testing is in Mojo (Andrew, 2026-11-27; replaces 2026-11-10).**
  - Kernel, numerical, native-state and lifetime tests are written in Mojo with std.testing's TestSuite.
  - Python tests exist only where the thing tested is Python: the public API boundary (buffer admission, dtype and
    shape refusals, exceptions, returned objects, get_params/set_params, pickling, callback refusal, scikit-learn API
    compliance), framework adapters, packaging and import, and the Python tools themselves.
  - No Python test computes a reference answer with NumPy, scikit-learn or scipy math. A reference is a stored,
    versioned fixture or a Mojo check.
  - Moving a library comparison (for example scikit-learn parity) means storing its expected values as fixtures,
    never dropping it.
  - Keep timing boundaries honest. Installing a Python package is not a runtime repair.
- Preserve supported interfaces through native implementation; do not remove a feature to claim compliance.
  Measure the gain; do not assume removing Python makes every workload faster.
- Audit the actual public operation and its transitive callees. Checker baseline entries, including `cpu-route`
  tags, are evidence to review, never exemptions; an empty baseline is not proof. Native execution and device
  behavior establish compliance; source-graph reachability does not distinguish admission from GPU computation.
- **The Python source guards are retired (Andrew, 2026-11-10).** Remove the kernel-path/token guard,
  shell-loop counter, GPU-route source-graph fence, runtime-import counter and public-runtime source-count gate
  from push and CI. Do not restore them under another name
  or replace them with source-count gates. They excluded binding dependence or rejected required UNPACK/PACK
  work, including native host input conversion and reading mutable admitted module metadata.
  Their counts never proved a Python-free operation. Complete the typed Mojo boundary migration and retain
  actual runtime correctness checks.

## 2026-12-06 (Andrew): "We are alpha" replaced by "We are beta"

Andrew, 2026-12-06: "YES CHANGE AGENTS.MD. We have a lot of enterprise grade checks. change to we are beta ... lets say
beta." Part 7's sentence changed; the publish and URL sentences after it are unchanged. The wording before:

- We are alpha: no enterprise-grade checks. The docs, mojolearn.org and the measurements are generated from the
  latest origin/main by one publish command, run only when Andrew says so. Old URLs may break; no redirects.

## "No new Python tests" (Andrew, 2026-12-09; ended the same evening)

Replaced in AGENTS.md part 5 "Lanes" by "Python tests are for the Python adapter". Andrew: "the new python adapter can
have python test work. remove that agents.md stuff it was only meant for the OLD python path." The text as it stood:

- **No new Python tests (Andrew, 2026-12-09).** The Python adapter is a thin wrapper. No lane writes a new Python
  test file. What is missing from the old Python adapter goes into the core, and its check is a Mojo native check or
  a verify lane.

## Replaced 2026-12-12: "No maintained documentation of verify success or failure"

Andrew, 2026-12-12: "yes summary and readme there, replace the rule." Replaced by "Test results in the repository: the
latest release run only" in AGENTS.md. The text as it stood:

### No maintained documentation of verify success or failure (Andrew, 2026-12-04)

- We run the checks. We maintain NO documentation of whether they passed or failed: no summary, README, status
  page, table, badge, changelog line or doc sentence saying verify, a release check, a gate or a column passed,
  failed, agreed or did not. Such text goes out of date and is wrong the day after it is written.
- This covers every plain-text file in the repository: Markdown, text and docs pages, `CHANGELOG.md`,
  `docs/MODULAR_ASKS.md` (a request to Modular states what we need and what it costs, never that a verify run
  agreed), README files, release notes and generated files alike. No tool writes such a file either: the
  release evidence set has no `SUMMARY.md`, and a SOFT failure leaves only `soft-failures.json` and a
  notification, no text file.
- The tools' own machine records (JSON, logs) may be kept as raw records. Nothing is written from them for people
  to read as a verdict, and no doc is updated to say a check passed or failed.
- Generators: a tool may write a doc only from facts it reads out of the code (names, versions, option lists, the
  API reference: `tools/docs_facts.py`, `docs-site/tools/gen_api.py`, `gen_models.py`). No tool writes a status,
  verdict or coverage report as a committed text file, and no check fails because such a report is stale. A
  generator that does is deleted together with its output (the release `SUMMARY.md` writer and
  `tools/verification_matrix.py` were, 2026-12-04).
- No tests of docs: a test whose only job is to check a doc (that it exists, its rows, its wording, that it is not
  stale) is deleted with the doc, not kept up to date. A test checks code.
- No dated result write-ups: a run's result is not written up as Markdown in the repository (bench, docs,
  experiments, verification and module folders alike). Design docs and contracts state what is pinned and why,
  never which runs agreed.
- A check's result is what `python -m mojolearn verify` prints when someone runs it, nothing else.

## Replaced 2026-12-13: "Preserve historical tables, raw failures and provenance"

Andrew, 2026-12-13: "i only care about what is in mojolearn itself. i want the latest evidence and only the latest
evidence in mojolearn." The rule it replaces, as it stood in AGENTS.md part 2 (Identity and bits):

- Preserve historical tables, raw failures and provenance. Fresh reference hashes are not independent correctness
  evidence and not a speed claim (2026-10-29).


## 2026-12-14: the evidence rule restated (replaced text, verbatim)

Replaced in AGENTS.md part 2 by "Evidence is stored once, in this repository, and overwritten every time":

> - **Only the latest evidence is in the repository (Andrew, 2026-12-13: "i only care about what is in mojolearn
>   itself. i want the latest evidence and only the latest evidence in mojolearn.").** Replaces "Preserve historical
>   tables, raw failures and provenance" (2026-10-29; text in docs/rules/RULES_HISTORY.md) for what the repository
>   keeps. Evidence in the repository is the newest run's, written in place by its tool and overwritten by the next
>   run: never a dated or sha-named directory, no pile-up, and nothing that says failed (the writers refuse a red,
>   missing or stale row, as `docs/tests/latest/` does). What was removed on 2026-12-13 (1,827
>   files) is kept in git history only, at a5e8f19730 (R2 and `~/mojolearn-evidence/` hold partial copies at most);
>   from now on a run's full logs go to R2 and `~/mojolearn-evidence/`, never to a dated directory in the repository.

Why it changed: that text sent a run's logs to R2 and `~/mojolearn-evidence/`, and the NVIDIA device column's results
were kept only there (five L40S runs on 2026-12-14, none written into the repository). Andrew, 2026-12-14: the
repository is the one home of every run's record, on every column.


## 2026-12-14: the experiment verdict rule (replaced text, verbatim)

Replaced in AGENTS.md part 5 "Experiments" by "The faster arm, with quality maintained, is the default":

> - A winner (faster, quality equal) becomes the default with a `_OFF` define and a code comment citing the A/B
>   numbers. A loser (slower, noise, quality or semantics change) never reaches main: delete its code from the lane
>   before merging; it stays recoverable at the lane's recorded sha.

Why it changed: "noise" counted as a loss, which kept the old arm whenever two arms were close, and the orchestrator
had put a tie between the GBDT staged path and the device quantizer to Andrew as a question of which arm to prefer.
Andrew, 2026-12-14: no arm is preferred; the faster one with quality maintained wins.

## 2026-12-15: Mojo checks outside verify, and where evidence history lives (replaced text, verbatim)

Replaced in AGENTS.md part 2 "All testing is in verify, at the C interface":

> - **Mojo test programs outside verify are being moved into verify lanes.** What cannot be seen through the public
>   functions (a counter of host crossings, a sabotage arm, an internal lifetime) stays a small internal check and is
>   listed as such. No new test is written outside verify when a verify lane can express it.

Why it changed: Andrew, 2026-12-15, on the proposal to keep the Mojo checks for numerical correctness, internal
state, memory lifetimes and difficult edge cases and to move only true duplicates: "i think we should do it this
way". The plan item "all old Mojo checks into verify (836 marked convertible)" ends with it.

Replaced in AGENTS.md part 4 "Test evidence in the repository":

> Every run's complete history is kept outside the repository (R2 and `~/mojolearn-evidence/`).

Why it changed: it contradicted the later rule of part 2, "Evidence is stored once, in this repository, and
overwritten every time" (2026-12-13, restated 2026-12-14), which wins.

Later the same day Andrew added: "can we keep full history OUTSIDE OF THE REPO IN ADDITION to the latest only inside
the repo". The part 4 sentence is back in that sense, and part 2 gained "THE FULL HISTORY IS ALSO KEPT OUTSIDE THE
REPOSITORY": the archive is history, the repository's latest is the record.

## 2026-12-15: the end-to-end Mojo program becomes the release checks (replaced text, verbatim)

Replaced in AGENTS.md part 2 "All testing is in verify, at the C interface":

> - **Every shipped feature that one machine can check is a verify test:** the estimators and functions, model
>   import, the language models, custom models. Multi-GPU has NO verify test (it needs two rented GPUs): it is a
>   case of the end-to-end Mojo program below.

> - **One end-to-end program in Mojo, not shipped,** does through the C functions what does not belong in the wheel
>   or needs special machines: multi-GPU (on one two-GPU machine at the release), import of real LightGBM, CatBoost
>   and XGBoost model files, the 128-step byte language model, the six pretrained networks. The separate evidence
>   tools for these are folded into it and removed. There is no cross-language identity test.

Replaced in AGENTS.md part 2 "Public verify and evidence tests":

> - **Maintained evidence experiments (Andrew, 2026-12-13).** Use `tools/ops/evidence.py status` for the experiments
>   in `verification/EVIDENCE.md`. Track the test inputs and provenance. Keep the latest record under
>   `verification/records/`, retaining previous records in Git and raw runs and failures in external evidence storage.
>   Cross-language, custom-model and multi-GPU evidence remain ad hoc. The 128-step byte-LM experiment is required
>   at release publication. At the freeze, reuse a qualifying record or collect missing or changed evidence during
>   the one verification campaign. Check its column keys against the frozen records. Never refresh it merely because
>   of a new date or version. Preserve the small public verification fixtures and development tiers.

Why it changed: Andrew, 2026-12-15, on the planned end-to-end Mojo program: "maybe we don't need it? i think we can
change it". No new program and no new mechanism: the four things it was for are ordinary Mojo checks of the existing
native-check mechanism, marked to run at the release tier only (`tests/native/release_*_check.mojo`), and the evidence
tools (`tools/ops/evidence.py`, `evidence_record.py`, `evidence_status.py`, `byte_lm_evidence.py`,
`custom_model_evidence.py`, `multi_gpu_evidence.py`) were deleted with their tests; the byte-LM gate of the release
became the release gate's native row.

## 2026-12-16: the maturity stage is no longer stated (replaced text, verbatim)

Replaced in AGENTS.md part 7:

> - We are beta (Andrew, 2026-12-06). The docs, mojolearn.org and the measurements are generated from the

Why it changed: Andrew, 2026-12-16: "i want to remove mojolearn is in beta... no mention of beta or alpha".

## 2026-12-16: the framework-adapter rule is withdrawn (replaced text, verbatim)

Removed from AGENTS.md part 2:

> #### Framework adapters are the same API in another format (Andrew, 2026-10-24)
>
> The Torch and MAX adapters are front-ends over the same compiled kernels and compute nothing of their own.
>
> - No identity lanes, verifier rows or sabotage arms for an adapter. If an adapter needs a value the kernels do not
>   provide, add it to the Mojo kernel.
> - An adapter is qualified by what is specific to it: its files build in every release leg, survive the wheel
>   audits, and load and run from the INSTALLED wheel on each vendor. That smoke is part of the release gate.
> - Adapter bugs are glue bugs; fix them in the adapter, never by changing kernel bits for one front-end.
> - Whole-model only. The per-operation surfaces removed on 2026-10-24 (`docs/TOMBSTONES.md`) must not come back.

Why it changed: Andrew, 2026-12-16, when the orchestrator used it to ask for a separate installed-wheel test for the MAX
front-end: "max is just a normal adapter. what oct rule?" The rule is cancelled; these front-ends are ordinary adapters.

## Replaced on 2026-12-19 (multi-GPU becomes the multi-driver verify check and a one-time cross-vendor test; one model, one tokenizer; one dead-man)

The wording these rules had in AGENTS.md before that date:

- **The evidence experiments are release checks (2026-12-15).** Multi-GPU training, real tree-model import, the
  128-step byte LM and the six pretrained networks are Mojo checks run at the release tier only (part 2, "All testing
  is in verify": "The release checks"; `verification/EVIDENCE.md`). Their inputs and provenance are tracked beside
  them (`tests/native/fixtures/`, `tests/custom_models/cases.json`); a check is carried by its key like every native
  check, never rerun for a new date or version. Preserve the small public verification fixtures and development tiers.
- **Every shipped feature that one machine can check is a verify test:** the estimators and functions, model
  import, the language models, custom models. Multi-GPU has NO verify test (it needs two rented GPUs): it is one of
  the release checks below.
  it? i think we can change it"; no separate end-to-end program).** What does not belong in the wheel or needs
  special machines is five Mojo checks of `tests/native/`, through the C functions, marked `release`
  (`# native-check: cpu gpu release`): multi-GPU training (`release_multi_gpu_check`, on one two-GPU machine at the
  release; on fewer GPUs its row says NOT ASSERTED for the two-GPU part), import of real LightGBM, CatBoost and XGBoost
  model files (`release_tree_import_check`), the 128-step byte language model (`release_byte_lm_check`), thirty-one
  public Hugging Face tokenizers against that library's own ids (`release_hf_tokenizers_check`) and the six
  pretrained networks (`release_pretrained_check`). Only the release tier runs them; their rows are in
  `docs/tests/latest/` and the release gate requires them. A required file that is absent makes the check red, never
  skipped. The separate evidence tools are removed. There is no cross-language identity test.
- **Rented GPUs only at the release:** one NVIDIA, one AMD and one Apple GPU, plus the CPU; multi-GPU on one
  two-GPU machine. No GPU run for a bundle, a lane or a fix. The exception is a measurement Andrew asks for (an A/B).
- Before taking a box down, check who owns it. Never take down another session's box. Arm a deadman on rentals.

## 2026-12-29: lanes no longer push (replaced in AGENTS.md part 5 "Lanes")

Until 2026-12-29 the rule read: "**Code, then queue.** A lane writes code, commits and pushes. It never ssh-es to, rents,
extends or releases a box." and "Commit after every edit and push often." Replaced by "Code, then hand over" and "One
integration worktree; one compile, from there" (Andrew, 2026-12-29), after eleven lanes' pushes ran the push hooks on the
laptop at once (load above 100 on 10 cores) while the orchestrator's own jobs ran.

### Subagent limits: wording replaced 2026-12-28

Replaced by Andrew's "no more than 10 subagents at a time" (2026-12-28). The earlier text, verbatim:

> - **Subagent limits (Andrew, 2026-12-09; the count lowered from 10 to 5 on 2026-12-21: "please reduce parallel
>   lanes to 5 from 10").** Subagents cannot call any subagents. The orchestrator can call no more than 5 at once; the
>   rest are queued and launched as one finishes.

### Subagent limits: wording replaced 2027-01-01

Replaced by Andrew's "going forward lets reduce lanes to 5" (2027-01-01). The earlier text, verbatim:

> - **Subagent limits (Andrew, 2026-12-28: "no more than 10 subagents at a time ... and no subagents of
>   subagents").** Subagents cannot call any subagents. The orchestrator runs no more than 10 at once, of which at most
>   two are Fable lanes; the rest are queued and launched as one finishes. Lanes already in flight when the count is
>   over the limit are left to finish, never interrupted; none is added until the count is under it.

### Subagent limits: wording replaced 2026-12-29

Replaced by Andrew's "reduce number of fable subagents at a time to 1" (2026-12-29). The earlier text (its "2027-01-01" was a mislabelled date; the day was 2026-12-28), verbatim:

> - **Subagent limits (Andrew, 2027-01-01: "going forward lets reduce lanes to 5 ... but don't interrupt anything in
>   flight"; no subagents of subagents, 2026-12-28).** Subagents cannot call any subagents. The orchestrator runs no more
>   than 5 at once, of which at most two are Fable lanes; the rest are queued and launched as one finishes. Lanes already
>   in flight when the count is over the limit are left to finish, never interrupted; none is added until the count is
>   under it. Subagents do not compile or measure, and they run no test, check,
>   generator or script, on the laptop or on any box (2026-12-21: "NO AGENT SHOULD BE DOING ANY OF THAT"): the
>   orchestrator alone runs things, locally and remotely. A lane that ran anything says so in its reply.
>   Every brief and spawn prompt carries these limits.

### How many lanes at once: Fable count replaced 2026-12-31

Replaced by Andrew's "use up to 2 fable subagents at a time. but use judicioulously only for complicated things"
(2026-12-31). The earlier text, verbatim:

> - **How many lanes at once (Andrew, 2026-12-30).** At most TEN Opus lanes, "judicious about it": a lane is started only
>   when its files are its own (no other running lane writes them) and the orchestrator can read its report and merge
>   it without a queue forming; at most ONE Fable lane, for work that is very difficult, performance-critical or needs
>   the best judgment. A subagent starts no subagents. Lanes in flight are never interrupted to meet the count.

### How many lanes at once: the count of Opus lanes, replaced 2026-01-01

Replaced by Andrew's "use more lanes as warranted" (2026-01-01, with the wave that finishes SciPy and adds twelve capabilities). The earlier
words of the bullet's first line, verbatim: "At most TEN Opus lanes". The Fable count (at most two) is unchanged: "use fable as warranted up
to 2 lanes at a time" (the same day).

### How many lanes at once: "as the work warrants", replaced the same day (2026-01-01 evening)

Andrew's afternoon "use more lanes as warranted" stood for a few hours (the bullet read "Opus lanes as the work warrants, past ten where each
lane owns its own directory and files"); his evening word replaced it: "i want only 10 subagents at a time but don't interrupt anything".

### When a removal needs a measurement: the bullet before it was narrowed (2027-01-02)

Andrew, 2027-01-02: "please change my rule ... it applies only to code with a recorded A/B win; everything else moves on reasoning."
The bullet of 2026-11-22 it replaced, verbatim:

- A measurement IS needed only when the change replaces the code that does the work on a hot path with different
  code: a hand-tuned or fused kernel swapped for a generic one, a different algorithm, a different fold order or
  precision. Then the replacement is timed against what it replaces on the measurement box, with quality beside the
  time ("What a win is"), before the old kernel goes. One measurement of the affected rows; not a campaign.
