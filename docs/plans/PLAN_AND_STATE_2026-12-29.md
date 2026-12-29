# Mojolearn 0.9.2 composition wave: plan and handoff (written 2026-12-29 14:00 by the laptop's clock)

Read this first. It replaces `HANDOFF_2026-12-29_COMPOSITION_WAVE.md` (written 00:20 the same day) for the current state.
The running record is the tail of `~/mojolearn-evidence/briefs-20261221/QUEUE.md`; its headings from "Dec 30" to "Jan 1"
and some clock times today run ahead of the real clock: trust `date` and git commit times.

## 1. State in eight lines

- **Nothing has been compiled or run on any machine.** About 150 lanes of code have been written, audited by a second lane
  and passed through the source tools only (generators, word checker, fault-patch apply check, lint and layering checks).
- Integration worktree `~/mojolearn-wt/w717-join`, branch `lane/w717-join`. Every merged lane is in it.
- Last fully green integration job: **regen61** at `155f598b8a`: both schema generators 0 problems (604 estimators, 4,574
  functions), words refused 0, verify table written, adapters generated, fault patches 7,621 of 7,621 apply, every merge
  check passes. It is pushed (see section 7 for the head after this file's commit).
- Merged this session and green: the final sweep for cost in loops, the define-arms wave, the merged core, all of
  "y lent from a device slot", sparse linear solvers and text steps, saved programs that capture estimators, gradient rules
  and the inventory, implicit adjoints, the last open refusals, duplicates folded, reference alignment.
- NOT merged (section 3): `lane/w1089` (boosting), `lane/w1101` (NaN in trees), `lane/w1103` (consolidation),
  `lane/w1105` (method bodies private). All four are pushed as branches.
- Two lanes were still writing when this was written: w1101b (Fable) and w1103 (Opus).
- No box is rented. Disk: 79 GB free.
- Andrew's latest words: **no new lanes; let what is in flight finish** (2026-12-29). Before that: at most five subagents,
  at most one Fable, Fable only for very difficult / performance-critical / judgment work.

## 2. Rules in force (all Andrew's, this session)

1. No new lanes until he says. Resuming a lane the network killed, or sending a lane the findings on its own work, is
   finishing in-flight work.
2. When lanes are allowed: at most five at once, one Fable at most; Opus for everything else; no subagents of subagents.
3. Every writing lane gets a separate audit-and-fix lane; an audit fixes in the same pass.
4. Lanes commit and never push, and run nothing. Only the orchestrator runs tools, merges and pushes; one job at a time.
5. Care (AGENTS.md): nothing added in a loop; hand-tuned kernels' default statements untouched; a measured winner stays
   until its A/B; a fold needs identical statements; `fast` and `identical` are never folded together.
6. Syntax follows the references (names, order, return forms); defaults stay deterministic.
7. Fix everything before the release; merge everything; then ONE compile in the integration worktree.
8. Standing hard rules: no Apple machines; never `git push --no-verify`; never rewrite history; no Claude attribution;
   send nothing upstream; Modular MAX licensing section of AGENTS.md (briefs cite docs/MODULAR_LICENSE_REVIEW.md).

## 3. Branches not yet in the integration branch

| Branch | Head | State | What it needs before merging |
|---|---|---|---|
| `lane/w1105` | `3501d8f07a` | finished, **unaudited** | Generator-only. Merge, then REGENERATE IN THE SAME COMMIT (the Python adapter does not import until then); `git rm --cached` eight MATLAB files that differ only in letter case (`~/mojolearn-evidence/w1105/needs.txt`); run `tools/tests/test_method_bodies.py` and the generator tests with the oracle venv's pytest. Audit owed. |
| `lane/w1089` | `851387d44a` | finished, **unaudited** | Boosting trainer paths, seven lanes deep. DO NOT merge unaudited: hot kernels; its projected monotone score under Ordered matched CatBoost on 289 of 300 probe tables (the rule is not exact: find the rule or refuse the combination); no final whole-diff pass; older gbdt fault patches unchecked. Blocked items: `per_feature_ctr`, model_size_reg under Depthwise / Lossguide, monotone MultiRMSE. Probe outputs: `~/mojolearn-evidence/w1089/probe_runs*/`. |
| `lane/w1101` | `18bf3ce4e0`+ | **w1101b still writing** (Fable, agent `aea014b43c09e39b6`) | NaN in ExtraTrees / random splitter / RandomTreesEmbedding served; widened predict copy removed. It is finishing IsolationForest with NaN, absolute_error on the ExtraTrees layout, four tests, compile doubts. Then an audit, then merge (conflicts expected with device y in `forest_member_run.mojo` `_fit`: `~/mojolearn-evidence/w1101/for_the_merge.txt`). |
| `lane/w1103` | `7a020d9be5`+ | **still writing** (Opus, agent `a66bf30052ee59605`) | Whole-product consolidation: one algorithm with two bodies, redundant names, dead code; plus the duplicates audit's open list. Public names it would remove go to `~/mojolearn-evidence/w1103/for_andrew.txt` (his call). Then an audit, then merge. |

Briefs for all lanes: `~/mojolearn-evidence/briefs-20261228pm/` (`_common.md` first; its end has six lessons of the wave).

## 4. The plan from here, in order

1. **Let w1101b and w1103 finish.** If the network kills one: `git status` in its tree, resume the same agent with
   SendMessage ("carry on where you stopped").
2. **Merge `lane/w1105`** (generator-only) with regeneration in the same commit; run its generator tests; integration job.
3. **When Andrew allows lanes:** four audit-and-fix lanes (Opus): w1089g, w1101b, w1103, w1105. Merge each after its
   audit. After any merge that adds tests, run needs.txt step 0 of `~/mojolearn-evidence/w1104/needs.txt` again
   (Session tensor argument `x` -> `input`); **never rerun step 0b** (not idempotent). Pretty-printed test files need the
   multi-line form of step 0 (see QUEUE, "optimize_w835").
4. **Integration job green and pushed** (`bash ~/mojolearn-evidence/first-runs-092/join-r52/integration_job.sh regen<N>
   "<message>" 35`, in the background from the integration tree; it now pushes only when the patches pass AND the verify
   table is written). After store-version bumps: `python3 tools/ops/check_hand_numbers.py --record-slots <sha>`.
5. **Rerun the alignment probe** for a clean count: `~/mojolearn-evidence/w1104/probe_runs/prog_q1.py <schema dir> 4`
   with the oracle venv's python (84 s).
6. **Before the compile:** read every `~/mojolearn-evidence/<lane>/needs.txt` for "before any compile" items and compile
   risks (each lane listed the Mojo forms it could not prove by reading).
7. **The ONE compile, in the integration worktree:** laptop front-end / `-O0` check first, one worker (the laptop cannot
   build the full C library); then the Linux CPU box: `tools/cpu_central.sh up; check <sha> release --cap 180; down`.
   Report built / reused counts and busy cores of total. Expect many compile errors: this wave is large and unseen by
   the compiler. Fix in the integration tree; a large one gets a fix lane.
8. **Box round:** verify tests and fault arms; time every test, shrink fixtures over the 10 s budget; then the GPU rounds
   (NVIDIA; AMD and Apple at the release's one verification); owed A/Bs on NVIDIA (each lane's needs.txt; four arms kept
   for their A/B: CD_FAST_GRAM_SWEEPS, CD_RANDOM_FUSED, METRIC_SUMS_FLOAT32, IDN_MOE_ONE_LAUNCH).
9. **Release 0.9.2** when Andrew says; CPU + GPU rentals and the release are authorized; never an Apple machine.

## 5. Open work that no lane owns yet (start only when lanes are allowed)

- The 106 open alignment rows needing new estimator code: 61 scikit-learn (sparsify / densify / `sparse_coef_`, `rank_` /
  `singular_`, MultiTask `path`, RandomTreesEmbedding `sample_weight`, 7 methods, 24 attributes), 45 PyTorch (hooks,
  `get_lr`, `reset_parameters`). List: `docs/plans/PROBED_ALIGNMENT_2026-12-29.tsv`.
- Sensitivities as an output of the pharmacometric and mixed-effects engines (blocks gradients through those solves).
- Gradients: 1,547 functions and 576 methods still refuse although a derivative exists; ranked by the mechanism each
  group needs in `~/mojolearn-evidence/w1097/refused_ranked.tsv`. GP hyper-parameter gradients need kernels' second
  derivatives.
- Device residency: no estimator METHOD runs entirely on the device yet (about 2,900 plain functions do).
- Still on the host for "y in a device slot": TunedThresholdClassifierCV's y, incremental-fit y, incremental X for
  estimators other than SGD, forests' sample weights.
- A FeatureUnion of text vectorizers still joins dense blocks; texts as X in the cross-validation functions.
- Multi-device: a language model given two devices generates on one; a device array cannot be the operand of a
  several-device fit. (No multi-device path was lost in this wave: 58 schema owners take `devices=` before and after.)
- NONMEM records refused in words: `$PRED`, `$PRIOR`, `$MIX`, `$DES` / `$MODEL`, ADVAN10. Chem `branched_paths`.
- Deferred to after the compile by design: the six decomposition twins (xdecomp-one-body).

## 6. Decisions waiting for Andrew (none blocks the plan)

- Allow lanes again (four audits are owed; the boosting branch stays unmerged until its audit).
- FlowSOM `init=True`: its only source is GPL; left refused, source not read.
- One PyTorch alignment difference about NaN answers ("D9" in the alignment document).
- `sparse_output` now defaults to True on OneHotEncoder and RandomTreesEmbedding (scikit-learn's default): say if dense
  should stay the default.
- Public names the consolidation lane proposes to retire: `~/mojolearn-evidence/w1103/for_andrew.txt` when it returns.
- Cloud review (`/code-review ultra <PR#>`): needs a pull request from `lane/w717-join` into `main`; best opened after
  the four branches merge. Not opened.
- Three class-wide tree differences from scikit-learn: `~/mojolearn-evidence/w1048/left.txt`.

## 7. Where things are

- Integration job results: `~/mojolearn-evidence/first-runs-092/join-r52/regen<N>.out` and `regen<N>/`.
- Merge logs: `~/mojolearn-evidence/first-runs-092/join-r52/land/`.
- Oracle environment (reference probes; lanes write programs, the orchestrator runs them, whole stdout kept):
  `~/mojolearn-evidence/oracle-venv` (scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, catboost 1.2.10, lightgbm 4.7.0,
  xgboost 3.4.1, statsmodels 0.15.0, and others; not installed: R / npde, scikit-survival, RDKit).
- This wave's measured counts for Andrew: backward rule for 2,586 functions and methods; differentiable through the fit:
  18 methods of 15 classes + 16 coefficient attributes + 6 solver functions + 8 linear steppers; 241 method bodies were
  exported twice (226 private on `lane/w1105`); duplicates: 21 groups (about 105 copies) folded, 576 lines fewer.
- Pushed heads at the time of writing: see `git ls-remote origin 'refs/heads/lane/w1*' 'refs/heads/lane/w717-join'`.
