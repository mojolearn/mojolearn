# A verification lane loads only the family it tests (2026-12-01)

Lane `post090-verify-split-1`, post-release work (not in 0.9.0). Andrew: a change in one family must not record
nearly every lane. This note gives the cause, the mechanism now in the tree, the first converted family and the
work list for the parallel lanes.

## 1. Why 879 of 1,107 lanes span several families

How `tools/release_families.py derive` gives a lane its families: the union of the families of the bindings that
`tools/lane_select.py` finds for the lane. That is a static closure: the bindings named in the lane's Python
closure (`why[lane]["bindings"]`), its declared host routes (`declared`), and the bindings its calls reach through
the shared host owner's import aliases (`lane_called_bindings`). It is a reach over-approximation, not a record of
what runs. Examples: `mamba1` derives cluster, linalg, linear, metrics, neural, tokenizer and trees; the six
`fn-pkpd-*` lanes derive eleven families.

At run time the records cannot say either: every lane record of the round 15 smoke lists 203 to 217 bindings,
because the harness hashed its provenance through `mojolearn._verify`, whose import runs `_families.load_all()`.
With `--record-per-lane` every later lane of the process then ran with every family loaded.

Classification of the 879 lanes (source: the lane_select map pickle of 2026-12-01 07:31, which reproduces the
committed map for 952 of 1,107 lanes; scripts and the per-lane table
`~/mojolearn-evidence/post090-verify-split-1/work/` (`classify2.py`, `tops.py`, `lanes_causes.tsv`)). A lane's
home family comes from its fragment (439), its one declared host family (105) or its public names (191); 138 are
cross-family by design and 6 have no home. Counts are lanes that have the cause (one lane can have several). The
primary cause comes first in priority order.

| cause | lanes | lane-family pairs | primary | what carries it (top bindings) |
|---|---|---|---|---|
| glue-names: an export of another family is named somewhere in the Python the lane reaches (the shared bridges, the routes table, the archive context) | 853 | 2,129 | 242 | `_mojolearn_x_linear` 481, `_mojolearn_x_tokenizer` 369, `_mojolearn_x_decomp` 347, `_mojolearn_estimators` 261, `_mojolearn_x_neighbors` 248, `_mojolearn_solver` 244 |
| own-door-spans: the lane's own host routes span families (product layout: the estimator's door names another family's binding) | 617 | 1,156 | 345 | `_mojolearn_linalg(_host)` 338, `_mojolearn_estimators(_host)` 195, `_mojolearn_metrics(_host)` 193, `_mojolearn_x_sequence` 154, `_mojolearn_x_cnn` / `_mojolearn_training` 122 |
| runtime-owner-alias: reached only through a call on a runtime owner that holds several families' doors | 450 | 847 | 3 | `_mojolearn_runtime_linalg_host` 431, `_mojolearn_x_linear_host` 426, `_mojolearn_runtime_metrics_host` 329, `_mojolearn_runtime_trees_host` 314 (it carries the KDE, k-NN predict, iforest and archive doors: `bindings/classical_trees_door.mojo`), `_mojolearn_x_decomp_host` 292 |
| verify-helper-fixture: harness helpers of the `-` modules (`units`, `_seq`, `check`, `verdict_line`) build fixtures with several families' estimators | 204 | - | 151 | `check-generic-*`, gbdt-cat lanes, the sequence and recipe helpers |
| cross-family-by-design: one lane runs several families' estimators (generic, coverage, parallel_single, m_transform / m_predict / m_score, functions_msel, scorecard) | 138 | - | 138 | the fragments named |
| name collision in the harness (inside glue-names): the selector matches a harness name to a package name | 159 + 163 | - | - | the function lanes' local `stats` read as `mojolearn.stats` (159 lanes, the stats family); `to_device` / `train_to_device` of `_functions_resident` read as the neural modules' (163 / 160 lanes: neural, tokenizer, linalg) |
| runtime: the provenance import loaded every family | all 1,107 records | - | - | `_verify.py:98` `_families.load_all()` |

Spanning lanes by home family: neural 242, cross-family by design 138, metrics 127, cluster 79, trees 65, prep 62,
linear 49, decomp 34, linalg 32, kernel 15, series 9, fft 6, pkpd 6, unknown 6, survival 4, stats 3, tokenizer 1,
image 1.

## 2. The mechanism (in the tree at `lane/post090-verify-split-1`)

- **A lane declares what it tests.** The files `bindings/lane_tests/<group>.json` contain `{lane: family or
  [families]}`, one file per group of families so that parallel lanes edit different files.
  `release_families.load` and `load_at` merge them, and a lane declared twice is refused. A declared lane uses its
  declaration in place of the derived set (`Families.lane_families`, `declared`). `derive --write` keeps the
  files and prints the declared table (`DECLARED-...`).
- **The records say what ran.** `python/mojolearn/_verify_provenance.py` holds `binding_artifacts` and `_sha256`,
  moved unchanged from `_verify.py`, which re-exports them, plus `loaded_python_modules`. This module imports
  nothing of the package. `tools/identity_break.py` takes the provenance from it and writes
  `package.loaded_python` and `package.loads_protocol = "lane-loads-v1"`. On `--resume` it carries the first
  attempt's loads, and only an attempt that had them yields the protocol.
- **The declaration is checked and cannot rot.** `record_loads` and `declared_load_problem` map every loaded
  binding to its family (by module basename) and every loaded Python glue file to its family (`python.rules`).
  `record_problems` (`check --records DIR`, `records DIR`) refuses a record of a declared lane in four cases: it
  loaded a family outside the declaration and `shared`, it has no lane-loads-v1 loads, it has a provenance error,
  or it loaded a binding with no family. `kept_refusals` keeps a declared lane's columns only on such a clean
  record, so a declared lane that starts loading another family records at the next release.
  `check --loads` no longer judges declared lanes by their static loads.
- **A record holds its process's loads.** A multi-lane record is judged whole against each lane's declaration,
  which can only refuse more. The smoke therefore batches lanes by declared set
  (`wheel_verify_smoke.declared_batch_keys`, a border in `lane_batches`). Its lanes step prints
  `lane-loads rc=` and writes `lanes/LANE_LOADS.txt`, and returns 1 on a problem.
- **Removed:** the harness's import of `_verify` for provenance, which existed only to reach `binding_artifacts`
  and loaded every family. Nothing else was identified: the derived sets stay for undeclared lanes.

## 3. The converted family: pkpd, with nlme declared

- **Cause fixed in the product.** `pharmacometrics.py` connected the nlme family's `_mojolearn_x_pmx_host` when
  it was imported, so `pharmacometrics.simulate`, `expm` and `expm_multiply` (pkpd) loaded nlme. `vpc` and `npde`
  moved unchanged to `_pmx_diagnostics.py` (nlme) and are now lazy names, like `simulate` already was. Existing
  callers do the same work: one import on first touch, then the bound name. `pharmacometrics.py` holds no code and
  its python rule is now `shared`. `_pmx_diagnostics.py` is nlme.
- **Cause fixed in the harness.** The local `stats` in `_functions_resident` is now `store_counts`.
- **Declarations.** `bindings/lane_tests/pharmacometrics.json` declares the six `fn-pkpd-*` lanes as pkpd and
  the eight nlme, NM-TRAN, VPC and NPDE lanes as nlme.
- **Before and after.** The six pkpd lanes go from 11 families each to 1, and the nlme lanes stay at 1. Lanes
  recorded when only nlme changes go from 15 to 9. When only linear, linalg, prep, metrics, trees, decomp,
  tokenizer, neural or stats changes, the count drops by 6 each (for example metrics 675 to 669). These counts
  are from `lanes_to_record`, computed by reading the map. They hold once the smoke's `lane-loads` check is clean
  for these 14 lanes, and they are realized at a release only when the recorder's chunks do not mix declared sets
  (batch A).

## 4. Work list: six independent batches (disjoint files)

Each batch writes the declarations of its families in its own `bindings/lane_tests/<group>.json`. A batch changes
product layout only where its families' records would otherwise show a foreign load, and each such change states
the loop it sits in (Care). Bits do not change: no kernel or fold changes, only which binary holds a door, which
module connects a binding, and how fixtures are built. Where a fixture must change, the change goes into
`LANE_REVISIONS` with the note "bits change". The expected result is the home lanes spanning before, then after
(after = 0 once the batch's records are clean).

| batch | families (spanning home lanes) | causes present | the edits | files (only this batch) |
|---|---|---|---|---|
| A, mechanism | (all) | runtime provenance, recorder mixing | The recorder groups chunks by declared set: `tools/identity_wheel_record.py` `chunks` and slots get a group key, and queue more chunks than slots. `_functions_resident` is split per form, so the arena lanes no longer name `to_device` / `train_to_device`. `bindings/lane_tests` is not under HARNESS_PATHS, so a declaration edit is not a harness change; keep it so. | `tools/identity_wheel_record.py`, `tools/record_identity_column.sh`, `tools/identity_lanes/functions.py` |
| B, cluster + trees | cluster 79 -> 0, trees 65 -> 0 | runtime-owner-alias (`_mojolearn_runtime_trees_host` carries KDE, k-NN predict and archive), glue-names (`_native_trees_bridge.py` names x_neighbors), own-door-spans (RF declares the estimators and metrics routes) | Split `bindings/classical_trees_door.mojo`: the density and k-NN predict operations go to the cluster runtime owner's door, the archive operations to the shared classical owner, and trees, host trees and iforest stay. Update `HOST_IMPORT_ALIASES` and the Python callers of `trees_native_call` for those operations. Declarations `cluster.json`, `trees.json`. | `bindings/classical_trees_door.mojo`, `bindings/_mojolearn_runtime_{trees,cluster,classical}_host.mojo`, `python/mojolearn/host_surface.py` (HOST_IMPORT_ALIASES only), `_native_trees_bridge.py`, `_host_cluster.py`, `_host_neighbors.py` |
| C, linear + linalg + decomp + kernel + series | linear 49, linalg 32, decomp 34, kernel 15, series 9 -> 0 | glue-names and runtime-owner-alias (`_native_classical_bridge._connect_tables` connects estimators, x_linear, x_decomp and x_metrics for every `connect_shared` caller, i.e. the decomposition bridges); `_mojolearn_solver` (linalg) holds `cd_fit` (linear) and `linkage_fit` (cluster); GP declares prep | Connect each family's tables in that family's bridge (decomposition bridges stop connecting the linear tables), or declare the real set. Decide where the solver's `cd_fit` and `linkage_fit` live. Declarations `linear.json` and similar. | `python/mojolearn/_native_classical_bridge.py`, `_native_decomp*_bridge.py`, `_native_pca_bridge.py`, `_native_ipca_bridge.py`, `_native_tsvd_bridge.py`, `_gp_impl.py`, `bindings/_mojolearn_solver*.mojo` |
| D, neural + tokenizer | neural 242, tokenizer 1 -> 0 | own-door-spans (neural routes declare `_mojolearn_linalg`), glue-names (`_mojolearn_x_tokenizer` named by 369 lanes through `models/causal_lm.py`, `neural_inference.py`, the training modules), verify-helper-fixture (`_seq`, `units`) | Make the tokenizer and linalg connections of the neural modules lazy, at the first call that needs them. Neural lanes that really run linalg kernels declare `[linalg, neural]`. Declarations `neural.json`. | `python/mojolearn/models/causal_lm.py`, `neural_inference.py`, `_training_impl.py`, `_native_xseq_bridge.py`, `_transformer_impl.py`, `_mamba_impl.py`, `tools/identity_lanes/{sequence,nn_*}.py` |
| E, the function lanes | metrics 127, prep 62, fft 6, survival 4, stats 3, image 1 -> 0 | glue-names through the shared function-lane helper, own-door-spans (m_score lanes score through the metrics routes), runtime-owner-alias (`_mojolearn_runtime_metrics_host`) | Declarations `metrics.json`, `prep.json`, `functions.json`. Remove any foreign load a record shows, by family. | `tools/identity_lanes/functions_{metrics,stats,fft,survival}.py`, `m_score.py`, `prep.py`, `image_resample.py` (declarations), `python/mojolearn/_metrics_door.py`, `_metrics_common.py` |
| F, cross-family by design | 138 + 6 unknown -> one family each, or a declared multi-family set | cross-family-by-design, verify-helper-fixture | Split each generic, coverage, parallel_single and m_* lane per family (one lane per family it covers), or declare its true set. Build fixtures with numpy, not with a foreign estimator (for example `check-generic-prep` builds DecisionTree, LogisticRegression, RF and Ridge models). Each moved fixture is a `LANE_REVISIONS` bump ("bits change"). | `tools/identity_lanes/{generic,checks_generic,coverage,parallel_single,m_transform,m_predict,functions_msel,functions_scorecard,native_owners,public_gap_methods}.py` |

Order and overlap. B owns `host_surface.py`. If C needs an alias change, it goes to B or waits for B. A owns
`functions.py`, and E only adds declarations. Every batch needs `derive --write` and the smoke's `lane-loads`
check afterwards (RUN OWED to the orchestrator).
