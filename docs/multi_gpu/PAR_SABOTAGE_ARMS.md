# The `par-*` negative controls: every arm, where it lives, how to watch it

`lane/par-sabotage-defines`, 2026-09-20. THE MANIFEST a two-device leg reads.

A sabotage nobody has watched fail is indistinguishable from no sabotage. On
2026-09-16 a sabotage audit found
that **no `par-*` lane had an arm that reached its CELLS**: the four defines
that existed (Cholesky, GMM, hierarchy, resample) defended the native
multi-GPU CHECKS under `src/training/checks/`, never an `identity_break` column.
On 2026-09-20 `lane/broken-par-sabotage-arms` closed eight of them on a CPU
column. This file is the rest: **thirteen new defines**, one per cooperative
partition no host binding restates, plus the Python-side switch for the
drivers that have no binding to rebuild.

## What every arm here does, and what makes it evidence

Each arm shifts a **READ offset** for owners above rank 0 and leaves the
length, the allocation, the validation and the write-back destination on the
true offset. The shard therefore computes a complete, well-formed, WRONG
answer, which only the hash can catch. Three properties are not negotiable:

* `comptime if is_defined[...]`, so no production bit can move.
* guarded by `rank > 0`, so the arm is **INERT AT ONE DEVICE**. That guard is
  what makes a moved cell attributable to the define rather than to the second
  device, and it is the control that makes the whole thing evidence.
* never a shape, a buffer size or anything a binding validates first, so the
  lane COMPLETES and its hash differs, instead of refusing.

And on the lane side: `tools/identity_break.py`'s 44 `par-*` lanes no longer
hold their sharded driver to the plain call with a bare `_same_bytes`, which
RAISES. Under any of these arms the two sides legitimately differ, so the
equality would fire and the cell would read REFUSED, and
`verify_surface_index.negative_control_moves` (tools/verify_surface_index.py) does not count a REFUSED cell --
a correctly-working negative control would credit nothing. Every one now uses
`_mismatch_bytes` / `_oracle_mismatch` and `raise NumericalMismatch(msg,
parts)`, which `_run_reference` catches and hashes.

## The seventeen build defines

(2026-12-28: the SVM, NEIGHBORS, KMEANS, GLM, DBSCAN, FOREST_POOL and HIERARCHY rows, and the GRAM define in
`src/glm/blocked_moments_multi_gpu.mojo`, are patches now, the arms `w1084ea-*-owner-*` of
`tools/identity_lanes/coverage_sabotage.tsv`: the same shift for every rank above 0, caught by the verify's
multi-driver check, two ranks on one GPU. The GBDT and ISOLATION_FOREST rows too: `w1084b-owner-group-early` and
`w1084b-iforest-owner-stream-early`, the fault in `src/isolation_forest/multi_gpu.mojo` now.)

| define | module(s) | lanes it is for |
|---|---|---|
| `MOJOLEARN_GBDT_PARALLEL_SABOTAGE` | `src/gbdt/methods/pointwise_multi_gpu.mojo`, `src/gbdt/methods/greedy_subsets_searcher/greedy_search_helper.mojo` | `par-boosting`, `par-boosting-clf`, `par-boosting-reg`, `par-boosting-pointwise`, `par-border-types`, `par-feature-freq`, `par-ordered`, `par-ordered-rmse` |
| `MOJOLEARN_GRAM_PARALLEL_SABOTAGE` | `src/core/gram_multi_gpu.mojo`, `src/core/gram_splitk.mojo` | `par-gram`, `par-gram-ols`, `par-gram-pca`, `par-gram-tsvd` |
| `MOJOLEARN_QR_PARALLEL_SABOTAGE` | `src/core/householder_qr.mojo` | `par-gram-pca`, `par-gram-tsvd` (the tall-QR arm) |
| `MOJOLEARN_SVM_PARALLEL_SABOTAGE` | `src/svm/impl/distance/kernel_matrices.mojo` | `par-svm`, `par-svm-svr`, `par-kernel-ridge`, `par-nystroem` |
| `MOJOLEARN_SOLVER_PARALLEL_SABOTAGE` | `src/solver/multi_gpu.mojo` | `par-cd`, `par-cd-elasticnet` |
| `MOJOLEARN_NEIGHBORS_PARALLEL_SABOTAGE` | `src/neighbors/impl/multi_gpu.mojo` | `par-graph-agglomerative`, `par-graph-spectral`, `par-graph-umap` |
| `MOJOLEARN_KMEANS_PARALLEL_SABOTAGE` | `src/cluster/multi_gpu.mojo` | `par-kmeans` |
| `MOJOLEARN_GLM_PARALLEL_SABOTAGE` | `src/glm/impl/qn/multi_gpu.mojo` | `par-logistic` |
| `MOJOLEARN_DBSCAN_PARALLEL_SABOTAGE` | `src/dbscan/impl/multi_gpu.mojo` | `par-dbscan` |
| `MOJOLEARN_GP_PARALLEL_SABOTAGE` | `src/gaussian_process/checks/kernels.mojo` | `par-gp` |
| `MOJOLEARN_ISOLATION_FOREST_PARALLEL_SABOTAGE` | `src/isolation_forest/impl/isolation_forest.mojo` | `par-iforest` |
| `MOJOLEARN_FOREST_POOL_PARALLEL_SABOTAGE` | `src/core/forest_inference_pool.mojo` | `par-forest-pool` |
| (a patch since 2026-12-28: `w1084d-byte-pool-owner-column-early` of `tools/identity_lanes/coverage_sabotage.tsv`, was `MOJOLEARN_BYTE_LM_PARALLEL_SABOTAGE`) | `src/training/byte_lm_parallel.mojo` | `identity.w1084d.lm-trainer-devices.pooled-step`, two ranks on one GPU |
| `MOJOLEARN_CHOLESKY_PARALLEL_SABOTAGE` (existed) | `src/cholesky/multi_gpu.mojo`, `src/cholesky/checks/trsm.mojo` | `par-cholesky`, `par-kernel-ridge` |
| `MOJOLEARN_GMM_PARALLEL_SABOTAGE` (existed) | `src/mixture/multi_gpu.mojo` | `par-gmm` |
| `MOJOLEARN_HIERARCHY_PARALLEL_SABOTAGE` (existed) | `src/hierarchy/impl/cluster/detail/multi_gpu.mojo` | `par-hdbscan` |
| `MOJOLEARN_RESAMPLE_PARALLEL_SABOTAGE` (existed) | `src/resample/estimator.mojo` | `par-resample` |

(2026-12-28: the GRAM define in `src/gemm/gram_multi_gpu.mojo` and the QR, SOLVER and CHOLESKY rows are patches now,
the arms `w1084c-*-owner-*` of `tools/identity_lanes/coverage_sabotage.tsv`, caught by the verify's multi-driver
check, two ranks on one GPU.)

Native drivers (2026-10-24, plan NATIVE_PARALLEL_DRIVER_20261024 (git history)).
`fit_kernel_method` and `apply_kernel_method` no longer start a cooperative
worker: one native call binds a thread-scoped device plan
(`src/core/device_plan.mojo`) around the plain owners. The `MOJOLEARN_SVM_` and
`MOJOLEARN_CHOLESKY_PARALLEL_SABOTAGE` arms are unchanged and remain the
negative controls of `par-kernel-ridge` and `par-nystroem`: both shift on the
owner RANK (`rank > 0`), never on the device the plan maps the rank to, so they
stay inert at one device and move only in a two-device column.

`MOJOLEARN_ISOLATION_FOREST_PARALLEL_SABOTAGE` is the one that is not a row
offset. `isolation_forest`'s `shard.first` is a curand SUBSEQUENCE base and
nothing else -- every buffer is indexed by the LOCAL tree id -- so the arm
shifts the RNG stream. The shard's trees are then entirely different rather
than slightly shifted; expect a large delta, not a small one.

## Which binding carries which define

Computed with `tools/bincache.py`'s own import-closure resolver, every script
at `scope="closure"` with no whole-tree widening, so these lists are exact and
not a guess. A define is passed through `MOJOLEARN_BUILD_EXTRA_DEFINES`, which
every one of these scripts appends verbatim to its `mojo build` line.

| build script | relevant `MOJOLEARN_*_PARALLEL_SABOTAGE` defines |
|---|---|
| `bindings/build.sh` | KMEANS, GRAM, NEIGHBORS |
| `bindings/build_estimators.sh` | GRAM, QR, GLM, DBSCAN |
| `bindings/build_gbdt.sh` | GBDT |
| `bindings/build_gp.sh` | GRAM, GP, CHOLESKY |
| `bindings/build_hdbscan.sh` | GRAM, NEIGHBORS, HIERARCHY |
| `bindings/build_ivf.sh` | KMEANS, GRAM |
| `bindings/build_kernel_methods.sh` | GRAM, SVM, CHOLESKY |
| `bindings/build_linalg.sh` | GRAM, QR |
| `bindings/build_metrics.sh` | KMEANS, GRAM, NEIGHBORS |
| `bindings/build_mixture.sh` | KMEANS, GRAM, CHOLESKY, GMM |
| `bindings/build_solver.sh` | GRAM, SOLVER, HIERARCHY |
| `bindings/build_svm.sh` | GRAM, SVM, ISOLATION_FOREST |
| `bindings/build_rf.sh`, `bindings/build_trees.sh` | FOREST_POOL |
| `bindings/build_byte_lm.sh` | BYTE_LM |
| `bindings/build_resample.sh` | RESAMPLE |
| `build_arima.sh`, `build_embedding.sh`, `build_mamba.sh`, `build_preprocessing.sh`, `build_training.sh`, `build_transformer.sh`, `build_tsa.sh` | none |

`MOJOLEARN_GRAM_PARALLEL_SABOTAGE` has the widest blast radius: eleven of the
twenty-three scripts reach `src/core/gram_multi_gpu.mojo` and `src/core/gram_splitk.mojo`
together. A leg that wants one lane's arm in isolation should build ONE script
with ONE define; a leg that wants the whole set in one pass should build all
sixteen scripts with every define at once and accept that a moved cell names
the SET rather than the arm. Both are useful and they answer different
questions; `lane/broken-par-sabotage-arms` showed why, when a five-family
build and a one-family build landed on different sabotaged hashes for the same
lane doing the same thing.

`tools/bincache.py::is_sabotage` matches `SABOTAGE` in the build args and
environment and gives the key `variant="sabotage"`, so none of these builds can
read or poison the production cache.

## THE COMMAND a two-device column should run

**Not runnable any more (lane old-python-core r4, 2026-12-08).** The binding build scripts of the table above
(`bindings/build*.sh`), `tools/identity_break.py` and its `par-*` lanes are deleted with the old Python package
and its verify; the steps below are the record of how the arms were watched (the commands themselves are in git
at 7a341c3efd:docs/multi_gpu/PAR_SABOTAGE_ARMS.md). The two-rank comparison today
is the verify's multi-driver check (`src/core/verify_run.mojo`: every multi-device lane again with two ranks on one
GPU, over the C library `tools/ops/capi_build.sh` builds); the operation-level drivers are its `distributed.driver_*`
lanes. An arm's define is passed to that build with `capi_build.sh --define NAME=1`.

One clean column and one sabotage column, on the same box, the same commit and
the same fixture. `--repeats 2` is not optional: `stable_digest()` refuses a
part with fewer than two repeats, so a sabotage column at one repeat has its
move silently discarded.

0. The box: two CUDA or HIP devices. Apple was excluded structurally (the device pool admitted metal only at
   group (0,)).
1. The clean bindings, and the clean two-device column of every `par-*` lane.
2. The sabotage bindings, every arm's `MOJOLEARN_*_PARALLEL_SABOTAGE=1` define at once, into a separate directory,
   and the sabotage two-device column against the same lanes.
3. The answer: every arm's lanes read DIVERGENT, the parts compared as lists, never as strings.
4. The control that makes it evidence: the same sabotage bindings at ONE device reproduce the clean one-device
   column exactly. Every arm is guarded by `rank > 0`, so a cell that moves there means an arm is NOT inert at one
   device and the two-device move above is not attributable.

Step 4 is the step this whole file exists for. Without it a moved two-device
cell says only "these bindings differ"; with it, it says "the arm fired, and
only above rank 0".

## The Python-side switch, for the drivers with no binding to rebuild

(2026-12-28: this switch is gone from the product. The same fault is the arm `w1084-owner-reads-one-early` of
`tools/identity_lanes/coverage_sabotage.tsv`; the mixture's, the resampling's and the Gaussian process' defines in the
table above are the arms `w1084-gmm-owner-row-early`, `w1084-resample-owner-one-late` and `w1084-gp-owner-row-early` there. The text below records how it was built.)

A COOPERATIVE driver hands the whole fit to one worker and splits inside the
GPU binding, which is what the seventeen defines above reach. A
NON-cooperative driver's partition and merge are the driver's OWN PYTHON --
the column ranges of the scalers' `devices` fit (was `parallel_preprocessing`), the global tree-ID ranges of
the forests' `devices` fit (was `parallel_ensemble.fit_forest`), the series ranges of `ARIMA` and `ExponentialSmoothing` with `devices`, the
query rows of the neighbors estimators with `devices` (were `parallel_neighbors`). No define reaches that code, so until now
the only negative control those lanes had was a HOST ARM, which perturbs the
shard's arithmetic and the plain call's arithmetic EQUALLY and therefore says
nothing about the partition.

`MOJOLEARN_PAR_DRIVER_SABOTAGE=1` with `MOJOLEARN_HOST_ALLOW_SABOTAGE=1`
(`python/mojolearn/_parallel_pool.py::driver_read_shift`) makes every shard
whose WORKER RANK is above 0 read one position early while the merge still
writes at the true offset. Two variables, for
`MOJOLEARN_FOLD_ORDER_SABOTAGE`'s reason: a switch that quietly returns wrong
answers on one env var is a footgun, and no build script, workflow or gate
sets either one. It needs no rebuild, so a CPU-only install can watch it.

THE RANK, NOT THE SHARD INDEX, and that distinction was measured rather than
reasoned. A Python-sharded driver cuts as many logical shards as its
`*_per_shard` argument asks for, whatever the device count: `fit_forest` with
`trees_per_shard=4` makes four shards on ONE device. The first version of this
switch was gated on `index > 0` and moved the SAME 15 cells at one device as
at two -- the control failing, in exactly the way requirement 4 of the build
arms exists to prevent. `DevicePool.map` dispatches in waves of `len(devices)`
and hands wave position `j` to worker `j`, so shard `index` runs on rank
`index % len(devices)`, and that is what the switch tests. At one device every
shard is rank 0 and the arm is inert.

WHICH DRIVERS CARRY IT. the forests' fit with `devices` (global tree-ID
ranges), the scalers' fit and transform with `devices` (column
ranges), `ARIMA` and `ExponentialSmoothing` fits and
`RBFSampler.transform` with `devices` (series and row ranges), the neighbors
estimators' queries with `devices` (query rows; were `the retired parallel query holder`) and
with `reference_rows_per_shard` (reference rows; were
`the retired reference-sharded k-NN holder`). NOT YET: the forecasters' predict and forecast
with `devices`, `IVFIndex.search` with `devices` (was `parallel_ivf`),
`GaussianProcessClassifier` and `cross_val_score` with `devices`, and
`CausalLM` with `devices` (was `models.the retired layer-placed causal LM class`). Those five are named here rather than left to be
rediscovered; each cuts its shards in Python the same way and is one
`driver_read_shift` call from being covered.

A column produced under it stamps `par_driver_sabotage: true`, read back from
the shipped module rather than from the environment.
`_verify_reference.admit()` refuses such a column (its generic `*_sabotage`
rule), which is correct.

WHAT IT IS NOT. It is not a build. `verify_surface_index.py::sabotage_signals`
classifies any truthy non-harness `*_sabotage` flag as kind `build`, so a
column carrying this flag would be read as `seen(build)` by the matrix, and
that would overstate it: nothing was compiled. Until the matrix grows a name
for a product-code arm, **a `par_driver_sabotage` column must not be committed
under `bench/results/`,** where the matrix scans it. Its hashes are recorded
as text in
`bench/results/identity_break/2026-09-20_par-sabotage-defines/README.md`
instead.
