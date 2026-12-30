# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The callable surface over the brute-force k-NN kernel.

**Why this file exists.** Before it, `neighbors/` held a verified kernel, a
benchmark that timed it, and checks that proved it correct -- and no way for
anyone outside this repository to call any of it. `neighbors/__init__.mojo`
was empty and every entry point under `neighbors/` was a `*_main.mojo` driver
or a `checks/*_check.mojo` verifier. Five algorithms measured, zero
reachable.

Nothing here is an implementation. `neighbors/gbdt/` cites cuVS as its reference and is governed by
This file is host-side policy that cuVS does not have a
counterpart for, in the same category as `checks/`. Every choice it makes
that a caller could observe is named in THE POLICY CHOICES below rather than
left implicit.

**The boundary shape is deliberate.** Data crosses as raw pointers plus
lengths, matching the convention `bindings/_mojolearn_trees.mojo` already
uses, so the eventual CPython extension passes buffer addresses straight
through without a second representation being invented in between.

THE POLICY CHOICES
------------------

1. `query_tile` defaults to the kernel-matrix row `knn_query_tile_for`
   (DEVIATION 2631: 4,096 on NVIDIA IDENTICAL, clamped to the query count
   when the request is narrower) and 256 on other columns and numeric modes.
   The NVIDIA default is backed by the large query-batch evidence in
   `bench/OPPONENT_REFERENCE.md`; the legacy override restores 256.
   `knn_search` reports the tile actually used after planning.

2. THE DISTANCE WORKSPACE IS CAPPED AND THE CAP CAN LOWER THE TILE.
   The cap is 768 MiB for the distance tile alone, not total request memory.
   For the measured NVIDIA IDENTICAL scope (index <= 400,000 and requested
   tile <= 512), planning uses the actual bounded index tile (65,536 columns
   at the large target). Elsewhere it retains the conservative full-index
   estimate. Queries also clamp the selected tile. Radix scratch, inputs,
   outputs and other preparation storage are additional allocations.

3. `return_sqrt` DEFAULTS TO TRUE, and the benchmark ran with it FALSE.
   scikit-learn's `kneighbors` returns Euclidean distances; the benchmark
   timed squared distances because that is what the check compares. The
   default here follows scikit-learn because this is the caller-facing file,
   and the difference is one `sqrt` per returned element -- `n_queries * k`
   of them, not `n_queries * n_index`. It is not on the hot path and it does
   not disturb the ordering, because `sqrt` is monotone. A caller who wants
   the benchmark's exact arithmetic passes `return_sqrt=False`.

4. THE `knn_method` DISPATCH IS NOT OVERRIDDEN. It is left at
   `KNN_METHOD_AUTO`, which is the shipped default under DEVIATION 36 and the
   arm every published k-NN number describes. This file does not get an
   opinion about which kernel runs.

WHAT IS NOT HERE YET, NAMED SO IT IS NOT MISTAKEN FOR DONE
----------------------------------------------------------

- `radius_neighbors` EXISTS since 2026-08-31: `radius_neighbors_count` /
  `radius_neighbors_fill` below, over the ball cover, bound as
  `_mojolearn.radius_neighbors_count` / `.radius_neighbors_fill` and exported
  as `mojolearn.RadiusNeighbors`. This bullet used to name it as absent. What
  is still owed is a FITTED DEVICE HANDLE, so the index is built once rather
  than once per boundary call; the RADIUS NEIGHBOURS banner below says where
  that cost is paid.
- Metrics other than expanded L2 EXIST since 2026-09-01:
  `impl/distance/detail/distance_ops.mojo::metric_distance_kernel` computes
  L2Expanded, L2SqrtExpanded, CosineExpanded, L1, L2Unexpanded,
  L2SqrtUnexpanded, Linf and LpUnexpanded, and `_METRIC_TABLE` in
  `python/mojolearn/neighbors.py` routes twelve spellings onto them. This
  bullet said cosine and L1 were "an implementation, not a flag" and that stopped being
  true when the metric lane landed. The other six names in cuML's
  `VALID_METRICS['brute']` are `extra_metric_cell`'s.
- k-NN OVER AN INDEX EXISTS since 2026-09-01: `rbc_knn_search` at the bottom
  of this file, over the same random ball cover the radius surface uses. It
  is EXACT, not approximate, and it is the honest answer to a request for
  `algorithm='kd_tree'`; `neighbors/impl/ball_cover/knn.mojo`
  carries the bounds, their proofs and DEVIATIONS 558 to 567. What is still
  owed there is the same fitted device handle the radius bullet owes, and a
  `bench/` row: no arm of that lane has measured SPEED, only exactness and
  the pruning ratio `rbc_knn_search` returns.
- `KNeighborsClassifier` / `KNeighborsRegressor` EXIST since 2026-08-23:
  `knn_classifier_predict` / `knn_regressor_predict` below, over the cuML
  implementation in `neighbors/impl/knn/knn.mojo` and
  `neighbors/impl/selection/knn.mojo`, bound as `_mojolearn.knn_classify`
  / `.knn_regress` and exported as `mojolearn.KNeighborsClassifier` /
  `.KNeighborsRegressor`. This bullet used to name them as absent.
- The CPython extension EXISTS: `bindings/_mojolearn.mojo::knn_search_binding`
  and `python/mojolearn/neighbors.py` (`mojolearn.NearestNeighbors`). This
  bullet used to say nothing here was importable from Python; that stopped
  being true when the binding landed and the sentence outlived it.

THE REPRODUCIBILITY LIMITATION, WHICH IS REAL AND IS NOT HIDDEN
---------------------------------------------------------------

RAFT places k-NN output with `atomicAdd` and has no index
tie-break, so under the DEFAULT build **which of several equidistant
neighbours is returned is not reproducible**. Distances are stable; the
identity of a tied neighbour is not. Any caller building a bit-identity
claim on the FAST build must know that. It is not hypothetical: with 40
identical queries, the fused arm has been observed returning a different
neighbour for row 16 than for row 0, in one process on one device
(`check_knn_fused_tie_set_is_geometry_invariant`).

**UNDER `NUMERIC_IDENTICAL` THIS IS CLOSED, 2026-08-23** (IDENTITY_PATHS
row 11, DEVIATIONS 500/501/502). The tiled arm's selector runs over a
64-bit `(distance, index)` composite key, so the tie class does not exist
and the lowest indices win by arithmetic; its output slots come from a rank
rather than an atomic arrival. The fused arm's `grid_x` is pinned to 1, so
no mutex merge decides anything, and the ARM ITSELF is pinned to cuVS's own
dispatch -- because the two arms break a tie differently and an AUTO that
chooses by SHAPE would make the answer depend on how many queries the
caller passed.

The host sort below is unchanged and still does its own job: it fixes the
ORDER of the set, which is a different property from WHICH set.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import bitcast
from std.sys.compile import is_defined
from core.identity_trace import IdentityTrace
from core.device_fold import device_sum_i32
from core.device_plan import DevicePlan
from neighbors.impl.multi_gpu import knn_device_count, neighbors_device_plan, parallel_knn_rows
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.math import sqrt
from core.admitted_finite_status import enqueue_finite_word
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_at, fold_x_fill_i32, fold_x_store_into
from model_selection.msel_device_x import msel_device_x_f32
from core.zero_row_device import device_first_zero_row, device_first_negative_word
from core.core_devctx_slot import CORE_DEVCTX_SLOT  # the slot of every context these searches run on
from core.sort_key_words import float_to_sortable
from neighbors.pair_order import pair_in_order
from neighbors.parts_merge_device import PartPlace, parts_put

# TOMBSTONE: MOJOLEARN_KNN_FAST_REFINE (NEUTRAL / REVERTED: rab5-knnref istella +3.7%, taxi -1.5%, recall identical) deleted 2026-11-15 by lane/expdel-06-base-cluster-kernel; code recoverable at 1fadfcc7b3.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_FAST_REFINE.patch; record in docs/TOMBSTONES.md.

from neighbors.impl.knn.knn import (
    knn_class_proba,
    knn_classify,
    knn_regress,
)
from neighbors.impl.selection.knn import device_distance_weights, device_check_index_range
from neighbors.impl.knn.knn import KNN_IDN_VOTE_CACHE, KnnVoteCache, KnnVoteCachePointer
from neighbors.impl.detail.knn_brute_force import (
    KNN_METHOD_AUTO,
    METRIC_FROM_IS_SQRT,
    KNN_RESIDENT_CACHE,
    KnnIndexCachePointer,
    knn_pool_view,
    knn_pool_host_dist,
    knn_pool_host_idx,
    knn_pool_acquire,
    knn_pool_release,
    brute_force_knn_impl,
    cached_index_norm_ready,
    compute_norms_for_metric,
    identical_index_tile,
    resolve_metric,
)
from neighbors.impl.selection.distance_weights import (
    WEIGHTS_DISTANCE,
    WEIGHTS_UNIFORM,
)
from neighbors.impl.distance.detail.distance_ops import (
    DIST_BRAY_CURTIS,
    DIST_CANBERRA,
    DIST_CORRELATION_EXPANDED,
    DIST_COSINE_EXPANDED,
    DIST_HAVERSINE,
    DIST_INNER_PRODUCT,
    DIST_JENSEN_SHANNON,
    DIST_L1,
    DIST_L2_EXPANDED,
    DIST_L2_SQRT_EXPANDED,
    DIST_LINF,
    DIST_LP_UNEXPANDED,
    DIST_LP_SUBNORMAL_F64,
    LP_F64_OPEN,
    lp_p_is_subnormal,
    cosine_zero_norm_row_ptr,
    metric_uses_norms,
    metric_value_name,
    validate_metric_arg,
)


def knn_metric_from_name(name: String) raises -> Int:
    """cuML's `NearestNeighbors._build_metric_type`
    (`nearest_neighbors.pyx:520-553`), the rows this tree computes.

    THIS TABLE IS NOT `kde/impl/neighbors/kernel_density.mojo::
    metric_from_name` AND THE DIFFERENCE IS UPSTREAM'S, NOT OURS.
    cuML has TWO metric tables and they disagree on one row:

        `pairwise_distances.pyx:71`   "euclidean" -> L2SqrtUNexpanded
        `nearest_neighbors.pyx:522`   "euclidean" -> L2SqrtEXpanded

    KDE goes through the first (`kernel_density.py:315`) and k-NN through
    the second, so the two lanes genuinely compute Euclidean by two
    different identities and can differ in the last bits. That is THEIR
    design and this implementation keeps it; a single shared table here would have
    silently corrected one of their call sites.

    `lp` is their alias for `minkowski` (`:532`) and `linf`/`taxicab` are
    their aliases too (`:526`, `:534`). Every name in their
    `VALID_METRICS["brute"]` set (`neighbors/__init__.py:27-48`) is a row.
    """
    if name == "euclidean" or name == "l2":
        return DIST_L2_SQRT_EXPANDED
    if name == "sqeuclidean":
        return DIST_L2_EXPANDED
    if (
        name == "cityblock"
        or name == "l1"
        or name == "manhattan"
        or name == "taxicab"
    ):
        return DIST_L1
    if name == "chebyshev" or name == "linf":
        return DIST_LINF
    if name == "cosine":
        return DIST_COSINE_EXPANDED
    if name == "minkowski" or name == "lp":
        return DIST_LP_UNEXPANDED
    if name == "canberra":
        return DIST_CANBERRA
    if name == "braycurtis":
        return DIST_BRAY_CURTIS
    if name == "correlation":
        return DIST_CORRELATION_EXPANDED
    if name == "jensenshannon":
        return DIST_JENSEN_SHANNON
    if name == "inner_product":
        return DIST_INNER_PRODUCT
    if name == "haversine":
        return DIST_HAVERSINE
    raise Error("mojolearn k-NN: unknown metric '" + name + "'")
from neighbors.checks.radius_distances import rbc_edge_distances
from neighbors.radius_shapes import radius_check_shapes  # the shapes' refusals, both columns'
from neighbors.impl.ball_cover.common import (
    RBC_METRIC_DEFAULT,
    rbc_validate_metric,
)
from neighbors.impl.ball_cover.knn import (
    RBC_KNN_MAX_K,
    rbc_knn_query,
)
from neighbors.impl.ball_cover.landmarks import rbc_n_landmarks
from neighbors.impl.ball_cover.ball_cover import (
    rbc_build_index,
    rbc_eps_nn_query_count,
    rbc_eps_nn_query_fill,
)


# Measured NVIDIA IDENTICAL query batching; row arithmetic is unchanged.
# Other columns retain 256.
from checks.kernel_matrix import TARGET_COLUMN, COLUMN_NVIDIA, knn_query_tile_for, knn_nvidia_schedule_column
# K1 (lane fg-knn-nb): the AMD column takes NVIDIA's scope too
# (`knn_nvidia_schedule_column`; AMD's legacy 256 arm was removed
# 2026-10-10, docs/TOMBSTONES.md). Query tiling never moves a bit.
# TOMBSTONE: MOJOLEARN_KNN_LEGACY_QUERY_TILE (old 256 tile path, no A/B row) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 31c68bae2d.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_LEGACY_QUERY_TILE.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_KNN_IDENTICAL_QUERY_TILE_512 (opt-in 512 tile on the other columns, no A/B row) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 2535c4cc75.
# Restore: git apply experiments/removed/MOJOLEARN_KNN_IDENTICAL_QUERY_TILE_512.patch; record in docs/TOMBSTONES.md.
comptime QUERY_TILE_512_CANDIDATE = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and knn_nvidia_schedule_column(TARGET_COLUMN)
)
# DEVIATION 2631 (kernel-matrix row `knn_query_tile_for`): the row's tile
# replaces the 512 candidate where it is set; 0 keeps the historical rule.
from neighbors.impl.detail.knn_brute_force import tiled_radix_scratch_len, tiled_distance_tile_cells
from neighbors.impl.detail.knn_brute_force import KNN_PHASE_TIMERS
from std.time import perf_counter_ns
comptime KNN_ROW_QUERY_TILE =knn_query_tile_for[TARGET_COLUMN, GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL]()
comptime DEFAULT_QUERY_TILE = (
    KNN_ROW_QUERY_TILE if (QUERY_TILE_512_CANDIDATE and KNN_ROW_QUERY_TILE > 0)
    else (512 if QUERY_TILE_512_CANDIDATE else 256)
)
"""The kernel-matrix row's tile on the column it names (DEVIATION 2631),
else the measured NVIDIA IDENTICAL 512 schedule, else 256, bounded below."""

comptime MIN_QUERY_TILE = 32
"""The floor the workspace cap will not lower past. Below this the tile loop
dominates and the arm stops resembling anything that was measured."""

comptime WORKSPACE_BUDGET_BYTES = 768 * 1024 * 1024
"""Ceiling on the `query_tile x n_index` distance tile ALONE.

Chosen so the benchmark's 400,000-point index at tile 256 (409 MB) is under
it and therefore untouched. This is a policy number on a 16 GB machine, not
a measured one.
"""


comptime KNN_ALLOCATED_TILE_PLAN = is_defined["MOJOLEARN_KNN_FAST_ALLOCATED_TILE_PLAN"]()
"""EXPERIMENT, DEFAULT OFF (docs/apple-fast/EXPERIMENTS.md): lane sc-ann-1's
query-tile planner (2026-11-28, commit d7f56da0ea), which sizes a query row
by what it allocates (`knn_workspace_bytes_per_query_row`) and not by
`n_index x 4` bytes. It was made the plan of every exact k-NN request with no
measurement; lane sc-hotpath-fix-1 (2026-11-28) put the plan of 0f0842675b
back as the default and kept this one as the arm:

- where the build tiles the index axis and k <= 64 it plans a LARGER tile at
  a large index (1e6 rows, NVIDIA IDENTICAL: 4096 instead of 128; 245 query
  tiles instead of 7,813) and allocates more for it (4096 x 65,536 cells);
- where the index axis is not tiled, or k > 64, it charges the radix scratch
  the default plan leaves out, so its tile is the default plan's or SMALLER.

Query tiling moves no bit on either plan. A/B OWED on the NVIDIA L40S before
it may be a default: exact k-NN at index sizes on both sides of the default
plan's first halving, k <= 64 and k > 64, a non-board dataset among them."""


comptime BOUNDED_WORKSPACE_CAP_BYTES = 3 * 1024 * 1024 * 1024
"""Ceiling on the WORST-CASE per-request workspace at the default query tile,
for the bounded-budget rule in `plan_query_tile`.

Per query row the tiled arm holds `identical_index_tile(n_index)` float32
distance cells plus, at worst (k above the small-k selector, so no radix
scratch shrink), `2 x n_index // 8` float32 radix pairs: `4 x index_tile +
n_index` bytes. A policy number (under a fifth of a 16 GB device), not a
measured one. On NVIDIA IDENTICAL (tile 4096, index tile 65,536) it admits
every index up to 524,288 rows; larger indices take the historical halving.

Under `KNN_ALLOCATED_TILE_PLAN` the workspace is counted as ALLOCATED
(`knn_workspace_bytes_per_query_row`): a k <= 64 request on an index-tiling
build is admitted at every index size, a k > 64 one up to about 262,144 rows.
"""


def knn_workspace_bytes_per_query_row(n_index: Int, k: Int) -> Int:
    """Bytes one query row of a tiled request allocates, counted from the
    allocations themselves (`dist_tile`, `buf_val`, `buf_idx` at every
    `knn_search` caller): `identical_index_tile(n_index)` float32 distance
    cells (the whole index unless the build tiles the index axis) plus
    `2 x tiled_radix_scratch_len(n_index, k)` float32 values and as many
    uint32 indices. The fused one-cell launch (DEVIATION 2667) allocates less;
    counting it as the full tile only plans a smaller tile, never a larger
    allocation than the budget. The row cost of `KNN_ALLOCATED_TILE_PLAN`;
    the default plan does not call it."""
    return identical_index_tile(n_index) * 4 + 16 * tiled_radix_scratch_len(n_index, k)


def query_tile_bounded_budget_applies(n_index: Int, k: Int) -> Bool:
    """Whether the default query tile's worst-case workspace fits
    `BOUNDED_WORKSPACE_CAP_BYTES`. Size-derived: continuous in `n_index`,
    no exact-shape keys. Query tiling never moves bits (each query's chain
    and merge do not depend on its tile; `query_batch_check` asserts it).
    `k` enters only under `KNN_ALLOCATED_TILE_PLAN` (the allocated row cost)."""
    var per_row = identical_index_tile(n_index) * 4 + n_index
    comptime if KNN_ALLOCATED_TILE_PLAN:
        per_row = knn_workspace_bytes_per_query_row(n_index, k)
    return DEFAULT_QUERY_TILE * per_row <= BOUNDED_WORKSPACE_CAP_BYTES


def plan_query_tile(n_index: Int, n_queries: Int, requested_tile: Int, k: Int) -> Int:
    """The tile actually used, after the workspace cap and the query clamp.

    Separated out so a caller can ask what a shape will cost before paying
    for it, and so a check can assert both rules fire where they should
    without allocating anything.

    THE DEFAULT PLAN is the one every exact k-NN request had at 0f0842675b
    (a row costs `n_index x 4` bytes; inside the bounded-budget scope the
    index tile's cells): lane sc-hotpath-fix-1, 2026-11-28, put it back after
    lane sc-ann-1 replaced it for every caller without a measurement. That
    lane's planner is the arm `KNN_ALLOCATED_TILE_PLAN` (its note above says
    where it plans a larger tile and where a smaller one). `k` is read only
    by the arm.
    """
    var tile = requested_tile
    if tile < 1:
        tile = DEFAULT_QUERY_TILE

    var per_row_bytes = n_index * 4
    comptime if KNN_ALLOCATED_TILE_PLAN:
        per_row_bytes = knn_workspace_bytes_per_query_row(n_index, k)
    var budget = WORKSPACE_BUDGET_BYTES
    comptime if QUERY_TILE_512_CANDIDATE:
        # DEVIATION 2631: the scope's tile ceiling is the default tile, and
        # the budget admits that tile's bounded distance tile (2048 x 65,536
        # cells is 512 MiB, 4096 is 1 GiB) so the row's tile is not halved.
        # The scope is a workspace bound, not an index size: see
        # `query_tile_bounded_budget_applies` (it replaced an
        # `n_index <= 400000` cut at the benchmark's index, 2026-10-04).
        if tile <= DEFAULT_QUERY_TILE and query_tile_bounded_budget_applies(n_index, k):
            comptime if not KNN_ALLOCATED_TILE_PLAN:
                per_row_bytes = identical_index_tile(n_index) * 4
            if DEFAULT_QUERY_TILE * per_row_bytes > budget:
                budget = DEFAULT_QUERY_TILE * per_row_bytes
    if per_row_bytes > 0:
        while (
            tile > MIN_QUERY_TILE
            and tile * per_row_bytes > budget
        ):
            tile = tile // 2
    if tile < MIN_QUERY_TILE:
        tile = MIN_QUERY_TILE

    # THE QUERY CLAMP, AND IT IS NOT DEFENSIVE TIDINESS.
    #
    # A tile wider than the query set is not merely wasteful, it returns
    # WRONG NEIGHBOURS, and the kernel does not guard it. Measured the first
    # time `check_knn_search_matches_host` ran, at tile 256 against 64
    # queries: 196 of 320 indices wrong, worst distance error 0.266, which is
    # a wrong answer rather than a precision artifact. `knn_check.mojo` never
    # saw it because its `KNN_TILE` is 64 and its `KNN_QUERIES` is 64, so
    # tile never exceeded the query count on any path that had been run.
    #
    # This clamp goes LAST, after the floor, because a caller with fewer
    # queries than `MIN_QUERY_TILE` must get their query count and not the
    # floor.
    if tile > n_queries:
        tile = n_queries
    if tile < 1:
        tile = 1
    return tile


def knn_search(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    negate_products: Bool = False,
) raises -> Int:
    """Exact k nearest neighbours, index and queries row-major on the host.

    The whole of the docstring is on `knn_search_traced`, which this calls
    with a trace read from the environment. Split 2026-08-23 for the same
    reason as `ols_fit_traced` (DEVIATION 517): the k-NN classifier and
    regressor run a search AND a vote, and a trace's `seq` must increase by
    one across the whole card (`core/identity_trace.mojo`), so the vote has
    to record into the SAME trace the search did. A second `IdentityTrace()`
    would append a second `seq 0` into the same file, which the differ
    refuses -- the exact defect DEVIATION 518 fixed for k-means++.
    """
    var trace = IdentityTrace()
    return knn_search_traced(
        ctx,
        trace,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        out_dist_ptr,
        out_idx_ptr,
        return_sqrt,
        requested_query_tile,
        knn_method,
        metric,
        metric_arg,
        negate_products,
    )


def knn_search_traced(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    negate_products: Bool = False,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_search_traced(
        neighbors_device_plan(),
        ctx,
        trace,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        out_dist_ptr,
        out_idx_ptr,
        return_sqrt,
        requested_query_tile,
        knn_method,
        metric,
        metric_arg,
        negate_products,
    )


def knn_search_traced(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    negate_products: Bool = False,
) raises -> Int:
    """Host-output search; device-result retention is internal to classification."""
    var retained = List[DeviceBuffer[DType.uint32]]()
    return _knn_search_traced_retaining(
        dplan, ctx, trace, retained, False, index_ptr, n_index, queries_ptr,
        n_queries, n_features, k, out_dist_ptr, out_idx_ptr, return_sqrt,
        requested_query_tile, knn_method, metric, metric_arg,
        negate_products,
    )


def _zero_query_row(row: Int) -> Error:
    """The cosine refusal of an all-zero query row (DEVIATION 553), wherever the row was tested."""
    return Error("knn_search: metric='cosine' but query row " + String(row)
                 + " is all zeros; cosine distance divides by ||x|| and is"
                 " undefined at the origin; drop the zero rows or use another metric")


def _knn_search_plan(
    dplan: DevicePlan,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    return_sqrt: Bool,
    requested_query_tile: Int,
    knn_method: Int,
    metric: Int,
    metric_arg: Float32,
    queries_on_device: Bool = False,
    zero_rows_checked: Bool = False,
    index_zero_row: Int = -2,
) raises -> Tuple[Int, Int, Int, Int]:
    """The refusals and the plan of `_knn_search_traced_retaining`, in its
    order, before any allocation: `(resolved metric, devices, query tile,
    buf_len)`. `queries_on_device` (lane a8b-device-x-neighbors-rest): the
    queries are a model-selection fold gathered on the device, so there are
    no host query words (`queries_ptr` is not read; the cosine metric, whose
    zero-row refusal reads them, is refused). `zero_rows_checked` (lane vdf-scope-cluster7): the caller made the
    cosine zero-row refusals itself on the device rows (core/zero_row_device.mojo, the same first row and
    words), so neither host scan runs and the device queries are taken. `index_zero_row` (lane vdf2-tail; -2: not
    checked) is a resident index's device zero-row word (neighbors/resident_index.mojo `zero_row`: -1 none, else
    the first all-zero row), taken in place of the host scan of `index_ptr` (a fold-built index has no host
    words); the host queries are still scanned. Split out 2026-09-17 (DEVIATION 2921) so `knn_search_resident`
    refuses and plans exactly as `knn_search` does; the statements are the
    ones that stood at the top of that function."""
    if n_index <= 0:
        raise Error("knn_search: n_index must be positive, got " + String(n_index))
    if n_queries <= 0:
        raise Error(
            "knn_search: n_queries must be positive, got " + String(n_queries)
        )
    if n_features <= 0:
        raise Error(
            "knn_search: n_features must be positive, got " + String(n_features)
        )
    if k <= 0:
        raise Error("knn_search: k must be positive, got " + String(k))
    if k > n_index:
        # `brute_force_knn_impl` refuses this too, for the reason in its
        # docstring: cuVS's `n < k` fill at `:157-166` is not implemented on
        # either arm. Caught here so the message names the caller's numbers.
        raise Error(
            "knn_search: k ("
            + String(k)
            + ") exceeds n_index ("
            + String(n_index)
            + "); the upstream's short-index fill is not implemented"
        )

    # THE METRIC, RESOLVED AND VALIDATED BEFORE ANY ALLOCATION.
    var mtr = resolve_metric(metric, return_sqrt)
    comptime if LP_F64_OPEN:
        # fast-kernels2 (2026-12-07): a fast library on NVIDIA / AMD computes
        # Minkowski at a float32-subnormal p in float64 (SciPy's formula,
        # distance_ops.mojo `lp_f64_cell`) instead of refusing it; decided
        # once per search, before any allocation.
        if mtr == DIST_LP_UNEXPANDED and lp_p_is_subnormal(metric_arg):
            mtr = DIST_LP_SUBNORMAL_F64
    validate_metric_arg(mtr, metric_arg)  # DEVIATION 552
    # haversine reads (latitude, longitude) and nothing else (scikit-learn's
    # rule); one compare per search.
    if mtr == DIST_HAVERSINE and n_features != 2:
        raise Error(
            "mojolearn k-NN: metric='haversine' takes exactly two features"
            " (latitude and longitude, in radians), got "
            + String(n_features)
        )
    if mtr == DIST_COSINE_EXPANDED and not zero_rows_checked:
        # DEVIATION 553: cosine divides by ||x||, and cuVS has no guard
        # (`cosine.cuh:86`, `knn_brute_force.cuh:221`). A zero row would
        # make a whole row of the distance matrix NaN, and the two
        # selectors this lane ships sort a NaN to OPPOSITE ends -- radix's
        # `twiddle_in` key puts it above every finite distance, the FAISS
        # queue's `<` never admits it -- so the same query would lose a
        # real neighbour differently on the two arms, with no error. The
        # module docstring of `neighbors/impl/distance/detail/
        # distance_ops.mojo` carries the full argument.
        var zi = index_zero_row if index_zero_row >= -1 else cosine_zero_norm_row_ptr(index_ptr, n_index, n_features)
        if zi >= 0:
            raise Error(
                "knn_search: metric='cosine' but index row "
                + String(zi)
                + " is all zeros; cosine distance divides by ||x|| and is"
                " undefined at the origin; drop the zero rows or use another metric"
            )
        if queries_on_device:
            raise Error(
                "knn_search: metric='cosine' needs the host query rows for its"
                " zero-row refusal; device-resident fold queries are not taken"
            )
        # a slot's rows (lane w833: a negative word) are tested on the device behind their copy
        # (`_knn_search_on_device_index`), in these words
        var zq = -1 if Int(queries_ptr) < 0 else cosine_zero_norm_row_ptr(queries_ptr, n_queries, n_features)
        if zq >= 0:
            raise _zero_query_row(zq)

    var devices = knn_device_count(dplan, n_queries, knn_method)
    var query_tile = plan_query_tile(n_index, n_queries, requested_query_tile, k)

    # `scaling_main.mojo`'s sizing. `buf_len` must clear `k` or the fallback
    # selector has nowhere to put a full result row.
    # DEVIATION 2631: `k` pairs where the small-k selector serves every tile.
    var buf_len = tiled_radix_scratch_len(n_index, k)
    return (mtr, devices, query_tile, buf_len)


def _knn_search_traced_retaining(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained_indices: List[DeviceBuffer[DType.uint32]],
    keep_device_indices: Bool,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    negate_products: Bool = False,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return _knn_search_traced_retaining(
        neighbors_device_plan(),
        ctx,
        trace,
        retained_indices,
        keep_device_indices,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        out_dist_ptr,
        out_idx_ptr,
        return_sqrt,
        requested_query_tile,
        knn_method,
        metric,
        metric_arg,
        negate_products,
    )


def _knn_search_traced_retaining(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained_indices: List[DeviceBuffer[DType.uint32]],
    keep_device_indices: Bool,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    negate_products: Bool = False,
) raises -> Int:
    """Exact k nearest neighbours, index and queries row-major on the host.

    THE METRIC, 2026-09-01. `metric` is a cuVS `DistanceType` value and
    `metric_arg` is Minkowski's `p`, which is how cuML spells the pair all
    the way down (`nearest_neighbors.pyx:852-854` passes
    `<DistanceType>_metric` and `<float>self.p` to `brute_force_knn`
    regardless of the metric, because every non-Lp op discards it). Use
    `knn_metric_from_name` above for the string table. The DEFAULT is the
    sentinel `METRIC_FROM_IS_SQRT`, which reproduces this function's
    pre-metric behaviour exactly -- `return_sqrt` choosing between
    `L2SqrtExpanded` and `L2Expanded` -- so the nine existing call sites
    across `metrics/`, `spectral/`, `hdbscan/`, `ivf/`, `bench/` and the
    check files keep their arm and their bits with no edit.

    Both inputs are read as `n x n_features` row-major Float32. Both outputs
    are written as `n_queries x k` row-major, distances and indices in the
    same order, which is scikit-learn's `(distances, indices)` layout.

    Returns THE QUERY TILE THAT RAN, so a caller can record which
    configuration produced a number instead of assuming it was the default.
    That is the same discipline `CONTRIBUTING.md` (Non-default paths) asks of the
    benchmark, applied at the boundary where a user can actually see it.

    Raises rather than clamping on every shape the kernel cannot serve. A
    clamp here would return a wrong answer quietly, which is the failure mode
    this repository has paid for repeatedly.
    """
    var plan = _knn_search_plan(
        dplan, index_ptr, n_index, queries_ptr, n_queries, n_features, k, return_sqrt,
        requested_query_tile, knn_method, metric, metric_arg,
    )
    var mtr = plan[0]
    var devices = plan[1]
    var query_tile = plan[2]
    var buf_len = plan[3]

    var index = ctx.enqueue_create_buffer[DType.float32](n_index * n_features)
    ctx.enqueue_copy(dst_buf=index, src_ptr=index_ptr)
    ctx.synchronize()
    return _knn_search_on_device_index(
        ctx, trace, retained_indices, keep_device_indices, index, n_index,
        queries_ptr, n_queries, n_features, k, out_dist_ptr, out_idx_ptr,
        return_sqrt, query_tile, knn_method, mtr, metric_arg, devices, buf_len, dplan,
        None, negate_products,
    )


def knn_search_resident(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    cache: KnnIndexCachePointer = None,
    negate_products: Bool = False,
    status_addr: Int = 0,
    index_zero_row: Int = -2,
    into: Optional[PartPlace] = None,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_search_resident(
        neighbors_device_plan(),
        ctx,
        index,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        out_dist_ptr,
        out_idx_ptr,
        return_sqrt,
        requested_query_tile,
        knn_method,
        metric,
        metric_arg,
        cache,
        negate_products,
        status_addr,
        index_zero_row,
        into,
    )


def knn_search_resident(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool = True,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    knn_method: Int = KNN_METHOD_AUTO,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    cache: KnnIndexCachePointer = None,
    negate_products: Bool = False,
    status_addr: Int = 0,
    index_zero_row: Int = -2,
    into: Optional[PartPlace] = None,
) raises -> Int:
    """`into`: `_knn_search_on_device_index`'s (the answer to a part's place in a room; returns its words).

    `knn_search` over an index ALREADY ON THE DEVICE (DEVIATION 2921,
    lane/infer-speed-classical, 2026-09-17): `index` holds the same
    `n_index x n_features` row-major float32 bytes `index_ptr` holds, uploaded
    once by `neighbors/resident_index.mojo::knn_index_prepare` and kept
    across calls, and `ctx` is the context that owns it. Everything after
    the upload is `_knn_search_on_device_index`, the one body `knn_search`
    runs, so the norms, the transposed layout, the distance chain, the
    selection, the sort and the outputs are the same statements on the
    same bytes; only the per-call host to device copy of the index (352 MB
    for the 400,000 x 220 Istella-S block, 48 ms of a 140 ms call on an
    RTX 4090) is gone. `index_ptr` is still read for the refusals that
    inspect the index on the host (the cosine zero row, DEVIATION 553),
    unless `index_zero_row` (lane vdf2-tail) carries the index's device test.
    """
    var trace = IdentityTrace()
    var plan = _knn_search_plan(
        dplan, index_ptr, n_index, queries_ptr, n_queries, n_features, k, return_sqrt,
        requested_query_tile, knn_method, metric, metric_arg, index_zero_row=index_zero_row,
    )
    # TOMBSTONE: MOJOLEARN_KNN_FAST_REFINE (pool + exact re-rank, NEUTRAL) deleted 2026-11-15; see the marker at the top of this file.
    var retained = List[DeviceBuffer[DType.uint32]]()
    return _knn_search_on_device_index(
        ctx, trace, retained, False, index, n_index, queries_ptr, n_queries,
        n_features, k, out_dist_ptr, out_idx_ptr, return_sqrt, plan[2],
        knn_method, plan[0], metric_arg, plan[1], plan[3], dplan, cache,
        negate_products, status_addr, into=into,
    )


def knn_self_search_device_indices(
    ctx: DeviceContext,
    data_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_features: Int,
    k: Int,
) raises -> DeviceBuffer[DType.uint32]:
    """Reads the device plan once and runs the planned overload below."""
    return knn_self_search_device_indices(
        neighbors_device_plan(),
        ctx,
        data_ptr,
        n,
        n_features,
        k,
    )


def knn_self_search_device_indices(
    dplan: DevicePlan,
    ctx: DeviceContext,
    data_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_features: Int,
    k: Int,
) raises -> DeviceBuffer[DType.uint32]:
    """The `n x k` neighbor indices of `data` searched against itself
    (L2SqrtExpanded), LEFT ON THE DEVICE and in the selector's own order
    within a row: no readback and no host sort. For callers that use the
    neighbor SET only (the FAST spectral graph). The refusals, the plan and
    the search are `knn_search`'s, so the set is the one it returns."""
    var plan = _knn_search_plan(
        dplan, data_ptr, n, data_ptr, n, n_features, k, True, DEFAULT_QUERY_TILE,
        KNN_METHOD_AUTO, METRIC_FROM_IS_SQRT, Float32(2.0),
    )
    var mtr = plan[0]
    var devices = plan[1]
    var query_tile = plan[2]
    var buf_len = plan[3]
    var index = ctx.enqueue_create_buffer[DType.float32](n * n_features)
    var queries = ctx.enqueue_create_buffer[DType.float32](n * n_features)
    var index_norm = ctx.enqueue_create_buffer[DType.float32](n)
    var query_norm = ctx.enqueue_create_buffer[DType.float32](n)
    var dist_tile = ctx.enqueue_create_buffer[DType.float32](
        tiled_distance_tile_cells(query_tile, n, n_features, k, mtr)
    )
    var buf_val = ctx.enqueue_create_buffer[DType.float32](query_tile * 2 * buf_len)
    var buf_idx = ctx.enqueue_create_buffer[DType.uint32](query_tile * 2 * buf_len)
    var out_dist = ctx.enqueue_create_buffer[DType.float32](n * k)
    var out_idx = ctx.enqueue_create_buffer[DType.uint32](n * k)
    var out_i32 = ctx.enqueue_create_buffer[DType.int32](n * k)
    ctx.enqueue_copy(dst_buf=index, src_ptr=data_ptr)
    ctx.enqueue_copy(dst_buf=queries, src_ptr=data_ptr)
    compute_norms_for_metric(ctx, index, index_norm, n, n_features, mtr)
    compute_norms_for_metric(ctx, queries, query_norm, n, n_features, mtr)
    if devices > 1:
        _ = parallel_knn_rows(ctx, queries, query_norm, index, index_norm,
            out_dist, out_idx, n, n, n_features, k, query_tile, buf_len,
            True, KNN_METHOD_AUTO, mtr, Float32(2.0), devices, dplan)
    else:
        brute_force_knn_impl(
            ctx, queries, query_norm, index, index_norm, dist_tile, buf_val,
            buf_idx, out_dist, out_idx, out_i32, n, n, n_features, k,
            query_tile, buf_len, True, False, True, True, KNN_METHOD_AUTO,
            mtr, Float32(2.0), KnnIndexCachePointer(None),
        )
    ctx.synchronize()
    _ = index^
    _ = queries^
    _ = index_norm^
    _ = query_norm^
    _ = dist_tile^
    _ = buf_val^
    _ = buf_idx^
    _ = out_dist^
    _ = out_i32^
    return out_idx^


def knn_self_search_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_self_search_resident(
        neighbors_device_plan(),
        ctx,
        trace,
        data,
        n,
        n_features,
        k,
        out_dist,
        out_idx,
        return_sqrt,
    )


def knn_self_search_resident(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
) raises -> Int:
    """`knn_search_traced(data, data, ...)` with the data ALREADY ON THE
    DEVICE and the result LEFT THERE (lane cgr3-hdbscan-mst, 2026-10-03):
    `data` holds `n x n_features` row-major float32 (it may be longer),
    `out_dist` / `out_idx` receive `n x k`, every row ascending by
    (distance, index). The refusals, plan, norms, search, order pass and
    trace records are `_knn_search_traced_retaining`'s statements on the
    same bytes (L2 metrics only: the cosine zero-row refusal reads the host
    data); only the host copies on either side are gone. Returns the query
    tile that ran."""
    if n <= 0 or n_features <= 0 or k <= 0:
        raise Error(
            "knn_self_search_resident: n, n_features and k must be positive,"
            " got " + String(n) + ", " + String(n_features) + ", " + String(k)
        )
    if k > n:
        raise Error(
            "knn_search: k (" + String(k) + ") exceeds n_index (" + String(n)
            + "); the upstream's short-index fill is not implemented"
        )
    var mtr = resolve_metric(METRIC_FROM_IS_SQRT, return_sqrt)
    validate_metric_arg(mtr, Float32(2.0))
    var devices = knn_device_count(dplan, n, KNN_METHOD_AUTO)
    var query_tile = plan_query_tile(n, n, DEFAULT_QUERY_TILE, k)
    var buf_len = tiled_radix_scratch_len(n, k)
    var nd = n * n_features
    var index = ctx.enqueue_create_buffer[DType.float32](nd)
    var queries = ctx.enqueue_create_buffer[DType.float32](nd)
    var index_norm = ctx.enqueue_create_buffer[DType.float32](n)
    var query_norm = ctx.enqueue_create_buffer[DType.float32](n)
    var dist_tile = ctx.enqueue_create_buffer[DType.float32](
        tiled_distance_tile_cells(query_tile, n, n_features, k, mtr)
    )
    var buf_val = ctx.enqueue_create_buffer[DType.float32](query_tile * 2 * buf_len)
    var buf_idx = ctx.enqueue_create_buffer[DType.uint32](query_tile * 2 * buf_len)
    var out_i32 = ctx.enqueue_create_buffer[DType.int32](n * k)
    var src = data.create_sub_buffer[DType.float32](0, nd)
    ctx.enqueue_copy(dst_buf=index, src_buf=src)
    ctx.enqueue_copy(dst_buf=queries, src_buf=src)
    compute_norms_for_metric(ctx, index, index_norm, n, n_features, mtr)
    compute_norms_for_metric(ctx, queries, query_norm, n, n_features, mtr)
    ctx.synchronize()
    if trace.enabled:
        trace.header(
            String("knn n_index=") + String(n) + " n_queries="
            + String(n) + " d=" + String(n_features) + " k="
            + String(k) + " method=" + String(KNN_METHOD_AUTO) + " sqrt="
            + String(return_sqrt) + " metric=" + metric_value_name(mtr)
            + " metric_arg=" + String(Float32(2.0))
        )
        if metric_uses_norms(mtr):
            trace.record_device(ctx, "knn.index_norm", index_norm, n)
            trace.record_device(ctx, "knn.query_norm", query_norm, n)
    if devices > 1:
        query_tile = parallel_knn_rows(ctx, queries, query_norm, index, index_norm,
            out_dist, out_idx, n, n, n_features, k, query_tile, buf_len,
            return_sqrt, KNN_METHOD_AUTO, mtr, Float32(2.0), devices, dplan)
    else:
        brute_force_knn_impl(
            ctx, queries, query_norm, index, index_norm, dist_tile, buf_val,
            buf_idx, out_dist, out_idx, out_i32, n, n, n_features, k,
            query_tile, buf_len, return_sqrt, False, True, True,
            KNN_METHOD_AUTO, mtr, Float32(2.0), KnnIndexCachePointer(None),
        )
    ctx.synchronize()
    if trace.enabled:
        trace.record_device(ctx, "knn.out_dist", out_dist, n * k)
        trace.record_device(ctx, "knn.out_idx", out_idx, n * k)
    _knn_order_rows_device(ctx, out_dist, out_idx, n, k)
    if trace.enabled:
        trace.record_device(ctx, "knn.sorted_dist", out_dist, n * k)
        trace.record_device(ctx, "knn.sorted_idx", out_idx, n * k)
    _ = src^
    _ = index^
    _ = queries^
    _ = index_norm^
    _ = query_norm^
    _ = dist_tile^
    _ = buf_val^
    _ = buf_idx^
    _ = out_i32^
    return query_tile


def knn_search_device_resident(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    mut queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    mut out_dist: DeviceBuffer[DType.float32],
    mut out_idx: DeviceBuffer[DType.uint32],
    return_sqrt: Bool = True,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """`metric` / `metric_arg` (audit w1024a): the caller's metric, any but cosine, whose zero-row refusal is not made
    here (the plan refuses it); without them the L2 metric of `return_sqrt`.

    `knn_search_traced(index, queries, ...)` with BOTH the index and the
    queries ALREADY ON THE DEVICE and the result LEFT THERE (lane vdf-misc4,
    2026-11-24, for HDBSCAN's resident fitted snapshot): `index` holds
    exactly `n_index x n_features` and `queries` exactly `n_queries x
    n_features` row-major float32 on `ctx`; `out_dist` / `out_idx` receive
    `n_queries x k`, every row ascending by (distance, index). The refusals
    and plan are `_knn_search_plan`'s with the default tile, method and the
    L2 metric of `return_sqrt` (no host words are read: the cosine refusal
    cannot arise), then `_knn_search_on_device_index`'s norms, search, order
    pass and trace records on the same bytes; only the host copies on either
    side are gone. Returns the query tile that ran."""
    var dplan = neighbors_device_plan()
    var none = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
    var plan = _knn_search_plan(
        dplan, none, n_index, none, n_queries, n_features, k, return_sqrt,
        DEFAULT_QUERY_TILE, KNN_METHOD_AUTO, metric, metric_arg, True,
    )
    var mtr = plan[0]
    var devices = plan[1]
    var query_tile = plan[2]
    var buf_len = plan[3]
    var index_norm = ctx.enqueue_create_buffer[DType.float32](n_index)
    var query_norm = ctx.enqueue_create_buffer[DType.float32](n_queries)
    var dist_tile = ctx.enqueue_create_buffer[DType.float32](
        tiled_distance_tile_cells(query_tile, n_index, n_features, k, mtr)
    )
    var buf_val = ctx.enqueue_create_buffer[DType.float32](query_tile * 2 * buf_len)
    var buf_idx = ctx.enqueue_create_buffer[DType.uint32](query_tile * 2 * buf_len)
    var out_i32 = ctx.enqueue_create_buffer[DType.int32](n_queries * k)
    compute_norms_for_metric(ctx, index, index_norm, n_index, n_features, mtr)
    compute_norms_for_metric(ctx, queries, query_norm, n_queries, n_features, mtr)
    ctx.synchronize()
    if trace.enabled:
        trace.header(
            String("knn n_index=") + String(n_index) + " n_queries="
            + String(n_queries) + " d=" + String(n_features) + " k="
            + String(k) + " method=" + String(KNN_METHOD_AUTO) + " sqrt="
            + String(return_sqrt) + " metric=" + metric_value_name(mtr)
            + " metric_arg=" + String(metric_arg)
        )
        if metric_uses_norms(mtr):
            trace.record_device(ctx, "knn.index_norm", index_norm, n_index)
            trace.record_device(ctx, "knn.query_norm", query_norm, n_queries)
    if devices > 1:
        query_tile = parallel_knn_rows(ctx, queries, query_norm, index, index_norm,
            out_dist, out_idx, n_queries, n_index, n_features, k, query_tile, buf_len,
            return_sqrt, KNN_METHOD_AUTO, mtr, metric_arg, devices, dplan)
    else:
        brute_force_knn_impl(
            ctx, queries, query_norm, index, index_norm, dist_tile, buf_val,
            buf_idx, out_dist, out_idx, out_i32, n_queries, n_index, n_features, k,
            query_tile, buf_len, return_sqrt, False, True, True,
            KNN_METHOD_AUTO, mtr, metric_arg, KnnIndexCachePointer(None),
        )
    ctx.synchronize()
    if trace.enabled:
        trace.record_device(ctx, "knn.out_dist", out_dist, n_queries * k)
        trace.record_device(ctx, "knn.out_idx", out_idx, n_queries * k)
    _knn_order_rows_device(ctx, out_dist, out_idx, n_queries, k)
    if trace.enabled:
        trace.record_device(ctx, "knn.sorted_dist", out_dist, n_queries * k)
        trace.record_device(ctx, "knn.sorted_idx", out_idx, n_queries * k)
    _ = index_norm^
    _ = query_norm^
    _ = dist_tile^
    _ = buf_val^
    _ = buf_idx^
    _ = out_i32^
    return query_tile


def knn_self_search_slot(
    ctx: DeviceContext,
    mut data: DeviceBuffer[DType.float32],
    n: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """`knn_search_resident(index, hx, n, hx, n, ...)` (the self-search UMAP's graph runs) over rows that are
    ONLY on the device (lane vdf-scope-cluster7, 2026-11-24: a model-selection fold slot of the metrics store):
    `data` holds at least `n x n_features` row-major float32 on `ctx`; the queries are those rows copied device
    to device (`self_queries`), the outputs land in the host words `out_dist_ptr` / `out_idx_ptr` as
    `knn_search_resident`'s do. The plan's refusals in their order, then the cosine zero-row refusal as a device
    reduction (core/zero_row_device.mojo: the host scan's first row and words; a self-search's index row
    is refused before any query row, so the query words never arise), then `_knn_search_on_device_index`: the
    same norms, search, order pass and outputs on the same bytes, every metric. Returns the query tile."""
    var dplan = neighbors_device_plan()
    var none = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
    var plan = _knn_search_plan(
        dplan, none, n, none, n, n_features, k, True, DEFAULT_QUERY_TILE, KNN_METHOD_AUTO, metric, metric_arg,
        True, True,
    )
    var head = data.create_sub_buffer[DType.float32](0, n * n_features)
    if plan[0] == DIST_COSINE_EXPANDED:
        var zi = device_first_zero_row(ctx, head, n, n_features)
        if zi >= 0:
            raise Error(
                "knn_search: metric='cosine' but index row "
                + String(zi)
                + " is all zeros; cosine distance divides by ||x|| and is"
                " undefined at the origin; drop the zero rows or use another metric"
            )
    var trace = IdentityTrace()
    var retained = List[DeviceBuffer[DType.uint32]]()
    var tile = _knn_search_on_device_index(
        ctx, trace, retained, False, head, n, none, n, n_features, k, out_dist_ptr, out_idx_ptr, True,
        plan[2], KNN_METHOD_AUTO, plan[0], metric_arg, plan[1], plan[3], dplan, self_queries=True,
    )
    _ = data.unsafe_ptr()  # the slot outlives the search's launches
    return tile


def knn_search_slot_queries(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries: DeviceBuffer[DType.float32],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """`knn_search_resident(index, hx, n_index, hq, n_queries, ...)` with BOTH the index and the queries only on
    the device (lane vdf-scope-cluster7: a fitted-rows slot and a fold slot of the metrics store, UMAP's
    transform): each at least its rows x `n_features` float32 on `ctx`, the outputs in host words as
    `knn_search_resident` writes them. The plan's refusals in their order, the cosine zero-row refusals as
    device reductions (index row first, then query row: the host scans' order and words), then
    `_knn_search_on_device_index` with the queries copied device to device. Every metric. Returns the tile."""
    var dplan = neighbors_device_plan()
    var none = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
    var plan = _knn_search_plan(
        dplan, none, n_index, none, n_queries, n_features, k, True, DEFAULT_QUERY_TILE, KNN_METHOD_AUTO, metric,
        metric_arg, True, True,
    )
    var head = index.create_sub_buffer[DType.float32](0, n_index * n_features)
    if plan[0] == DIST_COSINE_EXPANDED:
        var zi = device_first_zero_row(ctx, head, n_index, n_features)
        if zi >= 0:
            raise Error(
                "knn_search: metric='cosine' but index row "
                + String(zi)
                + " is all zeros; cosine distance divides by ||x|| and is"
                " undefined at the origin; drop the zero rows or use another metric"
            )
        var zq = device_first_zero_row(ctx, queries, n_queries, n_features)
        if zq >= 0:
            raise _zero_query_row(zq)
    var trace = IdentityTrace()
    var retained = List[DeviceBuffer[DType.uint32]]()
    var tile = _knn_search_on_device_index(
        ctx, trace, retained, False, head, n_index, none, n_queries, n_features, k, out_dist_ptr, out_idx_ptr,
        True, plan[2], KNN_METHOD_AUTO, plan[0], metric_arg, plan[1], plan[3], dplan,
        query_rows=Int(queries.unsafe_ptr()),
    )
    _ = index.unsafe_ptr()  # both slots outlive the search's launches
    _ = queries.unsafe_ptr()
    return tile


comptime _KO_TPB = 128
comptime _KFP = MutPointer[Float32, MutAnyOrigin]
comptime _KUP = MutPointer[UInt32, MutAnyOrigin]
comptime _KKP = MutPointer[UInt64, MutAnyOrigin]
comptime _KIP = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _knn_order_key(dv: Float32, iv: UInt32) -> UInt64:
    """(distance, index) as one key: the monotone float -> uint map
    (negatives flipped whole) above the index."""
    var ub = bitcast[DType.uint32](dv)
    var tw = ub ^ UInt32(0xFFFFFFFF) if (ub >> 31) == 1 else ub | UInt32(0x80000000)
    return (UInt64(tw) << 32) | UInt64(iv)


def knn_order_scan_kernel(pd: _KFP, pi: _KUP, keys: _KKP, state: _KIP, n_q: Int32, k_: Int32, pad_: Int32):
    """One thread per query row. state 0: already in (distance, index)
    order. state 1: no NaN and no -0.0, so the order has ONE answer, the
    ascending (distance, index) order (indices are distinct): the row's keys
    go to `keys` (padded with the largest key) for the block sort. state 2:
    a NaN or a -0.0: the host column's insertion sort, in place, by the one
    compare (neighbors/pair_order.mojo: a NaN last, by row)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_q):
        return
    var k = Int(k_)
    var pad = Int(pad_)
    var base = i * k
    var sorted_already = True
    var plain = True
    for a in range(k):
        var dv = pd.unsafe_load(base + a)
        var db = bitcast[DType.uint32](dv)
        if dv != dv or db == UInt32(0x80000000):
            plain = False
        if a > 0:
            var dp = pd.unsafe_load(base + a - 1)
            var ip = pi.unsafe_load(base + a - 1)
            var iv = pi.unsafe_load(base + a)
            if not pair_in_order(dp, ip, dv, iv):
                sorted_already = False
    if sorted_already:
        state.unsafe_store(i, Int32(0))
        return
    if plain:
        state.unsafe_store(i, Int32(1))
        for a in range(pad):
            keys.unsafe_store(i * pad + a, _knn_order_key(pd.unsafe_load(base + a), pi.unsafe_load(base + a))
                              if a < k else UInt64(0xFFFFFFFFFFFFFFFF))
        return
    state.unsafe_store(i, Int32(2))
    for a in range(1, k):
        var dv = pd.unsafe_load(base + a)
        var iv = pi.unsafe_load(base + a)
        var b = a - 1
        while b >= 0:
            var db = pd.unsafe_load(base + b)
            var ib = pi.unsafe_load(base + b)
            if pair_in_order(db, ib, dv, iv):
                break
            pd.unsafe_store(base + b + 1, db)
            pi.unsafe_store(base + b + 1, ib)
            b -= 1
        pd.unsafe_store(base + b + 1, dv)
        pi.unsafe_store(base + b + 1, iv)


def knn_order_keys_kernel(pd: _KFP, pi: _KUP, keys: _KKP, state: _KIP, n_q: Int32, k_: Int32, pad_: Int32):
    """`knn_order_scan_kernel` for a row another part's row is merged with (neighbors/parts_merge_device.mojo): the
    order is the merge's own key for every float, (float_to_sortable of the distance, index): -0.0 before +0.0, every
    NaN one key after +inf. state 0: the row ascends by it already. state 1: its keys go to `keys` for the block sort."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_q):
        return
    var k = Int(k_)
    var pad = Int(pad_)
    var base = i * k
    var sorted_already = True
    var before = UInt64(0)
    for a in range(k):
        var bits = bitcast[DType.uint32](pd.unsafe_load(base + a))
        var key = (UInt64(float_to_sortable(bits)) << 32) | UInt64(pi.unsafe_load(base + a))
        if key < before:
            sorted_already = False
        before = key
        keys.unsafe_store(i * pad + a, key)
    for a in range(k, pad):
        keys.unsafe_store(i * pad + a, UInt64(0xFFFFFFFFFFFFFFFF))
    state.unsafe_store(i, Int32(0) if sorted_already else Int32(1))


def knn_order_sort_kernel(keys: _KKP, state: _KIP, pad_: Int32):
    """One block per state-1 row: a bitonic sort of its `pad` (a power of
    two) keys in place. The keys are distinct, so every sort gives the one
    ascending order."""
    var i = Int(block_idx.x)
    if state.unsafe_load(i) != Int32(1):
        return
    var pad = Int(pad_)
    var row = keys.unsafe_offset(i * pad)
    var tid = Int(thread_idx.x)
    var size = 2
    while size <= pad:
        var stride = size // 2
        while stride > 0:
            var j = tid
            while j < pad // 2:
                var lo = 2 * stride * (j // stride) + (j % stride)
                var hi = lo + stride
                var a = row.unsafe_load(lo)
                var b = row.unsafe_load(hi)
                if (a > b) == ((lo & size) == 0):
                    row.unsafe_store(lo, b)
                    row.unsafe_store(hi, a)
                j += _KO_TPB
            barrier()
            stride //= 2
        size *= 2


def knn_order_store_kernel(pd: _KFP, pi: _KUP, keys: _KKP, state: _KIP, n_q: Int32, k_: Int32, pad_: Int32):
    """One thread per (row, rank): a state-1 row's sorted keys back to
    (distance, index)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var k = Int(k_)
    if t >= Int(n_q) * k:
        return
    var i = t // k
    if state.unsafe_load(i) != Int32(1):
        return
    var kk = keys.unsafe_load(i * Int(pad_) + (t - i * k))
    var tw = UInt32(kk >> 32)
    var ub = tw ^ UInt32(0x80000000) if (tw >> 31) == 1 else tw ^ UInt32(0xFFFFFFFF)
    pd.unsafe_store(t, bitcast[DType.float32](ub))
    pi.unsafe_store(t, UInt32(kk & 0xFFFFFFFF))


def _knn_order_rows_device(
    ctx: DeviceContext, mut out_dist: DeviceBuffer[DType.float32], mut out_idx: DeviceBuffer[DType.uint32],
    n_queries: Int, k: Int, by_key: Bool = False,
) raises:
    """`by_key` (lane w1139): the rows in the order of the merge over several parts (`knn_order_keys_kernel`).

    `_knn_search_on_device_index`'s order pass (the reasoning is at its
    call site) on the device, in place: every row ends in ascending
    (distance, index) order; a row with a NaN or a -0.0 gets the insertion
    sort's exact statements. cpu-gpu-cleanup c-xneighbors (2026-10-02):
    before, the rows were downloaded and ordered over the host cores, and a
    changed order uploaded again."""
    if n_queries <= 0 or k <= 1:
        return
    var pad = 1
    while pad < k:
        pad *= 2
    var keys = ctx.enqueue_create_buffer[DType.uint64](n_queries * pad)
    var state = ctx.enqueue_create_buffer[DType.int32](n_queries)
    var pd = out_dist.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pi = out_idx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pk = keys.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ps = state.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if by_key:
        ctx.enqueue_function[knn_order_keys_kernel](
            pd, pi, pk, ps, Int32(n_queries), Int32(k), Int32(pad),
            grid_dim=(n_queries + _KO_TPB - 1) // _KO_TPB, block_dim=_KO_TPB,
        )
    else:
        ctx.enqueue_function[knn_order_scan_kernel](
            pd, pi, pk, ps, Int32(n_queries), Int32(k), Int32(pad),
            grid_dim=(n_queries + _KO_TPB - 1) // _KO_TPB, block_dim=_KO_TPB,
        )
    ctx.enqueue_function[knn_order_sort_kernel](pk, ps, Int32(pad), grid_dim=n_queries, block_dim=_KO_TPB)
    ctx.enqueue_function[knn_order_store_kernel](
        pd, pi, pk, ps, Int32(n_queries), Int32(k), Int32(pad),
        grid_dim=(n_queries * k + _KO_TPB - 1) // _KO_TPB, block_dim=_KO_TPB,
    )
    ctx.synchronize()
    _ = keys^
    _ = state^


def knn_negate_kernel(pd: _KFP, n_: Int32):
    """One thread per entry: pd[t] = -pd[t] (exact)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(n_):
        return
    pd.unsafe_store(t, -pd.unsafe_load(t))


def _knn_negate_device(ctx: DeviceContext, mut out_dist: DeviceBuffer[DType.float32], n: Int) raises:
    """The inner-product search's products, in place on the device: the
    selection ran over the NEGATED products, so a caller that asked for the
    products (`negate_products`, `NearestNeighbors.kneighbors`) gets them
    negated back before the readback (lane pyglue-numeric: the Python
    wrapper negated the downloaded block on the host)."""
    if n <= 0:
        return
    var pd = out_dist.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[knn_negate_kernel](
        pd, Int32(n), grid_dim=(n + _KO_TPB - 1) // _KO_TPB, block_dim=_KO_TPB,
    )



# TOMBSTONE: MOJOLEARN_KNN_FAST_REFINE's re-rank kernels (_knn_refine_sq, knn_refine_score_kernel,
# knn_refine_store_kernel, _knn_refine_pool, _knn_refine_applies) deleted 2026-11-15; see the marker at the top of this file.


def knn_upload_finite_status(ctx: DeviceContext, mut words: DeviceBuffer[DType.float32], n: Int) raises -> Int32:
    """The finite status word of the `n` float32 words just uploaded into
    `words` (core/admitted_finite_status.mojo contract: 0 when every word is
    finite, 1 otherwise). Enqueues the test behind the upload, then makes the
    ONE synchronisation the caller makes after its upload in any case (lane
    a7b-device-x-neighbors: the k-NN doors admit a borrowed X with no host
    scan and refuse through `admitted_finite_refuse` on this word)."""
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_finite_word(ctx, words.unsafe_ptr(), n, status, 0)
    # perf-neighbors (2026-11-13): the one status word comes back straight
    # into native host memory, as x_linear's `_decision_status` returns its
    # word on every vendor, not through a pinned host buffer allocated and
    # freed per call (a k-NN fit + predict made two of them, a radius query
    # one). The copy completes inside the synchronize below.
    var word = List[Int32](length=1, fill=Int32(0))
    var word_address = Int(word.unsafe_ptr())
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=word_address), src_buf=status)
    ctx.synchronize()
    var result = word[0]
    _ = word^
    _ = status^
    return result


# TOMBSTONE: knn_upload_finite_status's two-buffer overload (an index and its queries in one status word) deleted 2026-11-09 by lane a8b-device-x-neighbors-rest: its one caller, radius_neighbors_count, tests only the queries now (the index is tested once at fit / archive load). Never reached a release; recoverable at 0ce88411d3.


def _knn_status_flagged(status_addr: Int, fold: Bool) -> Bool:
    """True when the entry's status word (and, for fold queries, the
    index-range word after it) is set: the door refuses, no vote runs."""
    if status_addr == 0:
        return False
    var words = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=status_addr)
    if words[unsafe_offset=0] != 0:
        return True
    # A fold's third word (lane vdf-scope-cluster8): the metric's input refusal (Jensen-Shannon X < 0).
    return fold and (words[unsafe_offset=1] != 0 or words[unsafe_offset=2] != 0)


def knn_put_status(status_addr: Int, word: Int32):
    """Store a status word at the caller's host address (0: not asked)."""
    if status_addr != 0:
        MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=status_addr).unsafe_store(0, word)


# TOMBSTONE: MOJOLEARN_KNN_FAST_REFINE's _knn_search_resident_refined deleted 2026-11-15; see the marker at the top of this file.


def _knn_search_on_device_index(
    ctx: DeviceContext,
    mut trace: IdentityTrace,
    mut retained_indices: List[DeviceBuffer[DType.uint32]],
    keep_device_indices: Bool,
    mut index: DeviceBuffer[DType.float32],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    return_sqrt: Bool,
    var query_tile: Int,
    knn_method: Int,
    mtr: Int,
    metric_arg: Float32,
    devices: Int,
    buf_len: Int,
    dplan: DevicePlan,
    cache: KnnIndexCachePointer = None,
    negate_products: Bool = False,
    status_addr: Int = 0,
    fold_base: Int = -1,
    fold_base_rows: Int = 0,
    fold_index: Int = -1,
    self_queries: Bool = False,
    query_rows: Int = 0,
    index_zero_row: Int = -2,
    into: Optional[PartPlace] = None,
) raises -> Int:
    """`into` (lane w1139): the index is one PART of the fitted rows and the answer goes to its place in the room of a
    search over several parts (neighbors/parts_merge_device.mojo), device to device: each row in the order of that merge,
    the inner products as they were selected, negated; `out_dist_ptr` and `out_idx_ptr` are not read, nothing is
    downloaded, and the words returned are `parts_put`'s instead of the query tile. One test a call without it.

    `index_zero_row` (lane vdf2-tail2; -2: not tested): a resident index's device zero-row word
    (neighbors/resident_index.mojo `zero_row`, tested once at its fold prepare); a fold-query cosine search reads
    it instead of scanning the index rows again on every call.

    `query_rows` (lane vdf-scope-cluster7), when not 0, is the DEVICE address on `ctx` of the `n_queries x
    n_features` row-major float32 queries (a model-selection fold slot of a family store): copied device to
    device into the query buffer, `queries_ptr` not read (plan with `queries_on_device`, or with
    `zero_rows_checked` after the device cosine refusal). The same words the host upload would place.

    `self_queries` (lane vdf-xm-wire): the queries ARE the index rows
    (a self-search, `n_queries == n_index`), copied device to device out of
    `index` into the query buffer; `queries_ptr` is not read (plan it with
    `queries_on_device`). The same words the host upload would place, so the
    same search and bits. For a device-resident X_embedded (trustworthiness).

    `status_addr` (lane a7b-device-x-neighbors), when not 0, is a host
    int32 word that receives the finite status of the uploaded queries
    (`knn_upload_finite_status`), tested behind the upload in the
    synchronisation that follows it; on a non-finite query the search stops
    there (outputs unwritten) and the door refuses.

    `fold_base` / `fold_base_rows` / `fold_index` (lane
    a8b-device-x-neighbors-rest; -1: none): the queries are a
    model-selection fold, the rows `fold_index` (int64) of the resident
    float32 base `fold_base` in model selection's store. They are gathered
    on the device straight into the query buffer (core/msel_device_x.mojo
    `msel_device_x_f32`, the finite and range tests in the same pass) and
    never uploaded; `queries_ptr` is not read. `ctx` must be the fold
    store's context (the gather refuses any other). `status_addr` then
    names THREE int32 words: the finite word, the index-range word and the
    metric word (lane vdf-scope-cluster8: Jensen-Shannon's X >= 0 test of the
    queries as a device reduction, 1 a negative query word; the outputs are
    then unwritten and the caller raises the estimator's words).

    `cache` (DEVIATION 3061) is a resident index's derived buffers, None
    for a per-call index: with it the index norms are copied from the cache
    (built on first use by the call below) and the tiled arm reads the
    cached transposed layout and admission metadata.

    The body of `_knn_search_traced_retaining` after the index is on the
    device: the query upload, the norms, the search, the readback, the
    sort and the outputs. `mtr` is the RESOLVED metric and `query_tile`,
    `devices` and `buf_len` are the plan's (`_knn_search_plan`). Split out
    2026-09-17 (DEVIATION 2921) so a resident index enters here; every
    statement below is where it was."""
    # K4 (the scratch pool; see knn_brute_force.mojo): a single-device
    # search over a resident index takes exact-length views of the handle's
    # pooled scratch instead of allocating it per call.
    # TOMBSTONE: MOJOLEARN_KNN_SCRATCH_POOL_OFF (per-call allocation rollback of the CONFIRMED pool) deleted 2026-11-15 by lane/expdel2-12-cluster; code recoverable at 465cb20ca0.
    # Restore: git apply experiments/removed/MOJOLEARN_KNN_SCRATCH_POOL_OFF.patch; record in docs/TOMBSTONES.md.
    var pooled = False
    if cache and devices <= 1:
        pooled = knn_pool_acquire(cache.value())
    var n_dist_cells = tiled_distance_tile_cells(query_tile, n_index, n_features, k, mtr)
    var queries: DeviceBuffer[DType.float32]
    var index_norm: DeviceBuffer[DType.float32]
    var query_norm: DeviceBuffer[DType.float32]
    var dist_tile: DeviceBuffer[DType.float32]
    var buf_val: DeviceBuffer[DType.float32]
    var buf_idx: DeviceBuffer[DType.uint32]
    var out_dist: DeviceBuffer[DType.float32]
    var out_idx: DeviceBuffer[DType.uint32]
    var out_i32: DeviceBuffer[DType.int32]
    if pooled:
        var cp = cache.value()
        queries = knn_pool_view[DType.float32](ctx, cp[].pool_queries, n_queries * n_features)
        index_norm = knn_pool_view[DType.float32](ctx, cp[].pool_index_norm, n_index)
        query_norm = knn_pool_view[DType.float32](ctx, cp[].pool_query_norm, n_queries)
        dist_tile = knn_pool_view[DType.float32](ctx, cp[].pool_dist_tile, n_dist_cells)
        buf_val = knn_pool_view[DType.float32](ctx, cp[].pool_buf_val, query_tile * 2 * buf_len)
        buf_idx = knn_pool_view[DType.uint32](ctx, cp[].pool_buf_idx, query_tile * 2 * buf_len)
        out_dist = knn_pool_view[DType.float32](ctx, cp[].pool_out_dist, n_queries * k)
        if keep_device_indices:
            # Moved out to the caller below: never a pool view.
            out_idx = ctx.enqueue_create_buffer[DType.uint32](n_queries * k)
        else:
            out_idx = knn_pool_view[DType.uint32](ctx, cp[].pool_out_idx, n_queries * k)
        out_i32 = knn_pool_view[DType.int32](ctx, cp[].pool_out_i32, n_queries * k)
    else:
        queries = ctx.enqueue_create_buffer[DType.float32](
            n_queries * n_features
        )
        index_norm = ctx.enqueue_create_buffer[DType.float32](n_index)
        query_norm = ctx.enqueue_create_buffer[DType.float32](n_queries)
        # `identical_index_tile` is `n_index` on FAST builds;
        # under IDENTICAL on the columns that tile the index axis it is the
        # kernel-matrix row's width, so the tile is bounded whatever the index.
        # DEVIATION 2667: one cell when the fused launch writes no matrix.
        dist_tile = ctx.enqueue_create_buffer[DType.float32](n_dist_cells)
        buf_val = ctx.enqueue_create_buffer[DType.float32](
            query_tile * 2 * buf_len
        )
        buf_idx = ctx.enqueue_create_buffer[DType.uint32](
            query_tile * 2 * buf_len
        )
        out_dist = ctx.enqueue_create_buffer[DType.float32](n_queries * k)
        out_idx = ctx.enqueue_create_buffer[DType.uint32](n_queries * k)
        out_i32 = ctx.enqueue_create_buffer[DType.int32](n_queries * k)
    ctx.synchronize()

    # PHASE TIMERS (`-D MOJOLEARN_KNN_PHASE_TIMERS=1`, lane/knn-tiled-distance):
    # the request's stages outside the tiled arm, printed as one line so the
    # transfer, norm, readback and sort costs sit beside the arm's classes.
    var t_phase = 0
    var ns_upload = 0
    var ns_norms = 0
    var ns_search = 0
    var ns_readback = 0
    var ns_sort = 0
    comptime if KNN_PHASE_TIMERS:
        t_phase = perf_counter_ns()
    if fold_base >= 0 and fold_index >= 0:
        # A model-selection fold (lane a8b-device-x-neighbors-rest): the
        # query rows are gathered out of the resident base on the device,
        # tested in the same pass; the two words come back in the one
        # synchronisation the upload made before.
        if status_addr == 0:
            raise Error("knn_search: fold queries need the status words' address")
        var fold_status = ctx.enqueue_create_buffer[DType.int32](2)
        enqueue_fill[DType.int32](ctx, fold_status, Int32(0))
        msel_device_x_f32(ctx, fold_base, fold_base_rows, n_features, fold_index, n_queries, queries,
                          fold_status.unsafe_ptr(), 0)
        var words = ctx.enqueue_create_host_buffer[DType.int32](2)
        ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=fold_status)
        ctx.synchronize()
        var finite_word = words.unsafe_ptr()[unsafe_offset=0]
        var range_word = words.unsafe_ptr()[unsafe_offset=1]
        _ = words^
        _ = fold_status^
        knn_put_status(status_addr, finite_word)
        knn_put_status(status_addr + 4, range_word)
        knn_put_status(status_addr + 8, Int32(0))
        if finite_word != 0 or range_word != 0:
            if pooled:
                knn_pool_release(cache.value())
            return query_tile
        if mtr == DIST_JENSEN_SHANNON:
            # THE JENSEN-SHANNON INPUT TEST over the gathered fold queries on the device (lane
            # vdf-scope-cluster8; the index was tested at its fit, on its host words): the third status word
            # carries the answer, and the caller raises the estimator's words.
            if device_first_negative_word(ctx, queries, n_queries * n_features) >= 0:
                knn_put_status(status_addr + 8, Int32(1))
                if pooled:
                    knn_pool_release(cache.value())
                return query_tile
        if mtr == DIST_COSINE_EXPANDED:
            # THE COSINE ZERO-ROW REFUSALS over device rows (lane vdf-scope-cluster7; the plan ran with
            # `zero_rows_checked`): the resident index's rows, then the gathered fold queries, as device
            # reductions with the host scans' first rows and words (DEVIATION 553). The index may be a fold
            # fitted on the device, whose rows have no host words.
            # the index's own word when its fold prepare tested it (lane vdf2-tail2): once per index
            var zi = index_zero_row if index_zero_row >= -1 else device_first_zero_row(ctx, index, n_index, n_features)
            var zq = -1
            if zi < 0:
                zq = device_first_zero_row(ctx, queries, n_queries, n_features)
            if zi >= 0 or zq >= 0:
                if pooled:
                    knn_pool_release(cache.value())
                raise Error(
                    "knn_search: metric='cosine' but " + ("index row " + String(zi) if zi >= 0
                    else "query row " + String(zq))
                    + " is all zeros; cosine distance divides by ||x|| and is"
                    " undefined at the origin; drop the zero rows or use another metric"
                )
    elif self_queries:
        # the index rows themselves, on the device (no host words, no upload; lane vdf-xm-wire)
        if n_queries != n_index:
            raise Error("knn_search: a self-search has as many queries as index rows")
        var head = index.create_sub_buffer[DType.float32](0, n_index * n_features)
        ctx.enqueue_copy(dst_buf=queries, src_buf=head)
        if status_addr != 0:
            var word = knn_upload_finite_status(ctx, queries, n_queries * n_features)
            knn_put_status(status_addr, word)
            if word != 0:
                if pooled:
                    knn_pool_release(cache.value())
                return query_tile
        else:
            ctx.synchronize()
        _ = head^
    elif query_rows != 0:
        # device-resident queries (lane vdf-scope-cluster7): no host words, no upload
        var rows_view = DeviceBuffer[DType.float32](
            ctx, MutPointer[Float32, MutAnyOrigin](unsafe_from_address=query_rows), n_queries * n_features,
            owning=False,
        )
        ctx.enqueue_copy(dst_buf=queries, src_buf=rows_view)
        if status_addr != 0:
            var word = knn_upload_finite_status(ctx, queries, n_queries * n_features)
            knn_put_status(status_addr, word)
            if word != 0:
                if pooled:
                    knn_pool_release(cache.value())
                return query_tile
        else:
            ctx.synchronize()
        _ = rows_view^
    else:
        # host rows, or (lane w833) a hand-off slot named by a negative word, copied device to device
        fold_x_fill(ctx, queries, Int(queries_ptr), n_queries * n_features)
        if status_addr != 0:
            # The finite test rides behind the upload, in its synchronisation.
            var word = knn_upload_finite_status(ctx, queries, n_queries * n_features)
            knn_put_status(status_addr, word)
            if word != 0:
                if pooled:
                    knn_pool_release(cache.value())
                return query_tile
        else:
            ctx.synchronize()
        if Int(queries_ptr) < 0 and mtr == DIST_COSINE_EXPANDED:
            # the zero-row refusal the plan makes of host rows, of a slot's rows (lane w833)
            var zq = device_first_zero_row(ctx, queries, n_queries, n_features)
            if zq >= 0:
                if pooled:
                    knn_pool_release(cache.value())
                raise _zero_query_row(zq)
        if Int(queries_ptr) < 0 and mtr == DIST_JENSEN_SHANNON and status_addr != 0:
            # the X >= 0 test the member makes of host rows, as a fold's third status word
            if device_first_negative_word(ctx, queries, n_queries * n_features) >= 0:
                knn_put_status(status_addr + 8, Int32(1))
                if pooled:
                    knn_pool_release(cache.value())
                return query_tile
    comptime if KNN_PHASE_TIMERS:
        ns_upload = perf_counter_ns() - t_phase
        t_phase = perf_counter_ns()

    # `knn_brute_force.cuh:117-140`: WHICH norm, and whether one at all,
    # is the metric's decision. L2 wants the SQUARED norm on both sides,
    # cosine wants the TRUE L2 norm, and every unexpanded metric wants
    # none -- their comment at `:122` says exactly that. This used to be
    # two unconditional `compute_norms(..., False)` calls, which was right
    # while `L2Expanded` was the only metric and is not right now.
    #
    # For a metric with no norm the two buffers are allocated (Mojo's
    # launch refuses a null pointer argument) and NEVER WRITTEN, so they
    # hold whatever the allocator left. `metric_distance_kernel` does not
    # read them on those arms; the identity trace below records them only
    # when they mean something, for the same reason.
    var use_cache = False
    comptime if KNN_RESIDENT_CACHE:
        use_cache = Bool(cache) and devices <= 1
    if use_cache and metric_uses_norms(mtr):
        # DEVIATION 3061: the same kernel's output over the same device
        # bytes, computed once per handle and copied device to device.
        cached_index_norm_ready(ctx, cache.value(), index, n_index, n_features, mtr)
        ctx.enqueue_copy(dst_buf=index_norm, src_buf=cache.value()[].index_norm.value())
    else:
        compute_norms_for_metric(ctx, index, index_norm, n_index, n_features, mtr)
    compute_norms_for_metric(
        ctx, queries, query_norm, n_queries, n_features, mtr
    )
    ctx.synchronize()
    comptime if KNN_PHASE_TIMERS:
        ns_norms = perf_counter_ns() - t_phase
        t_phase = perf_counter_ns()

    # THE STAGE HASHES (`core/identity_trace.mojo`), off unless
    # `MOJOLEARN_IDENTITY_TRACE` is set. FOUR records, and the split
    # between them is the diagnosis: the two norms are the input to every
    # distance, `search.out_dist` is the selection's values, and
    # `search.out_idx` is the one that carries the TIE CLASS. Two runs whose
    # distances agree and whose indices do not have diverged in the
    # selector and nowhere else -- which is precisely row 11's failure mode
    # and is invisible in any comparison of distances alone.
    #
    # The tags name algorithm positions and carry no tile, batch or grid,
    # so they align across machines (rule 2). The QUERY TILE is deliberately
    # absent from them for that reason, even though it is in the return
    # value: it is a memory number, and
    # `check_knn_tiled_is_query_tile_invariant` gates that the answer does
    # not depend on it.
    if trace.enabled:
        trace.header(
            String("knn n_index=") + String(n_index) + " n_queries="
            + String(n_queries) + " d=" + String(n_features) + " k="
            + String(k) + " method=" + String(knn_method) + " sqrt="
            + String(return_sqrt) + " metric=" + metric_value_name(mtr)
            + " metric_arg=" + String(metric_arg)
        )
        # ONLY WHEN THE METRIC HAS THEM. Hashing an unwritten buffer would
        # put allocator garbage into a card and make two runs of the SAME
        # call disagree at a stage the algorithm never reads -- the exact
        # false positive an identity card exists to avoid.
        if metric_uses_norms(mtr):
            trace.record_device(ctx, "knn.index_norm", index_norm, n_index)
            trace.record_device(ctx, "knn.query_norm", query_norm, n_queries)

    if devices > 1:
        query_tile = parallel_knn_rows(ctx, queries, query_norm, index, index_norm,
            out_dist, out_idx, n_queries, n_index, n_features, k, query_tile, buf_len,
            return_sqrt, knn_method, mtr, metric_arg, devices, dplan)
    else:
        brute_force_knn_impl(
            ctx,
            queries,
            query_norm,
            index,
            index_norm,
            dist_tile,
            buf_val,
            buf_idx,
            out_dist,
            out_idx,
            out_i32,
            n_queries,
            n_index,
            n_features,
            k,
            query_tile,
            buf_len,
            return_sqrt,
            False,
            True,
            True,
            knn_method,
            mtr,
            metric_arg,
            cache if use_cache else KnnIndexCachePointer(None),
        )
    ctx.synchronize()
    comptime if KNN_PHASE_TIMERS:
        ns_search = perf_counter_ns() - t_phase
        t_phase = perf_counter_ns()

    # Device -> pinned host buffer -> the caller's memory. The second hop is
    # not decoration: a pointer from
    # `enqueue_create_host_buffer` is not interchangeable with an arbitrary
    # host pointer on this stack, and the failure is SILENT. Copying through
    # a buffer the runtime made keeps this on the route the checks exercise.
    # THESE TWO ARE PRE-SORT, AND A CARD DIFF MUST READ THEM AS SUCH. The
    # host sort below normalizes an order the two arms genuinely disagree
    # about (the table further down measures TILED at 157 of 320 "wrong"
    # ordered and 0 wrong as a SET), so two machines can differ here for a
    # reason the caller never sees. Measured 2026-08-23 with
    # `tools/check_column_invariance.sh`: under FAST, the APPLE and AMD
    # COLUMNS of one source on one device diverge at `knn.out_dist` while
    # every sorted distance agrees -- the arms were different, the answer
    # was the same multiset. Diagnose from the `.sorted` pair below; these
    # two localize WHICH ARM produced the difference.
    if trace.enabled:
        trace.record_device(ctx, "knn.out_dist", out_dist, n_queries * k)
        trace.record_device(ctx, "knn.out_idx", out_idx, n_queries * k)

    if into:
        _knn_order_rows_device(ctx, out_dist, out_idx, n_queries, k, True)
        var staged = parts_put[CORE_DEVCTX_SLOT](ctx, into.value(), out_dist, out_idx, n_queries, k)
        if pooled:
            knn_pool_release(cache.value())
        return staged
    _knn_order_rows_device(ctx, out_dist, out_idx, n_queries, k)
    if negate_products and mtr == DIST_INNER_PRODUCT:
        _knn_negate_device(ctx, out_dist, n_queries * k)
    if Int(out_idx_ptr) < 0:
        # THE ANSWER STAYS ON THE DEVICE (lane w1132c): the words of two hand-off slots, which take the sorted indices and,
        # where asked, the distances, copied device to device as they lie (waited). No host stage is made. One compare for
        # host outputs
        if trace.enabled:
            trace.record_device(ctx, "knn.sorted_dist", out_dist, n_queries * k)
            trace.record_device(ctx, "knn.sorted_idx", out_idx, n_queries * k)
        fold_x_store_into(ctx, Int(out_idx_ptr), out_idx, n_queries * k)
        if Int(out_dist_ptr) < 0:
            fold_x_store_into(ctx, Int(out_dist_ptr), out_dist, n_queries * k)
        _ = out_dist^  # past the drains: the copies read it
        if pooled:
            knn_pool_release(cache.value())
        if keep_device_indices:
            retained_indices.append(out_idx^)
        return query_tile
    var hd = Optional[HostBuffer[DType.float32]]()
    var hi = Optional[HostBuffer[DType.uint32]]()
    var hdp: MutPointer[Float32, MutAnyOrigin]
    var hip: MutPointer[UInt32, MutAnyOrigin]
    # A caller that returns no distances (kneighbors(return_distance=False): the method's "when" output the core leaves
    # out of the RESULT) passes a NULL `out_dist_ptr`: the distances stay on the device (the sort above still keys on
    # them), get no pinned host stage of their own and are not downloaded. One compare per call
    var wants_dist = Int(out_dist_ptr) != 0
    if pooled:
        # K4: the handle's pinned readback stages.
        var cp = cache.value()
        hdp = knn_pool_host_dist(ctx, cp, n_queries * k)
        hip = knn_pool_host_idx(ctx, cp, n_queries * k)
    else:
        hi = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
        hip = hi.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if wants_dist:
            hd = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
            hdp = hd.value().unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        else:
            # never read (no distances are downloaded): a Pointer cannot be null, so it names the index stage's
            # address, which is live for the whole call
            hdp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(hip))
    if wants_dist:
        ctx.enqueue_copy(dst_ptr=hdp, src_buf=out_dist)
    ctx.enqueue_copy(dst_ptr=hip, src_buf=out_idx)
    ctx.synchronize()
    _ = out_dist^  # past the drain: the queued download reads it (lane w697c)
    comptime if KNN_PHASE_TIMERS:
        ns_readback = perf_counter_ns() - t_phase
        t_phase = perf_counter_ns()

    # THE SORT, AND IT IS A CORRECTNESS REQUIREMENT RATHER THAN A COURTESY.
    #
    # THE TWO SHIPPED ARMS DISAGREE ABOUT ORDER. Measured 2026-08-20 against
    # a Float64 host brute force, same data, same truth function:
    #
    #     arm      ordered comparison    set comparison
    #     FUSED         0 of 320 wrong    0 wrong
    #     TILED       157 of 320 wrong    0 wrong
    #
    # and the same split holds at `knn_check.check_knn`'s own shape
    # (4096 x 64 x 16, k=8): 385 of 512 wrong ordered, 0 wrong as a set. So
    # `tiled_brute_force_knn` returns the RIGHT k neighbours in an
    # UNSPECIFIED order -- RAFT's radix select does not sort -- while the
    # fused path's `WarpSelect` returns them ascending because a bitonic
    # queue is ordered by construction.
    #
    # `KNN_METHOD_AUTO` chooses between those two arms BY SHAPE. Without this
    # sort, the order of a caller's results would depend on how many queries
    # they happened to pass, which is the worst kind of API: correct on the
    # shape you tested and differently ordered on the one you shipped.
    #
    # scikit-learn's `kneighbors` returns neighbours sorted by ascending
    # distance, so a drop-in has to as well.
    #
    # The key is (distance, index), a TOTAL order, so the ORDER is
    # reproducible given the set. It cannot repair the separate issue of
    # WHICH of several equidistant neighbours lands in the set at all.
    # cpu-gpu-cleanup c-xneighbors (2026-10-02): the sort runs on the device
    # before the readback (`_knn_order_rows_device`, above), so the readback
    # is already sorted and the retained device indices need no re-upload.

    # THE CALLER-VISIBLE STAGES, added 2026-08-23. Everything above the sort
    # is an arm's internal order; THIS is what `kneighbors` returns, and it
    # is what a cross-vendor claim about k-NN is a claim about. Recorded as
    # two tags rather than one because the failure they separate is the
    # whole of IDENTITY_PATHS row 11: two runs whose DISTANCES agree and
    # whose INDICES do not have chosen different members of an equidistant
    # class and have diverged in the selector and nowhere else. That exact
    # signature was observed between two COLUMNS under FAST on 2026-08-23
    # (`bench/results/column_invariance/`), so the pair is not hypothetical
    # bookkeeping.
    if trace.enabled:
        if wants_dist:
            trace.record_host("knn.sorted_dist", hdp, n_queries * k)
        trace.record_host("knn.sorted_idx", hip, n_queries * k)

    if wants_dist:
        for i in range(n_queries * k):
            out_dist_ptr.unsafe_store(i, hdp.unsafe_load(i))
            out_idx_ptr.unsafe_store(i, hip.unsafe_load(i))
    else:
        for i in range(n_queries * k):
            out_idx_ptr.unsafe_store(i, hip.unsafe_load(i))
    _ = hd^
    _ = hi^
    if pooled:
        # Every queued read of the pool retired at the readback's wait.
        knn_pool_release(cache.value())
    comptime if KNN_PHASE_TIMERS:
        ns_sort = perf_counter_ns() - t_phase
        print(
            "KNN_PHASE_TIMERS", "request", "upload_ms", Float64(ns_upload) / 1000000.0,
            "norms_ms", Float64(ns_norms) / 1000000.0,
            "search_ms", Float64(ns_search) / 1000000.0,
            "readback_ms", Float64(ns_readback) / 1000000.0,
            "sort_ms", Float64(ns_sort) / 1000000.0,
        )

    # DEVIATION 2487: retain the existing sorted device indices. A real
    # host permutation must be uploaded; an already-sorted result needs no
    # index H2D copy at all. Host outputs and weighted arithmetic stay intact.
    if keep_device_indices:
        retained_indices.append(out_idx^)
    return query_tile


# =====================================================================
# THE k-NN CLASSIFIER AND REGRESSOR, 2026-08-23
#
# Host-side composition of TWO things that already exist: `knn_search_traced`
# above, and the cuML implementation in `neighbors/impl/knn/knn.mojo` (`ML::knn_classify`,
# `ML::knn_class_proba`, `ML::knn_regress`). cuML's Python does exactly this
# composition -- `kneighbors(X, return_distance=False)` then `knn_classify(...)`
# on the indices (`kneighbors_classifier.pyx:245-285`) -- and the only reason
# it is done in Mojo here rather than in `bindings/mojolearn/neighbors.py` is
# the IDENTITY TRACE: one card, one `seq` sequence, so the vote's stages sit
# after the search's stages in the same file. See `knn_search`'s docstring.
# THAT IS DEVIATION 544: their Python makes two calls (kneighbors, then
# knn_classify on the indices it got back); ours makes one, and the implemented
# `ML::` functions return the unique-label sets (theirs return void) so the
# composition can check them against the wrapper's (policy 7 below).
#
# POLICY, since this file is where policy is named:
#
# 5. THE VOTE AND THE MEAN ARE ONE ARITHMETIC IN BOTH MODES. cuML's kernels
#    are serial per query row in neighbour-slot order (no atomic, no block
#    fold), so FAST has nothing faster to choose and IDENTICAL has nothing to
#    replace; the mode changes only the row-10 flushes (`ftz`) at the seams,
#    which are inert on Apple. DEVIATION 542 in `selection/knn.mojo`.
#
# 6. WHAT `y` IS, AT THE BOUNDARY. `n_outputs` columns, each `n_index` long
#    and CONTIGUOUS -- cuML's `order='F'` `y` (`:197`), which is what makes
#    `y[:, i].ptr` a column pointer there. The wrapper transposes a 2-D `y`
#    into that layout once at `fit`.
#
# 7. THE CLASS SET IS COMPUTED TWICE, ON PURPOSE, AND CHECKED. The wrapper
#    takes `np.unique` per output for `classes_` (the pyx takes `cp.unique`)
#    and sizes `predict_proba`'s columns by it; the Mojo side recomputes the
#    set with the implemented `getUniquelabels` (`knn.cu:344`). `knn_classify`
#    returns its counts and THIS function raises if they disagree with the
#    wrapper's, rather than writing past the end of a buffer sized by the
#    other answer.
# =====================================================================


def knn_classifier_predict(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_outputs: Int,
    n_classes: List[Int],
    out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin],
    want_proba: Bool,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_classifier_predict(
        neighbors_device_plan(),
        ctx,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        y_ptr,
        n_outputs,
        n_classes,
        out_labels_ptr,
        out_proba_ptr,
        out_uniq_ptr,
        want_proba,
        requested_query_tile,
        metric,
        metric_arg,
        weights,
    )


def knn_classifier_predict(
    dplan: DevicePlan,
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_outputs: Int,
    n_classes: List[Int],
    out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin],
    want_proba: Bool,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
) raises -> Int:
    """Search, then vote (`want_proba=False`: `predict`) or tally
    (`want_proba=True`: `predict_proba`). Returns the query tile that ran.

    `metric` / `metric_arg` are cuVS `DistanceType` and Minkowski `p`,
    exactly as `knn_search_traced` takes them; `knn_metric_from_name` is
    the string table.

    `weights` is `WEIGHTS_UNIFORM` (cuML's only arm) or `WEIGHTS_DISTANCE`
    (DEVIATION 556, scikit-learn's semantics, `neighbors/impl/selection/
    distance_weights.mojo`).

    POLICY 8, NEW WITH THE WEIGHTED ARM: THE SEARCH'S `return_sqrt`
    DEPENDS ON `weights`. A UNIFORM vote reads only the ORDER of the
    distances and the squared distance is monotone in the distance, so
    this function has always passed `return_sqrt = False` and saved a
    root per cell. A DISTANCE weight reads the VALUE: `1/d^2` is not
    `1/d`, and a weighted vote taken on squared distances is a different
    estimator, not a rounding difference. So the weighted arm asks for the
    rooted distance and the uniform arm does not, and BOTH ARE RIGHT.
    Under a metric with no sqrt to skip (L1, Linf, cosine, Lp) the flag
    is inert -- `resolve_metric` only consults it for the sentinel.

    `y_ptr`: `n_outputs` contiguous int32 columns of `n_index` (policy 6).
    `n_classes[i]`: the wrapper's class count for output `i` (policy 7).
    `out_labels_ptr`: `n_queries x n_outputs` int32 row-major, written when
    `want_proba` is False (the ORIGINAL label values).
    `out_proba_ptr`: the per-output `n_queries x n_classes[i]` float32
    blocks, concatenated in output order, written when `want_proba` is True.
    `out_uniq_ptr`: the sorted unique labels per output, concatenated
    (`sum(n_classes)` int32), ALWAYS written -- the wrapper asserts it equals
    `classes_`, which is the check policy 7 describes made visible.

    One call does one of the two, never both: each records `knn_clf.votes`
    and a tag is unique within a trace. That matches cuML, where `predict`
    and `predict_proba` are two `kneighbors` calls.
    """
    if n_outputs < 1:
        raise Error(
            "knn_classifier_predict: n_outputs must be positive, got "
            + String(n_outputs)
        )
    if len(n_classes) != n_outputs:
        raise Error(
            "knn_classifier_predict: n_classes has "
            + String(len(n_classes))
            + " entries for "
            + String(n_outputs)
            + " outputs"
        )

    var trace = IdentityTrace()
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    var weighted = weights == WEIGHTS_DISTANCE
    if weights != WEIGHTS_UNIFORM and not weighted:
        raise Error(
            "knn_classifier_predict: weights value "
            + String(weights)
            + " is neither WEIGHTS_UNIFORM nor WEIGHTS_DISTANCE"
        )
    # `knn_search_traced` refuses k <= 0, k > n_index and the empty shapes
    # by name; nothing here re-derives those refusals.
    var retained_indices = List[DeviceBuffer[DType.uint32]]()
    var used_tile = _knn_search_traced_retaining(
        dplan,
        ctx,
        trace,
        retained_indices,
        True,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        h_dist.unsafe_ptr(),
        h_idx.unsafe_ptr(),
        weighted,  # policy 8: the weighted arm needs the ROOTED distance
        requested_query_tile,
        KNN_METHOD_AUTO,
        metric,
        metric_arg,
    )

    _knn_classifier_vote(ctx, trace, retained_indices, h_dist.unsafe_ptr(),
        n_index, n_queries, k, y_ptr, n_outputs, n_classes, out_labels_ptr,
        out_proba_ptr, out_uniq_ptr, want_proba, weighted)
    _ = h_dist^
    _ = h_idx^
    return used_tile


def knn_classifier_predict_resident(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_outputs: Int,
    n_classes: List[Int],
    out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin],
    want_proba: Bool,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
    cache: KnnIndexCachePointer = None,
    vote_cache: KnnVoteCachePointer = None,
    status_addr: Int = 0,
    fold_base: Int = -1,
    fold_base_rows: Int = 0,
    fold_index: Int = -1,
    index_zero_row: Int = -2,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_classifier_predict_resident(
        neighbors_device_plan(),
        ctx,
        index,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        y_ptr,
        n_outputs,
        n_classes,
        out_labels_ptr,
        out_proba_ptr,
        out_uniq_ptr,
        want_proba,
        requested_query_tile,
        metric,
        metric_arg,
        weights,
        cache,
        vote_cache,
        status_addr,
        fold_base,
        fold_base_rows,
        fold_index,
        index_zero_row=index_zero_row,
    )


def knn_classifier_predict_resident(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin],
    n_outputs: Int,
    n_classes: List[Int],
    out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin],
    want_proba: Bool,
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
    cache: KnnIndexCachePointer = None,
    vote_cache: KnnVoteCachePointer = None,
    status_addr: Int = 0,
    fold_base: Int = -1,
    fold_base_rows: Int = 0,
    fold_index: Int = -1,
    index_zero_row: Int = -2,
) raises -> Int:
    """`knn_classifier_predict` over an index ALREADY ON THE DEVICE
    (DEVIATION 3002, lane/knn-tiled-distance, 2026-09-17; the same door as
    DEVIATION 2921's `knn_search_resident`). `index` holds the bytes
    `index_ptr` holds, uploaded once by `neighbors/resident_index.mojo`;
    the search is `_knn_search_on_device_index`, the body
    `_knn_search_traced_retaining` runs after its own upload, and the vote
    is `_knn_classifier_vote` unchanged, so every statement after the
    upload is the one `knn_classifier_predict` runs and the bits are its.
    """
    if n_outputs < 1:
        raise Error(
            "knn_classifier_predict: n_outputs must be positive, got "
            + String(n_outputs)
        )
    if len(n_classes) != n_outputs:
        raise Error(
            "knn_classifier_predict: n_classes has "
            + String(len(n_classes))
            + " entries for "
            + String(n_outputs)
            + " outputs"
        )
    var trace = IdentityTrace()
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    var weighted = weights == WEIGHTS_DISTANCE
    if weights != WEIGHTS_UNIFORM and not weighted:
        raise Error(
            "knn_classifier_predict: weights value "
            + String(weights)
            + " is neither WEIGHTS_UNIFORM nor WEIGHTS_DISTANCE"
        )
    var plan = _knn_search_plan(
        dplan, index_ptr, n_index, queries_ptr, n_queries, n_features, k, weighted,
        requested_query_tile, KNN_METHOD_AUTO, metric, metric_arg, fold_index >= 0, fold_index >= 0,
        index_zero_row,
    )
    var retained_indices = List[DeviceBuffer[DType.uint32]]()
    var used_tile = _knn_search_on_device_index(
        ctx, trace, retained_indices, True, index, n_index, queries_ptr,
        n_queries, n_features, k, h_dist.unsafe_ptr(), h_idx.unsafe_ptr(),
        weighted, plan[2], KNN_METHOD_AUTO, plan[0], metric_arg, plan[1], plan[3], dplan, cache,
        False, status_addr, fold_base, fold_base_rows, fold_index, index_zero_row=index_zero_row,
    )
    if _knn_status_flagged(status_addr, fold_index >= 0 or Int(queries_ptr) < 0):
        # A non-finite query (lane a7b) or a fold row out of range: the door
        # refuses; no vote.
        return used_tile
    _knn_classifier_vote(ctx, trace, retained_indices, h_dist.unsafe_ptr(),
        n_index, n_queries, k, y_ptr, n_outputs, n_classes, out_labels_ptr,
        out_proba_ptr, out_uniq_ptr, want_proba, weighted, vote_cache)
    _ = h_dist^
    _ = h_idx^
    return used_tile


def knn_regressor_predict_resident(
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_outputs: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
    cache: KnnIndexCachePointer = None,
    status_addr: Int = 0,
    fold_base: Int = -1,
    fold_base_rows: Int = 0,
    fold_index: Int = -1,
    index_zero_row: Int = -2,
) raises -> Int:
    """Reads the device plan once and runs the planned overload below."""
    return knn_regressor_predict_resident(
        neighbors_device_plan(),
        ctx,
        index,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        y_ptr,
        n_outputs,
        out_ptr,
        requested_query_tile,
        metric,
        metric_arg,
        weights,
        cache,
        status_addr,
        fold_base,
        fold_base_rows,
        fold_index,
        index_zero_row=index_zero_row,
    )


def knn_regressor_predict_resident(
    dplan: DevicePlan,
    ctx: DeviceContext,
    mut index: DeviceBuffer[DType.float32],
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_outputs: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
    cache: KnnIndexCachePointer = None,
    status_addr: Int = 0,
    fold_base: Int = -1,
    fold_base_rows: Int = 0,
    fold_index: Int = -1,
    index_zero_row: Int = -2,
) raises -> Int:
    """`knn_regressor_predict` over an index ALREADY ON THE DEVICE
    (DEVIATION 3002): the search is `_knn_search_on_device_index` and the
    fold is `_knn_regressor_vote` unchanged; see
    `knn_classifier_predict_resident`."""
    if n_outputs < 1:
        raise Error(
            "knn_regressor_predict: n_outputs must be positive, got "
            + String(n_outputs)
        )
    var trace = IdentityTrace()
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    var weighted = weights == WEIGHTS_DISTANCE
    if weights != WEIGHTS_UNIFORM and not weighted:
        raise Error(
            "knn_regressor_predict: weights value "
            + String(weights)
            + " is neither WEIGHTS_UNIFORM nor WEIGHTS_DISTANCE"
        )
    var plan = _knn_search_plan(
        dplan, index_ptr, n_index, queries_ptr, n_queries, n_features, k, weighted,
        requested_query_tile, KNN_METHOD_AUTO, metric, metric_arg, fold_index >= 0, fold_index >= 0,
        index_zero_row,
    )
    var retained_indices = List[DeviceBuffer[DType.uint32]]()
    var used_tile = _knn_search_on_device_index(
        ctx, trace, retained_indices, False, index, n_index, queries_ptr,
        n_queries, n_features, k, h_dist.unsafe_ptr(), h_idx.unsafe_ptr(),
        weighted, plan[2], KNN_METHOD_AUTO, plan[0], metric_arg, plan[1], plan[3], dplan, cache,
        False, status_addr, fold_base, fold_base_rows, fold_index, index_zero_row=index_zero_row,
    )
    if _knn_status_flagged(status_addr, fold_index >= 0 or Int(queries_ptr) < 0):
        # A non-finite query (lane a7b) or a fold row out of range: the door
        # refuses; no vote.
        return used_tile
    _knn_regressor_vote(ctx, trace, h_dist.unsafe_ptr(), h_idx.unsafe_ptr(),
                        n_index, n_queries, k, y_ptr, n_outputs, out_ptr, weighted)
    _ = h_dist^
    _ = h_idx^
    return used_tile


def _knn_classifier_vote(
    ctx: DeviceContext, mut trace: IdentityTrace,
    mut retained_indices: List[DeviceBuffer[DType.uint32]],
    dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int, n_queries: Int, k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin], n_outputs: Int,
    n_classes: List[Int], out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin], want_proba: Bool,
    weighted: Bool,
    vote_cache: KnnVoteCachePointer = None,
    dist_there: Int = 0,
) raises:
    # `dist_there`: `device_distance_weights`'
    # lane/fam2-neighbors (KNN_IDN_VOTE_CACHE): a resident handle's labels
    # and unique sets stay on the device between predicts
    var use_vc = False
    comptime if KNN_IDN_VOTE_CACHE:
        if vote_cache and not trace.enabled:
            use_vc = True
    # DEVIATION 554: the weights are computed on the HOST, over the sorted
    # distances the search just wrote, exactly as scikit-learn computes
    # them in numpy over the same matrix. `distance_weights.mojo` carries
    # the reason (the zero test is a per-row any-reduction and the
    # replacement is row-level).
    var d_w = ctx.enqueue_create_buffer[DType.float32](n_queries * k)
    # cpu3-neighbors: the weight rule runs as a kernel on every GPU route
    # and mode (the host loop over the n_queries x k distances is gone from
    # the GPU path; `host_distance_weights` stays the host column). A
    # traced call records the device weights, which match the host rule bit
    # for bit (`distance_weights_kernel` is its statements).
    if weighted:
        device_distance_weights(ctx, dist_ptr, d_w, n_queries, k, dist_there)
        if trace.enabled:
            trace.record_device(ctx, "knn_clf.weights", d_w, n_queries * k)

    # Search returned its owned, sorted index buffer. It uploaded a host
    # permutation only if necessary; reuse the allocation for class_probs.
    var d_idx = retained_indices.pop()
    var y = List[DeviceBuffer[DType.int32]]()
    if use_vc:
        vote_cache.value()[].ensure(ctx, trace, y_ptr, n_index, n_outputs)
    else:
        for i in range(n_outputs):
            y.append(ctx.enqueue_create_buffer[DType.int32](n_index))
        ctx.synchronize()
        for i in range(n_outputs):
            # (lane w1090: host codes, or one output's in a slot: THE FOLD X WORD; audit w1090b: as int32 words)
            fold_x_fill_i32(ctx, y[i], Int(y_ptr.unsafe_offset(i * n_index)), n_index)
        ctx.synchronize()

    var uniq: List[List[Int32]]
    if want_proba:
        var probas = List[DeviceBuffer[DType.float32]]()
        for i in range(n_outputs):
            probas.append(
                ctx.enqueue_create_buffer[DType.float32](
                    n_queries * n_classes[i]
                )
            )
        ctx.synchronize()
        if use_vc:
            uniq = vote_cache.value()[].class_proba(
                ctx, trace, probas, d_idx, n_queries, k, d_w, weighted,
            )
        else:
            uniq = knn_class_proba(
                ctx, trace, probas, d_idx, y, n_index, n_queries, k, d_w,
                weighted,
            )
        _check_class_counts(uniq, n_classes)
        # The blocks, one output after another, straight into the caller's words (lane w1041: each came through a pinned
        # buffer and a host loop over its cells), or into the hand-off slot a negative address names
        # (core/fold_x_device.mojo; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): one block device to device, several
        # joined there first.
        var off = 0
        if Int(out_proba_ptr) >= 0:
            for i in range(n_outputs):  # driver-loop: over the target columns (one copy each)
                ctx.enqueue_copy(dst_ptr=out_proba_ptr.unsafe_offset(off), src_buf=probas[i])
                off += n_queries * n_classes[i]
            ctx.synchronize()
        elif n_outputs == 1:
            fold_x_store_into(ctx, Int(out_proba_ptr), probas[0], n_queries * n_classes[0])
        else:
            var total = 0
            for i in range(n_outputs):  # small-loop(n_outputs: target columns)
                total += n_queries * n_classes[i]
            var joined = ctx.enqueue_create_buffer[DType.float32](total)
            for i in range(n_outputs):  # driver-loop: over the target columns (one copy each)
                var cnt = n_queries * n_classes[i]
                ctx.enqueue_copy(dst_buf=joined.create_sub_buffer[DType.float32](off, cnt), src_buf=probas[i])
                off += cnt
            fold_x_store_into(ctx, Int(out_proba_ptr), joined, total)
            _ = joined^
        _ = probas^
    else:
        var labels = ctx.enqueue_create_buffer[DType.int32](
            n_queries * n_outputs
        )
        ctx.synchronize()
        if use_vc:
            uniq = vote_cache.value()[].classify(
                ctx, trace, labels, d_idx, n_queries, k, d_w, weighted,
            )
        else:
            uniq = knn_classify(
                ctx, trace, labels, d_idx, y, n_index, n_queries, k, d_w,
                weighted,
            )
        _check_class_counts(uniq, n_classes)
        # (straight into the caller's words, as the probabilities above: they came through a pinned buffer and a host loop)
        ctx.enqueue_copy(dst_ptr=out_labels_ptr, src_buf=labels)
        ctx.synchronize()
        _ = labels^

    # The unique sets the implementation computed, handed out so the wrapper can
    # compare them to `classes_` -- the only way a caller can SEE policy
    # 7's agreement rather than trust it.
    var off = 0
    for i in range(n_outputs):  # small-loop(n_outputs: target columns): hands out the per-output class sets, a few labels each
        for j in range(len(uniq[i])):
            out_uniq_ptr.unsafe_store(off + j, uniq[i][j])
        off += len(uniq[i])

    _ = d_idx^
    _ = d_w^
    _ = y^


def _check_class_counts(got: List[List[Int32]], want: List[Int]) raises:
    """Policy 7: the implementation's `getUniquelabels` count against the wrapper's."""
    for i in range(len(want)):  # small-loop(want: one class count per target column): compares set sizes only, no data
        if len(got[i]) != want[i]:
            raise Error(
                "knn_classifier_predict: the implemented getUniquelabels found "
                + String(len(got[i]))
                + " classes for output "
                + String(i)
                + " and the caller sized its buffers for "
                + String(want[i])
                + "; one of the two class sets is wrong and nothing is "
                + "written"
            )


def knn_regressor_predict(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_outputs: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    requested_query_tile: Int = DEFAULT_QUERY_TILE,
    metric: Int = METRIC_FROM_IS_SQRT,
    metric_arg: Float32 = Float32(2.0),
    weights: Int = WEIGHTS_UNIFORM,
) raises -> Int:
    """Search, then the mean of the `k` neighbours' targets per output --
    UNWEIGHTED (cuML's `regress_avg_kernel`) or DISTANCE-WEIGHTED
    (DEVIATION 556, scikit-learn's `sum(y w)/sum(w)`).
    Returns the query tile that ran.

    `y_ptr`: `n_outputs` contiguous float32 columns of `n_index` (policy 6).
    `out_ptr`: `n_queries x n_outputs` float32 row-major.
    `metric` / `metric_arg` / `weights`: as `knn_classifier_predict`,
    including POLICY 8 -- the weighted arm asks the search for the ROOTED
    distance because the weight reads the value and not only the order.
    """
    if n_outputs < 1:
        raise Error(
            "knn_regressor_predict: n_outputs must be positive, got "
            + String(n_outputs)
        )
    var trace = IdentityTrace()
    var h_dist = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var h_idx = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    var weighted = weights == WEIGHTS_DISTANCE
    if weights != WEIGHTS_UNIFORM and not weighted:
        raise Error(
            "knn_regressor_predict: weights value "
            + String(weights)
            + " is neither WEIGHTS_UNIFORM nor WEIGHTS_DISTANCE"
        )
    var used_tile = knn_search_traced(
        ctx,
        trace,
        index_ptr,
        n_index,
        queries_ptr,
        n_queries,
        n_features,
        k,
        h_dist.unsafe_ptr(),
        h_idx.unsafe_ptr(),
        weighted,  # policy 8
        requested_query_tile,
        KNN_METHOD_AUTO,
        metric,
        metric_arg,
    )

    _knn_regressor_vote(ctx, trace, h_dist.unsafe_ptr(), h_idx.unsafe_ptr(),
                        n_index, n_queries, k, y_ptr, n_outputs, out_ptr, weighted)
    _ = h_dist^
    _ = h_idx^
    return used_tile


def _neighbor_rows(
    ctx: DeviceContext, idx_ptr: MutPointer[UInt32, MutUntrackedOrigin], cells: Int, idx_there: Int,
) raises -> DeviceBuffer[DType.uint32]:
    """The row numbers a vote reads: of `idx_ptr`, host numbers or the word of the slot that holds them (lane w1144),
    copied (queued), or, `idx_there` not 0 (lane w1139), the DEVICE address on `ctx` where they lie: a view, no copy,
    `idx_ptr` not read."""
    if idx_there != 0:
        return DeviceBuffer[DType.uint32](
            ctx, MutPointer[UInt32, MutAnyOrigin](unsafe_from_address=idx_there), cells, owning=False)
    var rows = ctx.enqueue_create_buffer[DType.uint32](cells)
    fold_x_fill_at(ctx, rows, Int(idx_ptr), 0, cells)
    return rows^


def _knn_regressor_vote(
    ctx: DeviceContext, mut trace: IdentityTrace,
    dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    n_index: Int, n_queries: Int, k: Int,
    y_ptr: MutPointer[Float32, MutUntrackedOrigin], n_outputs: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin], weighted: Bool,
    check_index_range: Bool = False,
    dist_there: Int = 0,
    idx_there: Int = 0,
) raises:
    # `dist_there`, `idx_there`: `device_distance_weights`' and `_neighbor_rows`'
    var d_w = ctx.enqueue_create_buffer[DType.float32](n_queries * k)
    # cpu3-neighbors: the weight rule runs as a kernel on every GPU route
    # and mode (the host loop over the n_queries x k distances is gone from
    # the GPU path; `host_distance_weights` stays the host column). A
    # traced call records the device weights, which match the host rule bit
    # for bit (`distance_weights_kernel` is its statements).
    if weighted:
        device_distance_weights(ctx, dist_ptr, d_w, n_queries, k, dist_there)
        if trace.enabled:
            trace.record_device(ctx, "knn_reg.weights", d_w, n_queries * k)

    var d_idx = _neighbor_rows(ctx, idx_ptr, n_queries * k, idx_there)
    var y = List[DeviceBuffer[DType.float32]]()
    for i in range(n_outputs):
        y.append(ctx.enqueue_create_buffer[DType.float32](n_index))
    var out = ctx.enqueue_create_buffer[DType.float32](n_queries * n_outputs)
    ctx.synchronize()
    if check_index_range:
        device_check_index_range(ctx, d_idx, n_queries * k, n_index)
    for i in range(n_outputs):
        # (lane w1090: host targets, or one output's in a slot: THE FOLD X WORD)
        fold_x_fill(ctx, y[i], Int(y_ptr.unsafe_offset(i * n_index)), n_index)
    ctx.synchronize()

    knn_regress(
        ctx, trace, out, d_idx, y, n_index, n_queries, k, d_w, weighted
    )

    # straight into the caller's words, or its hand-off slot (lane w1041; `_knn_classifier_vote`: it came through a
    # pinned buffer and a host loop); waits
    fold_x_emit(ctx, out, Int(out_ptr), n_queries * n_outputs)
    # TOMBSTONE: MOJOLEARN_RADIUS_FAST_REUSE_COUNT (DROPPED-noise) deleted 2026-10-03 by f9af6028e; code recoverable at f9af6028e^.
    # Restore: git apply experiments/removed/MOJOLEARN_RADIUS_FAST_REUSE_COUNT.patch; record in docs/TOMBSTONES.md.

    _ = out^
    _ = d_w^
    _ = d_idx^
    _ = y^


# ---------------------------------------------------------------------------
# RADIUS NEIGHBOURS
#
# The bullet at the top of this file used to read "`radius_neighbors`.
# `ball_cover` already does radius search for DBSCAN and is the obvious
# substrate, but it is a different call and is not wired here." It is wired
# here now, and the bullet has been rewritten rather than left to rot.
#
# THE TWO-CALL PROTOCOL, AND WHY IT IS NOT AN ACCIDENT.
#
# A radius query's output size is not a function of its inputs. `nnz` is
# discovered by running the search, so a caller in a language that allocates
# its own output buffers cannot allocate them before the first call. cuML has
# the same problem and solves it the same way (`algo.cuh:137-162`: `eps_nn`
# with a null `ja` to count, then again with a sized one to fill), and this
# file follows it because the alternative is for Mojo to hand Python a pointer
# it must later be told to free.
#
# THE COST OF THAT CHOICE IS AN INDEX BUILT TWICE, and it is written down here
# rather than hidden. `rbc_build_index` depends only on `(x, m, n_cols,
# n_landmarks, seed)` and never on the query, so DBSCAN builds it once and
# queries it per batch (`dbscan/impl/runner.mojo:361`). This surface
# cannot, because nothing survives between the two Python calls. Making it
# survive means a fitted device handle, which this tree does not have anywhere
# yet, and introducing the first one to save a build on the first radius
# surface is the wrong order to do those two things in. The build is
# `O(sqrt(m))` landmarks against `m` points; the query is the part that scales
# with the neighbourhood. A reusable fitted device handle remains future work
# tracked in `ROADMAP.md` when it becomes a project priority.
#
# WHAT IS DELIBERATELY NOT HERE. `max_k` truncation. `rbc_eps_nn_query_max_k`
# keeps the FIRST `max_k` hits in emission order, so a truncated row keeps a
# DIFFERENT SUBSET on a 64-lane column (IDENTITY_PATHS row 61); under
# IDENTICAL it already refuses by name. A surface that returns every neighbour
# inside the radius has no reason to reach for it, so it does not.
# ---------------------------------------------------------------------------


def _rbc_index_and_count(
    ctx: DeviceContext,
    mut x: DeviceBuffer[DType.float32],
    mut queries: DeviceBuffer[DType.float32],
    mut r: DeviceBuffer[DType.float32],
    mut x_reordered: DeviceBuffer[DType.float32],
    mut r_indptr: DeviceBuffer[DType.int32],
    mut r_1nn_cols: DeviceBuffer[DType.int32],
    mut r_1nn_dists: DeviceBuffer[DType.float32],
    mut r_radius: DeviceBuffer[DType.float32],
    mut adj_ia: DeviceBuffer[DType.int32],
    mut vd: DeviceBuffer[DType.int32],
    n_index: Int,
    n_queries: Int,
    n_features: Int,
    n_landmarks: Int,
    radius: Float32,
    metric: Int = RBC_METRIC_DEFAULT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """Build the ball cover over `x`, then count `queries`' eps neighbours.

    The six index buffers are the caller's because both public entry points
    below need them and the fill path needs them to outlive the count.
    """
    var landmark_ids = ctx.enqueue_create_buffer[DType.int32](n_landmarks)
    var slot_cols = ctx.enqueue_create_buffer[DType.int32](n_index)
    var slot_dists = ctx.enqueue_create_buffer[DType.float32](n_index)
    var nearest = ctx.enqueue_create_buffer[DType.int32](n_index)
    var nearest_dist = ctx.enqueue_create_buffer[DType.float32](n_index)
    var counts = ctx.enqueue_create_buffer[DType.int32](n_landmarks)
    ctx.synchronize()

    rbc_build_index(
        ctx,
        x,
        r,
        x_reordered,
        landmark_ids,
        slot_cols,
        slot_dists,
        nearest,
        nearest_dist,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        counts,
        n_index,
        n_features,
        n_landmarks,
        UInt64(12345),
        metric,
        metric_arg,
    )

    # `eps` IS THE RADIUS, NOT ITS SQUARE. The kernel squares it internally
    # (`registers.mojo:253`); passing the square here silently widens every
    # neighbourhood, which is the trap `runner.mojo:391-396` warns about.
    var nnz = rbc_eps_nn_query_count(
        ctx,
        x_reordered,
        queries,
        r,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        adj_ia,
        vd,
        n_queries,
        n_features,
        n_landmarks,
        radius,
        metric,
        metric_arg,
    )
    _ = landmark_ids^
    _ = slot_cols^
    _ = slot_dists^
    _ = nearest^
    _ = nearest_dist^
    _ = counts^
    # The count is EXACT (summed in 64-bit, `scan.mojo::rbc_exact_edge_total_host`)
    # but this surface hands back int32 `indptr`, which cannot address it.
    # Refused by name with the true count, never returned wrapped.
    if nnz > 2147483647:
        raise Error(
            "radius_neighbors: the query has " + String(nnz)
            + " neighbour pairs, past the 2147483647 an int32 indptr"
            " addresses (" + String(nnz * 4) + " bytes of indices); query"
            " fewer rows per call or use a smaller radius"
        )
    return nnz


def radius_neighbors_count(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    radius: Float32,
    out_indptr_ptr: MutPointer[Int32, MutUntrackedOrigin],
    metric: Int = RBC_METRIC_DEFAULT,
    metric_arg: Float32 = Float32(2.0),
    status_addr: Int = 0,
) raises -> Int:
    """Pass one: how many neighbours, and where each query's row begins.

    `status_addr` (not 0; lane a7b-device-x-neighbors): a host int32 word
    that receives the finite status of the uploaded queries, tested behind
    their upload in its synchronisation; on a non-finite word the pass stops
    there (returns 0, `out_indptr_ptr` unwritten) and the door refuses. The
    index is not tested here: it was tested once, at fit or at archive load
    (lane a8b-device-x-neighbors-rest).

    Writes `n_queries + 1` int32 into `out_indptr_ptr`, the CSR row starts,
    and returns the total edge count. The caller sizes its index and distance
    arrays from the return value and calls `radius_neighbors_fill`.
    """
    radius_check_shapes(
        n_index, n_queries, n_features, radius, "radius_neighbors_count"
    )
    # DEVIATION 564: refuse a non-metric BEFORE anything is allocated or
    # uploaded. The message names the triangle inequality, because a caller
    # told only "refused" will reasonably read it as unimplemented work.
    rbc_validate_metric(metric, metric_arg)
    var n_landmarks = rbc_n_landmarks(n_index)

    var x = ctx.enqueue_create_buffer[DType.float32](n_index * n_features)
    var queries = ctx.enqueue_create_buffer[DType.float32](
        n_queries * n_features
    )
    var r = ctx.enqueue_create_buffer[DType.float32](n_landmarks * n_features)
    var x_reordered = ctx.enqueue_create_buffer[DType.float32](
        n_index * n_features
    )
    var r_indptr = ctx.enqueue_create_buffer[DType.int32](n_landmarks + 1)
    var r_1nn_cols = ctx.enqueue_create_buffer[DType.int32](n_index)
    var r_1nn_dists = ctx.enqueue_create_buffer[DType.float32](n_index)
    var r_radius = ctx.enqueue_create_buffer[DType.float32](n_landmarks)
    var adj_ia = ctx.enqueue_create_buffer[DType.int32](n_queries + 1)
    var vd = ctx.enqueue_create_buffer[DType.int32](n_queries + 1)
    ctx.synchronize()
    # host rows, or a slot's word (lane w833; the index's, lane w928)
    fold_x_fill(ctx, x, Int(index_ptr), n_index * n_features)
    fold_x_fill(ctx, queries, Int(queries_ptr), n_queries * n_features)
    if status_addr != 0:
        var word = knn_upload_finite_status(ctx, queries, n_queries * n_features)
        knn_put_status(status_addr, word)
        if word != 0:
            return 0
    else:
        ctx.synchronize()

    var nnz = _rbc_index_and_count(
        ctx,
        x,
        queries,
        r,
        x_reordered,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        adj_ia,
        vd,
        n_index,
        n_queries,
        n_features,
        n_landmarks,
        radius,
        metric,
        metric_arg,
    )
    ctx.enqueue_copy(dst_ptr=out_indptr_ptr, src_buf=adj_ia)
    ctx.synchronize()
    _ = x^
    _ = queries^
    _ = r^
    _ = x_reordered^
    _ = r_indptr^
    _ = r_1nn_cols^
    _ = r_1nn_dists^
    _ = r_radius^
    _ = adj_ia^
    _ = vd^
    return nnz


def radius_neighbors_fill(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    radius: Float32,
    out_indptr_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_idx_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    nnz_capacity: Int,
    return_sqrt: Bool = True,
    metric: Int = RBC_METRIC_DEFAULT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """Pass two: the columns and the distances, in CSR order.

    `nnz_capacity` is what pass one returned and what the caller allocated.
    A larger count here means the data changed between the two calls, which
    is refused rather than truncated: a short read would be a wrong answer
    that looked like a right one.

    Distances are recomputed from the finished CSR
    (`neighbors/checks/radius_distances.mojo`), never stored by the search
    kernel; that file carries the reasoning and the bit-equality argument.
    """
    radius_check_shapes(
        n_index, n_queries, n_features, radius, "radius_neighbors_fill"
    )
    rbc_validate_metric(metric, metric_arg)  # DEVIATION 564
    if nnz_capacity < 0:
        raise Error(
            "radius_neighbors_fill: nnz_capacity must not be negative, got "
            + String(nnz_capacity)
        )
    var n_landmarks = rbc_n_landmarks(n_index)

    var x = ctx.enqueue_create_buffer[DType.float32](n_index * n_features)
    var queries = ctx.enqueue_create_buffer[DType.float32](
        n_queries * n_features
    )
    var r = ctx.enqueue_create_buffer[DType.float32](n_landmarks * n_features)
    var x_reordered = ctx.enqueue_create_buffer[DType.float32](
        n_index * n_features
    )
    var r_indptr = ctx.enqueue_create_buffer[DType.int32](n_landmarks + 1)
    var r_1nn_cols = ctx.enqueue_create_buffer[DType.int32](n_index)
    var r_1nn_dists = ctx.enqueue_create_buffer[DType.float32](n_index)
    var r_radius = ctx.enqueue_create_buffer[DType.float32](n_landmarks)
    var adj_ia = ctx.enqueue_create_buffer[DType.int32](n_queries + 1)
    var vd = ctx.enqueue_create_buffer[DType.int32](n_queries + 1)
    ctx.synchronize()
    # host rows, or a slot's word (lane w833; the index's, lane w928)
    fold_x_fill(ctx, x, Int(index_ptr), n_index * n_features)
    fold_x_fill(ctx, queries, Int(queries_ptr), n_queries * n_features)
    ctx.synchronize()

    var nnz = _rbc_index_and_count(
        ctx,
        x,
        queries,
        r,
        x_reordered,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        adj_ia,
        vd,
        n_index,
        n_queries,
        n_features,
        n_landmarks,
        radius,
        metric,
        metric_arg,
    )
    if nnz > nnz_capacity:
        raise Error(
            "radius_neighbors_fill: the search found "
            + String(nnz)
            + " edges and the caller allocated for "
            + String(nnz_capacity)
            + ". The two calls saw different data. Re-run"
            " radius_neighbors_count against the arrays this call was given"
            " rather than truncating, which would return a subset that looks"
            " like a complete answer."
        )

    if nnz > 0:
        var adj_ja = ctx.enqueue_create_buffer[DType.int32](nnz)
        # a NULL `out_dist_ptr`: radius_neighbors(return_distance=False), whose RESULT holds no distances: the edge
        # distances are neither computed nor downloaded (the neighbour lists above and below do not read them). One
        # compare per call
        var wants_dist = Int(out_dist_ptr) != 0
        var out_dist = ctx.enqueue_create_buffer[DType.float32](nnz if wants_dist else 1)
        ctx.synchronize()
        # Under IDENTICAL this call also canonicalizes each row's column
        # order (DEVIATION 551), which is what makes the CSR below the same
        # bytes on every vendor.
        rbc_eps_nn_query_fill(
            ctx,
            x_reordered,
            queries,
            r,
            r_indptr,
            r_1nn_cols,
            r_1nn_dists,
            r_radius,
            adj_ia,
            adj_ja,
            n_queries,
            n_features,
            n_landmarks,
            radius,
            metric,
            metric_arg,
        )
        # THE SAME METRIC THE SEARCH USED, and it is not optional: the
        # returned distances have to be in the metric the caller asked for,
        # and a mismatch here would hand back Euclidean numbers beside an L1
        # neighbour list -- plausible, wrong, and invisible.
        if wants_dist:
            rbc_edge_distances(
                ctx,
                adj_ia,
                adj_ja,
                queries,
                x,
                out_dist,
                n_queries,
                n_features,
                nnz,
                nnz,
                return_sqrt,
                metric,
                metric_arg,
            )
        ctx.enqueue_copy(dst_ptr=out_idx_ptr, src_buf=adj_ja)
        if wants_dist:
            ctx.enqueue_copy(dst_ptr=out_dist_ptr, src_buf=out_dist)
        ctx.synchronize()
        _ = adj_ja^
        _ = out_dist^

    ctx.enqueue_copy(dst_ptr=out_indptr_ptr, src_buf=adj_ia)
    ctx.synchronize()
    _ = x^
    _ = queries^
    _ = r^
    _ = x_reordered^
    _ = r_indptr^
    _ = r_1nn_cols^
    _ = r_1nn_dists^
    _ = r_radius^
    _ = adj_ia^
    _ = vd^
    return nnz


# ---------------------------------------------------------------------------
# k-NEAREST NEIGHBOURS OVER THE BALL COVER
#
# The INDEXED k-NN entry point. `knn_search` above is exact brute force and
# stays the default; this is the same answer computed by pruning instead of
# by comparing every pair, and it is what a caller asking for a spatial index
# actually wants. `neighbors/impl/ball_cover/knn.mojo` carries the
# bounds and their proofs, and `NOT_IMPLEMENTED.tsv`'s kd-tree row records why
# a tree is not the structure that answers that request on a GPU.
#
# ONE CALL, NOT TWO. The radius surface above needs two boundary crossings
# because a radius query's output size is discovered by running it. A k-NN
# query's output size is `n_queries * k` and is known before the call, so
# there is one entry point here and the caller allocates up front.
#
# THE INDEX IS STILL BUILT PER CALL, for the same reason the radius surface
# gives: nothing in this library holds a fitted device handle yet. The build
# is O(m * sqrt(m)) against a query that is the part this exists to make
# sublinear, so a caller doing ONE query batch against a fresh index pays
# roughly what brute force costs and gains nothing; the win is a large query
# batch, and it is a large win only when the cover prunes. `out_n_dists` is
# returned so the caller can SEE how much it pruned rather than assume.
# ---------------------------------------------------------------------------


def rbc_knn_search(
    ctx: DeviceContext,
    index_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_index: Int,
    queries_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_queries: Int,
    n_features: Int,
    k: Int,
    out_idx_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    metric: Int = RBC_METRIC_DEFAULT,
    metric_arg: Float32 = Float32(2.0),
) raises -> Int:
    """Exact k-NN over a random ball cover built on `index_ptr`.

    Writes `n_queries * k` int32 into `out_idx_ptr` (original index-point
    ids, `-1` for an unfilled slot) and `n_queries * k` float32 into
    `out_dist_ptr` (TRUE distances in `metric`), both row-major and ordered
    by `(comparison-space distance, index)` ascending, which is the total
    order stated at the top of `impl/neighbors/ball_cover/knn.mojo`.

    Returns the TOTAL number of candidate distances the query actually
    computed. Brute force over the same shapes would compute
    `n_queries * n_index`, so the ratio of the two is the pruning this call
    achieved, and it is returned rather than printed because a caller and a
    benchmark both want it.
    """
    radius_check_shapes(
        n_index, n_queries, n_features, Float32(1.0), "rbc_knn_search"
    )
    rbc_validate_metric(metric, metric_arg)  # DEVIATION 564
    if k < 1:
        raise Error("rbc_knn_search: k must be at least 1, got " + String(k))
    if k > n_index:
        raise Error(
            "rbc_knn_search: k = "
            + String(k)
            + " exceeds the "
            + String(n_index)
            + " points in the index. Refused rather than padded: a padded"
            " answer is indistinguishable from a complete one."
        )
    if k > RBC_KNN_MAX_K:
        raise Error(
            "rbc_knn_search: k = "
            + String(k)
            + " exceeds RBC_KNN_MAX_K = "
            + String(RBC_KNN_MAX_K)
            + ". Use knn_search, whose selector is sized per launch."
        )
    var n_landmarks = rbc_n_landmarks(n_index)

    var x = ctx.enqueue_create_buffer[DType.float32](n_index * n_features)
    var queries = ctx.enqueue_create_buffer[DType.float32](
        n_queries * n_features
    )
    var r = ctx.enqueue_create_buffer[DType.float32](n_landmarks * n_features)
    var x_reordered = ctx.enqueue_create_buffer[DType.float32](
        n_index * n_features
    )
    var landmark_ids = ctx.enqueue_create_buffer[DType.int32](n_landmarks)
    var slot_cols = ctx.enqueue_create_buffer[DType.int32](n_index)
    var slot_dists = ctx.enqueue_create_buffer[DType.float32](n_index)
    var nearest = ctx.enqueue_create_buffer[DType.int32](n_index)
    var nearest_dist = ctx.enqueue_create_buffer[DType.float32](n_index)
    var r_indptr = ctx.enqueue_create_buffer[DType.int32](n_landmarks + 1)
    var r_1nn_cols = ctx.enqueue_create_buffer[DType.int32](n_index)
    var r_1nn_dists = ctx.enqueue_create_buffer[DType.float32](n_index)
    var r_radius = ctx.enqueue_create_buffer[DType.float32](n_landmarks)
    var counts = ctx.enqueue_create_buffer[DType.int32](n_landmarks)
    var out_inds = ctx.enqueue_create_buffer[DType.int32](n_queries * k)
    var out_dists = ctx.enqueue_create_buffer[DType.float32](n_queries * k)
    var dist_count = ctx.enqueue_create_buffer[DType.int32](n_queries)
    ctx.synchronize()
    # (lane w1144) both, and the two answers below, host words or a hand-off slot's (core/fold_x_device.mojo)
    fold_x_fill(ctx, x, Int(index_ptr), n_index * n_features)
    fold_x_fill(ctx, queries, Int(queries_ptr), n_queries * n_features)
    ctx.synchronize()

    rbc_build_index(
        ctx,
        x,
        r,
        x_reordered,
        landmark_ids,
        slot_cols,
        slot_dists,
        nearest,
        nearest_dist,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        counts,
        n_index,
        n_features,
        n_landmarks,
        UInt64(12345),
        metric,
        metric_arg,
    )
    rbc_knn_query(
        ctx,
        x_reordered,
        queries,
        r,
        r_indptr,
        r_1nn_cols,
        r_1nn_dists,
        r_radius,
        out_inds,
        out_dists,
        dist_count,
        n_queries,
        n_features,
        n_landmarks,
        k,
        metric,
        metric_arg,
    )
    if Int(out_idx_ptr) < 0:
        # (an unfilled place holds -1, the largest word unsigned: the member's test of its host numbers, made here)
        var filled = out_inds.create_sub_buffer[DType.uint32](0, n_queries * k)
        try:
            device_check_index_range(ctx, filled, n_queries * k, n_index)
        except error:
            if String(error).find("neighbor index outside") < 0:
                raise error^
            raise Error("RuntimeError: RBC returned an unfilled neighbor slot")  # (`neighbor_filled_admit`'s words)
        fold_x_store_into(ctx, Int(out_idx_ptr), out_inds, n_queries * k)
        _ = filled^
    else:
        ctx.enqueue_copy(dst_ptr=out_idx_ptr, src_buf=out_inds)
    if Int(out_dist_ptr) < 0:
        fold_x_store_into(ctx, Int(out_dist_ptr), out_dists, n_queries * k)
    elif Int(out_dist_ptr) != 0:
        # a NULL `out_dist_ptr`: kneighbors(return_distance=False), whose RESULT holds no distances: not downloaded
        ctx.enqueue_copy(dst_ptr=out_dist_ptr, src_buf=out_dists)
    ctx.synchronize()

    # lane cgr4-download-loop: the distance count folds on the device (exact)
    var total = Int(device_sum_i32(ctx, dist_count, n_queries))

    _ = x^
    _ = queries^
    _ = r^
    _ = x_reordered^
    _ = landmark_ids^
    _ = slot_cols^
    _ = slot_dists^
    _ = nearest^
    _ = nearest_dist^
    _ = r_indptr^
    _ = r_1nn_cols^
    _ = r_1nn_dists^
    _ = r_radius^
    _ = counts^
    _ = out_inds^
    _ = out_dists^
    _ = dist_count^
    return total


# Neighbours found beforehand: a tree's or a fingerprint search's on the host, or the merged answer of a search over
# several parts, on the device. These entries reuse the original vote bodies; no new floating-point fold.
def _validate_neighbors(idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
                       n_index: Int, n_queries: Int, k: Int,
                       n_outputs: Int, weights: Int) raises:
    if n_index < 1 or n_queries < 1 or k < 1 or k > n_index or n_outputs < 1:
        raise Error("precomputed neighbors: invalid shape")
    if weights != WEIGHTS_UNIFORM and weights != WEIGHTS_DISTANCE:
        raise Error("precomputed neighbors: unsupported weights")
    # cpu3-neighbors: the index bounds check runs on the device after the
    # upload (`device_check_index_range`), not as a host walk here.


def knn_classifier_from_neighbors(
    ctx: DeviceContext, dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    n_index: Int, n_queries: Int, k: Int,
    y_ptr: MutPointer[Int32, MutUntrackedOrigin], n_outputs: Int,
    n_classes: List[Int], out_labels_ptr: MutPointer[Int32, MutUntrackedOrigin],
    out_proba_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_uniq_ptr: MutPointer[Int32, MutUntrackedOrigin], want_proba: Bool,
    weights: Int, dist_there: Int = 0, idx_there: Int = 0,
) raises:
    """`dist_there`, `idx_there` (lane w1139), when not 0: the DEVICE addresses on `ctx` of the merged neighbours of a
    search over several parts, read where they lie; the two host arrays are then not read."""
    _validate_neighbors(idx_ptr, n_index, n_queries, k, n_outputs, weights)
    if len(n_classes) != n_outputs:
        raise Error("precomputed neighbors: class-count shape mismatch")
    for c in range(len(n_classes)):  # small-loop(n_classes: one count per target column): shape check, no data
        if n_classes[c] < 1:
            raise Error("precomputed neighbors: class counts must be positive")
    var trace = IdentityTrace()
    var retained = List[DeviceBuffer[DType.uint32]]()
    var indices = _neighbor_rows(ctx, idx_ptr, n_queries * k, idx_there)
    device_check_index_range(ctx, indices, n_queries * k, n_index)
    retained.append(indices^)
    _knn_classifier_vote(ctx, trace, retained, dist_ptr, n_index, n_queries, k,
        y_ptr, n_outputs, n_classes, out_labels_ptr, out_proba_ptr,
        out_uniq_ptr, want_proba, weights == WEIGHTS_DISTANCE, dist_there=dist_there)


def knn_regressor_from_neighbors(
    ctx: DeviceContext, dist_ptr: MutPointer[Float32, MutUntrackedOrigin],
    idx_ptr: MutPointer[UInt32, MutUntrackedOrigin],
    n_index: Int, n_queries: Int, k: Int,
    y_ptr: MutPointer[Float32, MutUntrackedOrigin], n_outputs: Int,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin], weights: Int,
    dist_there: Int = 0, idx_there: Int = 0,
) raises:
    """`dist_there`, `idx_there`: `knn_classifier_from_neighbors`'."""
    _validate_neighbors(idx_ptr, n_index, n_queries, k, n_outputs, weights)
    var trace = IdentityTrace()
    _knn_regressor_vote(ctx, trace, dist_ptr, idx_ptr, n_index, n_queries, k,
                        y_ptr, n_outputs, out_ptr, weights == WEIGHTS_DISTANCE,
                        check_index_range=True, dist_there=dist_there, idx_there=idx_there)
