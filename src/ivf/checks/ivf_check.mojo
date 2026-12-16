# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The IVF-FLAT gates.

    tools/with_build_lock.sh     pixi run mojo run -I . ivf/checks/ivf_check.mojo
    tools/with_identical_mode.sh pixi run mojo run -I . ivf/checks/ivf_check.mojo

Every check prints the mode this binary COMPILED in. Under `IDENTICAL` the
device-vs-oracle and device-vs-brute-force comparisons are ASSERTIONS (the
distances come from `pinned_distance_tile.mojo`, one thread per cell, and
the selection from the composite-key selector, so a host replay is the same
arithmetic in the same order). Under `FAST` those same comparisons are
REPORTS: the distances are MAX's matmul, whose tile shape and k-split are
per-shape and per-vendor, and the selector is RAFT's, whose tie back-fill
is an atomic arrival order. Everything structural -- the refusals, the
permutation invariants, the carry, the empty list, the tie rules, the card
-- asserts in BOTH modes, because none of it is a float question.

CHECKS, in the order `main` runs them

  check_nprobe_equals_nlists_is_brute_force   THE HEADLINE, and the first
                                              one written. n_probe ==
                                              n_lists against
                                              the selected IVF arithmetic's
                                              exhaustive reference, distances AND
                                              indices, bit for bit
  check_ivf_refusals                          IVF-PQ, HNSW, CAGRA, an
                                              unsupported metric, n_probe >
                                              n_lists, n_lists > n_rows,
                                              non-finite input, the three
                                              unimplemented index_params, and
                                              k > SELECT_BLOCK: each
                                              RAISES BY NAME
  check_list_layout_and_index_carry           the layout is a PERMUTATION
                                              and the carry survives it;
                                              SABOTAGED with the within-
                                              list position
  check_empty_list                            a list that comes out empty
                                              corrupts nothing; SABOTAGED
                                              with a chunk scan that counts
                                              it as one
  check_assignment_ties                       an exactly equidistant point
                                              goes to the LOWER list id,
                                              and reversing the centroid
                                              order does not move which
                                              list it is; the same rule on
                                              the coarse probe side,
                                              SABOTAGED
  check_quantizer_is_reproducible             HAZARD 2: the centroid set is
                                              the same bytes twice before
                                              any search result is called
                                              reproducible
  check_search_vs_oracle                      per query, per neighbour, bit
                                              for bit under IDENTICAL, on
                                              the hashed, duplicate and
                                              signed-zero fixtures
  check_recall_is_reported                    recall at several n_probes,
                                              printed as a REPORT
  check_launch_invariance                     two threads-per-block
                                              choices, a padded workspace,
                                              and one query alone versus
                                              inside a batch
  check_card_is_emitted                       the sixteen stages, and two
                                              runs record-identical
  check_l2_sqrt_is_the_root_of_l2             L2SqrtExpanded, SEARCHED: the
                                              build's centre norms squared,
                                              the same index searched under
                                              both metrics giving the same
                                              ids and the root of the
                                              squared distances, brute force
                                              at n_probe == n_lists, the
                                              oracle at n_probe < n_lists,
                                              and its own card
                                              (ivf_check.sqrt.card.*)

SABOTAGES: `ivf/checks/sabotage_layout.mojo` carries five arms and
`hierarchy/checks/sabotage_tile.mojo::sabotage_distance_tile_kernel` is
IMPORTED for the sixth rather than copied a third time. The table of what
each one did belongs in `ivf/README.md` and is filled in by whoever RUNS
this file. The five layout arms were driven on the Apple M4 on 2026-08-25;
their per-arm output is not yet transcribed into that table, and a sabotage
table written from expectation instead of from output is the exact thing
`[[reached-but-inert]]` is about.
"""

from std.memory import bitcast

from max.gpu.host import DeviceBuffer, DeviceContext

from cluster.impl.kmeans import predict
from cluster.impl.kmeans_params import (
    INIT_KMEANS_PLUS_PLUS,
    KMeansParams,
    METRIC_L2_EXPANDED,
    METRIC_L2_SQRT_EXPANDED,
)
from core.identity_trace import IdentityTrace, first_divergence, read_trace_lines
from ivf.checks.ivf_fixture import (
    ivf_duplicate_fixture,
    ivf_equidistant_centers,
    ivf_equidistant_centers_reversed,
    ivf_equidistant_points,
    ivf_index_fixture,
    ivf_planted_centers,
    ivf_planted_labels,
    ivf_query_fixture,
    ivf_query_source_row,
    ivf_signed_zero_fixture,
)
from ivf.checks.ivf_oracle import (
    OracleSearchResult,
    oracle_brute_force,
    oracle_direct_distance,
    oracle_expanded_distance,
    oracle_scan_distance,
    oracle_ivf_search,
    oracle_row_norms,
    oracle_select_k,
    recall_against,
    reference_assignment_f64,
    reference_distance_f64,
    reference_nearest_f64,
)
from core.classical_identical_controls.graph_controls import IVF_DIRECT_DISTANCE, KNN_DIRECT_DISTANCE
from ivf.checks.list_layout import (
    ListLayout,
    build_list_layout,
    extend_list_layout,
    gather_candidate_indices,
    merge_probed_lists,
)
from ivf.checks.sabotage_layout import (
    IVF_SAB_CARRY_POSITION,
    IVF_SAB_EMPTY_COUNTS_ONE,
    IVF_SAB_LIST_ARRIVAL_ORDER,
    IVF_SAB_MERGE_PROBE_ORDER,
    IVF_SAB_PROBE_TIE_HIGH,
    sabotage_build_list_layout,
    sabotage_calc_chunk_indices,
    sabotage_gather_candidate_indices,
    sabotage_merge_probed_lists,
    sabotage_name,
    sabotage_sort_probe_slots,
)
from ivf.impl.neighbors.ivf_common import calc_chunk_indices
from ivf.host.ivf_host import IvfHostIndex, host_ivf_search, host_pinned_distance
from ivf.impl.neighbors.ivf_flat.ivf_flat_build import (
    compute_row_norms,
    download_f32,
    ivf_flat_build,
    upload_f32,
)
from ivf.impl.neighbors.ivf_flat.ivf_flat_index import (
    METRIC_COSINE_EXPANDED,
    IvfFlatIndex,
    IvfFlatIndexParams,
    IvfFlatSearchParams,
    ivf_metric_from_name,
    ivf_index_params_validate,
    ivf_refuse_algorithm,
    ivf_search_params_validate,
    ivf_validate_data,
)
from ivf.impl.neighbors.ivf_flat.ivf_flat_search import (
    IVF_EXPAND_TPB,
    IvfSearchResult,
    ivf_flat_search_traced,
    sort_slots_by_distance_then_index,
)
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_sqrt,
    numeric_mode_name,
)
from neighbors.estimator import knn_search
from neighbors.checks.pinned_distance_tile import PINNED_TILE_TPB
from neighbors.impl.matrix.detail.select_radix import SELECT_BLOCK
from neighbors.impl.detail.knn_brute_force import KNN_METHOD_TILED
from checks.native_tests.kit import download_host_into


from checks.mode_policy import KERNEL_FORM_IDENTICAL as IDENTICAL

comptime N_ROWS = 320
"""Larger than SELECT_BLOCK so k257 reaches selection after candidate-count
validation. IDENTICAL now admits it; the other modes retain the256 cap.
The separate ivf_large_k_check uses1057 rows to qualify1024 and its bound."""

comptime N_QUERIES = 24
comptime DIM = 6
comptime N_LISTS = 6
comptime K = 5

comptime SCRATCH = "/tmp"
"""Where the per-check cards go. `/tmp` so the check runs on any box."""


def _mode_name() -> String:
    """The build's tier, from `numeric_mode_name()`."""
    return numeric_mode_name()


def _hex32(v: Float32) -> String:
    comptime DIGITS = "0123456789abcdef"
    var u = bitcast[DType.uint32](v)
    var out = String("0x")
    for i in range(8):
        var nib = Int((u >> UInt32(28 - 4 * i)) & UInt32(0xF))
        out += String(DIGITS[byte=nib])
    return out


@always_inline
def _same_bits(a: Float32, b: Float32) -> Bool:
    """Bitwise equality, which is NOT `a == b`: `+0.0 == -0.0` compares
    true and this lane has a fixture built out of that pair (row 39)."""
    return bitcast[DType.uint32](a) == bitcast[DType.uint32](b)


def _build_index(
    ctx: DeviceContext,
    x: List[Float32],
    n_rows: Int,
    dim: Int,
    n_lists: Int,
    seed: UInt64,
    metric: Int = METRIC_L2_EXPANDED,
) raises -> IvfFlatIndex:
    """A real fitted index, with the trace explicitly OFF.

    `IdentityTrace.disabled()` and not `IdentityTrace()`: a check whose
    behaviour depends on whether the operator happens to have
    `MOJOLEARN_IDENTITY_TRACE` exported is a check that passes or fails for
    reasons outside itself. `core/identity_trace.mojo` says exactly that
    where it defines `disabled()`.
    """
    var params = IvfFlatIndexParams.default()
    params.n_lists = n_lists
    params.kmeans_n_iters = 20
    params.kmeans_trainset_fraction = Float64(1.0)
    params.metric = metric
    params.seed = seed
    var trace = IdentityTrace.disabled()
    return ivf_flat_build(ctx, trace, params, x, n_rows, dim)


def _plant_index(
    ctx: DeviceContext,
    x: List[Float32],
    labels: List[UInt32],
    centers: List[Float32],
    n_rows: Int,
    dim: Int,
    n_lists: Int,
    metric: Int = METRIC_L2_EXPANDED,
) raises -> IvfFlatIndex:
    """An index whose LAYOUT is planted rather than fitted.

    For the degenerate cases the quantizer cannot be relied on to produce
    -- an empty list, a chosen carry -- because a check that only runs when
    k-means happens to cooperate cannot state that it ran. The centres are
    still real centres and the centre norms still come off
    `core/row_norms.mojo`, so the search path below is the shipped one.
    """
    var layout = build_list_layout(labels, x, n_rows, dim, n_lists)
    var dc = upload_f32(ctx, centers)
    var dn = ctx.enqueue_create_buffer[DType.float32](n_lists)
    ctx.synchronize()
    compute_row_norms(ctx, dc, dn, n_lists, dim)
    ctx.synchronize()
    var norms = download_f32(ctx, dn, n_lists)
    _ = dc^
    _ = dn^
    return IvfFlatIndex(
        n_lists,
        dim,
        n_rows,
        metric,
        centers.copy(),
        norms^,
        layout.offsets.copy(),
        layout.list_indices.copy(),
        layout.list_data.copy(),
        labels.copy(),
    )


def _search(
    ctx: DeviceContext,
    index: IvfFlatIndex,
    queries: List[Float32],
    n_queries: Int,
    k: Int,
    n_probes: Int,
    tile_tpb: Int = PINNED_TILE_TPB,
    expand_tpb: Int = IVF_EXPAND_TPB,
) raises -> IvfSearchResult:
    var sp = IvfFlatSearchParams(n_probes)
    var trace = IdentityTrace.disabled()
    return ivf_flat_search_traced(
        ctx, trace, index, sp, queries, n_queries, k, tile_tpb, expand_tpb
    )


def _knn_reference(
    ctx: DeviceContext,
    x: List[Float32],
    n_rows: Int,
    queries: List[Float32],
    n_queries: Int,
    dim: Int,
    k: Int,
) raises -> OracleSearchResult:
    """`neighbors/estimator.mojo::knn_search`, THE TILED ARM BY NAME.

    Not `KNN_METHOD_AUTO`. Under `IDENTICAL` AUTO already pins to tiled
    (DEVIATION 509), but under `FAST` it chooses by shape, and a reference
    whose arm depends on how many queries this check happens to pass is a
    reference that tests a different thing in the two modes.
    `CONTRIBUTING.md` (Non-default paths): the harness names the kernel it ran.

    `return_sqrt=False` because the index under test carries
    `METRIC_L2_EXPANDED`, which is SQUARED distances on both sides.
    """
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n_rows * dim)
    var hq = ctx.enqueue_create_host_buffer[DType.float32](n_queries * dim)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    for i in range(n_rows * dim):
        hx.unsafe_ptr().unsafe_store(i, x[i])
    for i in range(n_queries * dim):
        hq.unsafe_ptr().unsafe_store(i, queries[i])

    var used_tile = knn_search(
        ctx,
        hx.unsafe_ptr(),
        n_rows,
        hq.unsafe_ptr(),
        n_queries,
        dim,
        k,
        hd.unsafe_ptr(),
        hi.unsafe_ptr(),
        False,
        n_queries,
        KNN_METHOD_TILED,
    )
    _ = used_tile

    var out_d = List[Float32]()
    var out_i = List[UInt32]()
    var counts = List[Int32]()
    for i in range(n_queries * k):
        out_d.append(hd.unsafe_ptr().unsafe_load(i))
        out_i.append(hi.unsafe_ptr().unsafe_load(i))
    for _ in range(n_queries):
        counts.append(Int32(n_rows))
    _ = hx^
    _ = hq^
    _ = hd^
    _ = hi^
    return OracleSearchResult(out_d^, out_i^, counts^)


def _all_lists_reference(
    ctx: DeviceContext, x: List[Float32], n_rows: Int,
    queries: List[Float32], n_queries: Int, dim: Int, k: Int,
) raises -> OracleSearchResult:
    # Preserve the native kNN cross-check whenever the arithmetic matches.
    # The policy declarations are both in
    # core/classical_identical_controls/graph_controls.mojo:
    # IVF_DIRECT_DISTANCE was promoted 2026-10-08; KNN_DIRECT_DISTANCE was
    # tombstoned False 2026-10-11. Their different folds do not promise equal
    # last bits. The default comparison therefore uses the independent
    # float32 IVF fold and selection sort, never a production distance helper.
    comptime if IDENTICAL and IVF_DIRECT_DISTANCE != KNN_DIRECT_DISTANCE:
        return oracle_brute_force(x, n_rows, queries, n_queries, dim, k, False)
    else:
        return _knn_reference(ctx, x, n_rows, queries, n_queries, dim, k)


def check_distance_oracle_policy() raises:
    """A cancellation fixture distinguishes the two arithmetic contracts."""
    var q: List[Float32] = [Float32(10000.0)]
    var x: List[Float32] = [Float32(10001.0)]
    var qn = oracle_row_norms(q, 1, 1, False)
    var xn = oracle_row_norms(x, 1, 1, False)
    var direct = oracle_direct_distance(q, 0, x, 0, 1, False)
    var expanded = oracle_expanded_distance(q, 0, x, 0, 1, qn[0], xn[0], False)
    var selected = oracle_scan_distance(q, 0, x, 0, 1, qn[0], xn[0], False)
    if not _same_bits(direct, Float32(1.0)) or not _same_bits(expanded, Float32(0.0)):
        raise Error("IVF oracle cancellation fixture failed its exact direct=1, expanded=0 answers")
    if reference_distance_f64(q, 0, x, 0, 1, False) != Float64(1.0):
        raise Error("IVF oracle cancellation fixture failed the independent float64 answer")
    var expected = Float32(1.0) if IVF_DIRECT_DISTANCE else Float32(0.0)
    if not _same_bits(selected, expected):
        raise Error("IVF oracle selected arithmetic differs from the compiled distance policy")


def check_host_distance_sabotage_reach() raises:
    """The reverse-feature negative control changes the selected fold's bits."""
    # These exactly representable inputs distinguish ascending and descending
    # addition; no host search/build mutation or post-result value flip can
    # accidentally satisfy this check. Ordinary results still match the
    # independent scalar oracle from ivf_oracle.mojo.
    var q: List[Float32] = [Float32(4096.0), Float32(1.0), Float32(1.0)]
    var y: List[Float32] = [Float32(0.0), Float32(0.0), Float32(0.0)]
    var expected = Float32(16777216.0)
    var reversed_expected = Float32(16777218.0)
    comptime if not IVF_DIRECT_DISTANCE:
        q[0] = Float32(8192.0)
        y[0] = Float32(2048.0)
        y[1] = Float32(1.0)
        y[2] = Float32(1.0)
        expected = Float32(37748736.0)
        reversed_expected = Float32(37748732.0)
    var qn = oracle_row_norms(q, 1, 3, False)
    var yn = oracle_row_norms(y, 1, 3, False)
    var ordinary = host_pinned_distance(q, 0, y, 0, 3, qn[0], yn[0], False)
    var reversed = host_pinned_distance(q, 0, y, 0, 3, qn[0], yn[0], True)
    var reference = oracle_scan_distance(q, 0, y, 0, 3, qn[0], yn[0], False)
    if not _same_bits(ordinary, expected) or not _same_bits(ordinary, reference):
        raise Error("IVF host ordinary distance differs from its exact fixture and independent oracle")
    if not _same_bits(reversed, reversed_expected) or _same_bits(ordinary, reversed):
        raise Error("IVF host descending negative control did not reach the selected distance policy")


# =====================================================================
# THE HEADLINE GATE. Written first, for the reason the brief gives: it is
# the strongest statement this lane can make, and everything else is a
# statement about how it is reached.
# =====================================================================


def check_nprobe_equals_nlists_is_brute_force() raises:
    """Every indexed row is scored; exact distance bits and original IDs
    equal an exhaustive reference using the selected IVF arithmetic.

    The default direct fold is replayed independently on the host, with a
    selection sort over (distance, original index). When IVF and kNN use
    the same distance policy, retain the native tiled-kNN comparison too.
    FAST retains its vendor-matmul report because shape can change its fold.
    """
    check_distance_oracle_policy()
    check_host_distance_sabotage_reach()
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 3)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 3)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(7))

    var got = _search(ctx, index, q, N_QUERIES, K, N_LISTS)
    var want = _all_lists_reference(ctx, x, N_ROWS, q, N_QUERIES, DIM, K)

    var moved_d = 0
    var moved_i = 0
    var first = String("")
    for i in range(N_QUERIES * K):
        if not _same_bits(got.distances[i], want.distances[i]):
            moved_d += 1
            if first == "":
                first = (
                    "slot " + String(i) + " ivf " + _hex32(got.distances[i])
                    + " vs brute " + _hex32(want.distances[i])
                )
        if got.indices[i] != want.indices[i]:
            moved_i += 1
            if first == "":
                first = (
                    "slot " + String(i) + " ivf idx "
                    + String(got.indices[i]) + " vs brute idx "
                    + String(want.indices[i])
                )
    for qi in range(N_QUERIES):
        if Int(got.n_candidates[qi]) != N_ROWS:
            raise Error(
                "check_nprobe_equals_nlists_is_brute_force: query "
                + String(qi)
                + " scored "
                + String(got.n_candidates[qi])
                + " candidates at n_probe == n_lists, expected the whole"
                " index ("
                + String(N_ROWS)
                + "). The reduction cannot hold if the candidate set is not"
                " the index."
            )

    comptime if IDENTICAL:
        if moved_d != 0 or moved_i != 0:
            raise Error(
                "check_nprobe_equals_nlists_is_brute_force FAILED: "
                + String(moved_d)
                + " distances and "
                + String(moved_i)
                + " indices differ from the exhaustive selected-policy reference at n_probe =="
                " n_lists. First: "
                + first
            )
        print(
            "check_nprobe_equals_nlists_is_brute_force OK [IDENTICAL]: "
            + String(N_QUERIES * K)
            + " slots, distances AND indices bit for bit against"
            " the exhaustive selected-policy reference; every query scored all "
            + String(N_ROWS)
            + " candidates"
        )
    else:
        print(
            "check_nprobe_equals_nlists_is_brute_force REPORT [FAST]: "
            + String(moved_d)
            + " of "
            + String(N_QUERIES * K)
            + " distances and "
            + String(moved_i)
            + " indices differ from the tiled brute force. A REPORT and not"
            " an assertion: the FAST distances come from MAX's matmul,"
            " called at m=1 here and m=n_queries there, and the FAST"
            " selector resolves a tie by atomic arrival."
        )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# REFUSALS
# =====================================================================


def check_ivf_refusals() raises:
    var refused = 0

    var algos: List[String] = [
        "ivf_pq", "hnsw", "cagra", "ivf_sq", "ivf_rabitq", "scann",
        "vamana", "nn_descent",
    ]
    for ai in range(len(algos)):
        var name = algos[ai].copy()
        var raised = False
        try:
            ivf_refuse_algorithm(name)
        except e:
            raised = True
            refused += 1
            print("  refused  algorithm=" + name + ": " + String(e))
        if not raised:
            raise Error(
                "check_ivf_refusals: algorithm '" + name + "' did NOT raise"
            )
    # ivf_flat itself must NOT raise, or the refusal list is a wall.
    ivf_refuse_algorithm(String("ivf_flat"))

    var metrics: List[String] = ["cosine", "inner_product", "hamming"]
    for mi in range(len(metrics)):
        var name = metrics[mi].copy()
        var raised = False
        try:
            _ = ivf_metric_from_name(name)
        except e:
            raised = True
            refused += 1
            print("  refused  metric=" + name + ": " + String(e))
        if not raised:
            raise Error(
                "check_ivf_refusals: metric '" + name + "' did NOT raise"
            )
    _ = ivf_metric_from_name(String("l2_expanded"))
    _ = ivf_metric_from_name(String("l2_sqrt_expanded"))

    # The index_params refusals, one per parameter, each from a params
    # struct that differs from the default in exactly one field.
    var base = IvfFlatIndexParams.default()
    base.n_lists = N_LISTS
    base.kmeans_trainset_fraction = Float64(1.0)

    var cases = List[String]()
    var params_list = List[IvfFlatIndexParams]()

    var p_metric = base
    p_metric.metric = METRIC_COSINE_EXPANDED
    cases.append(String("metric=CosineExpanded"))
    params_list.append(p_metric)

    var p_frac = base
    p_frac.kmeans_trainset_fraction = Float64(0.5)
    cases.append(String("kmeans_trainset_fraction=0.5 (DEVIATION 1781)"))
    params_list.append(p_frac)

    var p_adapt = base
    p_adapt.adaptive_centers = True
    cases.append(String("adaptive_centers=True"))
    params_list.append(p_adapt)

    var p_cons = base
    p_cons.conservative_memory_allocation = True
    cases.append(String("conservative_memory_allocation=True"))
    params_list.append(p_cons)

    var p_add = base
    p_add.add_data_on_build = False
    cases.append(String("add_data_on_build=False"))
    params_list.append(p_add)

    var p_lists = base
    p_lists.n_lists = N_ROWS + 1
    cases.append(String("n_lists > n_rows (their :404)"))
    params_list.append(p_lists)

    for i in range(len(cases)):
        var raised = False
        try:
            ivf_index_params_validate(params_list[i], N_ROWS, DIM)
        except e:
            raised = True
            refused += 1
            print("  refused  " + cases[i] + ": " + String(e))
        if not raised:
            raise Error(
                "check_ivf_refusals: " + cases[i] + " did NOT raise"
            )
    # and the default shape validates
    ivf_index_params_validate(base, N_ROWS, DIM)

    # n_probes: zero, and greater than n_lists (theirs CLAMPS, ours refuses)
    var probe_cases = List[Int]()
    probe_cases.append(0)
    probe_cases.append(N_LISTS + 1)
    for i in range(len(probe_cases)):
        var raised = False
        try:
            ivf_search_params_validate(
                IvfFlatSearchParams(probe_cases[i]), N_LISTS, N_QUERIES, K
            )
        except e:
            raised = True
            refused += 1
            print(
                "  refused  n_probes=" + String(probe_cases[i]) + ": "
                + String(e)
            )
        if not raised:
            raise Error(
                "check_ivf_refusals: n_probes=" + String(probe_cases[i])
                + " did NOT raise"
            )
    ivf_search_params_validate(
        IvfFlatSearchParams(N_LISTS), N_LISTS, N_QUERIES, K
    )

    # Non-finite and over-magnitude input.
    var bad = ivf_index_fixture(4, 2, 5)
    bad[3] = bitcast[DType.float32](UInt32(0x7FC00000))
    var raised_nan = False
    try:
        ivf_validate_data(bad, 4, 2, String("dataset"))
    except e:
        raised_nan = True
        refused += 1
        print("  refused  NaN in the dataset: " + String(e))
    if not raised_nan:
        raise Error("check_ivf_refusals: a NaN in the dataset did NOT raise")

    var big = ivf_index_fixture(4, 2, 5)
    big[1] = bitcast[DType.float32](UInt32(0x7F800000))
    var raised_inf = False
    try:
        ivf_validate_data(big, 4, 2, String("dataset"))
    except e:
        raised_inf = True
        refused += 1
        print("  refused  +inf in the dataset: " + String(e))
    if not raised_inf:
        raise Error("check_ivf_refusals: a +inf in the dataset did NOT raise")

    # Preserve the old selector-cap refusal outside IDENTICAL. In IDENTICAL
    # k257 is now supported and the dedicated large-k gate covers1024/1025.
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 5)
    var q = ivf_query_fixture(x, N_ROWS, 2, DIM, 5)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(1))
    var raised_k = False
    try:
        _ = _search(ctx, index, q, 2, SELECT_BLOCK + 1, N_LISTS)
    except e:
        raised_k = True
        refused += 1
        print(
            "  refused  k = SELECT_BLOCK + 1 = "
            + String(SELECT_BLOCK + 1)
            + ": "
            + String(e)
        )
    if raised_k == IDENTICAL:
        raise Error("check_ivf_refusals: k257 admission disagrees with numeric mode")

    # A probe set too small to supply k is no longer a refusal: it is
    # short-filled, and `check_short_fill` below plants and gates it.

    print(
        "check_ivf_refusals OK ["
        + _mode_name()
        + "]: "
        + String(refused)
        + " refusals by name; ivf_flat, both implemented metrics and the default"
        " parameter set all resolve"
    )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# THE LAYOUT AND THE CARRY
# =====================================================================


def check_list_layout_and_index_carry() raises:
    """The layout is a PERMUTATION, and the ORIGINAL index survives it.

    Three claims, then the sabotage.

      (a) `list_offsets` partitions `[0, n_rows)`: it ascends, starts at 0,
          ends at `n_rows`.
      (b) `list_indices` is a PERMUTATION of `[0, n_rows)` -- every row
          appears exactly once -- and it ASCENDS within every list
          (DEVIATION 1783).
      (c) `list_data[slot]` is `x[list_indices[slot]]` BIT FOR BIT. This is
          the carry: a permutation changes nothing only if the thing that
          travels with the row is the row's own name.

    THE SABOTAGE. `IVF_SAB_CARRY_POSITION` carries the WITHIN-LIST
    POSITION instead. The distances are untouched by it -- the same
    candidates are scored in the same order -- so the only thing that moves
    is WHICH ROWS THE ANSWER NAMES, which is why this bug survives a
    distance-based review. The check selects the same k candidates through
    the oracle and maps them through both carries; the two must disagree,
    and the good one must equal the fitted search's answer.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 9)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 9)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(11))

    # (a)
    if Int(index.list_offsets[0]) != 0:
        raise Error("check_list_layout_and_index_carry: offsets[0] != 0")
    if Int(index.list_offsets[N_LISTS]) != N_ROWS:
        raise Error(
            "check_list_layout_and_index_carry: offsets[n_lists] = "
            + String(index.list_offsets[N_LISTS])
            + ", expected n_rows = "
            + String(N_ROWS)
        )
    for l in range(N_LISTS):
        if index.list_offsets[l + 1] < index.list_offsets[l]:
            raise Error(
                "check_list_layout_and_index_carry: offsets descend at list"
                " " + String(l)
            )

    # (b)
    var seen = List[Int]()
    for _ in range(N_ROWS):
        seen.append(0)
    for s in range(N_ROWS):
        var orig = Int(index.list_indices[s])
        if orig < 0 or orig >= N_ROWS:
            raise Error(
                "check_list_layout_and_index_carry: slot "
                + String(s)
                + " carries "
                + String(orig)
            )
        seen[orig] += 1
    for r in range(N_ROWS):
        if seen[r] != 1:
            raise Error(
                "check_list_layout_and_index_carry: original row "
                + String(r)
                + " appears "
                + String(seen[r])
                + " times in the layout; it is not a permutation"
            )
    for l in range(N_LISTS):
        var s = Int(index.list_offsets[l]) + 1
        while s < Int(index.list_offsets[l + 1]):
            if index.list_indices[s] <= index.list_indices[s - 1]:
                raise Error(
                    "check_list_layout_and_index_carry: list "
                    + String(l)
                    + " does not ascend in the carried index at slot "
                    + String(s)
                    + " (DEVIATION 1783)"
                )
            s += 1

    # (c)
    for s in range(N_ROWS):
        var orig = Int(index.list_indices[s])
        for f in range(DIM):
            if not _same_bits(
                index.list_data[s * DIM + f], x[orig * DIM + f]
            ):
                raise Error(
                    "check_list_layout_and_index_carry: slot "
                    + String(s)
                    + " column "
                    + String(f)
                    + " does not carry row "
                    + String(orig)
                    + "'s bits"
                )

    # THE SABOTAGE, on one query's candidate set.
    var got = _search(ctx, index, q, N_QUERIES, K, 2)
    var layout = ListLayout(
        N_LISTS,
        N_ROWS,
        DIM,
        index.list_offsets.copy(),
        index.list_indices.copy(),
        index.list_data.copy(),
    )
    var qn = oracle_row_norms(q, N_QUERIES, DIM, False)
    var cn = oracle_row_norms(index.centers, N_LISTS, DIM, False)
    var ln = oracle_row_norms(index.list_data, N_ROWS, DIM, False)

    var crow = List[Float32]()
    var cids = List[UInt32]()
    for l in range(N_LISTS):
        crow.append(
            oracle_scan_distance(
                q, 0, index.centers, l, DIM, qn[0], cn[l], False
            )
        )
        cids.append(UInt32(l))
    var probes_sel = oracle_select_k(crow, cids, 2)
    var probe_ids = List[UInt32]()
    for p in range(2):
        probe_ids.append(cids[Int(probes_sel[p])])

    var slots = merge_probed_lists(layout, probe_ids, 2)
    var good = gather_candidate_indices(layout, slots)
    var bad = sabotage_gather_candidate_indices(
        layout, slots, IVF_SAB_CARRY_POSITION
    )

    var crow2 = List[Float32]()
    for c in range(len(slots)):
        crow2.append(
            oracle_scan_distance(
                q, 0, index.list_data, Int(slots[c]), DIM, qn[0],
                ln[Int(slots[c])], False,
            )
        )
    var sel = oracle_select_k(crow2, good, K)

    var differ = 0
    for i in range(K):
        if good[Int(sel[i])] != bad[Int(sel[i])]:
            differ += 1
    if differ == 0:
        raise Error(
            "check_list_layout_and_index_carry: the IVF_SAB_CARRY_POSITION"
            " sabotage did NOT move the answer on any of the "
            + String(K)
            + " selected slots. A sabotage that changes nothing proves the"
            " path is not reached ([[reached-but-inert]]); pick a fixture"
            " where a candidate's within-list position and its original"
            " index differ."
        )

    comptime if IDENTICAL:
        for i in range(K):
            if got.indices[i] != good[Int(sel[i])]:
                raise Error(
                    "check_list_layout_and_index_carry: slot "
                    + String(i)
                    + " of the device search names row "
                    + String(got.indices[i])
                    + " where the good carry names "
                    + String(good[Int(sel[i])])
                )

    print(
        "check_list_layout_and_index_carry OK ["
        + _mode_name()
        + "]: offsets partition "
        + String(N_ROWS)
        + " rows, the carry is a permutation and ascends within every list,"
        " list_data matches x[carry] bit for bit, and"
        " IVF_SAB_CARRY_POSITION moves "
        + String(differ)
        + " of "
        + String(K)
        + " returned identities"
    )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# THE DEGENERATE LIST
# =====================================================================


def check_short_fill() raises:
    """Their `kOutOfBoundsRecord` short-fill (`ivf_common.cuh:106-108`;
    lane ivf-short-fill, DEVIATION 1794 lifted), PLANTED so it is reached
    rather than hoped for. Row 0 sits alone in list 0, whose centre IS row
    0; every other row is in list 1, whose centre IS row 1. Query 0 IS row
    0 and query 1 IS row 1, so at n_probes = 1 query 0 probes list 0 and
    holds ONE candidate against k = K, and query 1 probes list 1 and holds
    N_ROWS - 1.

    Gated, under both implemented metrics:
      * the counts are (1, N_ROWS - 1);
      * query 0's slot 0 is row 0 and its slots 1 .. K-1 are exactly
        (+inf, 0xFFFFFFFF), on the device and in the host column;
      * device, host column and oracle agree slot for slot (bits under
        IDENTICAL; the pad slots in every mode);
      * query 1's answer inside the mixed call is its answer alone, so a
        query that has k candidates is untouched by a short sibling
        (bits under IDENTICAL; a report under FAST, whose batched scan and
        per-query path differ by ulps);
      * a partial-storage search still pads with zeros (the shard driver's
        contract), on the device and in the host column.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 5)
    var labels = List[UInt32]()
    labels.append(UInt32(0))
    for _ in range(N_ROWS - 1):
        labels.append(UInt32(1))
    var centers = List[Float32]()
    for f in range(DIM):
        centers.append(x[f])
    for f in range(DIM):
        centers.append(x[DIM + f])
    var q = List[Float32]()
    for f in range(DIM):
        q.append(x[f])
    for f in range(DIM):
        q.append(x[DIM + f])
    var q1 = List[Float32]()
    for f in range(DIM):
        q1.append(x[DIM + f])
    # THE CHECK REFUSES ITSELF IF THE COARSE SELECTION IS NOT FORCED.
    var d00 = reference_distance_f64(q, 0, centers, 0, DIM, False)
    var d01 = reference_distance_f64(q, 0, centers, 1, DIM, False)
    var d10 = reference_distance_f64(q, 1, centers, 0, DIM, False)
    var d11 = reference_distance_f64(q, 1, centers, 1, DIM, False)
    if d00 >= d01 or d11 >= d10:
        raise Error(
            "check_short_fill: the planted fixture does not force the probes ("
            + String(d00) + " vs " + String(d01) + ", " + String(d11) + " vs "
            + String(d10) + "), so the short-fill would not be reached"
        )
    var inf_bits = UInt32(0x7F800000)
    var oob = UInt32(0xFFFFFFFF)
    var metrics: List[Int] = [METRIC_L2_EXPANDED, METRIC_L2_SQRT_EXPANDED]
    var fast_moved = 0
    for mi in range(len(metrics)):
        var metric = metrics[mi]
        var is_sqrt = metric == METRIC_L2_SQRT_EXPANDED
        var index = _plant_index(ctx, x, labels, centers, N_ROWS, DIM, 2, metric)
        var got = _search(ctx, index, q, 2, K, 1)
        var alone = _search(ctx, index, q1, 1, K, 1)
        var host_index = IvfHostIndex(
            2, DIM, N_ROWS, metric, index.centers.copy(), index.center_norms.copy(),
            index.list_offsets.copy(), index.list_indices.copy(), index.list_data.copy(),
        )
        var host = host_ivf_search(host_index, q, 2, K, 1)
        var want = oracle_ivf_search(
            index.centers, 2, index.list_offsets, index.list_indices, index.list_data,
            N_ROWS, q, 2, DIM, K, 1, is_sqrt,
        )
        if (
            got.n_candidates[0] != 1 or got.n_candidates[1] != Int32(N_ROWS - 1)
            or host.n_candidates[0] != 1 or host.n_candidates[1] != Int32(N_ROWS - 1)
            or want.n_candidates[0] != 1
        ):
            raise Error(
                "check_short_fill: FAIL counts device (" + String(got.n_candidates[0]) + ", "
                + String(got.n_candidates[1]) + ") host (" + String(host.n_candidates[0]) + ", "
                + String(host.n_candidates[1]) + "), want (1, " + String(N_ROWS - 1) + ")"
            )
        if got.indices[0] != 0 or host.indices[0] != 0:
            raise Error(
                "check_short_fill: FAIL query 0 slot 0 is device " + String(got.indices[0])
                + " host " + String(host.indices[0]) + ", not row 0"
            )
        for i in range(1, K):
            if got.indices[i] != oob or host.indices[i] != oob or want.indices[i] != oob:
                raise Error("check_short_fill: FAIL query 0 slot " + String(i) + " id is not kOutOfBoundsRecord")
            if (
                got.distances[i].to_bits() != inf_bits or host.distances[i].to_bits() != inf_bits
                or want.distances[i].to_bits() != inf_bits
            ):
                raise Error(
                    "check_short_fill: FAIL query 0 slot " + String(i) + " distance "
                    + _hex32(got.distances[i]) + " (host " + _hex32(host.distances[i]) + ") is not +inf"
                )
        for i in range(2 * K):
            var moved = (
                not _same_bits(got.distances[i], host.distances[i]) or got.indices[i] != host.indices[i]
                or not _same_bits(got.distances[i], want.distances[i]) or got.indices[i] != want.indices[i]
            )
            comptime if IDENTICAL:
                if moved:
                    raise Error(
                        "check_short_fill: FAIL slot " + String(i) + " device (" + _hex32(got.distances[i])
                        + ", " + String(got.indices[i]) + ") host (" + _hex32(host.distances[i]) + ", "
                        + String(host.indices[i]) + ") oracle (" + _hex32(want.distances[i]) + ", "
                        + String(want.indices[i]) + ")"
                    )
            else:
                if moved:
                    fast_moved += 1
        for i in range(K):
            var moved1 = (
                not _same_bits(got.distances[K + i], alone.distances[i])
                or got.indices[K + i] != alone.indices[i]
            )
            comptime if IDENTICAL:
                if moved1:
                    raise Error(
                        "check_short_fill: FAIL query 1 slot " + String(i)
                        + " moved when a short query shared its call"
                    )
            else:
                if moved1:
                    fast_moved += 1
        # partial storage: the shard driver's zero padding is unchanged
        var sp = IvfFlatSearchParams(1)
        var trace = IdentityTrace.disabled()
        var part = ivf_flat_search_traced(
            ctx, trace, index, sp, q, 2, K, PINNED_TILE_TPB, IVF_EXPAND_TPB, True
        )
        var host_part = host_ivf_search(host_index, q, 2, K, 1, True)
        for i in range(1, K):
            if (
                part.indices[i] != 0 or part.distances[i].to_bits() != 0
                or host_part.indices[i] != 0 or host_part.distances[i].to_bits() != 0
            ):
                raise Error("check_short_fill: FAIL partial storage slot " + String(i) + " is not the zero padding")
        _ = index^
    comptime if IDENTICAL:
        print(
            "  OK check_short_fill: query 0 holds 1 of k = " + String(K)
            + ", slots 1.." + String(K - 1) + " (+inf, kOutOfBoundsRecord) on device, host and"
            " oracle, query 1 unmoved by its short sibling, partial storage zero-padded; both metrics"
        )
    else:
        print(
            "  OK check_short_fill: short-fill slots exact on device and host; REPORT "
            + String(fast_moved) + " real slots differ from host/oracle/alone under FAST"
        )
    # DEVIATION 1946: the context dies LAST
    _ = ctx^


def check_empty_list() raises:
    """An empty list corrupts nothing, and the sabotage shows it could.

    The layout is PLANTED (`ivf_planted_labels`) so the empty list is a
    fact of the fixture and not something k-means might or might not have
    produced. Every list is probed, so the empty one IS probed, and the
    answer must still be the whole index's brute force.

    THE SABOTAGE. `IVF_SAB_EMPTY_COUNTS_ONE` gives the empty list a size of
    one in the chunk scan, so `n_samples` overcounts and the selector is
    handed a row longer than the one the distance kernel filled. The check
    only compares the COUNTS, because the corrupted read is uninitialized
    memory and a check that asserted on its VALUE would be asserting on
    garbage.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 13)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 13)
    var labels = ivf_planted_labels(N_ROWS, N_LISTS, 2)
    var centers = ivf_planted_centers(N_LISTS, DIM, 13)
    var index = _plant_index(
        ctx, x, labels, centers, N_ROWS, DIM, N_LISTS
    )

    if index.list_size(2) != 0:
        raise Error(
            "check_empty_list: list 2 holds "
            + String(index.list_size(2))
            + " vectors; the fixture was supposed to leave it empty"
        )
    for l in range(N_LISTS):
        if l != 2 and index.list_size(l) == 0:
            raise Error(
                "check_empty_list: list "
                + String(l)
                + " is ALSO empty, so 'one empty list' is not what this"
                " fixture plants"
            )

    var got = _search(ctx, index, q, N_QUERIES, K, N_LISTS)
    var want = _all_lists_reference(ctx, x, N_ROWS, q, N_QUERIES, DIM, K)
    var moved = 0
    for i in range(N_QUERIES * K):
        if not _same_bits(got.distances[i], want.distances[i]):
            moved += 1
        if got.indices[i] != want.indices[i]:
            moved += 1
    for qi in range(N_QUERIES):
        if Int(got.n_candidates[qi]) != N_ROWS:
            raise Error(
                "check_empty_list: query "
                + String(qi)
                + " counted "
                + String(got.n_candidates[qi])
                + " candidates with an empty list among the probes;"
                " expected "
                + String(N_ROWS)
            )

    # The sabotage, on the chunk scan alone.
    var list_sizes = List[Int32]()
    for l in range(N_LISTS):
        list_sizes.append(Int32(index.list_size(l)))
    var all_lists = List[UInt32]()
    for l in range(N_LISTS):
        all_lists.append(UInt32(l))
    var good_chunks = calc_chunk_indices(list_sizes, all_lists, N_LISTS)
    var bad_chunks = sabotage_calc_chunk_indices(
        list_sizes, all_lists, N_LISTS, IVF_SAB_EMPTY_COUNTS_ONE
    )
    if Int(good_chunks[N_LISTS - 1]) != N_ROWS:
        raise Error(
            "check_empty_list: the chunk scan totalled "
            + String(good_chunks[N_LISTS - 1])
            + ", expected "
            + String(N_ROWS)
        )
    if Int(bad_chunks[N_LISTS - 1]) != N_ROWS + 1:
        raise Error(
            "check_empty_list: IVF_SAB_EMPTY_COUNTS_ONE did NOT overcount;"
            " it totalled "
            + String(bad_chunks[N_LISTS - 1])
            + " where the good scan gives "
            + String(N_ROWS)
            + ". A sabotage that changes nothing proves nothing."
        )

    comptime if IDENTICAL:
        if moved != 0:
            raise Error(
                "check_empty_list FAILED: "
                + String(moved)
                + " of "
                + String(2 * N_QUERIES * K)
                + " values moved against the brute force with one empty"
                " list probed"
            )
        print(
            "check_empty_list OK [IDENTICAL]: list 2 empty, all "
            + String(N_LISTS)
            + " probed, answer bit-identical to brute force;"
            " IVF_SAB_EMPTY_COUNTS_ONE overcounts to "
            + String(bad_chunks[N_LISTS - 1])
        )
    else:
        print(
            "check_empty_list OK [FAST]: list 2 empty, all "
            + String(N_LISTS)
            + " probed, candidate counts exact,"
            " IVF_SAB_EMPTY_COUNTS_ONE overcounts to "
            + String(bad_chunks[N_LISTS - 1])
            + "; the "
            + String(moved)
            + " value differences against brute force are a REPORT under"
            " FAST (see check_nprobe_equals_nlists_is_brute_force)"
        )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# THE TIE RULES
# =====================================================================


def check_assignment_ties() raises:
    """An exactly equidistant point goes to the LOWER LIST ID, on both
    sides of the algorithm, and reversing the centroid order proves the
    rule reads the ID.

    PART 1, THE ASSIGNMENT (hazard 1, DEVIATION 1789). The fixture's point
    is exactly equidistant from the two centres -- every coordinate a power
    of two, so the two distances are EQUAL IN FLOAT and the check refuses
    itself if the Float64 reference says otherwise. `cluster/`'s
    `predict` must label it 0. With the centres REVERSED the geometry is
    unchanged and the ids have swapped, so a rule that reads the id still
    says 0 (now naming the other centre) while a rule that reads arrival
    order, a pointer or the fold shape has no reason to.

    THE TIE RULE IS NOT IMPLEMENTED HERE. It is `raft::argmin_op`'s
    `(value, key)` order, carried by `cluster/impl/distance/
    fused_distance_nn/simt_kernel.mojo:537`, and this check GATES it. If it
    ever fails, the defect is in `cluster/` and this lane's index is what
    noticed.

    PART 2, THE PROBE ORDER (DEVIATION 1788). The same tie on the query
    side: a query equidistant from two centroids must probe the lower list
    first, which comes from the coarse selector's composite key rather than
    from an argmin. SABOTAGED with `sabotage_sort_probe_slots`, whose only
    difference is `>=` where the real sort has `<=`.
    """
    var ctx = DeviceContext()
    var d = 4
    var n = 8
    var centers = ivf_equidistant_centers(d)
    var rev = ivf_equidistant_centers_reversed(d)
    var pts = ivf_equidistant_points(n, d, 0)

    # THE CHECK REFUSES ITSELF IF THE TIE IS NOT A TIE.
    var d0 = reference_distance_f64(pts, 0, centers, 0, d, False)
    var d1 = reference_distance_f64(pts, 0, centers, 1, d, False)
    if d0 != d1:
        raise Error(
            "check_assignment_ties: the fixture is not a tie ("
            + String(d0)
            + " vs "
            + String(d1)
            + "). Every gate below would be testing the non-tie path."
        )

    var ref_labels = reference_assignment_f64(pts, n, centers, 2, d)
    for r in range(n):
        if ref_labels[r] != UInt32(0):
            raise Error(
                "check_assignment_ties: the Float64 reference put an exactly"
                " equidistant point in list "
                + String(ref_labels[r])
                + ", not 0. The reference's own tie rule is wrong."
            )

    var got_fwd = _device_assignment(ctx, pts, n, centers, 2, d)
    var got_rev = _device_assignment(ctx, pts, n, rev, 2, d)
    for r in range(n):
        if got_fwd[r] != UInt32(0):
            raise Error(
                "check_assignment_ties FAILED: device assignment put row "
                + String(r)
                + " in list "
                + String(got_fwd[r])
                + ", not the LOWER id 0 (IDENTITY_PATHS row 22,"
                " simt_kernel.mojo:537)"
            )
        if got_rev[r] != UInt32(0):
            raise Error(
                "check_assignment_ties FAILED: with the centroids REVERSED,"
                " row "
                + String(r)
                + " went to list "
                + String(got_rev[r])
                + ". The rule must still name the lower id, which now names"
                " the other centre."
            )

    # PART 2: the probe order.
    var probe_d = List[Float32]()
    var probe_i = List[UInt32]()
    probe_d.append(Float32(1.25))
    probe_d.append(Float32(1.25))
    probe_i.append(UInt32(0))
    probe_i.append(UInt32(1))
    var good_d = probe_d.copy()
    var good_i = probe_i.copy()
    sort_slots_by_distance_then_index(good_d, good_i, 0, 2)
    var bad_d = probe_d.copy()
    var bad_i = probe_i.copy()
    sabotage_sort_probe_slots(bad_d, bad_i, 0, 2)
    if good_i[0] != UInt32(0):
        raise Error(
            "check_assignment_ties FAILED: the probe order broke a tie"
            " toward list " + String(good_i[0]) + ", not the lower id 0"
        )
    if bad_i[0] != UInt32(1):
        raise Error(
            "check_assignment_ties: IVF_SAB_PROBE_TIE_HIGH did NOT move the"
            " probe order; a sabotage that changes nothing proves nothing"
        )

    print(
        "check_assignment_ties OK ["
        + _mode_name()
        + "]: "
        + String(n)
        + " exactly equidistant points to list 0 in both centroid orders;"
        " the probe tie goes to the lower id and "
        + sabotage_name(IVF_SAB_PROBE_TIE_HIGH)
        + " flips it"
    )


def _device_assignment(
    ctx: DeviceContext,
    x: List[Float32],
    n_rows: Int,
    centers: List[Float32],
    n_lists: Int,
    dim: Int,
) raises -> List[UInt32]:
    """`cluster/impl/kmeans.mojo::predict` against given centres.

    The build's assignment step, called directly so the tie question can be
    asked without a k-means fit in the way. `x_norm` is computed here for
    the reason `cluster/estimator.mojo` records: `predict` does not compute
    it and passing it uninitialized MERGES CLUSTERS.
    """
    var kp = KMeansParams.default()
    kp.n_clusters = n_lists
    kp.init = INIT_KMEANS_PLUS_PLUS
    kp.metric = METRIC_L2_EXPANDED
    var dx = upload_f32(ctx, x)
    var dc = upload_f32(ctx, centers)
    var dl = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var dn = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var dmin = ctx.enqueue_create_buffer[DType.float32](n_rows)
    ctx.synchronize()
    compute_row_norms(ctx, dx, dn, n_rows, dim)
    ctx.synchronize()
    predict(ctx, dx, dn, dc, dl, dmin, kp, n_rows, dim)
    ctx.synchronize()
    var host = ctx.enqueue_create_host_buffer[DType.uint32](n_rows)
    download_host_into[DType.uint32](ctx, dl, host)
    ctx.synchronize()
    var out = List[UInt32]()
    for r in range(n_rows):
        out.append(host.unsafe_ptr().unsafe_load(r))
    _ = dx^
    _ = dc^
    _ = dl^
    _ = dn^
    _ = dmin^
    return out^


# =====================================================================
# HAZARD 2: THE CENTROIDS BEFORE ANYTHING DOWNSTREAM
# =====================================================================


def check_quantizer_is_reproducible() raises:
    """The centroid set is the same bytes twice, BEFORE any search result
    is called reproducible.

    HAZARD 2, and the order of these two claims is the whole point. List
    membership is a NUMERIC decision -- which vectors are in a list is
    which vectors the top-k sums over -- so the search result inherits
    every property the centroid set has and none it does not. A lane that
    gated its search and not its quantizer would be claiming
    reproducibility for a computation whose first stage it never looked at.

    WHAT THIS DOES AND DOES NOT ESTABLISH. It is TWO RUNS ON ONE DEVICE, in
    ONE process, in ONE mode. It cannot see contraction (IDENTITY_PATHS row
    9), the denormal policy (row 10) or the device transcendentals (row
    12), because those need a second backend. The cross-vendor statement
    for this k-means is `IDENTITY_PATHS.md`'s -- Apple, NVIDIA and
    AMD produce one distinct answer under IDENTICAL -- and this lane
    inherits exactly that and no more.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 17)
    var a = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(23))
    var b = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(23))

    var moved = 0
    for i in range(N_LISTS * DIM):
        if not _same_bits(a.centers[i], b.centers[i]):
            moved += 1
    var norm_moved = 0
    for l in range(N_LISTS):
        if not _same_bits(a.center_norms[l], b.center_norms[l]):
            norm_moved += 1
    var label_moved = 0
    for r in range(N_ROWS):
        if a.labels[r] != b.labels[r]:
            label_moved += 1
    var layout_moved = 0
    for s in range(N_ROWS):
        if a.list_indices[s] != b.list_indices[s]:
            layout_moved += 1

    if moved != 0 or norm_moved != 0 or label_moved != 0 or layout_moved != 0:
        raise Error(
            "check_quantizer_is_reproducible FAILED: two builds of one"
            " dataset at one seed differ -- "
            + String(moved)
            + " centroid values, "
            + String(norm_moved)
            + " centroid norms, "
            + String(label_moved)
            + " labels, "
            + String(layout_moved)
            + " layout slots. Nothing downstream of this can be called"
            " reproducible."
        )
    print(
        "check_quantizer_is_reproducible OK ["
        + _mode_name()
        + "]: two builds, same "
        + String(N_LISTS * DIM)
        + " centroid bytes, same "
        + String(N_LISTS)
        + " norms, same "
        + String(N_ROWS)
        + " labels and layout slots. ONE DEVICE, ONE PROCESS: rows 9, 10"
        " and 12 cannot fail this and E1 is not shortened by it."
    )
    _ = a^
    _ = b^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# THE ORACLE
# =====================================================================


def check_search_vs_oracle() raises:
    """Per query, per neighbour, bit for bit under IDENTICAL.

    Three fixtures, because the tie class is the interesting one and the
    hashed fixture does not reach it:

      hashed      no exact ties; the plain path
      duplicate   every distance attained by THREE original indices, so the
                  key's index half decides every slot
      signedzero  rows differing ONLY in the sign of a zero -- numerically
                  identical points that no distance comparison can order
                  (IDENTITY_PATHS row 39)

    The known-by-construction claim rides along: every EVEN query row is an
    exact copy of an index row, so that row must be its own first
    neighbour, and the Float64 reference says which row that is
    independently of any of this lane's arithmetic.
    """
    var ctx = DeviceContext()
    var names: List[String] = ["hashed", "duplicate", "signedzero"]
    var total_slots = 0
    var total_moved = 0

    for fi in range(3):
        var x: List[Float32]
        if fi == 0:
            x = ivf_index_fixture(N_ROWS, DIM, 29)
        elif fi == 1:
            x = ivf_duplicate_fixture(N_ROWS, DIM, 29)
        else:
            x = ivf_signed_zero_fixture(N_ROWS, DIM, 29)
        var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 29)
        var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(31))
        var n_probes = 3
        var got = _search(ctx, index, q, N_QUERIES, K, n_probes)
        var want = oracle_ivf_search(
            index.centers,
            N_LISTS,
            index.list_offsets,
            index.list_indices,
            index.list_data,
            N_ROWS,
            q,
            N_QUERIES,
            DIM,
            K,
            n_probes,
            False,
        )
        var moved = 0
        var first = String("")
        for i in range(N_QUERIES * K):
            var bad = False
            if not _same_bits(got.distances[i], want.distances[i]):
                bad = True
            if got.indices[i] != want.indices[i]:
                bad = True
            if bad:
                moved += 1
                if first == "":
                    first = (
                        "slot " + String(i) + " device ("
                        + _hex32(got.distances[i]) + ", "
                        + String(got.indices[i]) + ") oracle ("
                        + _hex32(want.distances[i]) + ", "
                        + String(want.indices[i]) + ")"
                    )
        for qi in range(N_QUERIES):
            if got.n_candidates[qi] != want.n_candidates[qi]:
                raise Error(
                    "check_search_vs_oracle ["
                    + names[fi]
                    + "]: query "
                    + String(qi)
                    + " scored "
                    + String(got.n_candidates[qi])
                    + " candidates, the oracle "
                    + String(want.n_candidates[qi])
                    + ". The two probe sets differ, which is a coarse-"
                    "selection difference and not a distance one."
                )
        total_slots += N_QUERIES * K
        total_moved += moved

        # THE KNOWN-BY-CONSTRUCTION CLAIM, from Float64 and from the
        # fixture's own expression, on the fixture that has no duplicates.
        if fi == 0:
            var truth = reference_nearest_f64(
                x, N_ROWS, q, N_QUERIES, DIM, 1, False
            )
            var wrong = 0
            for qi in range(N_QUERIES):
                var src = ivf_query_source_row(qi, N_ROWS)
                if src < 0:
                    continue
                if Int(truth[qi]) != src:
                    raise Error(
                        "check_search_vs_oracle: the Float64 reference says"
                        " query "
                        + String(qi)
                        + "'s nearest row is "
                        + String(truth[qi])
                        + ", the fixture built it as a copy of row "
                        + String(src)
                        + ". The fixture and the reference disagree."
                    )
                if Int(got.indices[qi * K]) != src:
                    wrong += 1
            if wrong != 0:
                print(
                    "  NOTE ["
                    + names[fi]
                    + "]: "
                    + String(wrong)
                    + " of the copied queries did not return their own row"
                    " first at n_probes="
                    + String(n_probes)
                    + ". That is IVF being APPROXIMATE -- the query's own"
                    " list was not probed -- and it is a REPORT, not a"
                    " failure. check_recall_is_reported is where it belongs."
                )

        comptime if IDENTICAL:
            if moved != 0:
                raise Error(
                    "check_search_vs_oracle FAILED ["
                    + names[fi]
                    + "]: "
                    + String(moved)
                    + " of "
                    + String(N_QUERIES * K)
                    + " slots differ from the serial float32 oracle. First: "
                    + first
                )
        _ = index^

        # DEVIATION 1946: the context dies LAST, after every value built on it.
        # Mojo frees at LAST USE, so without this the buffer releases above run
        # against a context that is already gone. On sm_89 the next GPU call in
        # the process then never returns (GPU idle, host threads in futex wait);
        # Apple and AMD do not show it, which is how it stayed latent here.
        _ = ctx^

    comptime if IDENTICAL:
        print(
            "check_search_vs_oracle OK [IDENTICAL]: "
            + String(total_slots)
            + " slots over hashed / duplicate / signed-zero fixtures, every"
            " distance AND index bit for bit against the serial oracle"
        )
    else:
        print(
            "check_search_vs_oracle REPORT [FAST]: "
            + String(total_moved)
            + " of "
            + String(total_slots)
            + " slots differ from the serial oracle. A REPORT: under FAST"
            " the distances are MAX's matmul and the selector resolves a"
            " tie by atomic arrival, and no host can replay either."
        )


# =====================================================================
# RECALL: A REPORT, NEVER AN ASSERTION
# =====================================================================


def check_recall_is_reported() raises:
    """Recall against brute force at several `n_probes`, as a REPORT.

    IVF IS APPROXIMATE. A recall below one at `n_probes < n_lists` is the
    algorithm working exactly as designed, so a threshold here would be a
    number nobody measured pretending to be a property, and this repository
    has a rule about that (`[[no-dataset-cherry-picking]]`'s neighbour:
    never build a gate to a number). The ONE assertion in this check is at
    `n_probes == n_lists`, where recall must be exactly 1.0 -- and that is
    not a recall claim at all, it is
    `check_nprobe_equals_nlists_is_brute_force` restated as a set.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 37)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 37)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(41))
    var truth = oracle_brute_force(
        x, N_ROWS, q, N_QUERIES, DIM, K, False
    )

    var probes: List[Int] = [1, 2, 3, 4, N_LISTS]
    for pi in range(len(probes)):
        var n_probes = probes[pi]
        # Probing one list of an unbalanced quantizer can leave a query
        # with fewer than k candidates; its short-filled slots
        # (kOutOfBoundsRecord) match no true neighbour and count as misses,
        # which is what that probe setting recalls.
        try:
            var got = _search(ctx, index, q, N_QUERIES, K, n_probes)
            var r = recall_against(
                got.indices, truth.indices, N_QUERIES, K
            )
            var scored = 0
            for qi in range(N_QUERIES):
                scored += Int(got.n_candidates[qi])
            print(
                "  REPORT recall@k="
                + String(K)
                + " n_probes="
                + String(n_probes)
                + " of "
                + String(N_LISTS)
                + " = "
                + String(r)
                + "  ("
                + String(scored)
                + " candidate cells scored of "
                + String(N_QUERIES * N_ROWS)
                + " a brute force would score).  THIS LINE IS A REPORT, not"
                " an assertion, and the cell count is not a speedup."
            )
            if n_probes == N_LISTS and r != Float64(1.0):
                raise Error(
                    "check_recall_is_reported: recall at n_probes =="
                    " n_lists is "
                    + String(r)
                    + ", not 1.0. That is not a recall failure, it is"
                    " check_nprobe_equals_nlists_is_brute_force failing as"
                    " a set."
                )
        except e:
            if n_probes == N_LISTS:
                raise Error(
                    "check_recall_is_reported: the n_probes == n_lists run"
                    " refused (every candidate is probed). " + String(e)
                )
            print(
                "  REPORT recall@k="
                + String(K)
                + " n_probes="
                + String(n_probes)
                + " NOT COMPUTED, the search refused -- "
                + String(e)
            )

    print(
        "check_recall_is_reported OK ["
        + _mode_name()
        + "]: "
        + String(len(probes))
        + " n_probes values REPORTED; the only assertion is recall == 1.0"
        " at n_probes == n_lists"
    )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# LAUNCH INVARIANCE
# =====================================================================


def check_launch_invariance() raises:
    """The answer does not move across two threads-per-block choices, a
    padded workspace, or a query answered alone versus inside a batch.

    THREADS PER BLOCK ARE SCHEDULING (`checks/numerics.mojo`'s
    `NumericMode`), so `tile_tpb` and `expand_tpb` may move and the answer
    may not. The NUMERIC choices -- the accumulator width, the feature-axis
    order, `SELECT_BLOCK`, the candidate merge's order, `n_probes` itself
    -- are pinned and are not varied here, because varying them is a
    different computation and `ivf/README.md` says which is which.

    THE PADDED ARM IS THE WORKSPACE, AND IT IS NOT AS STRONG AS A POISON.
    The candidate buffers are allocated once at `n_rows` and used at
    `n_cand`, so any `n_probes < n_lists` run already reads a buffer whose
    tail holds the previous query's values -- which is also why the
    alone-versus-batch arm doubles as the poison arm: the alone run gets
    freshly allocated buffers and the batch run gets dirty ones. What this
    does NOT do is choose the poison, so a value that happened to be
    benign would not be caught. A poison parameter belongs on the search
    entry and is named in `ivf/README.md`'s WHAT IS OWED rather than added
    here, because a test knob threaded into a production signature is a
    branch the shipped path can take.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 43)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 43)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(47))
    var n_probes = 3

    var base = _search(ctx, index, q, N_QUERIES, K, n_probes)
    var alt_tile = _search(
        ctx, index, q, N_QUERIES, K, n_probes, 64, IVF_EXPAND_TPB
    )
    var alt_expand = _search(
        ctx, index, q, N_QUERIES, K, n_probes, PINNED_TILE_TPB, 64
    )

    var moved_tile = 0
    var moved_expand = 0
    for i in range(N_QUERIES * K):
        if not _same_bits(base.distances[i], alt_tile.distances[i]):
            moved_tile += 1
        if base.indices[i] != alt_tile.indices[i]:
            moved_tile += 1
        if not _same_bits(base.distances[i], alt_expand.distances[i]):
            moved_expand += 1
        if base.indices[i] != alt_expand.indices[i]:
            moved_expand += 1

    # ALONE VERSUS INSIDE A BATCH. Query 5's answer computed on its own,
    # against the same query's slots inside the full batch.
    var one = List[Float32]()
    for f in range(DIM):
        one.append(q[5 * DIM + f])
    var alone = _search(ctx, index, one, 1, K, n_probes)
    var moved_batch = 0
    for i in range(K):
        if not _same_bits(alone.distances[i], base.distances[5 * K + i]):
            moved_batch += 1
        if alone.indices[i] != base.indices[5 * K + i]:
            moved_batch += 1
    if Int(alone.n_candidates[0]) != Int(base.n_candidates[5]):
        raise Error(
            "check_launch_invariance: query 5 scored "
            + String(alone.n_candidates[0])
            + " candidates alone and "
            + String(base.n_candidates[5])
            + " inside the batch. The candidate set is a function of the"
            " query and the index and of nothing else."
        )

    comptime if IDENTICAL:
        if moved_tile != 0 or moved_expand != 0 or moved_batch != 0:
            raise Error(
                "check_launch_invariance FAILED: tile_tpb moved "
                + String(moved_tile)
                + " values, expand_tpb moved "
                + String(moved_expand)
                + ", alone-vs-batch moved "
                + String(moved_batch)
                + ". Threads per block and batch composition are SCHEDULING"
                " and may not reach an output."
            )
        print(
            "check_launch_invariance OK [IDENTICAL]: "
            + String(N_QUERIES * K)
            + " slots unmoved across tile_tpb 256/64, expand_tpb 256/64,"
            " a workspace padded by "
            + String(N_ROWS - Int(base.n_candidates[5]))
            + " cells, and query 5 alone versus inside "
            + String(N_QUERIES)
        )
    else:
        print(
            "check_launch_invariance REPORT [FAST]: tile_tpb moved "
            + String(moved_tile)
            + ", expand_tpb moved "
            + String(moved_expand)
            + ", alone-vs-batch moved "
            + String(moved_batch)
            + " of "
            + String(2 * N_QUERIES * K)
            + ". A REPORT under FAST: the vendor matmul is entitled to a"
            " different k-split per shape, so the batch arm in particular"
            " is expected to move."
        )
    _ = index^

    # DEVIATION 1946: the context dies LAST, after every value built on it.
    # Mojo frees at LAST USE, so without this the buffer releases above run
    # against a context that is already gone. On sm_89 the next GPU call in
    # the process then never returns (GPU idle, host threads in futex wait);
    # Apple and AMD do not show it, which is how it stayed latent here.
    _ = ctx^


# =====================================================================
# THE CARD
# =====================================================================


def check_card_is_emitted() raises:
    """The sixteen `ivf.*` stages exist, in order, and two runs agree.

    A card is the instrument every cross-vendor claim about this lane will
    be made with, so the gate is that it EXISTS AND IS STABLE, not that its
    hashes are any particular value -- a hash asserted against a literal is
    a hash that has to be edited every time the fixture changes, which is
    how a card gate becomes a card rubber stamp.

    `IdentityTrace.to_path` and not `IdentityTrace()`: a check that reads
    `MOJOLEARN_IDENTITY_TRACE` behaves differently depending on the
    operator's shell.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(64, DIM, 53)
    var q = ivf_query_fixture(x, 64, 8, DIM, 53)
    var params = IvfFlatIndexParams.default()
    params.n_lists = 4
    params.kmeans_n_iters = 10
    params.kmeans_trainset_fraction = Float64(1.0)
    params.metric = METRIC_L2_EXPANDED
    params.seed = UInt64(59)
    var sp = IvfFlatSearchParams(2)

    var paths: List[String] = [
        String(SCRATCH) + "/ivf_check.card.a",
        String(SCRATCH) + "/ivf_check.card.b",
    ]
    for pi in range(2):
        var trace = IdentityTrace.to_path(paths[pi])
        var index = ivf_flat_build(ctx, trace, params, x, 64, DIM)
        _ = ivf_flat_search_traced(ctx, trace, index, sp, q, 8, 4)
        _ = index^

        # DEVIATION 1946: the context dies LAST, after every value built on it.
        # Mojo frees at LAST USE, so without this the buffer releases above run
        # against a context that is already gone. On sm_89 the next GPU call in
        # the process then never returns (GPU idle, host threads in futex wait);
        # Apple and AMD do not show it, which is how it stayed latent here.
        _ = ctx^

    var lines = read_trace_lines(paths[0])
    var expected: List[String] = [
        "ivf.centers", "ivf.center_norms", "ivf.assign", "ivf.list_offsets",
        "ivf.list_indices", "ivf.list_data", "ivf.query_norm",
        "ivf.coarse_dist", "ivf.probe_dist", "ivf.probe_lists",
        "ivf.cand_counts", "ivf.cand_idx", "ivf.cand_dist", "ivf.out_dist",
        "ivf.out_idx",
    ]
    var found = 0
    var quantizer = 0
    for i in range(len(lines)):
        var line = lines[i]
        if line.find("\tivf.quantizer.") >= 0:
            quantizer += 1
        for e in range(len(expected)):
            if line.find(String("\t") + expected[e] + "\t") >= 0:
                found += 1
    if found != len(expected):
        raise Error(
            "check_card_is_emitted: the card carries "
            + String(found)
            + " of the "
            + String(len(expected))
            + " expected ivf.* stages"
        )
    if quantizer == 0:
        raise Error(
            "check_card_is_emitted: the card carries NO ivf.quantizer.*"
            " stage, so the coarse fit wrote nothing into it and DEVIATION"
            " 1795's one-card property is not in force"
        )

    var div = first_divergence(paths[0], paths[1])
    if div != "":
        raise Error(
            "check_card_is_emitted: two runs of one build+search produced"
            " different cards. First divergence: " + div
        )

    print(
        "check_card_is_emitted OK ["
        + _mode_name()
        + "]: "
        + String(len(lines))
        + " records, "
        + String(len(expected))
        + " ivf.* stages plus "
        + String(quantizer)
        + " ivf.quantizer.* stages, two runs record-identical"
    )


# =====================================================================
# L2SqrtExpanded, SEARCHED (2026-09-14)
# =====================================================================


def _root_of(squared: Float32) -> Float32:
    """The contract's root of one squared distance: `identical_sqrt`
    (IDENTITY_PATHS row 10, DEVIATION 550), flushed, as
    `ivf_common.mojo::postprocess_distances` and the pinned tile apply it."""
    return ftz(identical_sqrt(squared))


def _compare_rooted(
    what: String,
    got: IvfSearchResult,
    want_squared_d: List[Float32],
    want_i: List[UInt32],
    n_slots: Int,
) -> String:
    """Every slot: the index equal and the distance the ROOT of the squared
    reference, bit for bit. Returns "" or the first differing slot, with
    the number of differing slots in front."""
    var moved = 0
    var first = String("")
    for i in range(n_slots):
        var want_d = _root_of(want_squared_d[i])
        if not _same_bits(got.distances[i], want_d) or (
            got.indices[i] != want_i[i]
        ):
            moved += 1
            if first == "":
                first = (
                    "slot " + String(i) + " L2SqrtExpanded ("
                    + _hex32(got.distances[i]) + ", "
                    + String(got.indices[i]) + ") vs root of the squared ("
                    + _hex32(want_d) + ", " + String(want_i[i]) + ")"
                )
    if moved == 0:
        return String("")
    return (
        what + ": " + String(moved) + " of " + String(n_slots)
        + " slots differ; first: " + first
    )


def check_l2_sqrt_is_the_root_of_l2() raises:
    """`L2SqrtExpanded` is `L2Expanded` with the selected distances rooted.

    WRITTEN BECAUSE NOTHING SEARCHED THE METRIC. `check_ivf_refusals` only
    parses the name, and through the Python door on the Apple M4 the metric
    returned 0.0 for every distance and ids that were not the nearest rows:
    every norm was rooted (`metric_is_sqrt` fed to the norm launch), so the
    expanded distance was `||q|| + ||y|| - 2 q.y`, clamped to zero.

    WHAT IT ASSERTS, under `IDENTICAL` (a REPORT under `FAST`, for
    `check_nprobe_equals_nlists_is_brute_force`'s reasons: the matmul's
    per-shape k-split and the selector's arrival-order ties):

      (a) the index built under L2SqrtExpanded carries SQUARED centre norms,
          equal to `oracle_row_norms(centers, take_sqrt=False)`;
      (b) ONE index (built under L2Expanded) searched under both metrics at
          n_probes = 2 and n_probes = n_lists: the same ids, the same
          candidate counts, and every distance the root of the squared
          one. Same index, so the quantizer cannot hide a difference;
      (c) the L2SqrtExpanded-BUILT index at n_probe == n_lists against the
          tiled brute force (squared) with its distances rooted, which is
          what the Python door's every-list case must return whatever the
          quantizer did;
      (d) the L2SqrtExpanded-built index at n_probes = 3 against
          `oracle_ivf_search(..., is_sqrt=True)`;
      (e) a card of one L2SqrtExpanded build + search written twice
          (`ivf_check.sqrt.card.a` / `.b`), record-identical, and its
          `ivf.out_dist` stage present. It is a separate file so the
          L2Expanded card `check_card_is_emitted` writes is untouched.

    Each of (b), (c) and (d) FAILS on the rooted-norm code: the distances
    come back 0.0 and the ids move.
    """
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 3)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 3)
    var failures = List[String]()

    # (a) the build's centre norms are squared.
    var rt = _build_index(
        ctx, x, N_ROWS, DIM, N_LISTS, UInt64(7), METRIC_L2_SQRT_EXPANDED
    )
    var cn = oracle_row_norms(rt.centers, N_LISTS, DIM, False)
    var norm_moved = 0
    for l in range(N_LISTS):
        if not _same_bits(rt.center_norms[l], cn[l]):
            norm_moved += 1
    if norm_moved != 0:
        failures.append(
            "(a) " + String(norm_moved) + " of " + String(N_LISTS)
            + " centre norms of the L2SqrtExpanded build are not the squared"
            " oracle norms"
        )

    # (b) one index, both metrics.
    var sq = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(7))
    var sq_as_rt = IvfFlatIndex(
        sq.n_lists,
        sq.dim,
        sq.n_rows,
        METRIC_L2_SQRT_EXPANDED,
        sq.centers.copy(),
        sq.center_norms.copy(),
        sq.list_offsets.copy(),
        sq.list_indices.copy(),
        sq.list_data.copy(),
        sq.labels.copy(),
    )
    var probe_list: List[Int] = [2, N_LISTS]
    for pi in range(len(probe_list)):
        var n_probes = probe_list[pi]
        var got_sq = _search(ctx, sq, q, N_QUERIES, K, n_probes)
        var got_rt = _search(ctx, sq_as_rt, q, N_QUERIES, K, n_probes)
        var msg = _compare_rooted(
            "(b) one index, n_probes=" + String(n_probes),
            got_rt, got_sq.distances, got_sq.indices, N_QUERIES * K,
        )
        if msg != "":
            failures.append(msg)
        for qi in range(N_QUERIES):
            if got_rt.n_candidates[qi] != got_sq.n_candidates[qi]:
                failures.append(
                    "(b) n_probes=" + String(n_probes) + " query "
                    + String(qi) + " candidate count "
                    + String(got_rt.n_candidates[qi]) + " vs "
                    + String(got_sq.n_candidates[qi])
                )
                break

    # (c) the L2SqrtExpanded build, every list probed, against brute force.
    var got_all = _search(ctx, rt, q, N_QUERIES, K, N_LISTS)
    var brute = _all_lists_reference(ctx, x, N_ROWS, q, N_QUERIES, DIM, K)
    var msg_c = _compare_rooted(
        "(c) L2SqrtExpanded build at n_probe == n_lists vs selected-policy exhaustive reference",
        got_all, brute.distances, brute.indices, N_QUERIES * K,
    )
    if msg_c != "":
        failures.append(msg_c)

    # (d) the L2SqrtExpanded build against the oracle at n_probes = 3. The
    # oracle roots what it returns, so it is compared bit for bit directly.
    var got_3 = _search(ctx, rt, q, N_QUERIES, K, 3)
    var want_3 = oracle_ivf_search(
        rt.centers, N_LISTS, rt.list_offsets, rt.list_indices, rt.list_data,
        N_ROWS, q, N_QUERIES, DIM, K, 3, True,
    )
    var moved_3 = 0
    var first_3 = String("")
    var zero_d = 0
    for i in range(N_QUERIES * K):
        if got_3.distances[i] == Float32(0.0):
            zero_d += 1
        if not _same_bits(got_3.distances[i], want_3.distances[i]) or (
            got_3.indices[i] != want_3.indices[i]
        ):
            moved_3 += 1
            if first_3 == "":
                first_3 = (
                    "slot " + String(i) + " device ("
                    + _hex32(got_3.distances[i]) + ", "
                    + String(got_3.indices[i]) + ") oracle ("
                    + _hex32(want_3.distances[i]) + ", "
                    + String(want_3.indices[i]) + ")"
                )
    if moved_3 != 0:
        failures.append(
            "(d) n_probes=3 vs oracle_ivf_search(is_sqrt=True): "
            + String(moved_3) + " of " + String(N_QUERIES * K)
            + " slots differ; first: " + first_3
        )

    # (e) the card, a structural assertion in both modes.
    var paths: List[String] = [
        String(SCRATCH) + "/ivf_check.sqrt.card.a",
        String(SCRATCH) + "/ivf_check.sqrt.card.b",
    ]
    var cx = ivf_index_fixture(64, DIM, 53)
    var cq = ivf_query_fixture(cx, 64, 8, DIM, 53)
    var params = IvfFlatIndexParams.default()
    params.n_lists = 4
    params.kmeans_n_iters = 10
    params.kmeans_trainset_fraction = Float64(1.0)
    params.metric = METRIC_L2_SQRT_EXPANDED
    params.seed = UInt64(59)
    var csp = IvfFlatSearchParams(2)
    for ci in range(2):
        var trace = IdentityTrace.to_path(paths[ci])
        var cindex = ivf_flat_build(ctx, trace, params, cx, 64, DIM)
        _ = ivf_flat_search_traced(ctx, trace, cindex, csp, cq, 8, 4)
        _ = cindex^
    var div = first_divergence(paths[0], paths[1])
    if div != "":
        raise Error(
            "check_l2_sqrt_is_the_root_of_l2: two runs of one L2SqrtExpanded"
            " build+search produced different cards. First divergence: " + div
        )
    var lines = read_trace_lines(paths[0])
    var has_out = False
    for i in range(len(lines)):
        if lines[i].find("\tivf.out_dist\t") >= 0:
            has_out = True
    if not has_out:
        raise Error(
            "check_l2_sqrt_is_the_root_of_l2: the L2SqrtExpanded card has no"
            " ivf.out_dist stage"
        )

    comptime if IDENTICAL:
        if len(failures) != 0:
            var joined = String("")
            for i in range(len(failures)):
                joined += "\n  " + failures[i]
            raise Error(
                "check_l2_sqrt_is_the_root_of_l2 FAILED ("
                + String(zero_d) + " of " + String(N_QUERIES * K)
                + " distances at n_probes=3 are exactly 0.0):" + joined
            )
        print(
            "check_l2_sqrt_is_the_root_of_l2 OK [IDENTICAL]: centre norms"
            " squared; one index under both metrics at n_probes 2 and "
            + String(N_LISTS)
            + " gives the same ids and the root of every squared distance; the"
            " L2SqrtExpanded build matches the rooted tiled brute force at"
            " n_probe == n_lists and oracle_ivf_search(is_sqrt=True) at"
            " n_probes 3, "
            + String(N_QUERIES * K)
            + " slots each; card "
            + String(len(lines))
            + " records, two runs record-identical"
        )
    else:
        print(
            "check_l2_sqrt_is_the_root_of_l2 REPORT [" + _mode_name() + "]: "
            + String(len(failures))
            + " of the IDENTICAL assertions differ (a REPORT here: the FAST"
            " matmul's per-shape k-split and the selector's arrival-order"
            " ties); card "
            + String(len(lines))
            + " records, two runs record-identical"
        )
        for i in range(len(failures)):
            print("  " + failures[i])

    _ = rt^
    _ = sq^
    _ = sq_as_rt^
    # DEVIATION 1946: the context dies LAST, after every value built on it.
    _ = ctx^


# =====================================================================
# THE REMAINING SABOTAGE ARMS
# =====================================================================


def check_ivf_sabotages() raises:
    """The two arms the other checks do not already drive.

    `IVF_SAB_CARRY_POSITION` is driven by
    `check_list_layout_and_index_carry`, `IVF_SAB_EMPTY_COUNTS_ONE` by
    `check_empty_list`, and `IVF_SAB_PROBE_TIE_HIGH` by
    `check_assignment_ties`. The two here are the layout's within-list
    order and the candidate merge's order, which are the two halves of
    DEVIATIONS 1783 and 1786 and which nothing else reaches.

    Both are gated on a STRUCTURAL property -- does the candidate order
    still ascend in the carried original index -- rather than on the final
    answer, and that is deliberate. The final answer moves only where an
    exact tie exists, so an answer-level gate would be silently satisfied
    on any fixture without one; the ordering property is violated the
    moment either arm is on, on every fixture.
    """
    # NO DEVICE WORK HERE. Both sabotages are host-side orderings and the
    # property they break is structural, so this check needs no context and
    # takes none: a check that opens a `DeviceContext` it does not use is a
    # check that fails on a box for a reason unrelated to what it tests.
    var x = ivf_duplicate_fixture(N_ROWS, DIM, 61)
    # ROUND-ROBIN LABELS, so lists 0 and 1 INTERLEAVE in the original index
    # (row 0 to list 0, row 1 to list 1, row 2 to list 0, ...). Two lists
    # holding disjoint ascending ranges would make the probe-order sabotage
    # inert, which is what the raise at the bottom of this check refuses.
    var labels = ivf_planted_labels(N_ROWS, N_LISTS, N_LISTS - 1)

    var good_layout = build_list_layout(labels, x, N_ROWS, DIM, N_LISTS)
    var bad_layout = sabotage_build_list_layout(
        labels, x, N_ROWS, DIM, N_LISTS, IVF_SAB_LIST_ARRIVAL_ORDER
    )

    var probes = List[UInt32]()
    probes.append(UInt32(0))
    probes.append(UInt32(1))

    var good_slots = merge_probed_lists(good_layout, probes, 2)
    var good_ids = gather_candidate_indices(good_layout, good_slots)
    for c in range(1, len(good_ids)):
        if good_ids[c] <= good_ids[c - 1]:
            raise Error(
                "check_ivf_sabotages: the PRODUCTION merge does not ascend"
                " at candidate " + String(c) + " (DEVIATION 1786)"
            )

    var arrival_slots = merge_probed_lists(bad_layout, probes, 2)
    var arrival_ids = gather_candidate_indices(bad_layout, arrival_slots)
    var arrival_break = 0
    for c in range(1, len(arrival_ids)):
        if arrival_ids[c] <= arrival_ids[c - 1]:
            arrival_break += 1
    if arrival_break == 0:
        raise Error(
            "check_ivf_sabotages: "
            + sabotage_name(IVF_SAB_LIST_ARRIVAL_ORDER)
            + " left the candidate order ascending. The merge assumes each"
            " list is sorted; a sabotage that changes nothing proves the"
            " assumption is not load-bearing on this fixture."
        )

    var probe_slots = sabotage_merge_probed_lists(
        good_layout, probes, 2, IVF_SAB_MERGE_PROBE_ORDER
    )
    var probe_ids = gather_candidate_indices(good_layout, probe_slots)
    var probe_break = 0
    for c in range(1, len(probe_ids)):
        if probe_ids[c] <= probe_ids[c - 1]:
            probe_break += 1
    if probe_break == 0:
        raise Error(
            "check_ivf_sabotages: "
            + sabotage_name(IVF_SAB_MERGE_PROBE_ORDER)
            + " left the candidate order ascending, so this fixture's two"
            " probed lists happen to hold disjoint ascending ranges. Pick"
            " lists whose members interleave."
        )

    print(
        "check_ivf_sabotages OK ["
        + _mode_name()
        + "]: the production merge ascends over "
        + String(len(good_ids))
        + " candidates; "
        + sabotage_name(IVF_SAB_LIST_ARRIVAL_ORDER)
        + " breaks it at "
        + String(arrival_break)
        + " positions and "
        + sabotage_name(IVF_SAB_MERGE_PROBE_ORDER)
        + " at "
        + String(probe_break)
    )


def check_extend_matches_build() raises:
    """`extend_list_layout` over a built layout is `build_list_layout` over the
    concatenated rows and labels, slot for slot (DEVIATION 1783: every list
    stays ascending in the original id, new ids at the end). The fixture
    sends new rows to every list, several to the same list, so a new row
    placed anywhere but the END of its list moves a slot."""
    comptime N_OLD = 37
    comptime N_NEW = 23
    comptime D = 3
    comptime L = 5
    var labels = List[UInt32]()
    var x = List[Float32]()
    for i in range(N_OLD + N_NEW):
        labels.append(UInt32((i * 7 + i // 3) % L))
        for f in range(D):
            x.append(Float32(i * D + f) * Float32(0.25) - Float32(3.0))
    var old_labels = List[UInt32]()
    var old_x = List[Float32]()
    var new_labels = List[UInt32]()
    var new_x = List[Float32]()
    for i in range(N_OLD + N_NEW):
        if i < N_OLD:
            old_labels.append(labels[i])
        else:
            new_labels.append(labels[i])
        for f in range(D):
            if i < N_OLD:
                old_x.append(x[i * D + f])
            else:
                new_x.append(x[i * D + f])
    var whole = build_list_layout(labels, x, N_OLD + N_NEW, D, L)
    var base = build_list_layout(old_labels, old_x, N_OLD, D, L)
    var ext = extend_list_layout(
        base.offsets, base.list_indices, base.list_data, N_OLD, D, L,
        new_labels, new_x, N_NEW,
    )
    # SEPARATION: the fixture must put at least two new rows into some list
    # that already has rows, or "appended at the end" and "prepended" agree.
    var shared = 0
    for l in range(L):
        var olds = Int(base.offsets[l + 1] - base.offsets[l])
        var news = 0
        for j in range(N_NEW):
            if Int(new_labels[j]) == l:
                news += 1
        if olds > 0 and news >= 2:
            shared += 1
    if shared == 0:
        raise Error("check_extend_matches_build: VACUOUS fixture (no list gets two new rows beside old ones)")
    for l in range(L + 1):
        if ext.offsets[l] != whole.offsets[l]:
            raise Error("check_extend_matches_build: FAIL offsets[" + String(l) + "]")
    for s in range(N_OLD + N_NEW):
        if ext.list_indices[s] != whole.list_indices[s]:
            raise Error(
                "check_extend_matches_build: FAIL slot " + String(s) + " holds id "
                + String(ext.list_indices[s]) + ", build over the whole set holds "
                + String(whole.list_indices[s])
            )
        for f in range(D):
            if bitcast[DType.uint32](ext.list_data[s * D + f]) != bitcast[DType.uint32](whole.list_data[s * D + f]):
                raise Error("check_extend_matches_build: FAIL slot " + String(s) + " feature " + String(f))
    print("  OK check_extend_matches_build: " + String(N_OLD) + " + " + String(N_NEW)
          + " rows, " + String(shared) + " lists take new rows beside old ones")


def check_filter_matches_oracle() raises:
    """THE SAMPLE FILTER (DEVIATION 5863). A filtered search, on the device
    and on the host, equals `oracle_ivf_search` over the SAME index with the
    removed rows deleted from their lists (offsets recomputed, centres
    unchanged, so the probes are the same), bit for bit, candidate counts
    included. The oracle never sees a filter: the removal is a different
    statement of the same set. Also: an all-ones filter is the unfiltered
    search, bit for bit.

    SEPARATION: some query's UNFILTERED answer must hold a removed row, or
    a filter that is ignored passes (VACUOUS otherwise)."""
    var ctx = DeviceContext()
    var x = ivf_index_fixture(N_ROWS, DIM, 29)
    var q = ivf_query_fixture(x, N_ROWS, N_QUERIES, DIM, 29)
    var index = _build_index(ctx, x, N_ROWS, DIM, N_LISTS, UInt64(31))
    var n_probes = 3
    var keep = List[Int32](capacity=N_ROWS)
    var ones = List[Int32](capacity=N_ROWS)
    for i in range(N_ROWS):
        keep.append(Int32(0) if (i * 7 + 3) % 5 < 2 else Int32(1))
        ones.append(Int32(1))
    var plain = _search(ctx, index, q, N_QUERIES, K, n_probes)
    var hits = 0
    for i in range(N_QUERIES * K):
        if keep[Int(plain.indices[i])] == 0:
            hits += 1
    if hits == 0:
        raise Error("check_filter_matches_oracle: VACUOUS fixture (no unfiltered answer holds a removed row)")

    var sp = IvfFlatSearchParams(n_probes)
    var trace = IdentityTrace.disabled()
    var all_kept = ivf_flat_search_traced(
        ctx, trace, index, sp, q, N_QUERIES, K, PINNED_TILE_TPB, IVF_EXPAND_TPB, False, ones
    )
    for i in range(N_QUERIES * K):
        if not _same_bits(all_kept.distances[i], plain.distances[i]) or all_kept.indices[i] != plain.indices[i]:
            raise Error("check_filter_matches_oracle: FAIL an all-ones filter moved slot " + String(i))
    var got = ivf_flat_search_traced(
        ctx, trace, index, sp, q, N_QUERIES, K, PINNED_TILE_TPB, IVF_EXPAND_TPB, False, keep
    )

    # The oracle's index: every list with its removed rows deleted.
    var offsets = List[Int32]()
    var ids = List[UInt32]()
    var data = List[Float32]()
    offsets.append(Int32(0))
    for l in range(N_LISTS):
        for sl in range(Int(index.list_offsets[l]), Int(index.list_offsets[l + 1])):
            var id = Int(index.list_indices[sl])
            if keep[id] != 0:
                ids.append(UInt32(id))
                for f in range(DIM):
                    data.append(index.list_data[sl * DIM + f])
        offsets.append(Int32(len(ids)))
    var want = oracle_ivf_search(
        index.centers, N_LISTS, offsets, ids, data, len(ids), q, N_QUERIES, DIM, K, n_probes, False,
    )
    var host = host_ivf_search(
        IvfHostIndex(
            N_LISTS, DIM, N_ROWS, index.metric, index.centers.copy(), index.center_norms.copy(),
            index.list_offsets.copy(), index.list_indices.copy(), index.list_data.copy(),
        ),
        q, N_QUERIES, K, n_probes, False, keep,
    )
    for qi in range(N_QUERIES):
        if got.n_candidates[qi] != want.n_candidates[qi] or host.n_candidates[qi] != want.n_candidates[qi]:
            raise Error(
                "check_filter_matches_oracle: FAIL query " + String(qi) + " counts device "
                + String(got.n_candidates[qi]) + " host " + String(host.n_candidates[qi])
                + " oracle " + String(want.n_candidates[qi])
            )
    var dist_diff = 0
    var idx_diff = 0
    for i in range(N_QUERIES * K):
        if keep[Int(got.indices[i])] == 0:
            raise Error("check_filter_matches_oracle: FAIL slot " + String(i) + " returns removed row " + String(got.indices[i]))
        var moved = not _same_bits(got.distances[i], want.distances[i]) or got.indices[i] != want.indices[i]
        comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
            if moved:
                raise Error(
                    "check_filter_matches_oracle: FAIL slot " + String(i) + " device ("
                    + _hex32(got.distances[i]) + ", " + String(got.indices[i]) + ") oracle ("
                    + _hex32(want.distances[i]) + ", " + String(want.indices[i]) + ")"
                )
            if not _same_bits(host.distances[i], want.distances[i]) or host.indices[i] != want.indices[i]:
                raise Error("check_filter_matches_oracle: FAIL slot " + String(i) + " host differs from the oracle")
        else:
            # FAST: the batched scan's distances are the direct sum of
            # squared differences and the oracle's the expanded norm form
            # (lane ivf-filter-fix): a REPORT, as check_nprobe_equals_nlists
            # reports its FAST distances; the counts, the kept set and the
            # all-ones equality above are the assertions
            if not _same_bits(got.distances[i], want.distances[i]):
                dist_diff += 1
            if got.indices[i] != want.indices[i]:
                idx_diff += 1
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        print("  OK check_filter_matches_oracle: " + String(N_QUERIES) + " queries, " + String(hits)
              + " unfiltered answers held a removed row; device == host == oracle")
    else:
        print("  OK check_filter_matches_oracle [FAST]: " + String(N_QUERIES) + " queries, " + String(hits)
              + " unfiltered answers held a removed row; all-ones == unfiltered, counts == oracle, no removed row returned;"
              + " REPORT " + String(dist_diff) + " distances and " + String(idx_diff) + " indices differ from the oracle's expanded form")
    _ = ctx^


def main() raises:
    print("ivf_check mode=" + _mode_name())
    check_nprobe_equals_nlists_is_brute_force()
    check_ivf_refusals()
    check_short_fill()
    check_list_layout_and_index_carry()
    check_extend_matches_build()
    check_filter_matches_oracle()
    check_empty_list()
    check_assignment_ties()
    check_quantizer_is_reproducible()
    check_search_vs_oracle()
    check_recall_is_reported()
    check_launch_invariance()
    check_card_is_emitted()
    check_l2_sqrt_is_the_root_of_l2()
    check_ivf_sabotages()
    print("ivf_check mode=" + _mode_name() + " ALL OK")
