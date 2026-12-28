# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DBSCAN TRAINING on the host, for a box with no GPU (workstream E, the
lane dbscan, 2026-09-14). A census found NO host oracle for this fit; this
file is that oracle, written as a second spelling of the device path.

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu` or a `DeviceContext`,
and no GPU binding imports this file. The only float arithmetic is the
eps-neighborhood predicate, spelled from the two device arms through
`checks/numerics.mojo` leaves; everything after it is integers.

WHAT IS RESTATED, AND WHERE THE ORIGINAL IS.

  `host_eps_dist_sq`       `eps_dist_sq`, `neighbors/impl/ball_cover/
                           common.mojo:88`: `diff = ftz(ftz(a) - ftz(b))`,
                           `acc = ftz(identical_mul_add(diff,diff,acc))`,
                           dims ascending. The ball cover's one distance
                           (`rbc_cmp_dist` at L2SqrtUnexpanded, the DBSCAN
                           metric the index admits).
  `host_rbc_build`         `rbc_build_index`, `ball_cover.mojo:426`:
                           `rbc_n_landmarks` (floor sqrt), `_floyd_sample`
                           at seed 12345 (host integer code, copied), the
                           landmark rows, `rbc_landmark_1nn_kernel` (the
                           nearest landmark under a strict `<` over
                           landmarks ascending, its distance rooted by
                           `identical_sqrt`), the per-landmark member lists
                           ranked by (distance, index) (`rbc_rank_kernel`),
                           the reordered rows, and each landmark's radius,
                           the LAST member's distance.
  `host_rbc_eps_row`       `block_rbc_kernel_eps_csr_pass`, `registers.mojo:
                           204`, one query: the landmark test `dist_sq(q, r_k)
                           <= (eps + radius_k)^2`, widened by the prunes'
                           slack (`rbc_landmark_in_reach`), in groups of RBC_LANES
                           landmarks, ascending; per admitted landmark the
                           member scan from the ragged tail chunk backward
                           in chunks of RBC_LANES members, each member
                           admitted when `dist_sq(q, member) <= eps * eps`,
                           and the exit `cur_r_dist - min_warp_dist` above
                           `eps` widened likewise (`rbc_group_limit`)
                           (the chunk's first member's distance, the
                           smallest of the chunk) with `cur_r_dist =
                           identical_sqrt(dist_sq(q, r_k))`, evaluated
                           AFTER the chunk as the kernel evaluates it. The
                           neighbors land in the kernel's write order
                           (chunk order, lane order); `host_dbscan_fit`
                           then sorts each row ascending, DEVIATION 551's
                           `rbc_canonicalize_row_order` (`registers.mojo`,
                           every IDENTICAL device fill), because the label
                           pass reads a row IN ORDER (a pull lowers `ci`
                           before the later pushes; lane r17-wave3,
                           2026-12-02). RBC_LANES is read from the
                           matrix as the kernel reads it
                           (`lib_lane_width_for[TARGET_COLUMN]`, 32 on the
                           CPU column as on Apple and NVIDIA; AMD's 64 is
                           a different chunking of the same exit test, and
                           the three GPU columns agree on this lane).
  `host_brute_eps_row`     `eps_unexp_neigh_kernel`, `dbscan/impl/
                           neighbors/epsilon_neighborhood.mojo`: the
                           BRUTE_FORCE arm, `diff = ftz(x - ftz(y))` (the
                           query value NOT flushed, the index value
                           flushed, the kernel's `_eps_acc`), L2
                           `ftz(identical_mul_add(diff, diff, acc))`, L1
                           `ftz(acc + abs(diff))`, k ascending, admitted
                           when `acc <= thresh` with `thresh =
                           dbscan_metric_threshold` (`Float32(eps)` squared
                           for L2, `Float32(eps)` for L1).
  `host_weak_cc`           `weak_cc_init_kernel`, then the IDENTICAL gated
                           route's synchronous passes
                           (`weak_cc_snapshot_kernel`,
                           `weak_cc_label_gated_kernel`,
                           `weak_cc_commit_gated_kernel`,
                           `dbscan/impl/sparse/detail/csr.mojo`), one batch
                           of every row: a core row starts at `i + 1`, a
                           non-core row at MAX_LABEL; each pass reads its
                           start state, propagates `min` from a core row
                           and adopts the label of a core neighbor into a
                           copy, then pointer-jumps the core rows, until a
                           pass changes no core label. Every pass is a
                           function of its start state on every column, so
                           the pass count (`n_iter_`, which
                           `training_digest_` hashes) is the device's
                           (lane r17-cpu-side, 2026-12-01; it was a
                           one-thread row-order replay whose count differed).
  `host_make_monotonic`    `make_monotonic` and `relabel_for_skl_kernel`:
                           the distinct non-noise labels ranked ascending,
                           each label replaced by its rank, MAX_LABEL to
                           -1.
  `host_dbscan_fit`        `dbscan_fit` (`dbscan/estimator.mojo:118`) and
                           `dbscan_fit_impl_weighted` plus `dbscan_fit`
                           (`dbscan/impl/dbscan.mojo`, `runner.mojo`): the
                           refusals in their words, `sparse_rbc_mode`
                           (RBC unless `n_features > MAX_LABEL // n_rows`),
                           the L1-on-RBC refusal, the brute overflow
                           refusal, ONE BATCH (the device sizes its batch
                           from its own memory; a host has no device
                           memory to size from, and the labels are batch
                           invariant), the vertex degrees, the core mask
                           (`vd >= min_pts`), the propagation, the relabel.

THE WEIGHTED CORE TEST (lane/cpu-training-batch3, 2026-09-14, the
dbscan-weighted lane, which the 136-lane record carries on all three GPU
columns). `sample_weight` changes the answer in one place,
`core_points_weighted_kernel` (`dbscan/impl/corepoints/compute.mojo`):
a row is core when its weighted degree `>= Float32(min_pts)`. The degree is
`host_weighted_degree`, a second spelling of the two device folds
(`dbscan/impl/vertexdeg/algo.mojo`), each WVD_TPB strided partials `acc =
ftz(acc + ftz(w))` then `pinned_block_sum`'s halving tree with no flush
inside and none after:
  the ball cover arm, `weighted_vertex_deg_csr_kernel`, strides CSR
  POSITIONS of the row as `rbc_eps_nn_query_fill` leaves it under
  IDENTICAL, canonicalized to ascending column (DEVIATION 551,
  `neighbors/checks/ball_cover_canonical_order.mojo`), so the host sorts
  the kernel-write-order row first;
  the brute arm, `weighted_vertex_deg_dense_kernel`, strides COLUMNS of the
  dense adjacency, adding where the bit is set.
WVD_TPB is read through `lib_block_size_for[K_LIB_WEIGHTED_VERTEX_DEG]`, a
NUMERIC row that resolves to the identity floor on every column.

NOT RESTATED, REFUSED BY NAME: an explicit `max_mbytes_per_batch` (the host
runs one batch and says so rather than pretending to size a device).

THE NEGATIVE CONTROL. `-D MOJOLEARN_HOST_SABOTAGE=1` (the routed families'
one define) increments the first final label, including noise (-1 to 0).
The earlier min_pts + 1 control missed all-noise fixtures: both thresholds
returned the same labels. This native output corruption changes a measured
label on every nonempty fit. Read back by `estimators_host_sabotage`.

The restatement is a prediction until measured. The CPU column of the
core verify (tools/ops/core_verify_column.sh, lanes core/schema/verify_lanes*.json;
the old tools/identity_break.py lane `dbscan` is at 838ad63a2e) is the
measurement.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.

from std.math import sqrt
from std.sys.compile import is_defined
from std.builtin.sort import sort

from checks.kernel_matrix import (
    K_LIB_WEIGHTED_VERTEX_DEG,
    TARGET_COLUMN,
    lib_block_size_for,
    lib_lane_width_for,
)
from checks.numerics import ftz, identical_mul_add, identical_sqrt
from neighbors.impl.ball_cover.common import (  # the one radius bound and the prunes' slack (audit w1011a, lane w1032)
    RBC_INF, RBC_METRIC_DEFAULT, rbc_cmp_bound, rbc_group_limit, rbc_landmark_in_reach, rbc_prune_floor, rbc_prune_rel,
)
from dbscan.cosine_rows import cosine_unit_rows
from neighbors.minkowski_cells import (  # lane w709a: the Minkowski metric of any power
    DBSCAN_MINKOWSKI_RADIUS, dbscan_is_minkowski, dbscan_minkowski_core, dbscan_minkowski_per_eps,
    dbscan_minkowski_power,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr
from std.atomic import Atomic
from x_decomp.host_cells import ftz_v, host_cells, mul_add_v
from core.host_predict_threads import HostF32Ptr


comptime DBSCAN_ORACLE_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()

#: `RBC_LANES` (`registers.mojo:170`), the chunk of the member scan.
comptime RBC_LANES = lib_lane_width_for[TARGET_COLUMN]()

#: Pairs per vector in the host distance scans (lane cluster-cpu).
comptime EPS_W = 8

#: `WVD_TPB` (`dbscan/impl/vertexdeg/algo.mojo`), the weighted degree's
#: stride and fold width, through the same accessor.
comptime WVD_TPB = lib_block_size_for[K_LIB_WEIGHTED_VERTEX_DEG, TARGET_COLUMN]()

#: `MAX_LABEL` (`csr.mojo`), the metric and method ids (`epsilon_neighborhood.mojo`, `runner.mojo`), restated
#: because those files import the GPU.
comptime MAX_LABEL = Int32(2147483647)
comptime DBSCAN_METRIC_L2 = 0
comptime DBSCAN_METRIC_L1 = 1
comptime DBSCAN_METRIC_COSINE = 2
comptime DBSCAN_METRIC_PRECOMPUTED = 3
comptime EPS_NN_BRUTE_FORCE = 0
comptime EPS_NN_RBC = 1
comptime RBC_SEED = UInt64(12345)


def host_eps_dist_sq(
    a: List[Float32], a_off: Int, b: List[Float32], b_off: Int, n_dims: Int,
) -> Float32:
    """`eps_dist_sq`, the ball cover's L2 fold."""
    var sum_sq = Float32(0.0)
    for i in range(n_dims):
        var diff = ftz(ftz(a[a_off + i]) - ftz(b[b_off + i]))
        sum_sq = ftz(identical_mul_add(diff,diff,sum_sq))
    return sum_sq


@always_inline
def _eps_dists8(xt: HostF32Ptr, mp: Int, q: HostF32Ptr, d: Int, pos0: Int) -> SIMD[DType.float32, EPS_W]:
    """`host_eps_dist_sq` of the query against members pos0 .. pos0+7 of the
    reordered set, one per lane, each lane the pair's own chain over the
    features ascending (`cluster/host/host_cells.mojo`)."""
    var acc = SIMD[DType.float32, EPS_W](0)
    for f in range(d):
        var diff = ftz_v[EPS_W](SIMD[DType.float32, EPS_W](q.unsafe_load(f)) - (xt.unsafe_offset(f * mp).unsafe_offset(pos0)).unsafe_load[width=EPS_W]())
        acc = ftz_v[EPS_W](mul_add_v[EPS_W](diff,diff,acc))
    return acc


def host_rbc_n_landmarks(m: Int) -> Int:
    """`rbc_n_landmarks`: floor(sqrt(m)), at least 1."""
    if m <= 1:
        return 1
    var s = Int(sqrt(Float64(m)))
    while (s + 1) * (s + 1) <= m:
        s += 1
    while s * s > m:
        s -= 1
    if s < 1:
        s = 1
    return s


def host_floyd_sample(m: Int, n_landmarks: Int, seed: UInt64) -> List[Int32]:
    """`_floyd_sample`, copied: splitmix64 draws, Floyd's sampling."""
    var picked = List[Int32]()
    var step = UInt64(0)
    for j in range(m - n_landmarks, m):
        var z = seed + step * UInt64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
        z = z ^ (z >> UInt64(31))
        step += UInt64(1)
        var t = Int32(Int(z % UInt64(j + 1)))
        var hit = False
        for q in range(len(picked)):
            if picked[q] == t:
                hit = True
                break
        if hit:
            picked.append(Int32(j))
        else:
            picked.append(t)
    return picked^


@fieldwise_init
struct RBCHostIndex(Movable):
    """What `rbc_build_index` leaves on the device, on the host."""

    var n_landmarks: Int
    var r: List[Float32]
    var x_reordered: List[Float32]
    var r_indptr: List[Int]
    var r_1nn_cols: List[Int32]
    var r_1nn_dists: List[Float32]
    var r_radius: List[Float32]
    var x_rt: List[Float32]
    """`x_reordered` feature-major, `x_rt[f * rt_stride + pos]`, flushed
    (lane cluster-cpu: eight members' distances per vector)."""
    var rt_stride: Int


def host_rbc_build(x: List[Float32], m: Int, n_cols: Int) -> RBCHostIndex:
    """`rbc_build_index` at the DBSCAN call (seed 12345, L2SqrtUnexpanded)."""
    var n_landmarks = host_rbc_n_landmarks(m)
    var picked = host_floyd_sample(m, n_landmarks, RBC_SEED)
    var r = List[Float32](length=n_landmarks * n_cols, fill=Float32(0.0))
    for k in range(n_landmarks):
        var src = Int(picked[k])
        for c in range(n_cols):
            r[k * n_cols + c] = x[src * n_cols + c]
    # rbc_landmark_1nn_kernel
    var nearest = List[Int](length=m, fill=0)
    var nearest_dist = List[Float32](length=m, fill=Float32(0.0))
    var np_ = nearest.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var ndp = host_list_ptr(nearest_dist)

    def _nn(i: Int) {imm x, imm r, imm np_, imm ndp, imm n_landmarks, imm n_cols}:
        var best = RBC_INF
        var best_k = 0
        for k in range(n_landmarks):
            var d = host_eps_dist_sq(x, i * n_cols, r, k * n_cols, n_cols)
            if d < best:
                best = d
                best_k = k
        np_[unsafe_offset=i] = best_k
        ndp.unsafe_store(i, identical_sqrt(best))

    host_cells(_nn, m, 3 * n_landmarks * n_cols)
    # counts, the exclusive scan, the slots
    var counts = List[Int](length=n_landmarks, fill=0)
    for i in range(m):
        counts[nearest[i]] += 1
    var r_indptr = List[Int](length=n_landmarks + 1, fill=0)
    for k in range(n_landmarks):
        r_indptr[k + 1] = r_indptr[k] + counts[k]
    # rbc_rank_kernel: within a landmark, ascending (distance, index). The
    # scatter's slot order is atomic and unspecified; the rank is a total
    # order so the ranked lists do not depend on it.
    var r_1nn_cols = List[Int32](length=m, fill=Int32(0))
    var r_1nn_dists = List[Float32](length=m, fill=Float32(0.0))
    var cursor = List[Int](length=n_landmarks, fill=0)
    var slot_cols = List[Int32](length=m, fill=Int32(0))
    var slot_dists = List[Float32](length=m, fill=Float32(0.0))
    for i in range(m):
        var k = nearest[i]
        var pos = r_indptr[k] + cursor[k]
        cursor[k] += 1
        slot_cols[pos] = Int32(i)
        slot_dists[pos] = nearest_dist[i]
    var rdp = host_list_ptr(r_1nn_dists)
    var rcp = r_1nn_cols.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

    # A landmark's ranks land in its own [s, e) slots only.
    def _rank(k: Int) {imm r_indptr, imm slot_dists, imm slot_cols, imm rdp, imm rcp}:
        var s = r_indptr[k]
        var e = r_indptr[k + 1]
        for p in range(s, e):
            var dp = slot_dists[p]
            var ip = slot_cols[p]
            var rank = 0
            for q in range(s, e):
                var dq = slot_dists[q]
                if dq < dp:
                    rank += 1
                elif dq == dp and slot_cols[q] < ip:
                    rank += 1
            rdp.unsafe_store(s + rank, dp)
            rcp[unsafe_offset=s + rank] = ip

    host_cells(_rank, n_landmarks, 4 * (m // n_landmarks + 1) * (m // n_landmarks + 1))
    var x_reordered = List[Float32](length=m * n_cols, fill=Float32(0.0))
    for pos in range(m):
        var src = Int(r_1nn_cols[pos])
        for c in range(n_cols):
            x_reordered[pos * n_cols + c] = x[src * n_cols + c]
    var r_radius = List[Float32](length=n_landmarks, fill=Float32(0.0))
    for k in range(n_landmarks):
        var s = r_indptr[k]
        var e = r_indptr[k + 1]
        if e <= s:
            r_radius[k] = Float32(0.0)
        else:
            r_radius[k] = r_1nn_dists[e - 1]
    var rt_stride = m + EPS_W
    var x_rt = List[Float32](length=n_cols * rt_stride, fill=Float32(0.0))
    for pos in range(m):
        for c in range(n_cols):
            x_rt[c * rt_stride + pos] = ftz(x_reordered[pos * n_cols + c])
    return RBCHostIndex(
        n_landmarks, r^, x_reordered^, r_indptr^, r_1nn_cols^, r_1nn_dists^,
        r_radius^, x_rt^, rt_stride,
    )


def host_rbc_eps_row(
    idx: RBCHostIndex, x: List[Float32], q: Int, n_cols: Int, eps: Float32,
) -> List[Int32]:
    """`block_rbc_kernel_eps_csr_pass` for one query row, the neighbors in
    the kernel's write order."""
    comptime assert RBC_LANES % EPS_W == 0, "dbscan host: the member scan's lane chunk must be a multiple of EPS_W"
    var out = List[Int32]()
    var x_base = n_cols * q
    var eps_cmp = rbc_cmp_bound(RBC_METRIC_DEFAULT, eps)
    var slack_rel = rbc_prune_rel(RBC_METRIC_DEFAULT, n_cols)
    var slack_floor = rbc_prune_floor(RBC_METRIC_DEFAULT, Float32(2.0), n_cols)
    var qf = List[Float32](length=n_cols, fill=Float32(0.0))
    for c in range(n_cols):
        qf[c] = ftz(x[x_base + c])
    var qp = host_list_ptr(qf)
    var xtp = host_list_ptr(idx.x_rt)
    var mp = idx.rt_stride
    var dist8 = SIMD[DType.float32, EPS_W](0)
    var cur_k0 = 0
    while cur_k0 < idx.n_landmarks:
        # The lane group: every admitted landmark of the group, ascending.
        for lane in range(RBC_LANES):
            var cur_k = cur_k0 + lane
            if cur_k >= idx.n_landmarks:
                break
            var lane_r_cmp = host_eps_dist_sq(x, x_base, idx.r, cur_k * n_cols, n_cols)
            if not rbc_landmark_in_reach(
                RBC_METRIC_DEFAULT, lane_r_cmp, eps, idx.r_radius[cur_k], slack_rel, slack_floor
            ):
                continue
            var r_start = idx.r_indptr[cur_k]
            var r_size = idx.r_indptr[cur_k + 1] - r_start
            var cur_r_dist = identical_sqrt(lane_r_cmp)
            var group_limit = rbc_group_limit(eps, cur_r_dist, slack_rel, slack_floor)
            var limit = (r_size // RBC_LANES) * RBC_LANES
            # The ragged tail chunk, lanes ascending.
            var min_warp_dist = cur_r_dist
            if limit < r_size:
                min_warp_dist = idx.r_1nn_dists[r_start + limit]
            for lid in range(RBC_LANES):
                var i = limit + lid
                if i < r_size:
                    if lid % EPS_W == 0:
                        dist8 = _eps_dists8(xtp, mp, qp, n_cols, r_start + i)
                    var dist = dist8[lid % EPS_W]
                    if dist <= eps_cmp:
                        out.append(idx.r_1nn_cols[r_start + i])
            var i0 = limit
            if cur_r_dist - min_warp_dist > group_limit:
                i0 = 0
            while i0 >= RBC_LANES:
                i0 -= RBC_LANES
                var min_warp_dist2 = idx.r_1nn_dists[r_start + i0]
                for lid in range(RBC_LANES):
                    if lid % EPS_W == 0:
                        dist8 = _eps_dists8(xtp, mp, qp, n_cols, r_start + i0 + lid)
                    var dist2 = dist8[lid % EPS_W]
                    if dist2 <= eps_cmp:
                        out.append(idx.r_1nn_cols[r_start + i0 + lid])
                if cur_r_dist - min_warp_dist2 > group_limit:
                    i0 = 0
        cur_k0 += RBC_LANES
    _ = qf^
    return out^


def host_brute_eps_row(
    x: List[Float32], q: Int, n_rows: Int, n_cols: Int, thresh: Float32, metric: Int,
    xt: List[Float32] = List[Float32](),
) -> List[Int32]:
    """`eps_unexp_neigh_kernel` for one query row against every row."""
    var out = List[Int32]()
    var x_base = q * n_cols
    if metric == DBSCAN_METRIC_PRECOMPUTED:
        # the device precomputed-neighbourhood kernel (DEVIATION 5114): row q of the
        # distance matrix against `Float32(eps)` (one comparison, no arithmetic).
        for j in range(n_rows):
            if x[x_base + j] <= thresh:
                out.append(Int32(j))
        return out^
    if metric > DBSCAN_METRIC_PRECOMPUTED:
        # lane w709a: the Minkowski metric of any power, `eps_minkowski_neigh_kernel`'s body (`thresh` is 1 / eps)
        var p = dbscan_minkowski_power(metric)
        for j in range(n_rows):  # native data loop (this query's pairs)
            var acc = Float32(0.0)
            for k in range(n_cols):  # native data loop (one pair's features)
                acc = dbscan_minkowski_core(acc, x[x_base + k], x[j * n_cols + k], p, thresh)
            if acc <= DBSCAN_MINKOWSKI_RADIUS:
                out.append(Int32(j))
        return out^
    if len(xt) > 0:
        # Eight rows per vector (`xt` feature-major, flushed, stride
        # `n_rows + EPS_W`): each lane the pair's own chain, in the order
        # below; rows appended in ascending order as before.
        var xtp = host_list_ptr(xt)
        var mp = n_rows + EPS_W
        var j0 = 0
        while j0 < n_rows:
            var acc = SIMD[DType.float32, EPS_W](0)
            for k in range(n_cols):
                var qv = SIMD[DType.float32, EPS_W](x[x_base + k])
                var diff = ftz_v[EPS_W](qv - (xtp.unsafe_offset(k * mp).unsafe_offset(j0)).unsafe_load[width=EPS_W]())
                if metric == DBSCAN_METRIC_L1:
                    acc = ftz_v[EPS_W](acc + abs(diff))
                else:
                    acc = ftz_v[EPS_W](mul_add_v[EPS_W](diff,diff,acc))
            for l in range(EPS_W):
                if j0 + l < n_rows and acc[l] <= thresh:
                    out.append(Int32(j0 + l))
            j0 += EPS_W
        return out^
    for j in range(n_rows):
        var acc = Float32(0.0)
        var y_base = j * n_cols
        for k in range(n_cols):
            var diff = ftz(x[x_base + k] - ftz(x[y_base + k]))
            if metric == DBSCAN_METRIC_L1:
                acc = ftz(acc + abs(diff))
            else:
                acc = ftz(identical_mul_add(diff,diff,acc))
        if acc <= thresh:
            out.append(Int32(j))
    return out^


def host_metric_threshold(metric: Int, eps: Float64) -> Float32:
    """`dbscan_metric_threshold`."""
    if metric == DBSCAN_METRIC_L1 or metric == DBSCAN_METRIC_PRECOMPUTED:
        return Float32(eps)
    if metric == DBSCAN_METRIC_COSINE:
        return Float32(2.0 * eps)
    if dbscan_is_minkowski(metric):
        return dbscan_minkowski_per_eps(eps)
    return rbc_cmp_bound(RBC_METRIC_DEFAULT, Float32(eps))


def host_weak_cc(
    mut labels: List[Int32],
    row_ptr: List[Int],
    col_ind: List[Int32],
    core: List[UInt8],
    n_rows: Int,
    max_iterations: Int,
) raises -> Int:
    """`weak_cc_batched` over one batch of every row (the IDENTICAL gated
    route, `dbscan/impl/sparse/detail/csr.mojo`); returns the pass count.

    SYNCHRONOUS, AS THE DEVICE (lane r17-cpu-side, 2026-12-01). Each pass
    reads the state at its start (`labels`) and lowers a copy of it
    (`work`): `weak_cc_snapshot_kernel`, `weak_cc_label_gated_kernel`. When
    a pass changed a core label, the commit pointer-jumps every core vertex
    on the pass's result (`weak_cc_commit_gated_kernel`); the state becomes
    the result either way (a pass that changed only border labels still
    keeps them). This was the one-thread row-order schedule with no pointer
    jump: the same fixed point, but a different pass count (`n_iter_`,
    hashed by `training_digest_`): CPU against NVIDIA and AMD on
    generic-digest-linear/denormal_ftz at f2929bd12ddd. Every pass is now a
    function of its start state, so the rows run as independent tasks and
    the count is the device's."""
    for i in range(n_rows):
        if core[i] != UInt8(0):
            labels[i] = Int32(i + 1)
        else:
            labels[i] = MAX_LABEL
    var work = labels.copy()
    var flags = List[UInt8](length=n_rows, fill=UInt8(0))
    var lp = labels.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var wp = work.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var fp = flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    # One row of `weak_cc_label_gated_kernel`, statement for statement: every read from the start state `lp`,
    # every lowering an atomic minimum into `wp` (a minimum is the same in any order, so the rows run as
    # independent tasks); `fp[i]` = 1 where the kernel's thread would write its gate cell.
    def _row(i: Int) {imm lp, imm wp, imm fp, imm row_ptr, imm col_ind, imm core}:
        var ci = lp[unsafe_offset=i]
        var ci_mod = False
        var ci_allow_prop = core[i] != UInt8(0)
        var hit = False
        for p in range(row_ptr[i], row_ptr[i + 1]):
            var j = Int(col_ind[p])
            var cj = lp[unsafe_offset=j]
            var cj_allow_prop = core[j] != UInt8(0)
            if ci < cj and ci_allow_prop:
                _ = Atomic.min(wp.unsafe_offset(j), ci)
                if cj_allow_prop:
                    hit = True
            elif ci > cj and cj_allow_prop:
                ci = cj
                ci_mod = True
        if ci_mod:
            _ = Atomic.min(wp.unsafe_offset(i), ci)
            if ci_allow_prop:
                hit = True
        fp[unsafe_offset=i] = UInt8(1) if hit else UInt8(0)

    var passes = 0
    var converged = False
    for _it in range(max_iterations):
        def _snap(v: Int) {imm lp, imm wp}:
            wp[unsafe_offset=v] = lp[unsafe_offset=v]
        host_parallelize(_snap, n_rows, n_rows)
        host_parallelize(_row, n_rows, 8 * (n_rows + Int(row_ptr[n_rows])))
        var changed = False
        for v in range(n_rows):  # driver-loop: over the pass's per-row flags, any set
            if flags[v] != UInt8(0):
                changed = True
                break
        passes += 1
        # the commit: the state becomes the pass's result, pointer-jumped on core rows when a core label moved
        def _commit(v: Int) {imm lp, imm wp, imm core, imm changed}:
            var l = wp[unsafe_offset=v]
            if changed and core[v] != UInt8(0) and l != MAX_LABEL:
                var up = wp[unsafe_offset=Int(l) - 1]
                if up < l:
                    l = up
            lp[unsafe_offset=v] = l
        host_parallelize(_commit, n_rows, 4 * n_rows)
        if not changed:
            converged = True
            break
    _ = work^
    _ = flags^
    if not converged:
        raise Error(
            "weak_cc_batched: label propagation did not converge in "
            + String(max_iterations)
            + " passes. Under identical a truncated propagation"
            " is refused rather than returned: its labels are a"
            " snapshot of the atomic order on THIS machine, not a"
            " function of the graph. Raise max_iterations."
        )
    return passes


def host_make_monotonic(mut labels: List[Int32], n_rows: Int):
    """`make_monotonic` then `relabel_for_skl_kernel`."""
    var seen = List[Int32](length=n_rows, fill=Int32(0))
    for i in range(n_rows):
        var l = labels[i]
        if l != MAX_LABEL:
            seen[Int(l) - 1] = Int32(1)
    var rank = List[Int32](length=n_rows, fill=Int32(0))
    var running = Int32(0)
    for i in range(n_rows):
        rank[i] = running
        running += seen[i]
    for i in range(n_rows):
        var l = labels[i]
        if l != MAX_LABEL:
            labels[i] = rank[Int(l) - 1] + Int32(1)
    for i in range(n_rows):
        if labels[i] == MAX_LABEL:
            labels[i] = Int32(-1)
        else:
            labels[i] = labels[i] - Int32(1)


def host_weighted_degree(
    row: List[Int32], weights: List[Float32], by_column: Bool, n_rows: Int, first: Int = 0, count: Int = -1,
) -> Float32:
    """One row's weighted degree. `row` is the row's neighbor columns in
    ASCENDING order, or with `count` >= 0 the `count` of them from `first`
    on (a CSR's columns, read where they are). `by_column` False is `weighted_vertex_deg_csr_kernel`
    (thread `t` strides CSR positions `t, t + WVD_TPB, ...`); True is
    `weighted_vertex_deg_dense_kernel` (thread `t` strides columns `t, t +
    WVD_TPB, ...` over all `n_rows`, adding where the adjacency bit is set).
    Both close on the halving tree `red[t] = red[t] + red[t + step]`."""
    comptime assert (WVD_TPB & (WVD_TPB - 1)) == 0, (
        "dbscan host: the halving tree needs a power-of-two block"
    )
    var red = List[Float32](length=WVD_TPB, fill=Float32(0.0))
    var end = first + (len(row) if count < 0 else count)
    if by_column:
        # Column `c` belongs to thread `c % WVD_TPB`, and each thread walks
        # its columns ascending, so the ascending row distributes exactly.
        for p in range(first, end):
            var c = Int(row[p])
            var t = c % WVD_TPB
            red[t] = ftz(red[t] + ftz(weights[c]))
    else:
        for t in range(WVD_TPB):
            var acc = Float32(0.0)
            var p = first + t
            while p < end:
                acc = ftz(acc + ftz(weights[Int(row[p])]))
                p += WVD_TPB
            red[t] = acc
    var step = WVD_TPB // 2
    while step > 0:
        for t in range(step):
            red[t] = red[t] + red[t + step]
        step //= 2
    return red[0]


def host_sorted_row(row: List[Int32]) -> List[Int32]:
    """A CSR row in ascending column order; the columns are unique.

    The weighted RBC path needs this exact order before distributing the
    columns across the pinned reduction's lanes.  Use the standard host sort
    rather than insertion sort: a dense epsilon neighbourhood can contain
    every sample, and doing a quadratic sort independently for every row
    made the CPU product and its identity proof needlessly quadratic on top
    of neighbourhood construction.  Sorting integer column ids performs no
    floating-point arithmetic and therefore cannot move the weighted fold's
    bits.
    """
    var out = row.copy()
    sort(out)
    return out^


def _empty_rows(n: Int) -> List[List[Int32]]:
    """`n` empty neighbor rows, one slot per query row for the row tasks."""
    var rows = List[List[Int32]](capacity=n)
    for _ in range(n):
        rows.append(List[Int32]())
    return rows^


@fieldwise_init
struct DBSCANHostFit(Movable):
    var labels: List[Int32]
    var passes: Int
    #: the core mask the propagation read, 1 where the core test held
    #: (lane/inference-transductive-predict, 2026-09-15, for
    #: `DBSCAN(prediction_data=True)`); the device copies its own.
    var core: List[UInt8]


def host_dbscan_fit(
    x: List[Float32],
    n_samples: Int,
    n_features: Int,
    eps: Float64,
    min_samples: Int,
    max_iterations: Int,
    eps_nn_method: Int,
    metric: Int,
    weights: List[Float32] = List[Float32](),
    has_weights: Bool = False,
) raises -> DBSCANHostFit:
    """`dbscan_fit` (`dbscan/estimator.mojo`) without the DeviceContext,
    one batch of every row."""
    if n_samples < 1 or n_features < 1:
        raise Error(
            "dbscan_fit needs n_samples and n_features >= 1: got "
            + String(n_samples)
            + ", "
            + String(n_features)
        )
    if not (eps > 0.0):
        raise Error("dbscan_fit needs eps > 0, got " + String(eps))
    if min_samples < 1:
        raise Error("dbscan_fit needs min_samples >= 1, got " + String(min_samples))
    if eps_nn_method != EPS_NN_RBC and eps_nn_method != EPS_NN_BRUTE_FORCE:
        raise Error(
            "dbscan_fit: eps_nn_method must be EPS_NN_RBC (1) or"
            " EPS_NN_BRUTE_FORCE (0), got " + String(eps_nn_method)
        )
    if metric < DBSCAN_METRIC_L2 or (metric > DBSCAN_METRIC_PRECOMPUTED and not dbscan_is_minkowski(metric)):
        raise Error(
            "dbscan_fit: metric must be DBSCAN_METRIC_L2 (0), L1 (1),"
            " COSINE (2), PRECOMPUTED (3) or a Minkowski power's word, got " + String(metric)
        )
    if metric == DBSCAN_METRIC_PRECOMPUTED and n_features != n_samples:
        raise Error(
            "dbscan_fit: metric='precomputed' needs the n x n distance"
            " matrix, got " + String(n_samples) + " x " + String(n_features)
        )
    var cap = max_iterations
    if cap <= 0:
        cap = n_samples + 1

    var n_rows = n_samples
    var sparse_rbc_mode = eps_nn_method == EPS_NN_RBC
    if sparse_rbc_mode and n_features > Int(MAX_LABEL) // n_rows:
        sparse_rbc_mode = False
    if sparse_rbc_mode and metric != DBSCAN_METRIC_L2:
        raise Error(
            "dbscan: metric code " + String(metric) + " is served by"
            " the BRUTE_FORCE arm only. The ball cover's landmark radii and"
            " its triangle-inequality bounds are computed as Euclidean"
            " distances, so an L1 query needs an L1 index, which does not"
            " exist yet. Pass algorithm='brute'."
        )
    if not sparse_rbc_mode and n_rows * n_rows >= Int(MAX_LABEL):
        raise Error(
            "An overflow occurred with the current choice of precision and"
            " the number of samples. (Max allowed batch size is "
            + String(Int(MAX_LABEL) // n_rows)
            + ", but was "
            + String(n_rows)
            + ")."
        )

    # The eps neighborhood of every row, CSR, in the arm's write order.
    var row_ptr = List[Int](length=n_rows + 1, fill=0)
    var col_ind = List[Int32]()
    var wght_sum = List[Float32]()
    if has_weights and len(weights) != n_rows:
        raise Error(
            "dbscan_fit: sample_weight holds " + String(len(weights))
            + " values, n_samples is " + String(n_rows)
        )
    if sparse_rbc_mode:
        var index = host_rbc_build(x, n_rows, n_features)
        var eps_radius = Float32(eps)
        # Every query row is independent: rows run as tasks into their own
        # slots, then the CSR is laid out in row order as before.
        var rows = _empty_rows(n_rows)
        var rows_p = rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        wght_sum = List[Float32](length=n_rows if has_weights else 0, fill=Float32(0.0))
        var wp = wght_sum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

        # THE ROW IN ASCENDING COLUMN ORDER (lane r17-wave3, 2026-12-02): the device's CSR is DEVIATION 551's
        # canonical order (`rbc_canonicalize_row_order`, neighbors/impl/ball_cover/registers.mojo, every
        # IDENTICAL fill, both the two-loop and the bitmap arm), and the label pass walks a row in order: a
        # pull lowers `ci` and every later push carries the lowered value (`weak_cc_label_gated_kernel`). The
        # kernel's write order here (landmark groups, member chunks backward) gave other per-pass labels and so
        # another pass count: `n_iter_` (generic-attrs-linear base/dupes, generic-digest-linear base:
        # training_digest_) differed on the CPU column alone at 669a8529a4, the fixed point (labels) the same.
        # The weighted degree already read this order; it now reads the same one sorted row.
        def _rbc_row(q: Int) {imm index, imm x, imm weights, imm rows_p, imm wp, imm n_features, imm eps_radius, imm has_weights, imm n_rows}:
            var row = host_sorted_row(host_rbc_eps_row(index, x, q, n_features, eps_radius))
            if has_weights:
                wp[unsafe_offset=q] = host_weighted_degree(row, weights, False, n_rows)
            rows_p[unsafe_offset=q] = row^

        host_cells(_rbc_row, n_rows, 8 * n_features * (host_rbc_n_landmarks(n_rows) + 64))
        for q in range(n_rows):
            for p in range(len(rows[q])):
                col_ind.append(rows[q][p])
            row_ptr[q + 1] = len(col_ind)
        # NO int32 EDGE BOUND HERE (lane dbscan-int64, 2026-09-29). The
        # device's bound is its int32 CSR offsets, and the device now meets
        # it by splitting the batch rather than refusing. This CSR's offsets
        # are `row_ptr: List[Int]` (64-bit) and its column ids are row
        # numbers below `n_rows`, so no edge count can wrap it; the refusal
        # that stood here was inherited from the device and bound nothing
        # real. What does bind is MEMORY: this host fit holds the WHOLE
        # graph, 4 bytes per edge in `col_ind` (plus the per-row lists while
        # it is laid out), where the device holds one batch's columns.
    else:
        var thresh = host_metric_threshold(metric, eps)
        # DEVIATION 5113: the device's unit rows, by the same host code.
        var xs = cosine_unit_rows(x, n_rows, n_features, "dbscan_fit") if metric == DBSCAN_METRIC_COSINE else x.copy()
        var rows = _empty_rows(n_rows)
        var rows_p = rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        wght_sum = List[Float32](length=n_rows if has_weights else 0, fill=Float32(0.0))
        var wp = wght_sum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var xt = List[Float32]()
        if metric < DBSCAN_METRIC_PRECOMPUTED:
            var mp = n_rows + EPS_W
            xt = List[Float32](length=n_features * mp, fill=Float32(0.0))
            for j in range(n_rows):
                for k in range(n_features):
                    xt[k * mp + j] = ftz(xs[j * n_features + k])

        def _brute_row(q: Int) {imm xs, imm xt, imm weights, imm rows_p, imm wp, imm n_rows, imm n_features, imm thresh, imm metric, imm has_weights}:
            var row = host_brute_eps_row(xs, q, n_rows, n_features, thresh, metric, xt)
            if has_weights:
                wp[unsafe_offset=q] = host_weighted_degree(row, weights, True, n_rows)
            rows_p[unsafe_offset=q] = row^

        host_cells(_brute_row, n_rows, 3 * n_rows * n_features)
        for q in range(n_rows):
            for p in range(len(rows[q])):
                col_ind.append(rows[q][p])
            row_ptr[q + 1] = len(col_ind)
    return host_dbscan_stages(row_ptr, col_ind, wght_sum, n_rows, min_samples, cap, has_weights)


def host_dbscan_stages(
    row_ptr: List[Int], col_ind: List[Int32], wght_sum: List[Float32], n_rows: Int, min_samples: Int, cap: Int,
    has_weights: Bool,
) raises -> DBSCANHostFit:
    """DBSCAN's STAGES AFTER ITS NEIGHBOURHOODS, one body (lane w749b: `host_dbscan_fit`'s last statements, moved
    here unchanged so that the fit from neighbours found elsewhere, `host_dbscan_fit_given`, runs the same ones): the
    core mask from the CSR's row lengths (or the weighted degrees), the propagation over one batch of every row,
    the monotonic labels. `host_dbscan_fit` calls it where those statements stood."""
    # the device core-points kernel's rule (one comparison): vd >= min_pts, vd the row's neighbor
    # count (the row itself included, its distance being zero).
    var core = List[UInt8](length=n_rows, fill=UInt8(0))
    var min_pts = min_samples
    if has_weights:
        # `core_points_weighted_kernel`: the float compared directly.
        for i in range(n_rows):
            core[i] = UInt8(1) if wght_sum[i] >= Float32(min_pts) else UInt8(0)
    else:
        for i in range(n_rows):
            var vd = row_ptr[i + 1] - row_ptr[i]
            core[i] = UInt8(1) if vd >= min_pts else UInt8(0)

    var labels = List[Int32](length=n_rows, fill=MAX_LABEL)
    var passes = host_weak_cc(labels, row_ptr, col_ind, core, n_rows, cap)
    host_make_monotonic(labels, n_rows)
    comptime if DBSCAN_ORACLE_HOST_SABOTAGE:
        # Corrupt an actual native label, even when every row is noise.
        # Production labels are -1 or at most n_rows - 1, so this fits Int32.
        labels[0] += 1
    return DBSCANHostFit(labels^, passes, core^)


def host_dbscan_fit_given(
    starts: List[Int32], cols: List[Int32], n_rows: Int, min_samples: Int, max_iterations: Int,
    weights: List[Float32], has_weights: Bool,
) raises -> DBSCANHostFit:
    """DBSCAN FROM NEIGHBOURS FOUND ELSEWHERE, the host column (lane w749b; dbscan/impl/given_neighbors.mojo is the
    device column and says what the fit is): `starts` (n_rows + 1) and `cols` are the CSR of every row's
    eps-neighbourhood, each row's columns ascending and the row itself among them (the tree's radius query:
    cluster/neighbor_search.mojo). The weighted degree of a row is `host_weighted_degree` over its CSR positions
    (the ball-cover arm's form, which the device's `weighted_vertex_deg_csr` states), the rows as independent tasks;
    then `host_dbscan_stages`."""
    if n_rows < 1:
        raise Error("No rows in the input array. DBSCAN cannot be fitted!")
    if min_samples < 1:
        raise Error("dbscan_fit needs min_samples >= 1, got " + String(min_samples))
    if len(starts) != n_rows + 1 or Int(starts[n_rows]) != len(cols):
        raise Error("dbscan_fit: the given neighbourhoods hold " + String(len(starts)) + " row starts and "
            + String(len(cols)) + " neighbour rows for " + String(n_rows) + " rows")
    if has_weights and len(weights) != n_rows:
        raise Error(
            "dbscan_fit: sample_weight holds " + String(len(weights))
            + " values, n_samples is " + String(n_rows)
        )
    var cap = max_iterations
    if cap <= 0:
        cap = n_rows + 1
    var row_ptr = List[Int](length=n_rows + 1, fill=0)
    for q in range(n_rows + 1):  # native data loop (the row starts widened once; the stages index with Int)
        row_ptr[q] = Int(starts[q])
    var wght_sum = List[Float32](length=n_rows if has_weights else 0, fill=Float32(0.0))
    if has_weights:
        # each row's columns read in place (audit w761: a list a row, filled with a copy of them)
        def _degree(q: Int) {imm cols, imm row_ptr, imm weights, mut wght_sum, imm n_rows}:
            wght_sum[q] = host_weighted_degree(cols, weights, False, n_rows, row_ptr[q], row_ptr[q + 1] - row_ptr[q])

        host_cells(_degree, n_rows, 8 * max(len(cols) // max(n_rows, 1), 1))
    return host_dbscan_stages(row_ptr, cols, wght_sum, n_rows, min_samples, cap, has_weights)
