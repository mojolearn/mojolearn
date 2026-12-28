# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN piece of the decomp lane's manifold estimators (lane entangled-mkit,
2026-11-12): ClassicalMDS, MDS, Isomap and LocallyLinearEmbedding as typed
steps on the typed kit (bindings/mani_kit_run.mojo `MRun`), statement for
statement the steps bindings/mani_decomp_native.mojo ran on the
Python-holding MKit: the same x_decomp operations, operands, float32 scalars
and order, the Lanczos batches, the shift-invert LLE solve and SMACOF with the
same float64 stopping tests. The door (bindings/mani_decomp_native.mojo)
unpacks the settings and inputs into the typed values below, releases the GIL
around each step and packs the results; nothing here holds or calls Python.
"""
from std.math import inf, sqrt
from checks.numerics import identical_mul64
from x_decomp.mani_kit_run import (
    MRun, MK_F32P, MK_F64P,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_SQRT, OP_SQ, OP_SCALE, OP_FMA, OP_ADDS, OP_GTS, OP_MIN, OP_LE,
    OP_ROOT_WITHIN, OP_APART, OP_MINS,
    SEL_MAXABS, SEL_MAX, SEL_MIN,
)
from x_decomp.descriptor_schema import XD_DEV_DOWNLOAD
from x_decomp.descriptor_mani_schema import (
    XD_LANCZOS, XD_EIGH_TRIDIAG, XD_DEV_LANCZOS, XD_DEV_EIGH_TRIDIAG, XD_LLE_ITERATE, XD_MDS_FIT,
)
from x_decomp.lanczos_step import LZ_TOP_MAX_BASIS, lz_top_cap, lz_top_tol, lz_top_width  # tol and max_iter

comptime _LANCZOS_MIN_N = 200
comptime _LANCZOS_MAX_NC = 10
comptime _LANCZOS_DEV_MAX_FLOATS = 1 << 26
comptime _LLE_ITER_MIN_N = 200
comptime _LLE_ITER_MAX_K = 10
comptime _LLE_SUBSPACE_TOL = 1e-5
comptime _LLE_STALL_TOL = 1e-2
comptime _LLE_NULL_GUARD = 1e-3
comptime _LLE_NULL_FLOOR = 8.0
comptime _F32_EPS = 1.1920928955078125e-07

# `_metric_spec` outcomes the door resolves (the kinds 0 .. 4 of pdist, or
# the two named routes that never went through `_metric_spec`)
comptime MANI_METRIC_PRECOMPUTED = -2
comptime MANI_METRIC_EUCLIDEAN = -1

# LLE methods
comptime LLE_STANDARD = 0
comptime LLE_LTSA = 1
comptime LLE_HESSIAN = 2
comptime LLE_MODIFIED = 3

# MDS starts
comptime MDS_INIT_ARRAY = 0
comptime MDS_INIT_CLASSICAL = 1
comptime MDS_INIT_RANDOM = 2


def mani_finite(v: Float64) -> Bool:
    """`math.isfinite(v)`."""
    return v - v == 0.0


def mani_col_range(a: Int, b: Int) -> List[Int]:
    var idx = List[Int]()
    for j in range(a, b):  # native data loop (not a driver loop), no CPython call: (columns: a column range): bounded by the caller
        idx.append(j)
    return idx^


def mani_desc_range(start: Int, count: Int) -> List[Int]:
    """`list(range(start, start - count, -1))`."""
    var idx = List[Int]()
    for t in range(count):  # driver-loop: native Mojo values, no CPython call: (components: the selected positions): bounded by n_components
        idx.append(start - t)
    return idx^


def mani_dist(mut run: MRun, k: Int, a: Int, b: Int, kind: Int, pw: Float64, same: Bool) raises -> Int:
    """`_dist(k, A, B, kind, pw, same)`."""
    if kind == 0:
        var sq = run.sqdist(k, a, b)
        return run.ew(k, OP_SQRT, sq)
    var d = run.pdist(k, a, b, kind, pw)
    if same and kind == 4:
        run.fill0(k, d, 0, run.r(b) + 1, min(run.r(a), run.r(b)))
    return d


def mani_dist_within(mut run: MRun, k: Int, a: Int, b: Int, kind: Int, pw: Float64, same: Bool, r: Float64) raises -> Int:
    """`mani_dist` for a radius graph (lane w1011: ONE BOUNDARY RULE for a row exactly at the radius). The euclidean
    distance is decided in its SQUARED form, d^2 <= r^2 in float32, as a tree's radius query, the radius neighbours and
    DBSCAN decide it (neighbors/impl/ball_cover/common.mojo `rbc_cmp_bound`; scikit-learn's reduced distance): the
    distances within the radius, infinity beyond it (read with MANI_CUT_RADIUS). It compared the rounded root with r,
    so a row whose d^2 is one step above r^2 was a neighbour of the pairwise route and not of the tree's. The launches
    are `mani_dist`'s. The other metrics compare the distance itself on both routes: their distances come uncut."""
    if kind != 0:
        return mani_dist(run, k, a, b, kind, pw, same)
    var bound = Float32(r)
    return run.ew(k, OP_ROOT_WITHIN, run.sqdist(k, a, b), s=Float64(bound * bound))


def mani_knn(mut run: MRun, k: Int, q: Int, x: Int, nn: Int, exclude_self: Bool, kind: Int,
             pw: Float64) raises -> Tuple[Int, Int]:
    """`_knn_mats(k, Q, X, nn, exclude_self, kind, pw)`."""
    var d: Int
    if kind == 0:
        d = run.sqdist(k, q, x)
    else:
        d = mani_dist(run, k, q, x, kind, pw, exclude_self)
    return run.graph_knn(k, d, nn, exclude_self)


def mani_all_within(mut run: MRun, k: Int, a: Int, b: Int, kind: Int, pw: Float64, same: Bool, r: Float64,
                    all_dst: Int) raises -> Int:
    """`mani_dist_within`, or `all_dst` where the distances are given (not cut: a metric other than the euclidean one)."""
    return all_dst if all_dst >= 0 else mani_dist_within(run, k, a, b, kind, pw, same, r)


def mani_all_knn(mut run: MRun, k: Int, q: Int, x: Int, nn: Int, exclude_self: Bool, kind: Int, pw: Float64,
                 all_dst: Int) raises -> Tuple[Int, Int]:
    """`mani_knn`, or the same selection in `all_dst` where the distances are given."""
    if all_dst >= 0:
        return run.graph_knn(k, all_dst, nn, exclude_self)
    return mani_knn(run, k, q, x, nn, exclude_self, kind, pw)


def mani_missing_far(mut run: MRun, k: Int, d: Int) raises -> Int:
    """The distances of rows with missing values, a pair without one (NaN: no feature present in both rows) at infinity:
    the graph takes such a pair last (the cells' comparisons read no NaN). One pass, once per fit or transform by
    'nan_euclidean'."""
    var far = run.ew(k, OP_MINS, d, s=inf[DType.float64]())
    return far


def mani_refuse_unreached(mut run: MRun, k: Int, d: Int) raises:
    """Isomap over given distances: a geodesic without a finite length refuses the call, never an embedding of infinities
    (a pair of rows with no feature present in both has no distance under 'nan_euclidean', and the graph had to take one).
    One reduction, one word read, once per fit or transform that reads given distances."""
    if not mani_finite(run.at(run.reduce(k, d, SEL_MAX), 0)):
        raise Error("ValueError: Isomap: a row of X has no finite distance to enough of the training rows; under "
                    + "'nan_euclidean' two rows need a feature that is present in both")


def mani_refuse_asymmetric(mut run: MRun, k: Int, m: Int) raises:
    """MDS and ClassicalMDS by 'precomputed': a matrix that is not square, or not symmetric within numpy.allclose's
    tolerances (atol 1e-10, rtol 1e-5), refused in the words of scikit-learn's check_symmetric. One transpose, one pass
    and one word read, once per fit of a given matrix."""
    if run.r(m) != run.c(m):
        raise Error("ValueError: array must be 2-dimensional and square. shape = (" + String(run.r(m)) + ", "
                    + String(run.c(m)) + ")")
    if run.at(run.reduce(k, run.ew(k, OP_APART, m, run.t(m, k), s=1e-10), SEL_MAX), 0) != 0.0:
        raise Error("ValueError: Array must be symmetric")


def mani_center(mut run: MRun, k: Int, kk: Int) raises -> Tuple[Int, Int, Int]:
    """`_center_kernel(k, K)`: (Kc, column means 1 x n, total mean 1 x 1)."""
    var n = run.r(kk)
    var col = run.ew(k, OP_SCALE, run.colsum(k, kk), s=1.0 / Float64(n))
    var allm = run.ew(k, OP_SCALE, run.total(k, col), s=1.0 / Float64(n))
    var row = run.ew(k, OP_SCALE, run.rowsum(k, kk), s=1.0 / Float64(run.c(kk)))
    var t1 = run.ew(k, OP_SUB, kk, col)
    var t2 = run.ew(k, OP_SUB, t1, row)
    var kc = run.ew(k, OP_ADD, t2, allm)
    return (kc, col, allm)


def mani_kdot(mut run: MRun, k: Int, a: Int, b: Int) raises -> Float64:
    """`_kdot(k, a, b)`: float(a^T b)."""
    var p = run.mm(k, a, b, True, False)
    return run.at(p, 0)


def mani_lanczos_top(mut run: MRun, k: Int, a: Int, nc: Int, tol: Float64 = 0.0,
                     max_iter: Int = 0) raises -> Tuple[Bool, Int, Int]:
    """`_lanczos_top(k, A, nc)`: (found, values, vectors); not found when the
    basis cap is reached unconverged (the caller then runs the exact solve,
    or raises where the solver was named). `tol`, `max_iter`: eigsh's (0: its
    default and None), x_decomp/lanczos_step.mojo `lz_top_tol`, `lz_top_cap`."""
    var n = run.r(a)
    var cap = lz_top_cap(n, nc, max_iter)
    var small = lz_top_tol(tol)
    if (cap + 1) * n > _LANCZOS_DEV_MAX_FLOATS:
        return Tuple[Bool, Int, Int](False, -1, -1)
    var q = run.ew(k, OP_ADDS, run.rand(k, n, 1, 0x1A2C05, 91, 0), s=-0.5)
    q = run.ew(k, OP_SCALE, q, s=1.0 / sqrt(mani_kdot(run, k, q, q)))
    # the batch's alphas and betas: a host store, made once per solve
    var ab = run.zeros(1, 2 * cap)
    var resident = run.images[k].resident
    var qd: Int
    var abd = -1
    var aid = -1
    if resident:
        qd = run.dout(k, cap + 1, n)
        run.place_rows(k, qd, run.reshape(q, 1, n), 0)
        abd = run.dout(k, 1, 2 * cap)
        aid = run.device(k, a)
    else:
        qd = run.zeros(cap + 1, n)
        run.place_rows(k, qd, run.reshape(q, 1, n), 0)
    var alphas = List[Float64]()
    var betas = List[Float64]()
    var m = lz_top_width(n, nc)
    var j = 0
    var stop = False
    var th = -1
    var yv = -1
    var top = List[Int]()
    while True:  # driver-loop: over Lanczos basis growth rounds (at most log2(LZ_TOP_MAX_BASIS / 20) + 1)
        if j < m and not stop:
            # `_lanczos_batch`: steps j .. m - 1, then their alphas and betas
            # up to the first breakdown
            if resident:
                _ = run.dcall(k, XD_DEV_LANCZOS, [aid, run.did_of(qd), run.did_of(abd), n, j, m, cap])
                _ = run.hcall(k, XD_DEV_DOWNLOAD, [run.addr(ab)], [run.did_of(abd), 2 * cap])
            else:
                var pa = run.addr(a)
                _ = run.hcall(k, XD_LANCZOS, [pa, run.addr(qd), run.addr(ab)], [n, j, m, cap])
            var abp = run.ptr(ab)
            var reached = m
            var broke = False
            for jj in range(j, m):  # driver-loop: over this batch's Lanczos steps (at most LZ_TOP_MAX_BASIS)
                var av = Float64(abp[unsafe_offset=jj])
                var bv = Float64(abp[unsafe_offset=cap + jj])
                alphas.append(av)
                betas.append(bv)
                # a zero beta is a breakdown the step already took (the next row
                # is the breakdown vector, T decouples); only an exhausted
                # basis (LZ_EXHAUSTED, x_decomp/lanczos_step.mojo) or n
                # steps stop (lane nf-leftovers, 2026-12-02; before: a stop
                # at beta <= 1e-30 max(1, |alpha|))
                if bv < 0.0 or jj + 1 == n:
                    reached = jj + 1
                    broke = True
                    break
            j = reached
            stop = broke
        # The projected solve is the executor op `eigh_op_tridiag` on the
        # alphas / betas the Lanczos step wrote (x_decomp/lanczos_dev.mojo
        # `dev_eigh_tridiag_run`, w and z left on the device), the host
        # column its twin on `ab` (x_decomp/lanczos_host.mojo).
        if resident:
            th = run.dout(k, 1, j)
            yv = run.dout(k, j, j)
            _ = run.dcall(k, XD_DEV_EIGH_TRIDIAG, [run.did_of(abd), run.did_of(th), run.did_of(yv), j, cap])
        else:
            th = run.zeros(1, j)
            yv = run.zeros(j, j)
            _ = run.hcall(k, XD_EIGH_TRIDIAG, [run.addr(ab), run.addr(th), run.addr(yv)], [j, cap])
        top = List[Int]()
        var stop_at = max(j - 1 - nc, -1)
        var t = j - 1
        while t > stop_at:  # driver-loop: native Mojo values, no CPython call: (components: the wanted Ritz positions): bounded by n_components
            top.append(t)
            t -= 1
        if len(top) < nc:
            return Tuple[Bool, Int, Int](False, -1, -1)
        var big = run.word(k, run.reduce(k, run.take_cols(th, top), SEL_MAXABS), 0)
        if big == 0.0:
            big = 1.0
        var last = run.take_cols(run.rows(yv, j - 1, j), top)
        var res = run.word(k, run.reduce(k, run.ew(k, OP_SCALE, last, s=betas[j - 1]), SEL_MAXABS), 0)
        if stop or res <= small * big:
            break
        if m >= cap:
            return Tuple[Bool, Int, Int](False, -1, -1)
        m = min(min(n, 2 * m), LZ_TOP_MAX_BASIS)
    var yt = run.take_cols(yv, top)
    var qm: Int
    if run.on_dev(qd):
        qm = run.add(-1, j, n, run.mats[qd].device, run.mats[qd].image)
    else:
        qm = run.rows(qd, 0, j)
    var v = run.mm(k, qm, yt, True, False)
    return (True, run.take_cols(th, top), v)


def mani_top_eig(mut run: MRun, k: Int, a: Int, nc: Int, topk: Bool, named: Bool = False, tol: Float64 = 0.0,
                 max_iter: Int = 0) raises -> Tuple[Int, Int]:
    """`_top_eig(k, A, nc, topk)`: the nc largest eigenpairs (descending),
    vectors in columns, each column signed by svd_flip(u_based_decision=True).
    `named` (Isomap's eigen_solver='arpack', or its 'auto' with a stated tol
    or max_iter where 'auto' picks the iteration): the Lanczos iteration with
    `tol` and `max_iter`, which raises when it does not converge."""
    var n = run.r(a)
    var found = False
    var w = -1
    var v = -1
    var lanczos = topk and n > _LANCZOS_MIN_N and nc < _LANCZOS_MAX_NC
    if nc < n and (named or (lanczos and (tol > 0.0 or max_iter > 0))):
        # (nc not below n: the dense solver, as scipy's eigsh answers a dense matrix with k >= n)
        var got = mani_lanczos_top(run, k, a, nc, tol, max_iter)
        if not got[0]:
            raise Error("RuntimeError: mojolearn Isomap: eigen_solver='arpack' did not converge for " + String(nc)
                        + " components of " + String(n) + " samples within "
                        + (String("max_iter=") + String(max_iter) if max_iter > 0
                           else String("its Lanczos basis limit"))
                        + "; pass eigen_solver='dense', or a larger tol")
        found = True
        w = got[1]
        v = got[2]
    elif lanczos:
        var got = mani_lanczos_top(run, k, a, nc)
        found = got[0]
        w = got[1]
        v = got[2]
    if not found:
        var eig = run.eigh(k, a)
        var order = mani_desc_range(n - 1, nc)
        w = run.take_cols(eig[0], order)
        v = run.take_cols(eig[1], order)
    var signs = run.absmax_signs(k, v, True)
    return (w, run.ew(k, OP_MUL, v, signs))


# ---------------------------------------------------------------- ClassicalMDS
def cmds_core(mut run: MRun, k: Int, m: Int, metric: Int, pw: Float64, nc: Int) raises -> Tuple[Int, Int, Int]:
    """`ClassicalMDS.fit`'s steps: (the dissimilarity matrix, eigenvalues
    1 x nc, embedding_m_). `metric` is MANI_METRIC_PRECOMPUTED,
    MANI_METRIC_EUCLIDEAN or a `_metric_spec` kind (with `pw`)."""
    var d2: Int
    var dissimilarity: Int
    if metric == MANI_METRIC_PRECOMPUTED:
        d2 = run.ew(k, OP_SQ, m)
        dissimilarity = m
    elif metric == MANI_METRIC_EUCLIDEAN:
        d2 = run.sqdist(k, m, m)
        dissimilarity = run.ew(k, OP_SQRT, d2)
    else:
        var dm = mani_dist(run, k, m, m, metric, pw, True)
        d2 = run.ew(k, OP_SQ, dm)
        dissimilarity = dm
    var centered = mani_center(run, k, run.ew(k, OP_SCALE, d2, s=-0.5))
    var eig = mani_top_eig(run, k, centered[0], nc, True)
    var w = eig[0]
    var v = eig[1]
    var embedding = run.ew(k, OP_MUL, v, run.ew(k, OP_SQRT, w))
    return (dissimilarity, w, embedding)


# ---------------------------------------------------------------- MDS
struct MdsPlan(Copyable, Movable):
    """MDS.fit_transform's settings as UNPACK resolved them."""
    var metric: Int
    var pw: Float64
    var metric_mds: Bool
    var norm: Bool
    var nc: Int
    var seed: Int  # `int(seed) & 0xFFFFFFFF`
    var init: Int  # MDS_INIT_*
    var restarts: Int
    var max_iter: Int
    var eps: Float64
    # the admitted `init` array (MDS_INIT_ARRAY), kept alive by the door
    var init_address: Int
    var init_rows: Int
    var init_cols: Int
    var init_ndim: Int
    # store_history (lane w530-t11b): the member's core FitHistory address, XD_MDS_FIT's address 4; 0 none
    var history: Int

    def __init__(out self):
        self.metric = MANI_METRIC_EUCLIDEAN
        self.pw = 2.0
        self.metric_mds = True
        self.norm = False
        self.nc = 2
        self.seed = 0
        self.init = MDS_INIT_RANDOM
        self.restarts = 1
        self.max_iter = 300
        self.eps = 1e-3
        self.init_address = 0
        self.init_rows = 0
        self.init_cols = 0
        self.init_ndim = 0
        self.history = 0


def mds_dissimilarity_run(mut run: MRun, k: Int, m: Int, plan: MdsPlan) raises -> Int:
    """MDS.fit_transform's dissimilarity matrix."""
    if plan.metric == MANI_METRIC_PRECOMPUTED:
        mani_refuse_asymmetric(run, k, m)
        return m
    if plan.metric == MANI_METRIC_EUCLIDEAN:
        return run.ew(k, OP_SQRT, run.sqdist(k, m, m))
    return mani_dist(run, k, m, m, plan.metric, plan.pw, True)


def mds_fit_run(mut run: MRun, k: Int, dis: Int, plan: MdsPlan) raises -> Tuple[Int, Float64, Int]:
    """MDS.fit_transform's starts and SMACOF: (y, stress, n_iter)."""
    var n = run.r(dis)
    var nc = plan.nc
    var starts = List[Int]()
    if plan.init == MDS_INIT_ARRAY:
        starts.append(run.host_snapshot(plan.init_address, plan.init_rows, plan.init_cols, plan.init_ndim, "init"))
    elif plan.init == MDS_INIT_CLASSICAL:
        # ClassicalMDS(nc, metric="precomputed", numeric_mode=self.numeric_mode_).fit(Dis.out()).embedding_m_
        var got = cmds_core(run, k, run.copy(dis), MANI_METRIC_PRECOMPUTED, 0.0, nc)
        _ = run.addr(got[2])  # the inner fit's embedding_ (it reads the start back to the host)
        starts.append(got[2])
    else:
        for r in range(plan.restarts):  # driver-loop: over random restarts (n_init)
            starts.append(run.rand(k, n, nc, plan.seed, 70 + r, 0))
    if not plan.metric_mds and n * n > 2147483647:
        raise Error("MDS(metric_mds=False): " + String(n) + " rows exceed the 32-bit pair index (n * n <= 2**31 - 1)")
    var s = run.vstack(k, starts) if len(starts) > 1 else starts[0]
    var y = run.zeros(n, nc)
    var pd = run.addr(dis)
    var ps = run.addr(s)
    var stress = List[Float64](length=1, fill=0.0)
    var floats: List[Float64] = [plan.eps]
    var n_iter = run.call(k, XD_MDS_FIT, [pd, ps, run.addr(y), Int(stress.unsafe_ptr()), plan.history],
                          [n, nc, len(starts), plan.max_iter, 1 if plan.metric_mds else 0, 1 if plan.norm else 0],
                          floats)
    return (y, stress[0], n_iter)


# ---------------------------------------------------------------- Isomap
#: the radius a tree's dense radius answer is read with (lane w997): float32's largest finite value, which every distance
#: the tree kept is within and the infinity of the others is not
comptime MANI_CUT_RADIUS = Float64(3.4028234663852886e38)


struct IsoPlan(Copyable, Movable):
    var use_radius: Bool
    var radius: Float64  # `_f32(float(radius))`
    var nn: Int
    var kind: Int
    var pw: Float64
    var topk: Bool
    var arpack: Bool  # eigen_solver == 'arpack': the Lanczos iteration at every size
    var eig_tol: Float64  # tol and max_iter of that iteration (0: scipy's default and None)
    var eig_max_iter: Int
    var nc: Int
    # lane w749b (neighbors_algorithm='kd_tree' / 'ball_tree'): arena matrices n x nn of each row's nn nearest OTHER
    # rows found by a tree (cluster/neighbor_search.mojo), the row numbers as exact floats and the distances; -1: the
    # fit finds them itself (`mani_knn`), as before. For a radius model (lane w997) `given_dst` alone: the n x n
    # distances of a tree's radius query, positive infinity where a row is not within the radius (THE DENSE FORM)
    var given_idx: Int
    var given_dst: Int
    # lane w1050: the n x n distances of the rows by a metric the kit has no kernel for, or a precomputed matrix; -1: the
    # kit's own (`mani_dist`), one compare a fit
    var all_dst: Int

    def __init__(out self):
        self.given_idx = -1
        self.given_dst = -1
        self.all_dst = -1
        self.use_radius = False
        self.radius = 0.0
        self.nn = 5
        self.kind = 0
        self.pw = 2.0
        self.topk = True
        self.arpack = False
        self.eig_tol = 0.0
        self.eig_max_iter = 0
        self.nc = 2


struct IsoFit(Movable):
    """Isomap.fit's matrices (arena indices) and the component count."""
    var d: Int
    var col: Int
    var allm: Int
    var w: Int
    var v: Int
    var em: Int
    var kc: Int
    var iv: Int
    var components: Int

    def __init__(out self):
        self.d = -1
        self.col = -1
        self.allm = -1
        self.w = -1
        self.v = -1
        self.em = -1
        self.kc = -1
        self.iv = -1
        self.components = 0


def iso_graph_run(mut run: MRun, k: Int, m: Int, plan: IsoPlan) raises -> Tuple[Int, Int]:
    """`Isomap._graph`: (the dense neighbor graph, its component count)."""
    var n = run.r(m)
    var wg: Int
    if plan.use_radius:
        # (lane w997: a tree word's distances are cut already, the rows beyond the radius at infinity: every finite
        # one is an edge, and the cut's cell reads them as it reads the pairwise distances)
        var cut = plan.given_dst >= 0
        var d = plan.given_dst if cut else mani_all_within(run, k, m, m, plan.kind, plan.pw, True, plan.radius, plan.all_dst)
        wg = run.graph_radius(k, d, MANI_CUT_RADIUS if cut or plan.kind == 0 else plan.radius)
    else:
        var nn = plan.nn
        if nn >= n:
            # scikit-learn's kneighbors refusal (the query point itself is
            # one of the n_neighbors + 1 it asks for)
            raise Error("Expected n_neighbors <= n_samples_fit, but n_neighbors = " + String(nn + 1)
                        + ", n_samples_fit = " + String(n) + ", n_samples = " + String(n))
        var idx = plan.given_idx
        var sq = plan.given_dst
        if idx < 0:
            var got = mani_all_knn(run, k, m, m, nn, True, plan.kind, plan.pw, plan.all_dst)
            idx = got[0]
            sq = got[1]
            if plan.kind == 0:
                sq = run.ew(k, OP_SQRT, sq)
        # (lane w749b: a tree word's neighbours are given, their distances already distances; one compare otherwise)
        wg = run.graph_knn_dense(k, idx, sq, n)
    var comp = run.graph_components(k, wg)
    var count = comp[1]
    if count > 1:
        # the door warns (UserWarning) after this step, before publishing
        var d = plan.all_dst if plan.all_dst >= 0 else mani_dist(run, k, m, m, plan.kind, plan.pw, True)
        run.graph_join(k, wg, d, comp[0], count)
    return (wg, count)


def iso_fit_run(mut run: MRun, k: Int, m: Int, plan: IsoPlan) raises -> IsoFit:
    var out = IsoFit()
    var graph = iso_graph_run(run, k, m, plan)
    out.components = graph[1]
    out.d = run.dijkstra(k, graph[0])
    if plan.all_dst >= 0:
        mani_refuse_unreached(run, k, out.d)
    var g = run.ew(k, OP_SCALE, run.ew(k, OP_SQ, out.d), s=-0.5)
    var centered = mani_center(run, k, g)
    out.kc = centered[0]
    out.col = centered[1]
    out.allm = centered[2]
    var eig = mani_top_eig(run, k, out.kc, plan.nc, plan.topk, plan.arpack, plan.eig_tol, plan.eig_max_iter)
    out.w = eig[0]
    out.v = eig[1]
    out.em = run.ew(k, OP_MUL, eig[1], run.ew(k, OP_SQRT, eig[0]))
    # transform's eigenvectors / sqrt(eigenvalues) (row N295), made once here
    out.iv = run.ew(k, OP_DIV, eig[1], run.ew(k, OP_SQRT, eig[0]))
    return out^


struct IsoState(Copyable, Movable):
    """Isomap.transform's fitted matrices (arena indices; `iv` -1 for a model
    fitted before `_iso_v_m_` was kept) and settings."""
    var fit_x: Int
    var d: Int
    var col: Int
    var allm: Int
    var iv: Int
    var w: Int
    var v: Int
    var knn: Int  # n_neighbors, -1 for a radius model
    var radius: Float64
    var radius_text: String
    var kind: Int
    var pw: Float64
    # lane w749b: the queries' nn nearest fitted rows found by a tree (`IsoPlan.given_*`'s form); -1: `mani_knn`. A
    # radius model's (lane w997): `given_dst` alone, the queries' dense distances (nq x n)
    var given_idx: Int
    var given_dst: Int
    # lane w1050: the queries' nq x n distances to the fitted rows, as `IsoPlan.all_dst`
    var all_dst: Int

    def __init__(out self):
        self.given_idx = -1
        self.given_dst = -1
        self.all_dst = -1
        self.fit_x = -1
        self.d = -1
        self.col = -1
        self.allm = -1
        self.iv = -1
        self.w = -1
        self.v = -1
        self.knn = -1
        self.radius = 0.0
        self.radius_text = String("")
        self.kind = 0
        self.pw = 2.0


def iso_transform_run(mut run: MRun, k: Int, q: Int, st: IsoState) raises -> Int:
    """`Isomap.transform(X)`: the embedding of q (an arena matrix)."""
    var n = run.r(st.fit_x)
    var g = -1
    if st.knn < 0:
        # `_radius_geodesic`
        # (lane w997: `given_dst` a tree's dense radius answer, cut already: `iso_graph_run`'s note)
        var cut = st.given_dst >= 0
        var r = MANI_CUT_RADIUS if cut or st.kind == 0 else st.radius
        var dq = st.given_dst if cut else mani_all_within(run, k, q, st.fit_x, st.kind, st.pw, False, st.radius, st.all_dst)
        var within = run.ew(k, OP_LE, dq, run.of([r], 1, 1))
        var hits = run.ew(k, OP_GTS, run.rowsum(k, within), s=0.5)
        var qr = run.r(q)
        if qr > 0 and run.at(run.total(k, hits), 0) != Float64(qr):
            var hp = run.ptr(hits)
            var first = 0
            for i in range(run.n(hits)):  # cpu-route: the refusal names the first query row without a training row in reach
                if Float64(hp[unsafe_offset=i]) == 0.0:
                    first = i
                    break
            raise Error("Isomap.transform: query row " + String(first) + " has no training row within radius "
                        + st.radius_text)
        g = run.graph_radius_geo(k, dq, st.d, r)
    else:
        var nn = st.knn
        # the neighbour matrices as they come (indices as exact floats),
        # each neighbour's rows of D gathered on the device
        var im = st.given_idx
        var sq = st.given_dst
        if im < 0:
            var got = mani_all_knn(run, k, q, st.fit_x, nn, False, st.kind, st.pw, st.all_dst)
            im = got[0]
            sq = got[1]
            if st.kind == 0:
                sq = run.ew(k, OP_SQRT, sq)
        # A resident image makes the whole gather-and-min in one native
        # operation (row N295): the same launches, in the same order.
        var fused = run.iso_gather_min(k, st.d, im, sq, run.r(q), nn)
        if fused >= 0:
            g = fused
        else:
            var running = -1
            for a in range(nn):  # driver-loop: over neighbor ranks (n_neighbors), one gather-and-min step each (host image)
                var rows = run.take_rows_at(k, st.d, im, run.r(q), nn, a, 0)
                var cand = run.ew(k, OP_ADD, rows, run.take_cols(sq, mani_col_range(a, a + 1)))
                if running < 0:
                    running = cand
                else:
                    running = run.ew(k, OP_MIN, running, cand)
            if running >= 0:
                g = running
    if g < 0:
        raise Error("RuntimeError: Isomap.transform: no neighbor rank to gather")
    if st.all_dst >= 0:
        mani_refuse_unreached(run, k, g)
    g = run.ew(k, OP_SCALE, run.ew(k, OP_SQ, g), s=-0.5)
    var row = run.ew(k, OP_SCALE, run.rowsum(k, g), s=1.0 / Float64(n))
    var t1 = run.ew(k, OP_SUB, g, st.col)
    var t2 = run.ew(k, OP_SUB, t1, row)
    var kc = run.ew(k, OP_ADD, t2, st.allm)
    # eigenvectors / sqrt(eigenvalues), kept by fit (models fitted before it
    # was kept make it here, as every transform did)
    var v = st.iv
    if v < 0:
        v = run.ew(k, OP_DIV, st.v, run.ew(k, OP_SQRT, st.w))
    return run.mm(k, kc, v, False, False)


def iso_reconstruction_error_run(mut run: MRun, k: Int, kc: Int, w: Int) raises -> Float64:
    """`Isomap.reconstruction_error()`: a difference of two nearly equal sums,
    accumulated in binary64 (`_dsum_sq`)."""
    var t = run.dsum_sq(k, kc) - run.dsum_sq(k, w)
    if t > 0:
        return sqrt(t) / Float64(run.r(kc))
    return 0.0


# ---------------------------------------------------------------- LocallyLinearEmbedding
struct LlePlan(Copyable, Movable):
    var method: Int  # LLE_*
    var nn: Int
    var nc: Int
    var reg: Float64
    var tol: Float64  # hessian_tol / modified_tol for those methods
    var auto_solver: Bool  # eigen_solver == 'auto'
    var max_iter: Int
    var seed: Int  # `int(_seed_of(random_state)) & 0xFFFFFFFF`
    # lane w749b (neighbors_algorithm='kd_tree' / 'ball_tree'): an arena matrix n x nn of each row's nn nearest OTHER
    # rows found by a tree, the row numbers as exact floats; -1: the fit finds them itself (`mani_knn`)
    var given_idx: Int
    var arpack: Bool  # eigen_solver == 'arpack' (lane w768a): `lle_lanczos_run`, whatever the method and the size
    var eig_tol: Float64  # the parameter tol: the stopping test of either iteration

    def __init__(out self):
        self.given_idx = -1
        self.arpack = False
        self.eig_tol = 1e-6
        self.method = LLE_STANDARD
        self.nn = 5
        self.nc = 2
        self.reg = 1e-3
        self.tol = 0.0
        self.auto_solver = True
        self.max_iter = 100
        self.seed = 0


struct LleFit(Movable):
    """LocallyLinearEmbedding.fit's outcome. `refusal` 1: the subspace
    iteration did not settle (`change` its last subspace change); 2: it
    returned columns of squared norm `norms` (not unit). The door words the
    refusal (it formats Python floats)."""
    var em: Int
    var reconstruction_error: Float64
    var refusal: Int
    var change: Float64
    var norms: List[Float64]

    def __init__(out self):
        self.em = -1
        self.reconstruction_error = 0.0
        self.refusal = 0
        self.change = 0.0
        self.norms = List[Float64]()


def lle_smallest_run(mut run: MRun, k: Int, f: Int, nc: Int, max_iter: Int, seed: Int, tol: Float64,
                     mut outcome: LleFit) raises -> Tuple[Bool, Int, Int]:
    """`_lle_smallest(k, F, nc, max_iter, seed)`: (found, embedding, sv) by
    the shift-invert subspace iteration on the deflated F0; not found sends
    the caller to the full SVD. A refusal is left in `outcome`."""
    var n = run.c(f)
    if run.r(f) != n:
        return Tuple[Bool, Int, Int](False, -1, -1)
    var n1 = n - 1
    var p = min(n1, max(2 * nc + 1, 20))
    if p <= nc:
        return Tuple[Bool, Int, Int](False, -1, -1)
    var rn = 1.0 / sqrt(Float64(n))
    var hv = List[Float64](length=n, fill=rn)
    hv[n - 1] = rn - 1.0
    # pinned products (contraction census, lane w95-census-a: `_fit_lle` 1/0 on every library, this `a*b + c*d`
    # inlined into it): each product rounded, then the add, on every column
    var coef = 2.0 / (identical_mul64(Float64(n - 1), identical_mul64(rn, rn)) + identical_mul64(rn - 1.0, rn - 1.0))
    var h = run.of(hv, n, 1)
    var un = run.fill(rn, n, 1)
    var hrow = run.fill(rn, 1, n1)
    var fh = run.mm(k, f, h, False, False)
    var hfull_v = List[Float64](length=n, fill=rn)
    hfull_v[n - 1] = 0.0
    var mask_v = List[Float64](length=n, fill=1.0)
    mask_v[n - 1] = 0.0
    var last_v = List[Float64](length=n, fill=0.0)
    last_v[n - 1] = rn
    var hfull = run.of(hfull_v, 1, n)
    var mask = run.of(mask_v, 1, n)
    var last = run.of(last_v, 1, n)
    var dd = run.ew(k, OP_SUB, f, run.ew(k, OP_SCALE, run.mm(k, fh, hfull, False, False), s=coef))
    var f0 = run.ew(k, OP_FMA, dd, mask, last)
    var fu = run.mm(k, f, un, False, False)
    var g = sqrt(run.dsum_sq(k, fu))
    var tot = run.at(run.total(k, run.ew(k, OP_SQ, f)), 0)
    # max(tot, 0.0): Python's order (tot unless 0.0 is larger)
    var kept = Float64(0.0) if 0.0 > tot else tot
    var rms = sqrt(kept / Float64(n))
    if not (g <= _LLE_NULL_GUARD * rms):
        return Tuple[Bool, Int, Int](False, -1, -1)
    var floor = _LLE_NULL_FLOOR * _F32_EPS * rms
    var fac = run.lu(k, f0)
    var lu = fac[0]
    var aux = run.lu_aux(k, lu, fac[1], True)
    var big = aux[0][0]
    var pm = aux[2]
    var im = aux[3]
    if not (big > 0.0 and mani_finite(big)):
        return Tuple[Bool, Int, Int](False, -1, -1)
    var en = run.zeros(n, 1)
    run.ptr(en)[unsafe_offset=n - 1] = 1.0
    var z = run.trisolve(k, lu, im, en, 1)
    var zn = sqrt(run.dsum_sq(k, z))
    if not zn > 0.0 or not mani_finite(zn):
        return Tuple[Bool, Int, Int](False, -1, -1)
    z = run.ew(k, OP_SCALE, z, s=1.0 / zn)
    # `_lle_iterate`
    var xm = run.zeros(n1, p)
    var ym = run.zeros(n1, nc)
    var sm = run.zeros(1, p)
    var change = List[Float64](length=1, fill=0.0)
    # the parameter tol where it is above what the float32 iteration settles to
    var settled = tol if tol > _LLE_SUBSPACE_TOL else _LLE_SUBSPACE_TOL
    var tols: List[Float64] = [floor, settled, _LLE_STALL_TOL]
    var pf = run.addr(f0)
    var pl = run.addr(lu)
    var pp = run.addr(pm)
    var pi = run.addr(im)
    var pz = run.addr(z)
    var status = run.call(k, XD_LLE_ITERATE, [pf, pl, pp, pi, pz, run.addr(xm), run.addr(ym), run.addr(sm),
                                              Int(change.unsafe_ptr())], [n, n1, nc, p, max(1, max_iter), seed], tols)
    if status == 2:
        outcome.refusal = 1
        outcome.change = change[0]
        return Tuple[Bool, Int, Int](False, -1, -1)
    var sv = run.take_cols(sm, mani_desc_range(p - 1, nc))
    # back to R^n: H [Y; 0] = [Y; 0] - coef h (h^T [Y; 0])
    var t = run.mm(k, hrow, ym, False, False)
    var full = run.pad_zero_row(k, ym)
    var v = run.ew(k, OP_SUB, full, run.ew(k, OP_SCALE, run.mm(k, h, t, False, False), s=coef))
    var sq = run.colsum(k, run.ew(k, OP_SQ, v))
    var lo = run.word(k, run.reduce(k, sq, SEL_MIN), 0)
    var hi = run.word(k, run.reduce(k, sq, SEL_MAX), 0)
    if not (0.9 <= lo and hi <= 1.1) or not mani_finite(run.word(k, run.reduce(k, sv, SEL_MAXABS), 0)):
        var sp = run.ptr(sq)
        for i in range(run.n(sq)):  # driver-loop: over (components: the refusal lists each column's squared norm): bounded by n_components
            outcome.norms.append(Float64(sp[unsafe_offset=i]))
        outcome.refusal = 2
        return Tuple[Bool, Int, Int](False, -1, -1)
    var signs = run.absmax_signs(k, v, True)
    return (True, run.ew(k, OP_MUL, v, signs), sv)


def lle_lanczos_run(mut run: MRun, k: Int, f: Int, nc: Int, tol: Float64, max_iter: Int, mut outcome: LleFit) raises:
    """eigen_solver='arpack' (lane w768a): the embedding by the shift-invert Lanczos iteration at 0, which is what
    scikit-learn's `null_space` asks of ARPACK (eigsh(M, k + 1, sigma=0.0), its first pair dropped), over the one
    Lanczos body ClassicalMDS and Isomap run (`mani_lanczos_top`).

    M = F^T F with F u = 0, u = (1, ..., 1) / sqrt n: the pair scikit-learn drops. Here u is taken out before the
    solve instead of after it, because M itself has no inverse. R is F's triangular QR factor (R^T R = M, R u = 0)
    and R~ = R + c u u^T, with c the size of R's columns, has one. z, the unit vector of R~^-T u, spans the left null
    space of R (R~^T z = c u (u^T z) gives R^T z = 0), and
        B = K K^T,  K = R~^-1 (I - z z^T) = R~^-1 - (R~^-1 z) z^T
    is M's inverse on the vectors orthogonal to u and 0 on u: for b orthogonal to u, y = R~^-T b solves R^T y = b,
    its part orthogonal to z lies in R's range, and R~^-1 takes it back orthogonal to u. So B's largest eigenvalues
    are 1 / (the smallest eigenvalues of M past the null one), with their vectors, and the Lanczos meets them first.

    Leaves the embedding (n x nc, the smallest eigenvalue first, each column's largest entry positive) and the sum of
    the kept eigenvalues of M in `outcome`; raises where ARPACK raises."""
    var n = run.c(f)
    if nc + 1 >= n:
        raise Error("ValueError: LocallyLinearEmbedding: eigen_solver='arpack' takes n_components + 1 < n_samples, got "
                    + "n_components=" + String(nc) + " and n_samples=" + String(n) + "; pass eigen_solver='dense'")
    var r = run.tall_r(k, f)
    var size = sqrt(run.dsum_sq(k, r) / Float64(n))
    if not (size > 0.0) or not mani_finite(size):
        raise Error("ValueError: Error in determining null-space with ARPACK. Error message: 'the matrix is zero or not "
                    + "finite'. Note that eigen_solver='arpack' can fail when the weight matrix is singular or otherwise "
                    + "ill-behaved. In that case, eigen_solver='dense' is recommended.")
    var shifted = run.ew(k, OP_ADDS, r, s=size / Float64(n))
    var fac = run.lu(k, shifted)
    # a zero pivot (a second null vector, exactly) is clamped, as in `lle_smallest_run`: its direction comes first
    var aux = run.lu_aux(k, fac[0], fac[1], True)
    var z = run.trisolve(k, fac[0], aux[3], run.fill(1.0, n, 1), 1)
    var zn = sqrt(run.dsum_sq(k, z))
    if not (zn > 0.0) or not mani_finite(zn):
        raise Error("ValueError: Error in determining null-space with ARPACK. Error message: 'Factor is exactly "
                    + "singular'. Note that eigen_solver='arpack' can fail when the weight matrix is singular or "
                    + "otherwise ill-behaved. In that case, eigen_solver='dense' is recommended.")
    z = run.ew(k, OP_SCALE, z, s=1.0 / zn)
    var eye = run.zeros(n, n)
    var ep = run.ptr(eye)
    for i in range(n):  # small-loop(the identity's ones: n of its n^2 words)
        ep[unsafe_offset=i * n + i] = 1.0
    var inverse = run.trisolve(k, fac[0], aux[2], eye, 0)
    var iz = run.mm(k, inverse, z, False, False)
    var half = run.ew(k, OP_SUB, inverse, run.mm(k, iz, z, False, True))
    var b = run.mm(k, half, half, False, True)
    var got = mani_lanczos_top(run, k, b, nc, tol, max_iter)
    if not got[0]:
        raise Error("RuntimeError: LocallyLinearEmbedding: eigen_solver='arpack' did not converge for "
                    + String(nc) + " components of " + String(n) + " samples within max_iter=" + String(max_iter)
                    + " and its Lanczos basis limit; pass eigen_solver='dense', or a larger tol")
    var error = 0.0
    for i in range(nc):  # small-loop(the kept eigenvalues)
        var theta = run.at(got[1], i)
        if not (theta > 0.0) or not mani_finite(theta):
            raise Error("ValueError: Error in determining null-space with ARPACK. Error message: 'an eigenvalue left "
                        + "float32's range'. Note that eigen_solver='arpack' can fail when the weight matrix is singular "
                        + "or otherwise ill-behaved. In that case, eigen_solver='dense' is recommended.")
        error += 1.0 / theta
    var signs = run.absmax_signs(k, got[2], True)
    outcome.em = run.ew(k, OP_MUL, got[2], signs)
    outcome.reconstruction_error = error


def lle_fit_run(mut run: MRun, k: Int, hk: Int, m: Int, plan: LlePlan) raises -> LleFit:
    """`LocallyLinearEmbedding.fit(X)` after X is admitted (`m`) and the
    door's n_neighbors / method refusals."""
    var out = LleFit()
    var n = run.r(m)
    # n_neighbors / method refusals: the door's UNPACK, after X
    var nn = plan.nn
    var nc = plan.nc
    var idm = plan.given_idx
    if idm < 0:
        var knn = mani_knn(run, k, m, m, nn, True, 0, 2.0)
        idm = knn[0]
    var iw: Int
    if plan.method == LLE_STANDARD:
        var wb = run.barycenter(k, m, m, idm, plan.reg)
        iw = run.graph_lle_iw(k, idm, wb, n)
    elif plan.method == LLE_LTSA:
        iw = run.lle_local(k, m, idm, 0, nn, nc, 0.0)
    elif plan.method == LLE_HESSIAN:
        iw = run.lle_local(k, m, idm, 1, nn, nc, plan.tol)
    else:
        iw = run.lle_local(k, m, idm, 2, nn, nc, plan.tol)
    if plan.arpack:
        run.enable_lle_precision(k)
        lle_lanczos_run(run, k, iw, nc, plan.eig_tol, plan.max_iter, out)
        return out^
    var found = False
    var em = -1
    var sv = -1
    if plan.method == LLE_STANDARD and plan.auto_solver and n > _LLE_ITER_MIN_N and nc + 1 < _LLE_ITER_MAX_K:
        run.enable_lle_precision(k)
        var got = lle_smallest_run(run, k, iw, nc, plan.max_iter, plan.seed, plan.eig_tol, out)
        if out.refusal != 0:
            return out^
        found = got[0]
        em = got[1]
        sv = got[2]
    if not found:
        var dec = run.svd(k, iw, hk)
        var rows = mani_desc_range(n - 2, nc)
        em = run.t(run.take_rows_list(dec[1], rows, hk), hk)
        sv = run.take_cols(dec[0], rows)
    out.em = em
    out.reconstruction_error = run.dsum_sq(k, sv)
    return out^


def lle_transform_run(mut run: MRun, k: Int, q: Int, fit_x: Int, embedding: Int, nn: Int, reg: Float64,
                      given_idx: Int = -1) raises -> Int:
    """`LocallyLinearEmbedding.transform(X)`. `given_idx` (lane w749b; -1: `mani_knn`): the queries' nn nearest
    fitted rows found by a tree, an arena matrix of row numbers as exact floats."""
    var idm = given_idx
    if idm < 0:
        var knn = mani_knn(run, k, q, fit_x, nn, False, 0, 2.0)
        idm = knn[0]
    var wb = run.barycenter(k, q, fit_x, idm, reg)
    return run.lle_apply(k, wb, idm, embedding)
