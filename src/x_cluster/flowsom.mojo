# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FlowSOM (lane flowsom-1, 2026-11-29): ONE generic driver over `ClusterOps`, run on the device column (DeviceOps)
and the host column (HostOps) from this one source.

References: Van Gassen et al. 2015 (Cytometry A 87, 636); the FlowSOM R package (`SOM`, `som.c`, `BuildMST`,
`metaClustering_consensus`); the Python `flowsom` package (`SOMEstimator`, `ConsensusCluster`); ConsensusClusterPlus.
The steps and their order are FlowSOM's:

  importance: the columns of X (and of given codes) times their weights; the codes are reported divided back.
  init: m = xdim * ydim rows of X drawn without replacement (R's default), the PCA grid, or the given codes.
  nhbr: the chebyshev distance of the grid positions; radius default (q, 0), q its 0.67 quantile (R's type 7).
  mst runs: the alpha and radius ranges split linearly over the runs (R's `seq(.., length.out = mst + 1)`); after
    each run but the last the map distance becomes the edge count of the codes' minimum spanning tree.
  training: online (R's: rlen * n draws, each moving the codes near its nearest code) or batch (rlen epochs: every
    row to its nearest code, then each code the neighbourhood mean of the rows' sums at the epoch's radius).
  map: every row to its nearest code and distance.
  FlowSOM.fit adds: Prim's tree of the codes (euclidean, from code 0); the consensus metaclustering: `reps`
    repetitions in parallel, each an agglomerative clustering into `k_inner` clusters of its own seeded sample of
    `ms` codes, the consensus matrix, then the agglomerative clustering of 1 - consensus (precomputed, the
    repository's `agglo_tree`) cut into `n_clusters` (`tree_labels`); each row's metacluster through its code.

What differs from the references (each a determinism or parallel form, stated in the public docstrings too): the
draws are counter-based splitmix64 streams of the seed (`fs_draw`); float32 throughout with pinned fold orders; the
rows sampled for the initial codes are Floyd's sample, then shuffled; the consensus repetitions draw their samples
from per-repetition streams and run in parallel; the final cut clusters the consensus distances (ConsensusClusterPlus),
where the Python package's `ConsensusCluster.fit_predict` clusters the codes themselves with average linkage
(flowsom models/consensus_cluster.py:105-109, models/base_flowsom_estimator.py:62-66; api-gaps-sc corrected this
note, which said it clusters the rows of 1 - consensus).

Host control (the runs, the epochs, the schedules, the size-only quantile) is this file, compiled into both
bindings; every pass over rows or codes is one primitive of the ops.
"""
from checks.numerics import identical_mul64
from x_cluster.ops import ClusterOps
from x_cluster.agglo import agglo_tree
from x_cluster.tree_cut import tree_labels
from x_cluster.flowsom_bodies import fs_draw, fs_sched, fs_sums_words, fs_moment_words
from x_cluster.flowsom_api import FlowsomResult, FLOWSOM_INIT_PCA, FLOWSOM_INIT_GIVEN, FLOWSOM_INIT_SPREAD
from x_cluster.minibatch import mb_fold_scratch
from cluster.plus_plus_cells import FM_VAL
from core.fit_history import history_at

comptime FS_RADIUS_QUANTILE = 0.67
comptime FS_SALT_INIT = UInt64(0x494E4954534F4D31)
comptime FS_SALT_RUN = UInt64(0x52554E534F4D3031)
comptime FS_SALT_CC = UInt64(0x434F4E53454E5355)


@fieldwise_init
struct SomParams(Copyable, Movable):
    var n: Int
    var d: Int
    var xdim: Int
    var ydim: Int
    var rlen: Int
    var mst: Int
    var distf: Int
    var gauss: Bool
    var online: Bool
    var init: Int
    var seed: UInt64
    var map: Bool
    var has_imp: Bool
    var a0: Float64
    var a1: Float64
    var r0: Float64
    var r1: Float64
    # THE FIT HISTORY (lane w530-t11b, store_history): the member's core FitHistory address (the request's address 5),
    # 0 none. Batch training adds one row per epoch, online training one row after its runs (`som_train`).
    var history: Int


@fieldwise_init
struct MetaParams(Copyable, Movable):
    var n_clusters: Int
    var k_inner: Int
    var reps: Int
    var ms: Int
    var linkage: Int
    var seed: UInt64


def _pairs_within(dim: Int, t: Int) -> Int:
    """Ordered pairs of positions on a line of `dim` whose distance is at most t."""
    var c = dim
    for a in range(1, min(t, dim - 1) + 1):  # small-loop(grid offsets: at most max(xdim, ydim))
        c += 2 * (dim - a)
    return c


def _grid_sorted_at(xdim: Int, ydim: Int, r: Int) -> Int:
    """The r-th smallest (0-based) of the m^2 chebyshev grid distances: the least t whose pairs within t exceed r."""
    var tmax = max(xdim, ydim) - 1
    for t in range(tmax + 1):  # small-loop(grid distances: at most max(xdim, ydim))
        if _pairs_within(xdim, t) * _pairs_within(ydim, t) > r:
            return t
    return tmax


def fs_grid_quantile(xdim: Int, ydim: Int, prob: Float64) -> Float64:
    """R's `quantile(nhbrdist, prob)` (type 7) of the m^2 grid distances, from the sizes alone (the counts of
    pairs within each distance), without the m x m matrix."""
    var m = xdim * ydim
    var total = m * m
    # Contraction census (lane w95-census-a, 2026-12-14; job cpc1-0018, som_train 1/0 on every library): both
    # products are pinned, so `h - lo` and `v_lo + frac * dv` are a rounded product then a rounded add/sub on every
    # column (R's type-7 arithmetic), never an fma the backend chose. Bits change (the default radius r0).
    var h = identical_mul64(Float64(total - 1), prob)
    var lo = Int(h)
    var frac = h - Float64(lo)
    var v_lo = _grid_sorted_at(xdim, ydim, lo)
    var v_hi = _grid_sorted_at(xdim, ydim, min(lo + 1, total - 1))
    return Float64(v_lo) + identical_mul64(frac, Float64(v_hi - v_lo))


def fs_sample_rows(n: Int, m: Int, seed: UInt64) raises -> List[Int32]:
    """m distinct rows of n (Floyd's sample of the stream seed ^ FS_SALT_INIT), then shuffled (Fisher-Yates on the
    same stream): the initial codes' rows, R's `sample(1:nrow(data), nCodes)`. Host work over the m codes only."""
    if m > n:
        raise Error("ValueError: FlowSOM: xdim * ydim must not exceed n_samples when the codes start from rows of X")
    var st = seed ^ FS_SALT_INIT
    var chosen = List[Int32](capacity=m)
    var q = 0
    for j in range(n - m, n):  # small-loop(codes: one draw per code)
        var t = fs_draw(st, q, j + 1)
        q += 1
        var dup = False
        for c in range(len(chosen)):  # small-loop(codes drawn so far)
            if Int(chosen[c]) == t:
                dup = True
                break
        chosen.append(Int32(j) if dup else Int32(t))
    for i in range(m - 1, 0, -1):  # small-loop(codes: the shuffle)
        var r = fs_draw(st, q, i + 1)
        q += 1
        var a = chosen[i]
        chosen[i] = chosen[r]
        chosen[r] = a
    return chosen^


def _lerp(a: Float64, b: Float64, i: Int, k: Int) -> Float64:
    return a + (b - a) * Float64(i) / Float64(k)


@fieldwise_init
struct SomSlots(Copyable, Movable):
    """The trained map on the column: the codes on the input's scale, the rows' codes and distances (mapped)."""
    var codes: Int
    var labels: Int
    var dist: Int
    var radius: Float64


def som_train[O: ClusterOps](
    mut ops: O, x: List[Float32], codes0: List[Float32], imp: List[Float32], p: SomParams, x_slot: Int = -1
) raises -> SomSlots:
    """The map's training with its variant chosen once per fit: `p.history` nonzero (store_history, lane
    w530-t11b) runs `_som_train[True]`; 0 the old statements. `x_slot`: `flowsom_map`'s (lane w1132b)."""
    if p.history != 0:
        return _som_train[O, True](ops, x, codes0, imp, p, x_slot)
    return _som_train[O, False](ops, x, codes0, imp, p, x_slot)


def _som_train[O: ClusterOps, HIST: Bool](
    mut ops: O, x: List[Float32], codes0: List[Float32], imp: List[Float32], p: SomParams, x_slot: Int
) raises -> SomSlots:
    """HIST (store_history): batch training folds each epoch's nearest-code distances (the ones its assignment just
    wrote on the column, in the training's own measure: no extra distance work) into a device buffer, two words an
    epoch (`ops.fold_at`, the float-float fold), read home ONCE after the runs; each epoch's row is [the mean distance
    of the rows to their nearest code at the epoch's start (R kohonen's `changes`), the run]. Online training draws
    rows inside one launch and has no epoch value: after its runs one assignment (only for a fit that asked) gives the
    one row [the mean distance after training, the last run]. The host column runs these same statements."""
    var n = p.n
    var d = p.d
    var m = p.xdim * p.ydim
    var xs = x_slot if x_slot >= 0 else ops.put(x)  # (a slot of these ops, this fit's own: scaled in place below)
    var ws = -1
    if p.has_imp:
        ws = ops.put(imp)
        ops.fs_scale(xs, n, d, ws, False, xs)
    var cs: Int
    if p.init == FLOWSOM_INIT_GIVEN:
        cs = ops.put(codes0)
        if p.has_imp:
            ops.fs_scale(cs, m, d, ws, False, cs)
    elif p.init == FLOWSOM_INIT_PCA:
        if n < 2:
            raise Error("ValueError: FlowSOM: the PCA initialization needs at least two rows")
        var mean = ops.zeros(d)
        var cov = ops.zeros(d * d)
        var mparts = ops.empty(fs_moment_words(n, d))
        ops.fs_moments(xs, n, d, mean, cov, mparts)
        var work = ops.zeros(d * d + 4 * d + 8)
        cs = ops.zeros(m * d)
        ops.fs_pca_grid(cov, mean, d, p.xdim, p.ydim, work, cs)
    elif p.init == FLOWSOM_INIT_SPREAD:
        # a row drawn from the seed, then each time the row farthest from those picked (lane w1289c)
        var near = ops.alloc(n)
        var picks = ops.zeros_i(m)
        ops.fs_spread(xs, n, d, m, fs_draw(p.seed ^ FS_SALT_INIT, 0, n), near, picks)
        cs = ops.zeros(m * d)
        ops.gather_rows(xs, d, picks, m, cs)
    else:
        var rows = fs_sample_rows(n, m, p.seed)
        var ids = ops.put_i(rows)
        cs = ops.zeros(m * d)
        ops.gather_rows(xs, d, ids, m, cs)
    var nh = ops.zeros(m * m)
    ops.fs_grid(p.xdim, m, nh)
    var r0 = p.r0
    var r1 = p.r1
    if r0 < 0.0:
        r0 = fs_grid_quantile(p.xdim, p.ydim, FS_RADIUS_QUANTILE)
        r1 = 0.0
    var labels = ops.zeros_i(n)
    var dist = ops.zeros(n)
    var sums = -1
    var sparts = -1
    if not p.online:
        sums = ops.zeros(m * (d + 1))
        sparts = ops.empty(fs_sums_words(n, m, d))
    var parent = -1
    var order = -1
    var key = -1
    var intree = -1
    var depth = -1
    if p.mst > 1:
        parent = ops.zeros_i(m)
        order = ops.zeros_i(m)
        key = ops.zeros(m)
        intree = ops.zeros_i(m)
        depth = ops.zeros_i(m)
    # store_history: the epochs' fold targets (2 words a row) and the fold's scratch, allocated once, only when asked
    var hrows = 0
    var hist = -1
    var fth = -1
    var ftl = -1
    comptime if HIST:
        hrows = 1 if p.online else p.mst * p.rlen
        hist = ops.zeros(2 * hrows)
        var fsn = mb_fold_scratch(n)
        fth = ops.alloc(fsn)
        ftl = ops.alloc(fsn)
    for run in range(p.mst):  # driver-loop: over the mst runs
        var a0 = Float32(_lerp(p.a0, p.a1, run, p.mst))
        var a1 = Float32(_lerp(p.a0, p.a1, run + 1, p.mst))
        var q0 = Float32(_lerp(r0, r1, run, p.mst))
        var q1 = Float32(_lerp(r0, r1, run + 1, p.mst))
        if p.online:
            var niter = p.rlen * n
            ops.fs_online(xs, n, d, cs, m, nh, p.distf, p.gauss, 0, niter, niter, p.seed ^ (FS_SALT_RUN + UInt64(run)),
                          a0, a1, q0, q1)
        else:
            for e in range(p.rlen):  # driver-loop: over the batch epochs
                var thr = fs_sched(q0, q1, e, p.rlen)
                ops.fs_assign(xs, n, d, cs, m, p.distf, labels, dist, False)
                comptime if HIST:
                    ops.fold_at(dist, n, FM_VAL, hist, 2 * (run * p.rlen + e), fth, ftl)
                ops.fs_code_sums(xs, n, d, labels, m, sums, sparts)
                ops.fs_batch(sums, m, d, nh, thr, p.gauss, cs)
        if run + 1 < p.mst:
            ops.fs_mst(cs, m, d, parent, order, key, intree)
            ops.fs_hops(parent, m, depth, nh)
    comptime if HIST:
        if p.online:
            # the one row online training has: an assignment after its runs (the map's own assignment below, when
            # asked, overwrites labels and dist again)
            ops.fs_assign(xs, n, d, cs, m, p.distf, labels, dist, False)
            ops.fold_at(dist, n, FM_VAL, hist, 0, fth, ftl)
        # the rows home in ONE read; each the fold's two words over the row count
        var words = ops.get(hist, 2 * hrows)
        var table = history_at(p.history)
        for r in range(hrows):  # small-loop(the kept rows of one fit's history, once per fit that asked for it)
            var run_of = p.mst - 1 if p.online else r // p.rlen
            table[].add((Float64(words[2 * r]) + Float64(words[2 * r + 1])) / Float64(n), Float64(run_of))
    if p.map:
        ops.fs_assign(xs, n, d, cs, m, p.distf, labels, dist, True)
    if p.has_imp:
        ops.fs_scale(cs, m, d, ws, True, cs)
    return SomSlots(cs, labels, dist, r0)


def flowsom_som[O: ClusterOps](
    mut ops: O, x: List[Float32], codes0: List[Float32], imp: List[Float32], p: SomParams, x_slot: Int = -1
) raises -> FlowsomResult:
    """SelfOrganizingMap.fit: the trained codes and (with `map`) the rows' codes and distances."""
    var m = p.xdim * p.ydim
    var s = som_train(ops, x, codes0, imp, p, x_slot)
    var res = FlowsomResult()
    res.radius = s.radius
    if p.map:
        ops.leave_i(s.labels, p.n)
        ops.get_if(s.labels, p.n, s.dist, p.n, res.labels, res.dist)
    res.codes = ops.get(s.codes, m * p.d)
    return res^


def flowsom_fit[O: ClusterOps](
    mut ops: O, x: List[Float32], codes0: List[Float32], imp: List[Float32], p: SomParams, q: MetaParams,
    x_slot: Int = -1,
) raises -> FlowsomResult:
    """FlowSOM.fit: the map (always mapped), the codes' tree and the consensus metaclustering, each row's
    metacluster through its code. The codes and labels stay on the column between the steps."""
    var n = p.n
    var d = p.d
    var m = p.xdim * p.ydim
    var s = som_train(ops, x, codes0, imp, p, x_slot)
    var res = FlowsomResult()
    res.radius = s.radius
    var parent = ops.zeros_i(m)
    var order = ops.zeros_i(m)
    var key = ops.zeros(m)
    var intree = ops.zeros_i(m)
    ops.fs_mst(s.codes, m, d, parent, order, key, intree)
    ops.sqrt(key, m)
    var cons = ops.zeros(m * m)
    var cdist = ops.zeros(m * m)
    ops.fs_consensus(s.codes, m, d, q.reps, q.ms, q.k_inner, q.linkage, q.seed ^ FS_SALT_CC, cons, cdist)
    var children = List[Int32]()
    var merge_d = List[Float32]()
    var ncomp = 0
    var none = List[Float32]()
    if ops.agglo_on_device():
        # lane devices-gaps-b: the device merge reads the consensus distances where they are (agglo_tree's
        # `x_slot`; they were downloaded and uploaded again). 1 - consensus is finite and in [0, 1], so the host
        # route's precomputed-matrix refusal has nothing to refuse here.
        var empty = List[Float32]()
        agglo_tree(ops, empty, m, m, q.linkage, 5, Float32(2), none, -1, m - 1, children, merge_d, ncomp,
                   x_slot=cdist)
    else:
        var dl = ops.get(cdist, m * m)
        agglo_tree(ops, dl, m, m, q.linkage, 5, Float32(2), none, -1, m - 1, children, merge_d, ncomp)
    var meta = List[Int32]()
    _ = tree_labels(ops, children, merge_d, m, m - 1, q.n_clusters, 0.0, False, meta)
    var ms_ = ops.put_i(meta)
    var ml = ops.zeros_i(n)
    ops.fs_gather_i(ms_, s.labels, n, ml)
    ops.leave_i(ml, n)
    ops.get_if(s.labels, n, s.dist, n, res.labels, res.dist)
    res.meta_labels = ops.get_i(ml, n)
    res.codes = ops.get(s.codes, m * d)
    res.parent = ops.get_i(parent, m)
    res.order = ops.get_i(order, m)
    res.lengths = ops.get(key, m)
    res.consensus = ops.get(cons, m * m)
    res.meta = meta^
    return res^


def flowsom_map[O: ClusterOps](
    mut ops: O, x: List[Float32], codes: List[Float32], imp: List[Float32], meta: List[Int32], n: Int, d: Int,
    m: Int, distf: Int, has_imp: Bool, has_meta: Bool, x_slot: Int = -1, labels_word: Int = 0,
) raises -> FlowsomResult:
    """predict: each row's nearest code and distance (on the importance-weighted columns, as fitted) and, with
    `has_meta`, its metacluster. `x_slot`: the float slot of `ops` that holds X (the GPU column put it there from the
    caller's rows or a hand-off slot, lane w833; `x` is then empty), -1 the words of `x`.
    `labels_word` (lane w1132b): below 0, the hand-off slot the answer's int32 labels stay in, and nothing comes home."""
    var xs = x_slot if x_slot >= 0 else ops.put(x)
    var cs = ops.put(codes)
    if has_imp:
        var ws = ops.put(imp)
        ops.fs_scale(xs, n, d, ws, False, xs)
        ops.fs_scale(cs, m, d, ws, False, cs)
    var labels = ops.zeros_i(n)
    var dist = ops.zeros(n)
    ops.fs_assign(xs, n, d, cs, m, distf, labels, dist, True)
    var res = FlowsomResult()
    if has_meta:
        var mm = ops.put_i(meta)
        var ml = ops.zeros_i(n)
        ops.fs_gather_i(mm, labels, n, ml)
        if labels_word < 0:
            ops.emit_i(ml, n, labels_word)
            return res^
        res.meta_labels = ops.get_i(ml, n)
    if labels_word < 0:
        ops.emit_i(labels, n, labels_word)
        return res^
    ops.get_if(labels, n, dist, n, res.labels, res.dist)
    return res^
