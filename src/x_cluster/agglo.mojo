# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Agglomerative clustering, every linkage (lane/algos-cluster, option parity).
Reference: scikit-learn `sklearn/cluster/_agglomerative.py` (`ward_tree`
:196-430, `linkage_tree` :433-700, `_fix_connectivity` :37-100,
`_fix_connected_components` in `utils/graph.py`), scipy
`cluster/_hierarchy.pyx::nn_chain` and `_hierarchy_distance_update.pxi`.

The dense n x n dissimilarities are the device's (`ClusterOps.sqdist` /
`pdist`, DEVIATIONS 5100, 5101, 5111). On the GPU column the merge loop is
the device's (`DeviceOps.agglo_merge`, with or without a connectivity
graph); the host column runs the loop below, the same order:

- every step merges the pair (i < j) of live clusters with the LOWEST
  dissimilarity among the pairs the connectivity allows (every pair without
  one), THE LOWEST i THEN THE LOWEST j ON A TIE. This is scikit-learn's
  connectivity heap (the global minimum each step) and, for the four
  reducible linkages, the same dendrogram scipy's nn-chain returns once
  sorted; only the order of exactly tied merges can differ. DEVIATION 5118.
- the merged cluster keeps the lower slot; its row is the Lance-Williams
  update (`bodies.lance_williams`, DEVIATION 5117) against every live
  cluster; its node id is n + step.
- ward runs on SQUARED euclidean dissimilarities and reports the root of
  each merge's value, which is scikit-learn's `sqrt(2 * inertia)` and
  scipy's ward distance.
- a connectivity graph with several components is joined first, as
  scikit-learn's `_fix_connected_components`: for every pair of components
  (i, j < i, in the order components are found from vertex 0) the closest
  pair of points, the lowest (row of i, row of j) on a tie, becomes an edge.

ONE BODY (lane w530-t9, 2026-12-20; AGENTS.md "One body per operation"):
AgglomerativeClustering's tree route, scikit-learn's `ward_tree` /
`linkage_tree` function forms (they fit the class) and SciPy's
`cluster.hierarchy.linkage` (hierarchy/linkage_fn.mojo) all run this loop.
linkage adds what SciPy's function has and the class has not: the
'weighted', 'centroid' and 'median' updates (`bodies.lance_williams`;
centroid and median run on squared dissimilarities as ward does,
`bodies.link_squared`), the condensed distance vector as input (metric 6)
and the 'sqeuclidean' metric (-2). The class never passes them, so its
fits run exactly the statements they ran before.
"""
from std.sys.compile import is_defined
from std.time import perf_counter_ns

from checks.numerics import identical_sqrt
from core.fn_entry_kit import fn_lent
from core.host_parallel import host_parallelize
from x_cluster.bodies import (
    LINK_WARD, LINK_COMPLETE, LINK_AVERAGE, LINK_SINGLE, LINK_WEIGHTED, LINK_CENTROID, LINK_MEDIAN,
    lance_williams, link_squared, agglo_distance_ok, agglo_distance_square, AGGLO_DISTANCE_TEXT, AGGLO_SQUARE_TEXT,
    METRIC_PAIR,
)
from x_cluster.ops import ClusterOps
from x_cluster.single_order import single_linkage_from_walk


def _components(adj: List[Bool], n: Int, mut comp: List[Int]) -> Int:
    """Connected components by a breadth-first walk from the lowest unseen
    vertex; component ids in the order found (scipy's connected_components
    numbering)."""
    comp = List[Int](length=n, fill=-1)
    var c = 0
    var queue = List[Int](capacity=n)
    for s in range(n):
        if comp[s] >= 0:
            continue
        comp[s] = c
        queue.clear()
        queue.append(s)
        var h = 0
        while h < len(queue):
            var u = queue[h]
            h += 1
            for v in range(n):
                if adj[u * n + v] and comp[v] < 0:
                    comp[v] = c
                    queue.append(v)
        c += 1
    return c


def _row_min(
    i: Int, n: Int, live: List[Bool], adj: List[Bool], constrained: Bool, dm: List[Float32],
    mut nn: List[Int], mut md: List[Float32],
):
    """nn[i], md[i] = the live partner j > i (an edge when constrained) at the
    lowest dissimilarity, the lowest j on a tie; -1 and +inf when none."""
    var best = -1
    var bv = Float32.MAX * Float32(2)
    for j in range(i + 1, n):
        if not live[j]:
            continue
        if constrained and not adj[i * n + j]:
            continue
        var v = dm[i * n + j]
        if best < 0 or v < bv:
            best = j
            bv = v
    nn[i] = best
    md[i] = bv


comptime _RW = 8  # SIMD width of the unconstrained row scan


@always_inline
def _rescan(
    i: Int, n: Int, live: List[Bool], adj: List[Bool], constrained: Bool, dm: List[Float32],
    dead: List[Float32], mut nn: List[Int], mut md: List[Float32],
):
    if constrained:
        _row_min(i, n, live, adj, constrained, dm, nn, md)
    else:
        _row_min_open(i, n, live, dm, dead, nn, md)


def _row_min_open(
    i: Int, n: Int, live: List[Bool], dm: List[Float32], dead: List[Float32], mut nn: List[Int],
    mut md: List[Float32],
):
    """`_row_min` without a connectivity graph, on a matrix whose DEAD rows
    and columns hold +inf: the minimum of the row's tail by a SIMD reduction
    (a minimum is order-free and exact), then the FIRST column holding a
    value equal to it, which is the lowest j on a tie, exactly what
    `_row_min`'s strict `<` scan returns (a -0.0 and a +0.0 compare equal
    there as here; the value kept is the one AT that column). A tail whose
    minimum is +inf, or that holds a NaN, takes `_row_min` itself: there a
    dead +inf could tie a live one, and a NaN orders differently."""
    var lo = i + 1
    if lo >= n:
        nn[i] = -1
        md[i] = Float32.MAX * Float32(2)
        return
    var p = dm.unsafe_ptr().unsafe_offset(i * n)
    var dp = dead.unsafe_ptr()
    var inf = Float32.MAX * Float32(2)
    var vmin = SIMD[DType.float32, _RW](inf)
    var nan = False
    var j = lo
    # `dead[j]` is -inf for a live column (max(v, -inf) is v, bit for bit,
    # -0.0 included) and +inf for a dead one (lane/cluster-apple: a mask
    # read contiguously, where writing +inf down the dead column strode by
    # n through the matrix at every merge)
    while j + _RW <= n:
        var v = p.unsafe_load[width=_RW](j)
        nan = nan or v.ne(v).reduce_or()
        vmin = min(vmin, max(v, dp.unsafe_load[width=_RW](j)))
        j += _RW
    var m = vmin.reduce_min()
    while j < n:
        var v = p[unsafe_offset=j]
        if v != v:
            nan = True
        var vm = max(v, dp[unsafe_offset=j])
        if vm < m:
            m = vm
        j += 1
    if nan or not (m < inf):
        var none = List[Bool]()
        _row_min(i, n, live, none, False, dm, nn, md)
        return
    for q in range(lo, n):
        if live[q] and p[unsafe_offset=q] == m:
            nn[i] = q
            md[i] = p[unsafe_offset=q]
            return


@always_inline
def _lw_row[LINK: Int](
    a: Int, b: Int, n: Int, dab: Float32, na: Float32, nb: Float32, constrained: Bool, live: List[Bool],
    size: List[Float32], mut dm: List[Float32], mut adj: List[Bool],
):
    """Row and column a of the matrix after merging a and b: the Lance-Williams value of (a u b) to every live k
    other than a and b (`bodies.lance_williams[LINK]`); under a connectivity graph the merged cluster takes the
    union of the edges and a pair neither child touched keeps its value (unless the update is a squared one)."""
    comptime squared = LINK == LINK_WARD or LINK == LINK_CENTROID or LINK == LINK_MEDIAN
    for k in range(n):
        if not live[k] or k == a or k == b:
            continue
        var ha = True
        var hb = True
        if constrained:
            ha = adj[a * n + k]
            hb = adj[b * n + k]
        if squared or ha or hb:
            var v = lance_williams[LINK](dm[a * n + k], dm[b * n + k], dab, na, nb, size[k], ha, hb)
            dm[a * n + k] = v
            dm[k * n + a] = v
        if constrained and (ha or hb):
            adj[a * n + k] = True
            adj[k * n + a] = True


#: x_cluster phase timer, as x_cluster/device_ops.mojo XC_PHASES_ON. Before
#: (lane envgate-classical-deviceplan): a getenv per agglomerative fit.
comptime XC_PHASES_ON = is_defined["MOJOLEARN_XC_PHASES"]()
# TOMBSTONE: MOJOLEARN_WARD_ROUNDS (unmeasured opt-in arm, no A/B recorded) deleted 2026-11-15 by lane/expdel2-14-cluster; code recoverable at afbd9a0583.
# Restore: git apply experiments/removed/MOJOLEARN_WARD_ROUNDS.patch; record in docs/TOMBSTONES.md.
# DELETED AGAIN 2026-12-03 by lane/purge-classical (MOJOLEARN_WARD_ROUNDS: restored 2026-11-15, never measured; `fast` is active): code recoverable at c5085ac112; Restore: git apply ~/mojolearn-evidence/experiments-removed/<DEFINE>.purge-classical.patch


def _dissimilarities[O: ClusterOps](
    mut ops: O, xs: Int, n: Int, d: Int, metric: Int, p: Float32, squared: Bool, ds: Int,
) raises:
    """The n x n dissimilarities of the rows in float slot `xs` into slot `ds` (`agglo_tree`'s metrics -2 .. 4;
    `squared`: the linkage merges on squared ones). Moved unchanged out of `agglo_tree`'s two columns (lane w702), the
    one body of those and of the single-linkage walk."""
    if metric >= 0:
        ops.pdist(xs, n, xs, n, d, metric, p, ds)
    else:
        ops.sqdist(xs, n, xs, n, d, ds)
        if metric == -1 and not squared:
            ops.sqrt(ds, n * n)


def _single_walk_tree[O: ClusterOps](
    mut ops: O, x: List[Float32], x_slot: Int, n: Int, d: Int, metric: Int, p: Float32, mut children: List[Int32],
    mut dist: List[Float32],
) raises:
    """(lane w702a) The full single-linkage tree of the rows of X as scikit-learn builds it (x_cluster/
    single_order.mojo): Prim's walk over the n x n distances on the column (`ClusterOps.single_walk`, n steps of one
    pass over the n rows each), then the tree from the walk. No merge loop runs: a step reads one row of the
    distances, where a step of the loop reads two, writes a row and a column and rescans rows; the distances are formed
    once and only read."""
    var xs = x_slot if x_slot >= 0 else ops.put(x)
    var ds = ops.alloc(n * n)
    _dissimilarities(ops, xs, n, d, metric, p, False, ds)
    var order = List[Int32]()
    var step = List[Float32]()
    ops.single_walk(ds, n, order, step)
    single_linkage_from_walk(order, step, n, children, dist)


def _distances_ok(address: Int, n: Int) -> Bool:
    """Whether every one of the n x n float32 host words at `address` is a distance (`bodies.agglo_distance_ok`), the rows
    split over the host's cores."""
    var bad = List[UInt8](length=n, fill=UInt8(0))

    def row(i: Int) {imm address, imm n, mut bad}:
        var words = fn_lent[DType.float32](address, n * n)
        var refused = False
        for j in range(i * n, (i + 1) * n):  # this row's distances
            if not agglo_distance_ok(words[j]):
                refused = True
        if refused:
            bad[i] = UInt8(1)

    host_parallelize(row, n, n * n)
    for i in range(n):  # small-loop(one word a row of the n x n)
        if bad[i] != UInt8(0):
            return False
    return True


def pair_metric_tree[O: ClusterOps](
    mut ops: O, x: List[Float32], x_slot: Int, n: Int, d: Int, linkage: Int, metric: Int, walked: Bool, n_merges: Int,
    mut children: List[Int32], mut dist: List[Float32],
) raises:
    """The tree of the rows of X under a METRIC_PAIR metric (`bodies.metric_pair_served`; `walked`:
    `bodies.metric_pair_walked` of the name the caller gave), without a connectivity graph:
    the n x n distances formed on the column, then the tree of that matrix as of a precomputed one, whose read refuses a
    distance that is not finite (SciPy's linkage: "must contain only finite values"). A full single linkage of a metric
    of scikit-learn's DistanceMetric is its own spanning tree walk over the same distances."""
    if n < 2:
        raise Error("AgglomerativeClustering: at least two samples are needed")
    var walk = linkage == LINK_SINGLE and n_merges == n - 1 and walked
    var xs = x_slot if x_slot >= 0 else ops.put(x)
    var ds = ops.alloc(n * n)
    ops.pdist(xs, n, xs, n, d, metric, Float32(0.0) if walk else Float32(1.0), ds)
    var components = 1
    if not walk:
        if ops.agglo_on_device():
            agglo_tree(ops, x, n, n, linkage, 5, Float32(2.0), List[Float32](), -1, n_merges, children, dist, components, 0, ds)
        else:
            agglo_tree(ops, ops.get(ds, n * n), n, n, linkage, 5, Float32(2.0), List[Float32](), -1, n_merges, children,
                       dist, components)
        return
    if ops.agglo_on_device():
        var held = ops.alloc(n * n)
        ops.agglo_mirror(ds, n, held, False, False)  # (refuses a distance that is not finite)
        ds = held
    elif not _distances_ok(ops.at(ds), n):
        raise Error(AGGLO_DISTANCE_TEXT)
    var order = List[Int32]()
    var step = List[Float32]()
    ops.single_walk(ds, n, order, step)
    single_linkage_from_walk(order, step, n, children, dist)


def nearest_graph_tree[O: ClusterOps](
    mut ops: O, x: List[Float32], x_slot: Int, n: Int, d: Int, linkage: Int, metric: Int, k: Int, n_merges: Int,
    mut children: List[Int32], mut dist: List[Float32], mut n_components: Int,
) raises:
    """connectivity='knn' (cuML's word; lane w1289c): the tree of the rows of X constrained to the graph of each row's k
    nearest rows (itself among them) by the metric of the merges. The n x n distances and the graph are formed on the
    column; the tree is `agglo_tree`'s over that dense graph, which joins the components of a graph in pieces by their
    closest pairs. `metric` as `agglo_tree`'s, or a METRIC_PAIR code, whose tree reads the distances formed here."""
    if n < 2:
        raise Error("AgglomerativeClustering: at least two samples are needed")
    var xs = x_slot if x_slot >= 0 else ops.put(x)
    var ds = xs
    if metric != 5:
        ds = ops.alloc(n * n)
        ops.pdist(xs, n, xs, n, d, 0 if metric < 0 else metric, Float32(1.0), ds)
    var graph = ops.alloc(n * n)
    ops.nearest_mask(ds, n, k, graph)
    var given = metric == 5 or metric >= METRIC_PAIR  # the tree reads the distances, not the rows
    var tree_metric = 5 if given else metric
    var width = n if given else d
    if ops.agglo_on_device():
        agglo_tree(ops, x, n, width, linkage, tree_metric, Float32(2.0), List[Float32](), n * n, n_merges, children, dist,
                   n_components, 1, ds if given else xs, False, -1, -1, graph)
        return
    var edges = ops.get(graph, n * n)
    if metric >= METRIC_PAIR:
        agglo_tree(ops, ops.get(ds, n * n), n, width, linkage, tree_metric, Float32(2.0), edges, n * n, n_merges, children,
                   dist, n_components, 1)
    else:
        agglo_tree(ops, x, n, width, linkage, tree_metric, Float32(2.0), edges, n * n, n_merges, children, dist,
                   n_components, 1)


def agglo_tree[O: ClusterOps](
    mut ops: O, x: List[Float32], n: Int, d: Int, linkage: Int, metric: Int, p: Float32,
    edges: List[Float32], n_edges: Int, n_merges: Int,
    mut children: List[Int32], mut dist: List[Float32], mut n_components: Int,
    edge_mode: Int = 0, x_slot: Int = -1, single_walk: Bool = False, ch_slot: Int = -1, h_slot: Int = -1,
    edges_slot: Int = -1,
) raises:
    """metric -1: euclidean (squared for ward, centroid and median, rooted
    otherwise, through the squared distance); -2 squared euclidean (lane
    w530-t9: SciPy's 'sqeuclidean', never rooted); 0-4 the
    `bodies.pdist_cell` metrics; 5 precomputed (`x` is the n x n matrix; its
    UPPER triangle is read, as scipy's condensed form); 6 condensed (lane
    w530-t9: `x` is SciPy's condensed vector of the n (n - 1) / 2 upper
    distances, row by row). A precomputed or condensed distance is squared
    (one pinned product) for the squared linkages (`bodies.link_squared`).
    `edges` holds n_edges (row, col) pairs of the connectivity graph
    (as exact floats), symmetrized here, the diagonal dropped; n_edges < 0
    means no connectivity (every pair). edge_mode 1: `edges` is the dense
    n x n connectivity matrix (n_edges = n * n), 2: its COO rows, columns and
    values concatenated (n_edges entries each); a nonzero entry off the
    diagonal is an edge (lane apple-fast-py2mojo-cluster: Python built the
    pairs). `children` gets n_merges (lower id,
    higher id) pairs, `dist` the merge values. `x_slot` >= 0 (lane
    vdf-scope-cluster8): X is that float slot of `ops` already (a model-selection
    fold taken on the device); `x` is not read, and the host-word routes (the
    fast ward rounds, the precomputed check of the host column) refuse it.
    `single_walk` (lane w702a; AgglomerativeClustering's single linkage over the rows of X, a full tree without
    connectivity): scikit-learn's own walk (`_single_walk_tree`) in place of the merge loop, each merge's children in
    its order; every other caller runs the statements it ran.
    `ch_slot`, `h_slot` (lane w1032; linkage's): on the GPU column the merges stay in these slots and the lists stay
    empty (`ClusterOps.agglo_merge`); the host column's merges are host words, in the lists.
    `edges_slot` >= 0 (lane w1090): the connectivity's words are that float slot of `ops` already, and `edges` is not read;
    the GPU column alone."""
    if single_walk and (linkage != LINK_SINGLE or metric >= 5 or n_edges >= 0 or n_merges != n - 1):
        raise Error("AgglomerativeClustering: single_walk is a full single linkage tree's over the rows of X")
    if n < 2:
        raise Error("AgglomerativeClustering: at least two samples are needed")
    if n_merges < 0 or n_merges > n - 1:
        raise Error("AgglomerativeClustering: n_merges must be in [0, n - 1]")
    if single_walk:
        n_components = 1
        _single_walk_tree(ops, x, x_slot, n, d, metric, p, children, dist)
        return
    var inf = Float32.MAX * Float32(2)
    # read once per fit: ward, centroid and median merge on squared dissimilarities
    var squared = link_squared(linkage)
    # THE MERGE LOOP ON THE DEVICE (lane hr2-mds-agglo; with a connectivity
    # graph lane cgr2-cluster): the GPU column keeps the n x n matrix
    # resident and runs every step as parallel kernels (`DeviceOps.
    # agglo_merge`): the argmin over the rows' nearest pairs, the
    # Lance-Williams row update, and the row rescans, each a min-reduction
    # with the lowest index on a tie, which is this loop's own order; the same
    # children and values. A connectivity graph lives on the device too
    # (`agglo_connect`: the symmetrized edges, the components by label
    # propagation, the closest pair of every two components as an edge), and
    # the kernels read and grow it as this loop does. The host column answers
    # False and runs the loop below.
    if ops.agglo_on_device():
        var xs0 = x_slot if x_slot >= 0 else ops.put(x)
        var ds_dev = ops.alloc(n * n)
        if metric == 5 or metric == 6:
            ops.agglo_mirror(xs0, n, ds_dev, metric == 6, squared)
        else:
            _dissimilarities(ops, xs0, n, d, metric, p, squared, ds_dev)
        var adj_dev = -1
        n_components = 1
        if n_edges >= 0:
            var es = edges_slot if edges_slot >= 0 else ops.put(edges)
            adj_dev = ops.zeros_i(n * n)
            n_components = ops.agglo_connect(es, n_edges, n, ds_dev, linkage, adj_dev, edge_mode)
        ops.agglo_merge(ds_dev, adj_dev, n, linkage, n_merges, children, dist, ch_slot, h_slot)
        return
    if edges_slot >= 0:
        raise Error("AgglomerativeClustering: the host column reads a connectivity graph as host words")
    var dm = List[Float32]()
    if metric == 5 or metric == 6:
        if x_slot >= 0:
            raise Error("AgglomerativeClustering: the host column reads a precomputed matrix as host words")
        dm = List[Float32](length=n * n, fill=Float32(0))
        # every distance is read first and the refusals follow in one order (a bad distance before an overflowing
        # square), as the device's `_agg_mirror_kernel` flags them: the same words on both columns
        var bad_distance = False
        var bad_square = False
        for i in range(n):
            # metric 6: row i's run of the condensed vector starts at n i - i (i + 1) / 2 (SciPy's condensed index)
            var row = i * n if metric == 5 else i * n - (i * (i + 1)) // 2 - i - 1
            for j in range(i + 1, n):
                var v = x[row + j]
                if not agglo_distance_ok(v):
                    bad_distance = True
                elif squared:
                    v = agglo_distance_square(v)
                    if not agglo_distance_ok(v):
                        bad_square = True
                dm[i * n + j] = v
                dm[j * n + i] = v
        if bad_distance:
            raise Error(AGGLO_DISTANCE_TEXT)
        if bad_square:
            raise Error(AGGLO_SQUARE_TEXT)
    else:
        var xs = x_slot if x_slot >= 0 else ops.put(x)
        var ds = ops.zeros(n * n)
        _dissimilarities(ops, xs, n, d, metric, p, squared, ds)
        dm = ops.get(ds, n * n)

    # -------------------------------------------------- the connectivity
    var constrained = n_edges >= 0
    var adj = List[Bool]()
    n_components = 1
    if constrained:
        adj = List[Bool](length=n * n, fill=False)
        for e in range(n_edges):
            var r: Int
            var c: Int
            if edge_mode == 1:
                r = e // n
                c = e - r * n
                if edges[e] == Float32(0):
                    continue
            elif edge_mode == 2:
                r = Int(edges[e])
                c = Int(edges[n_edges + e])
                if edges[2 * n_edges + e] == Float32(0) or r == c:
                    continue
            else:
                r = Int(edges[2 * e])
                c = Int(edges[2 * e + 1])
            if r < 0 or r >= n or c < 0 or c >= n:
                raise Error("AgglomerativeClustering: a connectivity edge is outside [0, n)")
            if r != c:
                adj[r * n + c] = True
                adj[c * n + r] = True
        var comp = List[Int]()
        n_components = _components(adj, n, comp)
        if n_components > 1:
            var members = List[List[Int]]()
            for _c in range(n_components):
                members.append(List[Int]())
            for v in range(n):
                members[comp[v]].append(v)
            for ci in range(n_components):
                for cj in range(ci):
                    var bi = -1
                    var bj = -1
                    var bv = inf
                    for a in members[ci]:
                        for b in members[cj]:
                            var v = dm[a * n + b]
                            if squared:
                                v = identical_sqrt(v)
                            if bi < 0 or v < bv:
                                bi = a
                                bj = b
                                bv = v
                    adj[bi * n + bj] = True
                    adj[bj * n + bi] = True

    # -------------------------------------------------- the merge loop
    # `-D MOJOLEARN_XC_PHASES` (a diagnostic, lane cluster-apple3): the wall
    # time of the loop's four parts, printed once. Off, four untaken branches
    # a step.
    var ph_on = XC_PHASES_ON
    var ph_t = Int(perf_counter_ns()) if ph_on else 0
    var ph_init = 0
    var ph_argmin = 0
    var ph_lw = 0
    var ph_rescan = 0
    var live = List[Bool](length=n, fill=True)
    var node = List[Int](capacity=n)
    var size = List[Float32](length=n, fill=Float32(1))
    for i in range(n):
        node.append(i)
    var nn = List[Int](length=n, fill=-1)
    var md = List[Float32](length=n, fill=inf)
    var dead = List[Float32](length=n, fill=-inf)

    for i in range(n):
        _rescan(i, n, live, adj, constrained, dm, dead, nn, md)
    if ph_on:
        var now = Int(perf_counter_ns())
        ph_init = now - ph_t
        ph_t = now
    children = List[Int32](capacity=2 * n_merges)
    dist = List[Float32](capacity=n_merges)
    for step in range(n_merges):
        var a = -1
        for i in range(n):
            if live[i] and nn[i] >= 0 and (a < 0 or md[i] < md[a]):
                a = i
        if ph_on:
            var now = Int(perf_counter_ns())
            ph_argmin += now - ph_t
            ph_t = now
        if a < 0:
            raise Error("AgglomerativeClustering: no connected pair is left to merge")
        var b = nn[a]
        var dab = dm[a * n + b]
        var lo = node[a] if node[a] < node[b] else node[b]
        var hi = node[b] if node[a] < node[b] else node[a]
        children.append(Int32(lo))
        children.append(Int32(hi))
        dist.append(identical_sqrt(dab) if squared else dab)
        var na = size[a]
        var nb = size[b]
        # the linkage chosen once per step (lane w530-t9: was a run-time code read by the body per element; the
        # update is now a compile-time variant, so each element runs only its own formula)
        if linkage == LINK_WARD:
            _lw_row[LINK_WARD](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        elif linkage == LINK_COMPLETE:
            _lw_row[LINK_COMPLETE](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        elif linkage == LINK_AVERAGE:
            _lw_row[LINK_AVERAGE](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        elif linkage == LINK_SINGLE:
            _lw_row[LINK_SINGLE](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        elif linkage == LINK_WEIGHTED:
            _lw_row[LINK_WEIGHTED](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        elif linkage == LINK_CENTROID:
            _lw_row[LINK_CENTROID](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        else:
            _lw_row[LINK_MEDIAN](a, b, n, dab, na, nb, constrained, live, size, dm, adj)
        if ph_on:
            var now = Int(perf_counter_ns())
            ph_lw += now - ph_t
            ph_t = now
        live[b] = False
        nn[b] = -1
        size[a] = na + nb
        node[a] = n + step
        # the dead cluster's column reads +inf in `_row_min_open` through
        # the mask; nothing reads a dead slot's value
        dead[b] = inf
        _rescan(a, n, live, adj, constrained, dm, dead, nn, md)
        for i in range(b):
            if not live[i] or i == a:
                continue
            if nn[i] == a or nn[i] == b:
                _rescan(i, n, live, adj, constrained, dm, dead, nn, md)
            elif i < a and (not constrained or adj[i * n + a]):
                var v = dm[i * n + a]
                if nn[i] < 0 or v < md[i] or (v == md[i] and a < nn[i]):
                    nn[i] = a
                    md[i] = v
        if ph_on:
            var now = Int(perf_counter_ns())
            ph_rescan += now - ph_t
            ph_t = now
    if ph_on:
        print(
            "XCPHASE agglo.loop init_ms=" + String(Float64(ph_init) / 1.0e6) + " argmin_ms="
            + String(Float64(ph_argmin) / 1.0e6) + " lance_williams_ms=" + String(Float64(ph_lw) / 1.0e6)
            + " rescan_ms=" + String(Float64(ph_rescan) / 1.0e6)
        )
