# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PUBLIC GRAPH ROUTINES OF `sparse.csgraph` AND `utils.graph` (lane w530-t7, 2026-12-20; w522 task T7; AGENTS.md
"What we compute and is useful, we expose", "One body per operation", "The GPU path"): the runs behind the graph
function entry's operations 17 .. 21 (x_neighbors/graph_fn_entry.mojo) on BOTH columns. Each run holds no math of
its own: it builds the compressed rows its body reads and calls that body, the one every algorithm of this library
that forms the same quantity calls:

  laplacian                         spectral/lap_cells.mojo (the spectral family's Laplacian on both columns,
                                    LabelSpreading's graph): the degree in THE degree order, the diagonal's
                                    subtraction, sqrt with zero to one, SciPy's division scale
  shortest_path / dijkstra /        x_decomp/graph_cells.mojo `sp_row` (Isomap's geodesic rows on both columns): one
  single_source_shortest_path_len.  Dijkstra row per source set, its tie rule fixed (graph_cells' module note)
  minimum_spanning_tree             THE MST order of hierarchy/checks/edge_order.mojo (`triple_less` on (weight key,
                                    lower end, higher end)): on the CPU column Kruskal's walk over the edges sorted by
                                    it; on a GPU column the hierarchy family's Boruvka solver (hierarchy/impl/sparse/
                                    solver/mst_solver.mojo `mst`, the single-linkage and HDBSCAN trees' own), which
                                    decides every tie by the same triple. Under a strict total order the spanning
                                    forest is unique, so both columns return the same edges with the same weights.

THE GRAPH (`CsgGraph`): a square CSR the entry admitted (the one CSR admission, or a dense matrix's nonzeros), int32
offsets and columns, float32 weights or none (a pattern: every weight 1). What an edge is (SciPy's rules):
  * a stored entry of a sparse graph, or a nonzero of a dense one (the entry's conversion drops the zeros);
  * an infinite or NaN weight is no edge (SciPy's dense rule; on a sparse graph it changes no distance and no tree);
  * a self loop changes no path and no tree and is dropped from the arcs (the Laplacian keeps it: its diagonal);
  * the minimum spanning tree also drops a zero weight (SciPy: "if both are zero, no edge"); a path may use one.
Column indices outside [0, n) are refused before anything reads them.

THE ARCS (`csg_arc_*_node`): node u's arcs are its row's kept entries and, for an undirected graph, the kept entries
of column u (the transpose's row u), each with its final weight (1 when unweighted or a pattern), written once per
arc. A negative weight is counted there and refused by the shortest paths (Dijkstra's method).

THE TRANSPOSE (`csg_transpose_*`): column c's entries in ascending entry index (so ascending source row), on the host
by a two-phase counting scatter over row chunks (each chunk counts, one running offset over (column, chunk), each
chunk scatters its own rows), on a device by the stable radix sort of (column, entry) (umap/sparse_graph.mojo's
form). Integer placement, the same words on every column; the in-degree folds over it in that order.

PARALLEL PLAN: every per-node, per-entry and per-source pass is split over the host's workers
(core/host_column.mojo `host_items`) or one device thread per item; the offsets are one running sum (serial by
nature, n integer adds). Serial by nature and said so: one weighted source set's Dijkstra (each settle step depends
on the one before: a run of rows is parallel over its sources; an UNWEIGHTED single source runs the breadth-first
frontier form instead, parallel over each level's frontier, `csg_bfs_*`) and Kruskal's acceptance walk (each
acceptance depends on every earlier one; the GPU column runs Boruvka's parallel rounds instead). Kruskal's
candidates are built per node and sorted by the parallel merge sort `csg_mst_sort`.

CARE: nothing here runs unless its public function is called; no existing caller's loop changed (Isomap, the
spectral family and LabelSpreading call the same bodies from their own runs). State: none (a second binary compiling
this file holds nothing; the device context is the slot below, shared like every family's).
"""
from std.atomic import Atomic
from std.builtin.sort import sort
from std.math import isfinite
from core.launch_words import launch_tid as _gid
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import ftz, identical_mul
from core.host_column import host_items
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.fold_x_device import fold_x_fill
from core.member_dtypes import MEMBER_I64
from core.session_context import sequence_ctx
from x_neighbors.lent_out import GraphLent
from core.neural_context import process_ctx
from core.launch_log import activity_downloaded
from core.step_phase import step_count_d2h, step_count_sync
from core.transfer import transfer_upload_ptr, transfer_upload_list, transfer_download_list
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from dbscan.impl.adjgraph.algo import exclusive_scan, scan_blocks_needed
from x_decomp.graph_cells import sp_row, SP_NO_PRED
from spectral.lap_cells import lap_degree, lap_sqrt_one, lap_scale_div, lap_normed_diag
from hierarchy.checks.edge_order import weight_order_key, triple_less

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _CSG_SLOT = "MojolearnCsgraphContextV1"
comptime CSG_TPB = 256
#: Rows of shortest paths per launch (the heap and position scratch are CSG_SP_ROWS x n ints each).
comptime CSG_SP_ROWS = 4096
#: the shortest paths' source forms (`csg_shortest_path`): every node a row of its own (indices None), one row per
#: listed source, or one row from every listed source together (dijkstra's min_only)
comptime CSG_SOURCES_ALL = 0
comptime CSG_SOURCES_ROWS = 1
comptime CSG_SOURCES_MIN_ONLY = 2


@always_inline
def _blocks(n: Int) -> Int:
    return max(1, (n + CSG_TPB - 1) // CSG_TPB)


struct CsgGraph(Copyable, Movable):
    """A square CSR graph (module note), every word borrowed: `indptr` (n + 1 int32), `indices` (nnz int32), `data`
    (nnz float32, or 0: a pattern). Or a DENSE GRAPH LENT ON THE DEVICE (lane w911a; a GPU library alone): `dense` below 0
    is the hand-off word (core/fold_x_word.mojo) of its n x n float32 words, n >= 1, the CSR words are 0 and the device
    column makes them itself (`_dev_dense_csr`); its answers then stay on the device too (`CsgCsr.stay`,
    `CsgPaths.stay`)."""
    var n: Int
    var nnz: Int
    var indptr: Int
    var indices: Int
    var data: Int
    var dense: Int

    def __init__(out self, n: Int, nnz: Int, indptr: Int, indices: Int, data: Int, dense: Int = 0):
        self.n = n
        self.nnz = nnz
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.dense = dense

    @always_inline
    def lent(self) -> Bool:
        return self.dense < 0

    # the borrowed words as typed pointers: the one place that turns the graph's addresses into them (lane w781)
    @always_inline
    def starts(self) -> _I32P:
        return _I32P(unsafe_from_address=self.indptr)

    @always_inline
    def columns(self) -> _I32P:
        return _I32P(unsafe_from_address=self.indices)

    @always_inline
    def weights(self) -> _F32P:
        return _F32P(unsafe_from_address=self.data)


struct CsgCsr(Movable):
    """A CSR result (n rows): int32 offsets, int32 columns, float32 values; `diag` the Laplacian's n-vector. A graph lent
    on the device (`CsgGraph.dense`) leaves its answer in `stay` and the lists empty: a Laplacian the dense n x n matrix
    and `diag`, a tree its int64 offsets, columns and values with `nnz` entries."""
    var indptr: List[Int32]
    var indices: List[Int32]
    var data: List[Float32]
    var diag: List[Float32]
    var stay: GraphLent
    var nnz: Int

    def __init__(out self):
        self.stay = GraphLent()
        self.nnz = 0
        self.indptr = List[Int32]()
        self.indices = List[Int32]()
        self.data = List[Float32]()
        self.diag = List[Float32]()


struct CsgPaths(Movable):
    """Shortest paths: `rows` x n distances, and with predecessors the same shape of predecessors and origins. A graph lent
    on the device (`CsgGraph.dense`) leaves them in `stay`, in that order, and the lists empty."""
    var rows: Int
    var dist: List[Float32]
    var pred: List[Int32]
    var origin: List[Int32]
    var stay: GraphLent

    def __init__(out self):
        self.stay = GraphLent()
        self.rows = 0
        self.dist = List[Float32]()
        self.pred = List[Int32]()
        self.origin = List[Int32]()


# ---------------------------------------------------------------- THE CELLS (one item each, both columns)


@always_inline
def csg_weight(data: _F32P, has_data: Bool, e: Int) -> Float32:
    """Entry e's weight as every column reads it (flushed; 1 for a pattern)."""
    return ftz(data.unsafe_load(e)) if has_data else Float32(1)


@always_inline
def csg_keep(w: Float32, drop_zero: Bool) -> Bool:
    """An edge (module note): a finite weight, and nonzero when `drop_zero`."""
    return isfinite(w) and (not drop_zero or w != Float32(0))


@always_inline
def csg_deg_weight(data: _F32P, has_data: Bool, e: Int, row: Int, col: Int) -> Float32:
    """Entry e (at row, col) as its node's degree reads it: 0 on the diagonal, else `csg_weight`. The degree is
    defined without the diagonal (SciPy's dense `fill_diagonal(m, 0)`, scikit-learn's LabelSpreading) and is
    computed without it (spectral/lap_cells.mojo, THE DIAGONAL: no cancellation by a later subtraction)."""
    return Float32(0) if row == col else csg_weight(data, has_data, e)


@always_inline
def csg_bad_columns(indptr: _I32P, indices: _I32P, u: Int, n: Int) -> Bool:
    """Row u holds a column outside [0, n)."""
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u's entries
        var c = Int(indices.unsafe_load(e))
        if c < 0 or c >= n:
            return True
    return False


@always_inline
def csg_arc_count_node(
    u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Bool, drop_zero: Bool,
) -> Int:
    """Node u's arc count: its row's kept entries, and (undirected) its column's (module note: THE ARCS)."""
    var c = 0
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
        if Int(indices.unsafe_load(e)) != u and csg_keep(csg_weight(data, has_data, e), drop_zero):
            c += 1
    if not directed:
        for k in range(Int(tptr.unsafe_load(u)), Int(tptr.unsafe_load(u + 1))):  # column u
            var e = Int(tent.unsafe_load(k))
            if Int(erow.unsafe_load(e)) != u and csg_keep(csg_weight(data, has_data, e), drop_zero):
                c += 1
    return c


@always_inline
def csg_arc_fill_node(
    u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Bool, drop_zero: Bool, unweighted: Bool, rp: _I32P, adj: _I32P, wt: _F32P,
) -> Int:
    """`csg_arc_count_node`'s arcs of node u from rp[u] (its row's, then its column's), each with its final weight;
    returns how many kept weights were negative."""
    var at = Int(rp.unsafe_load(u))
    var neg = 0
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
        var v = Int(indices.unsafe_load(e))
        var w = csg_weight(data, has_data, e)
        if v != u and csg_keep(w, drop_zero):
            if w < Float32(0):
                neg += 1
            adj.unsafe_store(at, Int32(v))
            wt.unsafe_store(at, Float32(1) if unweighted else w)
            at += 1
    if not directed:
        for k in range(Int(tptr.unsafe_load(u)), Int(tptr.unsafe_load(u + 1))):  # column u
            var e = Int(tent.unsafe_load(k))
            var v = Int(erow.unsafe_load(e))
            var w = csg_weight(data, has_data, e)
            if v != u and csg_keep(w, drop_zero):
                if w < Float32(0):
                    neg += 1
                adj.unsafe_store(at, Int32(v))
                wt.unsafe_store(at, Float32(1) if unweighted else w)
                at += 1
    return neg


@always_inline
def csg_g_fill_node(
    u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    symmetrized: Bool, gptr: _I32P, gidx: _I32P, gval: _F32P, gdeg: _F32P,
):
    """The Laplacian's graph G, row u from gptr[u]: A's row u (every stored entry, its diagonal too), then with
    `symmetrized` A^T's row u (SciPy's `csgraph + csgraph.T`, kept as two entries where both are stored); gdeg the
    same values with the diagonal zeroed (`csg_deg_weight`: the out-degree's segment)."""
    var at = Int(gptr.unsafe_load(u))
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
        gidx.unsafe_store(at, indices.unsafe_load(e))
        gval.unsafe_store(at, csg_weight(data, has_data, e))
        gdeg.unsafe_store(at, csg_deg_weight(data, has_data, e, u, Int(indices.unsafe_load(e))))
        at += 1
    if symmetrized:
        for k in range(Int(tptr.unsafe_load(u)), Int(tptr.unsafe_load(u + 1))):  # column u
            var e = Int(tent.unsafe_load(k))
            gidx.unsafe_store(at, erow.unsafe_load(e))
            gval.unsafe_store(at, csg_weight(data, has_data, e))
            gdeg.unsafe_store(at, csg_deg_weight(data, has_data, e, u, Int(erow.unsafe_load(e))))
            at += 1


@always_inline
def csg_lap_node(
    u: Int, gptr: _I32P, gidx: _I32P, dptr: _I32P, dval: _F32P, normed: Bool, w_out: _F32P,
    s_out: _F32P, lcount: _I32P,
):
    """Node u's degree w[u] (THE degree order over its degree segment dptr[u] .. dptr[u + 1] of dval: G's row u, or
    the transpose's for the in-degree, each with its diagonal zeroed: `csg_deg_weight`), the scale s[u] (normed:
    sqrt with zero to one) and the length of L's row u (G's off-diagonal entries plus one diagonal entry)."""
    var lo = Int(dptr.unsafe_load(u))
    var w = lap_degree[DType.float32](dval, lo, Int(dptr.unsafe_load(u + 1)) - lo, 1)
    var off = 0
    for e in range(Int(gptr.unsafe_load(u)), Int(gptr.unsafe_load(u + 1))):  # G's row u
        if Int(gidx.unsafe_load(e)) != u:
            off += 1
    w_out.unsafe_store(u, w)
    s_out.unsafe_store(u, lap_sqrt_one[DType.float32](w) if normed else w)
    lcount.unsafe_store(u, Int32(off + 1))


@always_inline
def csg_lap_fill_node(
    u: Int, gptr: _I32P, gidx: _I32P, gval: _F32P, w: _F32P, s: _F32P, normed: Bool, lptr: _I32P, lidx: _I32P,
    lval: _F32P,
):
    """L's row u from lptr[u]: G's off-diagonal entries with a column below u (stored order), the diagonal entry,
    then those above u (so a row stored sorted comes out sorted). Off the diagonal -a (normed: -a / s[c] / s[u],
    SciPy's division scale); on it w[u] (normed: SciPy's 1 - isolated)."""
    var at = Int(lptr.unsafe_load(u))
    var g0 = Int(gptr.unsafe_load(u))
    var g1 = Int(gptr.unsafe_load(u + 1))
    for part in range(2):  # below the diagonal, then above it
        if part == 1:
            lidx.unsafe_store(at, Int32(u))
            lval.unsafe_store(at, lap_normed_diag(w.unsafe_load(u)) if normed else w.unsafe_load(u))
            at += 1
        for e in range(g0, g1):  # G's row u
            var c = Int(gidx.unsafe_load(e))
            if c == u or (c < u) != (part == 0):
                continue
            var a = ftz(gval.unsafe_load(e))
            lidx.unsafe_store(at, Int32(c))
            lval.unsafe_store(at, -lap_scale_div(a, s.unsafe_load(u), s.unsafe_load(c)) if normed else -a)
            at += 1


# THE BREADTH-FIRST FORM (`csg_bfs_*`): the unweighted shortest paths of ONE source set (one source, or dijkstra's
# min_only sources together), level by level, each level's frontier expanded in parallel (one item per frontier
# node). It returns what the one Dijkstra row (`sp_row`) returns for unit weights, word for word:
#   * the distance of a node at level L is the float32 sum of L ones from +0.0, which is exactly min(L, 2**24) (the
#     sum stops growing at 2**24, where 2**24 + 1 rounds to even), `csg_bfs_level_dist`; `limit` stops the levels
#     where Dijkstra's `nd <= limit` stops its relaxations;
#   * the predecessor of a node at level L is the lowest-index node of level L - 1 with an arc to it (an order-free
#     integer atomic minimum): Dijkstra settles every node of level L - 1 before any of level L, and its tie rule
#     keeps the lowest-index relaxer of equal distance;
#   * its origin is its predecessor's (written after the level's predecessors are final); a source's origin is
#     itself, an unreached node's -9999.
# A node is claimed for the next frontier once (an integer fetch-add on its claim word); the frontier's order varies
# from run to run, the results do not (every write is either one value or an integer minimum). Past 2**24 levels
# Dijkstra's float distances tie where the levels do not, and the predecessor of such a node may differ: no graph the
# int32 offsets admit reaches 2**24 levels in a source's breadth-first tree short of a 16.7-million-node path.
comptime CSG_LVL_UNSET = Int32(0x7FFFFFFF)


@always_inline
def csg_bfs_level_dist(level: Int) -> Float32:
    """The float32 distance of breadth-first level `level`: the sum of `level` ones from +0.0 (module note)."""
    return Float32(min(level, 16777216))


@always_inline
def csg_bfs_expand_node[PRED: Bool](
    u: Int, level: Int32, rp: _I32P, adj: _I32P, lvl: _I32P, pw: _I32P, claim: _I32P, nxt: _I32P, ncount: _I32P,
):
    """Frontier node u (of level `level`): every arc u -> v whose v is not of an earlier level or this one gets level
    + 1, u offered as its predecessor (the integer minimum), and v appended to the next frontier by its first
    claimer."""
    for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
        var v = Int(adj.unsafe_load(e))
        if lvl.unsafe_load(v) <= level:
            continue
        lvl.unsafe_store(v, level + 1)  # every writer stores the same level
        comptime if PRED:
            _ = Atomic.min(pw.unsafe_offset(v), Int32(u))
        if Atomic.fetch_add(claim.unsafe_offset(v), Int32(1)) == Int32(0):
            var slot = Int(Atomic.fetch_add(ncount, Int32(1)))
            nxt.unsafe_store(slot, Int32(v))


@always_inline
def csg_bfs_seed(s: Int, lvl: _I32P, claim: _I32P, org: _I32P, front: _I32P, fcount: _I32P):
    """Source s at level 0, its own origin, in the first frontier once (a repeated source counts once)."""
    if Atomic.fetch_add(claim.unsafe_offset(s), Int32(1)) == Int32(0):
        lvl.unsafe_store(s, Int32(0))
        org.unsafe_store(s, Int32(s))
        var slot = Int(Atomic.fetch_add(fcount, Int32(1)))
        front.unsafe_store(slot, Int32(s))


@always_inline
def csg_bfs_final_node[PRED: Bool](
    v: Int, lvl: _I32P, pw: _I32P, org: _I32P, dist: _F32P, pred: _I32P, origin: _I32P, unreached: Float32,
):
    """Node v's row words: its distance (`unreached` past every level), with PRED its predecessor (-9999 for a source
    and an unreached node) and origin."""
    var l = lvl.unsafe_load(v)
    if l == CSG_LVL_UNSET:
        dist.unsafe_store(v, unreached)
        comptime if PRED:
            pred.unsafe_store(v, SP_NO_PRED)
            origin.unsafe_store(v, SP_NO_PRED)
        return
    dist.unsafe_store(v, csg_bfs_level_dist(Int(l)))
    comptime if PRED:
        pred.unsafe_store(v, SP_NO_PRED if l == Int32(0) else pw.unsafe_load(v))
        origin.unsafe_store(v, org.unsafe_load(v))


# ---------------------------------------------------------------- THE DEVICE KERNELS (one item per thread)


def csg_bad_kernel(indptr: _I32P, indices: _I32P, n: Int32, flag: _I32P):
    var u = _gid()
    if u < Int(n) and csg_bad_columns(indptr, indices, u, Int(n)):
        flag.unsafe_store(0, Int32(1))


def csg_erow_kernel(indptr: _I32P, erow: _I32P, n: Int32):
    """Each stored entry's row (one thread per row)."""
    var u = _gid()
    if u < Int(n):
        for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):
            erow.unsafe_store(e, Int32(u))


def csg_tcount_kernel(indices: _I32P, keys: _U32P, order: _U32P, tcount: _I32P, nnz: Int32):
    """Per entry: its column's count (an integer add, order-free) and the (column, entry) pair the stable sort takes."""
    var e = _gid()
    if e < Int(nnz):
        var c = indices.unsafe_load(e)
        _ = Atomic.fetch_add(tcount.unsafe_offset(Int(c)), Int32(1))
        keys.unsafe_store(e, UInt32(c))
        order.unsafe_store(e, UInt32(e))


def csg_u32_to_i32_kernel(src: _U32P, dst: _I32P, count: Int32):
    var e = _gid()
    if e < Int(count):
        dst.unsafe_store(e, Int32(src.unsafe_load(e)))


def csg_arc_count_kernel(
    indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Int32, drop_zero: Int32, cnt: _I32P, n: Int32,
):
    var u = _gid()
    if u < Int(n):
        cnt.unsafe_store(u, Int32(csg_arc_count_node(u, indptr, indices, data, has_data != 0, tptr, tent, erow,
                                                     directed != 0, drop_zero != 0)))


def csg_arc_fill_kernel(
    indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Int32, drop_zero: Int32, unweighted: Int32, rp: _I32P, adj: _I32P, wt: _F32P, neg: _I32P, n: Int32,
):
    var u = _gid()
    if u < Int(n):
        if csg_arc_fill_node(u, indptr, indices, data, has_data != 0, tptr, tent, erow, directed != 0,
                             drop_zero != 0, unweighted != 0, rp, adj, wt) > 0:
            neg.unsafe_store(0, Int32(1))


def csg_g_count_kernel(indptr: _I32P, tptr: _I32P, symmetrized: Int32, cnt: _I32P, n: Int32):
    var u = _gid()
    if u < Int(n):
        var c = Int(indptr.unsafe_load(u + 1)) - Int(indptr.unsafe_load(u))
        if symmetrized != 0:
            c += Int(tptr.unsafe_load(u + 1)) - Int(tptr.unsafe_load(u))
        cnt.unsafe_store(u, Int32(c))


def csg_g_fill_kernel(
    indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32, tptr: _I32P, tent: _I32P, erow: _I32P,
    symmetrized: Int32, gptr: _I32P, gidx: _I32P, gval: _F32P, gdeg: _F32P, n: Int32,
):
    var u = _gid()
    if u < Int(n):
        csg_g_fill_node(u, indptr, indices, data, has_data != 0, tptr, tent, erow, symmetrized != 0, gptr, gidx,
                        gval, gdeg)


def csg_tval_kernel(
    data: _F32P, has_data: Int32, tent: _I32P, erow: _I32P, indices: _I32P, tval: _F32P, nnz: Int32,
):
    """The transpose's values in its order, the diagonal zeroed (the in-degree's segments: `csg_deg_weight`)."""
    var k = _gid()
    if k < Int(nnz):
        var e = Int(tent.unsafe_load(k))
        tval.unsafe_store(k, csg_deg_weight(data, has_data != 0, e, Int(erow.unsafe_load(e)),
                                            Int(indices.unsafe_load(e))))


def csg_lap_kernel[IN_DEGREE: Bool](
    gptr: _I32P, gidx: _I32P, tptr: _I32P, dval: _F32P, normed: Int32, w: _F32P, s: _F32P,
    lcount: _I32P, n: Int32,
):
    """Node u's degree and row length (`csg_lap_node`): the in-degree's segments are the transpose's (tptr, the
    zeroed tval), else G's own rows (gptr, the zeroed gdeg). A compile-time choice: one buffer is never passed
    twice to one launch."""
    var u = _gid()
    if u < Int(n):
        comptime if IN_DEGREE:
            csg_lap_node(u, gptr, gidx, tptr, dval, normed != 0, w, s, lcount)
        else:
            csg_lap_node(u, gptr, gidx, gptr, dval, normed != 0, w, s, lcount)


def csg_lap_fill_kernel(
    gptr: _I32P, gidx: _I32P, gval: _F32P, w: _F32P, s: _F32P, normed: Int32, lptr: _I32P, lidx: _I32P,
    lval: _F32P, n: Int32,
):
    var u = _gid()
    if u < Int(n):
        csg_lap_fill_node(u, gptr, gidx, gval, w, s, normed != 0, lptr, lidx, lval)


def csg_sp_kernel[PRED: Bool, LIMIT: Bool](
    rp: _I32P, adj: _I32P, wt: _F32P, dist: _F32P, pred: _I32P, origin: _I32P, heap: _I32P, pos: _I32P,
    srcs: _I32P, form: Int32, k: Int32, n: Int32, row0: Int32, rows: Int32, limit: Float32,
):
    """Rows row0 .. row0 + rows - 1 of one source form (module constants), each through the one shortest-path body;
    heap and pos are `rows` x n scratch (slot t = row - row0)."""
    var t = _gid()
    if t < Int(rows):
        var r = Int(row0) + t
        var nn = Int(n)
        var s0 = r
        var sc = 0
        if form == Int32(CSG_SOURCES_ROWS):
            s0 = Int(srcs.unsafe_load(r))
        elif form == Int32(CSG_SOURCES_MIN_ONLY):
            s0 = 0
            sc = Int(k)
        _ = sp_row[PRED, LIMIT](rp, adj, wt, dist, pred, origin, heap, pos, srcs, s0, sc, r * nn, t * nn, t * nn,
                                nn, Float32.MAX * Float32(2), limit)


def csg_bfs_seed_kernel(srcs: _I32P, k: Int32, lvl: _I32P, claim: _I32P, org: _I32P, front: _I32P, fcount: _I32P):
    var i = _gid()
    if i < Int(k):
        csg_bfs_seed(Int(srcs.unsafe_load(i)), lvl, claim, org, front, fcount)


def csg_bfs_expand_kernel[PRED: Bool](
    rp: _I32P, adj: _I32P, lvl: _I32P, pw: _I32P, claim: _I32P, front: _I32P, nxt: _I32P, ncount: _I32P,
    fc: Int32, level: Int32,
):
    var i = _gid()
    if i < Int(fc):
        csg_bfs_expand_node[PRED](Int(front.unsafe_load(i)), level, rp, adj, lvl, pw, claim, nxt, ncount)


def csg_bfs_origin_kernel(nxt: _I32P, pw: _I32P, org: _I32P, nc: Int32):
    """The new frontier's origins: each node's predecessor's (final once the level's expansion ended)."""
    var i = _gid()
    if i < Int(nc):
        var v = Int(nxt.unsafe_load(i))
        org.unsafe_store(v, org.unsafe_load(Int(pw.unsafe_load(v))))


def csg_bfs_final_kernel[PRED: Bool](
    lvl: _I32P, pw: _I32P, org: _I32P, dist: _F32P, pred: _I32P, origin: _I32P, n: Int32, unreached: Float32,
):
    var v = _gid()
    if v < Int(n):
        csg_bfs_final_node[PRED](v, lvl, pw, org, dist, pred, origin, unreached)


def csg_mst_key_kernel(src: _I32P, dst: _I32P, lo: _U32P, hi: _U32P, perm: _U32P, m: Int32):
    var e = _gid()
    if e < Int(m):
        var a = src.unsafe_load(e)
        var b = dst.unsafe_load(e)
        lo.unsafe_store(e, UInt32(a if a < b else b))
        hi.unsafe_store(e, UInt32(b if a < b else a))
        perm.unsafe_store(e, UInt32(e))


def csg_mst_relo_kernel(lo: _U32P, perm: _U32P, keys: _U32P, m: Int32):
    """The lower ends in the order the first (stable) sort left, the second sort's keys."""
    var e = _gid()
    if e < Int(m):
        keys.unsafe_store(e, lo.unsafe_load(Int(perm.unsafe_load(e))))


def csg_mst_out_kernel(
    lo: _U32P, hi: _U32P, w: _F32P, perm: _U32P, rows: _I32P, cols: _I32P, vals: _F32P, rcount: _I32P, m: Int32,
):
    """The tree's edges in (lower end, higher end) order: the CSR's columns and values, and each row's count."""
    var e = _gid()
    if e < Int(m):
        var p = Int(perm.unsafe_load(e))
        var r = Int32(lo.unsafe_load(p))
        rows.unsafe_store(e, r)
        cols.unsafe_store(e, Int32(hi.unsafe_load(p)))
        vals.unsafe_store(e, w.unsafe_load(p))
        _ = Atomic.fetch_add(rcount.unsafe_offset(Int(r)), Int32(1))


# ---------------------------------------------------------------- the host column's passes


def _ip(lst: List[Int32]) -> _I32P:
    return _I32P(unsafe_from_address=Int(lst.unsafe_ptr()))


def _fp(lst: List[Float32]) -> _F32P:
    return _F32P(unsafe_from_address=Int(lst.unsafe_ptr()))


def _offsets(counts: List[Int32], n: Int) raises -> List[Int32]:
    """n counts as n + 1 offsets: one running sum (serial by nature: each offset is the sum of every count before
    it), refused past the int32 offsets the cells read."""
    var off = List[Int32](length=n + 1, fill=Int32(0))
    var run = 0
    for u in range(n):  # the running sum
        run += Int(counts[u])
        if run > 2147483647:
            raise Error("ValueError: mojolearn: the graph has more than 2**31 - 1 entries after its expansion")
        off[u + 1] = Int32(run)
    return off^


def _host_check_columns(g: CsgGraph) raises:
    var flags = List[Int32](length=max(g.n, 1), fill=Int32(0))
    var pf = _ip(flags)
    var ip = g.starts()
    var ix = g.columns()
    var n = g.n

    def body(u: Int) {imm pf, imm ip, imm ix, imm n}:
        if csg_bad_columns(ip, ix, u, n):
            pf.unsafe_store(u, Int32(1))

    host_items(body, n, g.nnz + n)
    for u in range(n):  # the flags (one compare each)
        if flags[u] != 0:
            raise Error("ValueError: mojolearn: the graph holds a column index outside 0 .. " + String(n - 1))


def csg_transpose_host(g: CsgGraph, mut tptr: List[Int32], mut tent: List[Int32], mut erow: List[Int32]) raises:
    """The transpose's offsets, each column's entries (as entry indices) in ascending entry order, and each entry's
    row (module note: THE TRANSPOSE; the columns were checked first)."""
    var n = g.n
    var nnz = g.nnz
    var ip = g.starts()
    var ix = g.columns()
    erow = List[Int32](length=max(nnz, 1), fill=Int32(0))
    tent = List[Int32](length=max(nnz, 1), fill=Int32(0))
    tptr = List[Int32](length=n + 1, fill=Int32(0))
    var tasks = max(1, host_predict_task_count_work(n, nnz + n))
    var chunk = max(1, host_predict_chunk(n, tasks))
    tasks = max(1, (n + chunk - 1) // chunk)
    var counts = List[Int32](length=max(tasks * n, 1), fill=Int32(0))
    var pc = _ip(counts)
    var pr = _ip(erow)

    def count(t: Int) {imm ip, imm ix, imm pc, imm pr, imm chunk, imm n}:
        for u in range(t * chunk, min(n, (t + 1) * chunk)):  # the chunk's rows
            for e in range(Int(ip.unsafe_load(u)), Int(ip.unsafe_load(u + 1))):  # row u
                var c = Int(ix.unsafe_load(e))
                pc.unsafe_store(t * n + c, pc.unsafe_load(t * n + c) + 1)
                pr.unsafe_store(e, Int32(u))

    host_parallelize(count, tasks, nnz)
    var run = 0
    for c in range(n):  # the running offset over (column, chunk): serial by nature
        tptr[c] = Int32(run)
        for t in range(tasks):
            var k = Int(counts[t * n + c])
            counts[t * n + c] = Int32(run)
            run += k
    tptr[n] = Int32(run)
    var pt = _ip(tent)

    def scatter(t: Int) {imm ip, imm ix, imm pc, imm pt, imm chunk, imm n}:
        for u in range(t * chunk, min(n, (t + 1) * chunk)):  # the chunk's rows, ascending
            for e in range(Int(ip.unsafe_load(u)), Int(ip.unsafe_load(u + 1))):  # row u, ascending
                var c = Int(ix.unsafe_load(e))
                var at = Int(pc.unsafe_load(t * n + c))
                pt.unsafe_store(at, Int32(e))
                pc.unsafe_store(t * n + c, Int32(at + 1))

    host_parallelize(scatter, tasks, nnz)
    _ = counts^


def _host_arcs(
    g: CsgGraph, directed: Bool, drop_zero: Bool, unweighted: Bool, tptr: List[Int32], tent: List[Int32],
    erow: List[Int32], mut rp: List[Int32], mut adj: List[Int32], mut wt: List[Float32],
) raises -> Int:
    """The arcs on the host (node tasks); returns the count of negative kept weights."""
    var n = g.n
    var ip = g.starts()
    var ix = g.columns()
    var dp = g.weights()
    var has_data = g.data != 0
    var tp = _ip(tptr)
    var te = _ip(tent)
    var er = _ip(erow)
    var cnt = List[Int32](length=max(n, 1), fill=Int32(0))
    var pc = _ip(cnt)

    def count(u: Int) {imm ip, imm ix, imm dp, imm has_data, imm tp, imm te, imm er, imm directed, imm drop_zero,
                       imm pc}:
        pc.unsafe_store(u, Int32(csg_arc_count_node(u, ip, ix, dp, has_data, tp, te, er, directed, drop_zero)))

    host_items(count, n, 2 * g.nnz + n)
    rp = _offsets(cnt, n)
    var ne = Int(rp[n])
    adj = List[Int32](length=max(ne, 1), fill=Int32(0))
    wt = List[Float32](length=max(ne, 1), fill=Float32(0))
    var prp = _ip(rp)
    var pa = _ip(adj)
    var pw = _fp(wt)

    def fill(u: Int) {imm ip, imm ix, imm dp, imm has_data, imm tp, imm te, imm er, imm directed, imm drop_zero,
                      imm unweighted, imm prp, imm pa, imm pw, imm pc}:
        pc.unsafe_store(u, Int32(csg_arc_fill_node(u, ip, ix, dp, has_data, tp, te, er, directed, drop_zero,
                                                   unweighted, prp, pa, pw)))

    host_items(fill, n, 2 * g.nnz + n)
    var neg = 0
    for u in range(n):  # the per-node negative counts
        neg += Int(cnt[u])
    return neg


# ---------------------------------------------------------------- the device column's passes


def _dev_ctx() raises -> DeviceContext:
    return process_ctx[_CSG_SLOT]()


def _dev_scan(ctx: DeviceContext, mut counts: DeviceBuffer[DType.int32], n: Int) raises -> DeviceBuffer[DType.int32]:
    """Exclusive scan of `n` counts into `n + 1` offsets (total last); the scan's block sums sit past them in the same
    buffer, which the caller names past its own wait (enqueued only)."""
    var blocks = scan_blocks_needed(n) + 1
    var off = ctx.enqueue_create_buffer[DType.int32](n + 1 + blocks)
    var bs = off.create_sub_buffer[DType.int32](n + 1, blocks)
    exclusive_scan(ctx, off, counts, bs, n)
    return off^


def _dev_word(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], at: Int) raises -> Int:
    var sub = buf.create_sub_buffer[DType.int32](at, 1)
    var got = transfer_download_list[DType.int32](ctx, sub, 1)
    _ = sub^
    return Int(got[0])


def _queue_word(ctx: DeviceContext, buf: DeviceBuffer[DType.int32], at: Int, mut got: List[Int32], slot: Int) raises:
    """Word `at` of `buf` on its way to got[slot]: queued, there after the caller's wait, past which the caller names
    `got`. Several words come home behind one wait."""
    var sub = buf.create_sub_buffer[DType.int32](at, 1)
    activity_downloaded(4)
    step_count_d2h()
    ctx.enqueue_copy(dst_ptr=got.unsafe_ptr().unsafe_offset(slot), src_buf=sub)
    _ = sub^


#: A fixed point's rounds behind one wait (`_next_rounds`): a round over at most this many nodes and arcs is a few
#: microseconds of a device, less than the wait that reads its word; over more, a round nobody needs costs more than a wait.
comptime CSG_BATCH_WORK = 1 << 14
comptime CSG_BATCH_ROUNDS = 16


def _next_rounds(rounds: Int, work: Int) -> Int:
    """The rounds to queue behind the next wait after `rounds` whose last one still moved a word, `work` nodes and arcs a
    round: twice as many on a small graph, so the idle ones past the fixed point, which change nothing, are never more
    than the useful ones; one on a large graph. The caller clears the word before the batch's last round only."""
    return min(2 * rounds, CSG_BATCH_ROUNDS) if work <= CSG_BATCH_WORK else 1


struct _DevLevels(Movable):
    """The two offset arrays of a breadth-first walk's levels, made once a walk of n nodes: `off` ranks a level's arcs,
    `won` the nodes it meets."""

    var off: DeviceBuffer[DType.int32]
    var won: DeviceBuffer[DType.int32]
    var sums: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.off = ctx.enqueue_create_buffer[DType.int32](n + 1)
        self.won = ctx.enqueue_create_buffer[DType.int32](n + 1)
        self.sums = ctx.enqueue_create_buffer[DType.int32](scan_blocks_needed(n) + 1)

    def rank_arcs(mut self, ctx: DeviceContext, mut counts: DeviceBuffer[DType.int32], fc: Int) raises:
        exclusive_scan(ctx, self.off, counts, self.sums, fc)

    def rank_met(mut self, ctx: DeviceContext, mut counts: DeviceBuffer[DType.int32], fc: Int) raises:
        exclusive_scan(ctx, self.won, counts, self.sums, fc)


@always_inline
def csg_stored(word: UInt32) -> Bool:
    """Whether a dense graph's float32 is a stored entry: any but either zero, a NaN included (core/sparse_coo_csr_impl.mojo
    `sparse_dense_row_counts`' `!= 0`, asked of the bits, so that a device that flushes a subnormal in a comparison
    stores the same entries)."""
    return (word & UInt32(0x7FFFFFFF)) != 0


def csg_dense_count_kernel(dense: _U32P, n: Int32, cnt: _I32P):
    """One row per thread: its stored entries."""
    var u = _gid()
    if u < Int(n):
        var c = Int32(0)
        for j in range(Int(n)):  # row u
            if csg_stored(dense.unsafe_load(u * Int(n) + j)):
                c += 1
        cnt.unsafe_store(u, c)


def csg_dense_fill_kernel(dense: _U32P, n: Int32, indptr: _I32P, indices: _I32P, data: _U32P):
    """One row per thread: its stored entries in ascending column (`sparse_dense_fill`)."""
    var u = _gid()
    if u < Int(n):
        var at = Int(indptr.unsafe_load(u))
        for j in range(Int(n)):  # row u
            var w = dense.unsafe_load(u * Int(n) + j)
            if csg_stored(w):
                indices.unsafe_store(at, Int32(j))
                data.unsafe_store(at, w)
                at += 1


def _dev_dense_csr(ctx: DeviceContext, g: CsgGraph, mut indptr: DeviceBuffer[DType.int32],
                   mut indices: DeviceBuffer[DType.int32], mut data: DeviceBuffer[DType.float32]) raises -> Int:
    """The CSR of a dense graph lent on the device (`CsgGraph.dense`), made there: the words neighbors/
    neighbors_graph_run.mojo `xn_graph_dense_counts` / `_fill` make of a host one. The entry count, the one word home."""
    var n = g.n
    var cells = n * n
    var dense = ctx.enqueue_create_buffer[DType.float32](cells)
    fold_x_fill(ctx, dense, g.dense, cells)
    var bits = dense.create_sub_buffer[DType.uint32](0, cells)
    var cnt = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[csg_dense_count_kernel](bits.unsafe_ptr(), Int32(n), cnt.unsafe_ptr(), grid_dim=_blocks(n),
                                                 block_dim=CSG_TPB)
    indptr = _dev_scan(ctx, cnt, n)
    var nnz = _dev_word(ctx, indptr, n)
    indices = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
    data = ctx.enqueue_create_buffer[DType.float32](max(nnz, 1))
    var words = data.create_sub_buffer[DType.uint32](0, max(nnz, 1))
    ctx.enqueue_function[csg_dense_fill_kernel](bits.unsafe_ptr(), Int32(n), indptr.unsafe_ptr(), indices.unsafe_ptr(),
                                                words.unsafe_ptr(), grid_dim=_blocks(n), block_dim=CSG_TPB)
    ctx.synchronize()
    _ = bits^
    _ = dense^
    _ = cnt^
    _ = words^
    return nnz


struct _DevGraph(Movable):
    """The graph on the device, its transpose and each entry's row (`with_t`)."""
    var n: Int
    var nnz: Int
    var has_data: Int32
    var indptr: DeviceBuffer[DType.int32]
    var indices: DeviceBuffer[DType.int32]
    var data: DeviceBuffer[DType.float32]
    var tptr: DeviceBuffer[DType.int32]
    var tent: DeviceBuffer[DType.int32]
    var erow: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, g: CsgGraph, with_t: Bool) raises:
        # every buffer made in a local first (a refusal leaves no half-made graph), the fields set once at the end
        var nnz = g.nnz
        var indptr: DeviceBuffer[DType.int32]
        var indices: DeviceBuffer[DType.int32]
        var data = ctx.enqueue_create_buffer[DType.float32](1)
        if g.lent():
            indptr = ctx.enqueue_create_buffer[DType.int32](1)
            indices = ctx.enqueue_create_buffer[DType.int32](1)
            nnz = _dev_dense_csr(ctx, g, indptr, indices, data)
        else:
            indptr = transfer_upload_ptr[DType.int32](ctx, MutPointer[Int32, MutUntrackedOrigin](
                unsafe_from_address=g.indptr), g.n + 1, g.n + 1)
            indices = transfer_upload_ptr[DType.int32](ctx, MutPointer[Int32, MutUntrackedOrigin](
                unsafe_from_address=g.indices), nnz, max(nnz, 1))
            if g.data != 0:
                data = transfer_upload_ptr[DType.float32](ctx, MutPointer[Float32, MutUntrackedOrigin](
                    unsafe_from_address=g.data), nnz, max(nnz, 1))
            # the columns checked before anything reads them
            var flag = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(flag, Int32(0))
            ctx.enqueue_function[csg_bad_kernel](indptr.unsafe_ptr(), indices.unsafe_ptr(), Int32(g.n),
                                                 flag.unsafe_ptr(), grid_dim=_blocks(g.n), block_dim=CSG_TPB)
            var bad = _dev_word(ctx, flag, 0) != 0
            _ = flag^
            if bad:
                raise Error("ValueError: mojolearn: the graph holds a column index outside 0 .. " + String(g.n - 1))
        var cap = max(nnz, 1)
        var erow = ctx.enqueue_create_buffer[DType.int32](cap)
        var tent = ctx.enqueue_create_buffer[DType.int32](cap)
        var tcount = ctx.enqueue_create_buffer[DType.int32](max(g.n, 1))
        ctx.enqueue_memset(tcount, Int32(0))
        if with_t:
            ctx.enqueue_function[csg_erow_kernel](indptr.unsafe_ptr(), erow.unsafe_ptr(), Int32(g.n),
                                                  grid_dim=_blocks(g.n), block_dim=CSG_TPB)
            var keys = ctx.enqueue_create_buffer[DType.uint32](cap)
            var order = ctx.enqueue_create_buffer[DType.uint32](cap)
            var tkeys = ctx.enqueue_create_buffer[DType.uint32](cap)
            var torder = ctx.enqueue_create_buffer[DType.uint32](cap)
            var sort_counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(cap), 1))
            if nnz > 0:
                ctx.enqueue_function[csg_tcount_kernel](indices.unsafe_ptr(), keys.unsafe_ptr(), order.unsafe_ptr(),
                                                        tcount.unsafe_ptr(), Int32(nnz), grid_dim=_blocks(nnz),
                                                        block_dim=CSG_TPB)
                # a stable sort of (column, entry): each column's entries in ascending entry index
                fast_radix_sort_pairs_u32(ctx, nnz, keys, order, tkeys, torder, sort_counts)
                ctx.enqueue_function[csg_u32_to_i32_kernel](order.unsafe_ptr(), tent.unsafe_ptr(), Int32(nnz),
                                                            grid_dim=_blocks(nnz), block_dim=CSG_TPB)
            ctx.synchronize()
            _ = keys^
            _ = order^
            _ = tkeys^
            _ = torder^
            _ = sort_counts^
        # the transpose's offsets (all zero without it: no column is read then)
        var tptr = _dev_scan(ctx, tcount, g.n)
        ctx.synchronize()
        _ = tcount^
        self.n = g.n
        self.nnz = nnz
        self.has_data = Int32(1) if g.data != 0 or g.lent() else Int32(0)
        self.indptr = indptr^
        self.indices = indices^
        self.data = data^
        self.tptr = tptr^
        self.tent = tent^
        self.erow = erow^


struct _DevArcs(Movable):
    var rp: DeviceBuffer[DType.int32]
    var adj: DeviceBuffer[DType.int32]
    var wt: DeviceBuffer[DType.float32]
    var count: Int
    var negative: Bool

    def __init__(out self, ctx: DeviceContext, mut dg: _DevGraph, directed: Bool, drop_zero: Bool,
                 unweighted: Bool) raises:
        var n = dg.n
        var cnt = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        var d = Int32(1) if directed else Int32(0)
        var z = Int32(1) if drop_zero else Int32(0)
        var uw = Int32(1) if unweighted else Int32(0)
        ctx.enqueue_function[csg_arc_count_kernel](
            dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data, dg.tptr.unsafe_ptr(),
            dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), d, z, cnt.unsafe_ptr(), Int32(n), grid_dim=_blocks(n),
            block_dim=CSG_TPB)
        var rp = _dev_scan(ctx, cnt, n)
        var count = _dev_word(ctx, rp, n)
        var cap = max(count, 1)
        var adj = ctx.enqueue_create_buffer[DType.int32](cap)
        var wt = ctx.enqueue_create_buffer[DType.float32](cap)
        var neg = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(neg, Int32(0))
        ctx.enqueue_function[csg_arc_fill_kernel](
            dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data, dg.tptr.unsafe_ptr(),
            dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), d, z, uw, rp.unsafe_ptr(), adj.unsafe_ptr(),
            wt.unsafe_ptr(), neg.unsafe_ptr(), Int32(n), grid_dim=_blocks(n), block_dim=CSG_TPB)
        var negative = _dev_word(ctx, neg, 0) != 0
        _ = neg^
        _ = cnt^
        self.rp = rp^
        self.adj = adj^
        self.wt = wt^
        self.count = count
        self.negative = negative


# ---------------------------------------------------------------- laplacian


@always_inline
def csg_lap_dense_row(u: Int, n: Int, ip: _I32P, ix: _I32P, dv: _F32P, dst: _F32P):
    """Row u of a CSR Laplacian as the dense row SciPy returns for a dense input (`_laplacian_dense`): every cell starts
    at -0.0 (SciPy's negated zero: `m *= -1` of an off-diagonal 0) and each stored entry is added to it in the row's
    stored order (-0.0 + v is v exactly; symmetrized's pair stored both ways is two entries, summed). THE body of the
    host's packing (x_neighbors/graph_fn_entry.mojo `_keep_dense_of_csr32`) and of the kernel."""
    for c in range(n):  # row u's cells
        dst.unsafe_store(u * n + c, -Float32(0))
    for e in range(Int(ip.unsafe_load(u)), Int(ip.unsafe_load(u + 1))):  # row u's stored entries, in order
        var at = u * n + Int(ix.unsafe_load(e))
        dst.unsafe_store(at, ftz(dst.unsafe_load(at) + dv.unsafe_load(e)))


def csg_lap_dense_kernel(ip: _I32P, ix: _I32P, dv: _F32P, dst: _F32P, n: Int32):
    var u = _gid()
    if u < Int(n):
        csg_lap_dense_row(u, Int(n), ip, ix, dv, dst)


def csg_laplacian(g: CsgGraph, normed: Bool, out_degree: Bool, symmetrized: Bool) raises -> CsgCsr:
    """`scipy.sparse.csgraph.laplacian(csgraph, normed, use_out_degree, symmetrized=)` as a CSR L (n x n) and its
    n-vector (`diag`: SciPy's return_diag, the degrees less the diagonal, or the scales when normed) (module note)."""
    var n = g.n
    var res = CsgCsr()
    var need_t = symmetrized or not out_degree
    if n == 0:  # an empty graph: an empty Laplacian (no launch of zero blocks)
        res.indptr = List[Int32](length=1, fill=Int32(0))
        return res^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_check_columns(g)
        var tptr = List[Int32](length=n + 1, fill=Int32(0))
        var tent = List[Int32](length=1, fill=Int32(0))
        var erow = List[Int32](length=1, fill=Int32(0))
        if need_t:
            csg_transpose_host(g, tptr, tent, erow)
        var ip = g.starts()
        var ix = g.columns()
        var dp = g.weights()
        var has_data = g.data != 0
        var gcount = List[Int32](length=max(n, 1), fill=Int32(0))
        var pgc = _ip(gcount)
        var tpp = _ip(tptr)

        def gcnt(u: Int) {imm ip, imm tpp, imm symmetrized, imm pgc}:
            var c = Int(ip.unsafe_load(u + 1)) - Int(ip.unsafe_load(u))
            if symmetrized:
                c += Int(tpp.unsafe_load(u + 1)) - Int(tpp.unsafe_load(u))
            pgc.unsafe_store(u, Int32(c))

        host_items(gcnt, n, 2 * n)
        var gptr = _offsets(gcount, n)
        var gm = Int(gptr[n])
        var gidx = List[Int32](length=max(gm, 1), fill=Int32(0))
        var gval = List[Float32](length=max(gm, 1), fill=Float32(0))
        var gdeg = List[Float32](length=max(gm, 1), fill=Float32(0))
        var tp = _ip(tptr)
        var te = _ip(tent)
        var er = _ip(erow)
        var pg = _ip(gptr)
        var pgi = _ip(gidx)
        var pgv = _fp(gval)
        var pgd = _fp(gdeg)

        def gfill(u: Int) {imm ip, imm ix, imm dp, imm has_data, imm tp, imm te, imm er, imm symmetrized, imm pg,
                           imm pgi, imm pgv, imm pgd}:
            csg_g_fill_node(u, ip, ix, dp, has_data, tp, te, er, symmetrized, pg, pgi, pgv, pgd)

        host_items(gfill, n, gm + n)
        # the degree segments: G's rows (out-degree, or the symmetrized graph), else the transpose's
        var tval = List[Float32](length=1, fill=Float32(0))
        var dptr = pg
        var dval = pgd
        if not out_degree and not symmetrized:
            tval = List[Float32](length=max(g.nnz, 1), fill=Float32(0))
            var ptv = _fp(tval)
            var nnz = g.nnz

            def tv(k: Int) {imm dp, imm has_data, imm te, imm er, imm ix, imm ptv}:
                var e = Int(te.unsafe_load(k))
                ptv.unsafe_store(k, csg_deg_weight(dp, has_data, e, Int(er.unsafe_load(e)),
                                                   Int(ix.unsafe_load(e))))

            host_items(tv, nnz, nnz)
            dptr = tp
            dval = ptv
        var w = List[Float32](length=max(n, 1), fill=Float32(0))
        var s = List[Float32](length=max(n, 1), fill=Float32(0))
        var lcount = List[Int32](length=max(n, 1), fill=Int32(0))
        var pw = _fp(w)
        var ps = _fp(s)
        var plc = _ip(lcount)

        def lap(u: Int) {imm pg, imm pgi, imm dptr, imm dval, imm normed, imm pw, imm ps, imm plc}:
            csg_lap_node(u, pg, pgi, dptr, dval, normed, pw, ps, plc)

        host_items(lap, n, gm + 40 * n)
        res.indptr = _offsets(lcount, n)
        var lm = Int(res.indptr[n])
        res.indices = List[Int32](length=max(lm, 1), fill=Int32(0))
        res.data = List[Float32](length=max(lm, 1), fill=Float32(0))
        var pl = _ip(res.indptr)
        var pli = _ip(res.indices)
        var plv = _fp(res.data)

        def lfill(u: Int) {imm pg, imm pgi, imm pgv, imm pw, imm ps, imm normed, imm pl, imm pli, imm plv}:
            csg_lap_fill_node(u, pg, pgi, pgv, pw, ps, normed, pl, pli, plv)

        host_items(lfill, n, gm + n)
        res.diag = s^
        _ = w^
        _ = tval^
        _ = gptr^
        _ = gidx^
        _ = gval^
        _ = gdeg^
        _ = tptr^
        _ = tent^
        _ = erow^
        _ = lcount^
        return res^
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, need_t)
        var sy = Int32(1) if symmetrized else Int32(0)
        var nm = Int32(1) if normed else Int32(0)
        var gcount = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        ctx.enqueue_function[csg_g_count_kernel](dg.indptr.unsafe_ptr(), dg.tptr.unsafe_ptr(), sy,
                                                 gcount.unsafe_ptr(), Int32(n), grid_dim=_blocks(n),
                                                 block_dim=CSG_TPB)
        var gptr = _dev_scan(ctx, gcount, n)
        var gm = _dev_word(ctx, gptr, n)
        var gidx = ctx.enqueue_create_buffer[DType.int32](max(gm, 1))
        var gval = ctx.enqueue_create_buffer[DType.float32](max(gm, 1))
        var gdeg = ctx.enqueue_create_buffer[DType.float32](max(gm, 1))
        ctx.enqueue_function[csg_g_fill_kernel](
            dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data, dg.tptr.unsafe_ptr(),
            dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), sy, gptr.unsafe_ptr(), gidx.unsafe_ptr(), gval.unsafe_ptr(),
            gdeg.unsafe_ptr(), Int32(n), grid_dim=_blocks(n), block_dim=CSG_TPB)
        var tval = ctx.enqueue_create_buffer[DType.float32](max(dg.nnz, 1))
        var in_degree = not out_degree and not symmetrized
        if in_degree and dg.nnz > 0:
            ctx.enqueue_function[csg_tval_kernel](dg.data.unsafe_ptr(), dg.has_data, dg.tent.unsafe_ptr(),
                                                  dg.erow.unsafe_ptr(), dg.indices.unsafe_ptr(), tval.unsafe_ptr(),
                                                  Int32(dg.nnz), grid_dim=_blocks(dg.nnz), block_dim=CSG_TPB)
        var w = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var s = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var lcount = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        if in_degree:
            ctx.enqueue_function[csg_lap_kernel[True]](gptr.unsafe_ptr(), gidx.unsafe_ptr(), dg.tptr.unsafe_ptr(),
                                                       tval.unsafe_ptr(), nm, w.unsafe_ptr(), s.unsafe_ptr(),
                                                       lcount.unsafe_ptr(), Int32(n), grid_dim=_blocks(n),
                                                       block_dim=CSG_TPB)
        else:
            ctx.enqueue_function[csg_lap_kernel[False]](gptr.unsafe_ptr(), gidx.unsafe_ptr(), dg.tptr.unsafe_ptr(),
                                                        gdeg.unsafe_ptr(), nm, w.unsafe_ptr(), s.unsafe_ptr(),
                                                        lcount.unsafe_ptr(), Int32(n), grid_dim=_blocks(n),
                                                        block_dim=CSG_TPB)
        var lptr = _dev_scan(ctx, lcount, n)
        var lm = _dev_word(ctx, lptr, n)
        var lidx = ctx.enqueue_create_buffer[DType.int32](max(lm, 1))
        var lval = ctx.enqueue_create_buffer[DType.float32](max(lm, 1))
        ctx.enqueue_function[csg_lap_fill_kernel](gptr.unsafe_ptr(), gidx.unsafe_ptr(), gval.unsafe_ptr(),
                                                  w.unsafe_ptr(), s.unsafe_ptr(), nm, lptr.unsafe_ptr(),
                                                  lidx.unsafe_ptr(), lval.unsafe_ptr(), Int32(n),
                                                  grid_dim=_blocks(n), block_dim=CSG_TPB)
        if g.lent():  # the dense answer of a dense graph lent there, and its diagonal, stay (`CsgCsr.stay`)
            var full = ctx.enqueue_create_buffer[DType.float32](n * n)
            ctx.enqueue_function[csg_lap_dense_kernel](lptr.unsafe_ptr(), lidx.unsafe_ptr(), lval.unsafe_ptr(),
                                                       full.unsafe_ptr(), Int32(n), grid_dim=_blocks(n),
                                                       block_dim=CSG_TPB)
            res.stay.keep(ctx, full, n * n)
            res.stay.keep(ctx, s, n)
            _ = full^
        else:
            res.indptr = transfer_download_list[DType.int32](ctx, lptr, n + 1)
            res.indices = transfer_download_list[DType.int32](ctx, lidx, lm)
            res.data = transfer_download_list[DType.float32](ctx, lval, lm)
            res.diag = transfer_download_list[DType.float32](ctx, s, n)
        ctx.synchronize()
        _ = dg^
        _ = gcount^
        _ = gptr^
        _ = gidx^
        _ = gval^
        _ = gdeg^
        _ = tval^
        _ = w^
        _ = s^
        _ = lcount^
        _ = lptr^
        _ = lidx^
        _ = lval^
        return res^


# ---------------------------------------------------------------- shortest paths


def _csg_bfs_host(
    rp: List[Int32], adj: List[Int32], srcs: List[Int32], n: Int, want_pred: Bool, has_limit: Bool, limit: Float32,
    mut res: CsgPaths,
) raises:
    """The breadth-first form (module cells `csg_bfs_*`) on the host: each level's frontier split over the host's
    workers. THE LEVELS ARE SERIAL BY NATURE (AGENTS.md part 1): level L + 1 is the set level L's frontier finds."""
    var lvl = List[Int32](length=max(n, 1), fill=CSG_LVL_UNSET)
    var claim = List[Int32](length=max(n, 1), fill=Int32(0))
    var pw = List[Int32](length=max(n, 1), fill=CSG_LVL_UNSET)
    var org = List[Int32](length=max(n, 1), fill=SP_NO_PRED)
    var fa = List[Int32](length=max(n, 1), fill=Int32(0))
    var fb = List[Int32](length=max(n, 1), fill=Int32(0))
    var cnt = List[Int32](length=1, fill=Int32(0))
    var prp = _ip(rp)
    var padj = _ip(adj)
    var plvl = _ip(lvl)
    var pcl = _ip(claim)
    var ppw = _ip(pw)
    var porg = _ip(org)
    var pa = _ip(fa)
    var pb = _ip(fb)
    var pcnt = _ip(cnt)
    for k in range(len(srcs)):  # the sources (a short list: one, or min_only's given sources)
        csg_bfs_seed(Int(srcs[k]), plvl, pcl, porg, pa, pcnt)
    var fc = Int(cnt[0])
    var level = 0
    var cur_a = True
    var arcs = len(adj)
    while fc > 0:  # the breadth-first levels (serial by nature: the docstring)
        if has_limit and not (csg_bfs_level_dist(level + 1) <= limit):
            break
        cnt[0] = Int32(0)
        var pf = pa if cur_a else pb
        var pn = pb if cur_a else pa
        var lev = Int32(level)

        def expand(i: Int) {imm pf, imm pn, imm lev, imm prp, imm padj, imm plvl, imm ppw, imm pcl, imm pcnt,
                            imm want_pred}:
            if want_pred:
                csg_bfs_expand_node[True](Int(pf.unsafe_load(i)), lev, prp, padj, plvl, ppw, pcl, pn, pcnt)
            else:
                csg_bfs_expand_node[False](Int(pf.unsafe_load(i)), lev, prp, padj, plvl, ppw, pcl, pn, pcnt)

        host_items(expand, fc, fc + arcs)
        var nc = Int(cnt[0])
        if want_pred and nc > 0:

            def origins(i: Int) {imm pn, imm ppw, imm porg}:
                var v = Int(pn.unsafe_load(i))
                porg.unsafe_store(v, porg.unsafe_load(Int(ppw.unsafe_load(v))))

            host_items(origins, nc, nc)
        fc = nc
        level += 1
        cur_a = not cur_a
    var pd = _fp(res.dist)
    var pp = _ip(res.pred)
    var po = _ip(res.origin)
    var unreached = Float32.MAX * Float32(2)

    def final(v: Int) {imm plvl, imm ppw, imm porg, imm pd, imm pp, imm po, imm want_pred, imm unreached}:
        if want_pred:
            csg_bfs_final_node[True](v, plvl, ppw, porg, pd, pp, po, unreached)
        else:
            csg_bfs_final_node[False](v, plvl, ppw, porg, pd, pp, po, unreached)

    host_items(final, n, n)
    _ = lvl^
    _ = claim^
    _ = pw^
    _ = org^
    _ = fa^
    _ = fb^
    _ = cnt^


def _csg_bfs_level(
    ctx: DeviceContext, mut arcs: _DevArcs, mut lvl: DeviceBuffer[DType.int32], mut pw: DeviceBuffer[DType.int32],
    mut claim: DeviceBuffer[DType.int32], mut front: DeviceBuffer[DType.int32], mut nxt: DeviceBuffer[DType.int32],
    mut cnt: DeviceBuffer[DType.int32], mut org: DeviceBuffer[DType.int32], fc: Int, level: Int, want_pred: Bool,
) raises -> Int:
    """One breadth-first level on a device: the frontier `front` (fc nodes) expanded into `nxt`, then (want_pred) the
    new frontier's origins; returns the new frontier's size (the one word read per level). The two frontier buffers
    swap roles from level to level by the caller's argument order: each launch takes each buffer once."""
    if want_pred:
        ctx.enqueue_function[csg_bfs_expand_kernel[True]](
            arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), lvl.unsafe_ptr(), pw.unsafe_ptr(), claim.unsafe_ptr(),
            front.unsafe_ptr(), nxt.unsafe_ptr(), cnt.unsafe_ptr(), Int32(fc), Int32(level), grid_dim=_blocks(fc),
            block_dim=CSG_TPB)
    else:
        ctx.enqueue_function[csg_bfs_expand_kernel[False]](
            arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), lvl.unsafe_ptr(), pw.unsafe_ptr(), claim.unsafe_ptr(),
            front.unsafe_ptr(), nxt.unsafe_ptr(), cnt.unsafe_ptr(), Int32(fc), Int32(level), grid_dim=_blocks(fc),
            block_dim=CSG_TPB)
    var nc = _dev_word(ctx, cnt, 0)
    if want_pred and nc > 0:
        ctx.enqueue_function[csg_bfs_origin_kernel](nxt.unsafe_ptr(), pw.unsafe_ptr(), org.unsafe_ptr(), Int32(nc),
                                                    grid_dim=_blocks(nc), block_dim=CSG_TPB)
    return nc


def _csg_bfs_device(
    ctx: DeviceContext, mut arcs: _DevArcs, mut dsrc: DeviceBuffer[DType.int32], k: Int, n: Int, want_pred: Bool,
    has_limit: Bool, limit: Float32, mut dist: DeviceBuffer[DType.float32], mut pred: DeviceBuffer[DType.int32],
    mut origin: DeviceBuffer[DType.int32],
) raises:
    """The breadth-first form on a device: one thread per source to seed, one per frontier node per level, one per
    node to finish; the GPU path stays on the device (no host step reads the graph). The host reads one word per
    level (the next frontier's size), its driver loop over the levels (serial by nature: `_csg_bfs_host`)."""
    var lvl = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var claim = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var pw = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var org = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var fa = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var fb = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var cnt = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(lvl, CSG_LVL_UNSET)
    ctx.enqueue_memset(claim, Int32(0))
    ctx.enqueue_memset(pw, CSG_LVL_UNSET)
    ctx.enqueue_memset(org, SP_NO_PRED)
    ctx.enqueue_memset(cnt, Int32(0))
    ctx.enqueue_function[csg_bfs_seed_kernel](dsrc.unsafe_ptr(), Int32(k), lvl.unsafe_ptr(), claim.unsafe_ptr(),
                                              org.unsafe_ptr(), fa.unsafe_ptr(), cnt.unsafe_ptr(),
                                              grid_dim=_blocks(k), block_dim=CSG_TPB)
    var fc = _dev_word(ctx, cnt, 0)
    var level = 0
    var cur_a = True
    while fc > 0:  # driver-loop: over the breadth-first levels (one word read per level)
        if has_limit and not (csg_bfs_level_dist(level + 1) <= limit):
            break
        ctx.enqueue_memset(cnt, Int32(0))
        var nc: Int
        if cur_a:
            nc = _csg_bfs_level(ctx, arcs, lvl, pw, claim, fa, fb, cnt, org, fc, level, want_pred)
        else:
            nc = _csg_bfs_level(ctx, arcs, lvl, pw, claim, fb, fa, cnt, org, fc, level, want_pred)
        fc = nc
        level += 1
        cur_a = not cur_a
    var unreached = Float32.MAX * Float32(2)
    if want_pred:
        ctx.enqueue_function[csg_bfs_final_kernel[True]](
            lvl.unsafe_ptr(), pw.unsafe_ptr(), org.unsafe_ptr(), dist.unsafe_ptr(), pred.unsafe_ptr(),
            origin.unsafe_ptr(), Int32(n), unreached, grid_dim=_blocks(n), block_dim=CSG_TPB)
    else:
        ctx.enqueue_function[csg_bfs_final_kernel[False]](
            lvl.unsafe_ptr(), pw.unsafe_ptr(), org.unsafe_ptr(), dist.unsafe_ptr(), pred.unsafe_ptr(),
            origin.unsafe_ptr(), Int32(n), unreached, grid_dim=_blocks(n), block_dim=CSG_TPB)
    ctx.synchronize()
    _ = lvl^
    _ = claim^
    _ = pw^
    _ = org^
    _ = fa^
    _ = fb^
    _ = cnt^


# ---- BELLMAN AND FORD'S METHOD (lane w780): negative weights. A round gives every node, for every source row at once,
# the least of its distance and of its in-arcs' `cur[u] + w`, read from the round before (Jacobi's order: no node reads
# what another wrote in the same round), so the words do not depend on any thread. A node keeps the predecessor of the
# round that last lowered it, the lowest of those that gave the least. n - 1 rounds settle every path of n nodes; the
# rounds end earlier when one changes nothing. A graph that still changes after n rounds has a cycle of negative
# weight, unless what is left is the rounding of a cycle of weight 0 (CSG_CYCLE_SLACK).

#: a further fall of a distance below this part of the words it comes from is rounding, not a negative cycle: 2^-21
comptime CSG_CYCLE_SLACK = Float32(4.76837158203125e-07)
#: what csg_shortest_path does with a negative weight: refuse it (Dijkstra's method), or run Johnson's
comptime CSG_NEGATIVE_REFUSED = 0
comptime CSG_NEGATIVE_JOHNSON = 1
#: Dijkstra's refusal, after the function's name
comptime CSG_NEGATIVE_TEXT = ": the graph has negative edge weights; Dijkstra's method needs non-negative weights (Bellman and Ford's, Johnson's and Floyd and Warshall's take them: bellman_ford, johnson, floyd_warshall)"


@always_inline
def csg_pull_least(
    v: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Bool, unweighted: Bool, cur: _F32P, base: Int, mut who: Int,
) -> Float32:
    """The least of `cur[base + u] + w` over v's in-arcs u -> v (column v; undirected: row v too) that is below
    cur[base + v], `who` its node (the lowest of several), or cur[base + v] and -1."""
    var best = cur.unsafe_load(base + v)
    who = -1
    for side in range(1 if directed else 2):  # column v, then (undirected) row v
        var bounds = tptr if side == 0 else indptr
        for k in range(Int(bounds.unsafe_load(v)), Int(bounds.unsafe_load(v + 1))):
            var e = Int(tent.unsafe_load(k)) if side == 0 else k
            var u = Int(erow.unsafe_load(e)) if side == 0 else Int(indices.unsafe_load(e))
            var w = csg_weight(data, has_data, e)
            if not isfinite(w):
                continue
            var nd = ftz(cur.unsafe_load(base + u) + (Float32(1) if unweighted else w))
            if nd < best or (nd == best and u < who):
                best = nd
                who = u
    return best


@always_inline
def csg_bf_start_node(t: Int, n: Int, srcs: _I32P, form: Int, cur: _F32P, pred: _I32P, want_pred: Bool):
    """Cell t = (row, node) before the first round: 0 at the row's source, else unreached; CSG_SOURCES_MIN_ONLY: 0
    everywhere (Johnson's added node, an arc of weight 0 to every node)."""
    var r = t // n
    var v = t - r * n
    var s = r if form == CSG_SOURCES_ALL else Int(srcs.unsafe_load(r))
    cur.unsafe_store(t, Float32(0) if form == CSG_SOURCES_MIN_ONLY or v == s else Float32.MAX * Float32(2))
    if want_pred:
        pred.unsafe_store(t, SP_NO_PRED)


@always_inline
def csg_bf_round_node(
    t: Int, n: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Bool, unweighted: Bool, cur: _F32P, nxt: _F32P, pred: _I32P, want_pred: Bool,
) -> Bool:
    """Cell t's round; whether it fell."""
    var r = t // n
    var who = -1
    var best = csg_pull_least(t - r * n, indptr, indices, data, has_data, tptr, tent, erow, directed, unweighted, cur,
                              r * n, who)
    nxt.unsafe_store(t, best)
    if who < 0:
        return False
    if want_pred:
        pred.unsafe_store(t, Int32(who))
    return True


@always_inline
def csg_bf_cycle_node(
    t: Int, n: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, tptr: _I32P, tent: _I32P, erow: _I32P,
    directed: Bool, unweighted: Bool, cur: _F32P,
) -> Bool:
    """Cell t could still fall by more than rounding: it is on, or behind, a cycle of negative weight."""
    var r = t // n
    var who = -1
    var best = csg_pull_least(t - r * n, indptr, indices, data, has_data, tptr, tent, erow, directed, unweighted, cur,
                              r * n, who)
    if who < 0:
        return False
    var old = cur.unsafe_load(t)
    if not isfinite(old) or not isfinite(best):
        return True
    var room = abs(old) + abs(cur.unsafe_load(r * n + who))
    return ftz(old - best) > ftz(identical_mul(CSG_CYCLE_SLACK, room))


@always_inline
def csg_reweigh_node(u: Int, rp: _I32P, adj: _I32P, wt: _F32P, h: _F32P):
    """Johnson's weights of node u's arcs: w + h[u] - h[v], never negative (a rounding below 0 is 0)."""
    var hu = h.unsafe_load(u)
    for e in range(Int(rp.unsafe_load(u)), Int(rp.unsafe_load(u + 1))):  # u's arcs
        var w = ftz(ftz(wt.unsafe_load(e) + hu) - h.unsafe_load(Int(adj.unsafe_load(e))))
        wt.unsafe_store(e, w if w > Float32(0) else Float32(0))


@always_inline
def csg_unweigh_cell(t: Int, n: Int, srcs: _I32P, each: Bool, h: _F32P, dist: _F32P):
    """The distance under the graph's own weights: d + h[v] - h[source] (`each`: row r's source is node r)."""
    var r = t // n
    var d = dist.unsafe_load(t)
    if isfinite(d):
        var s = r if each else Int(srcs.unsafe_load(r))
        dist.unsafe_store(t, ftz(ftz(d + h.unsafe_load(t - r * n)) - h.unsafe_load(s)))


def csg_bf_start_kernel(
    n: Int32, cells: Int64, srcs: _I32P, form: Int32, cur: _F32P, pred: _I32P, want_pred: Int32,
):
    var t = _gid()
    if t < Int(cells):
        csg_bf_start_node(t, Int(n), srcs, Int(form), cur, pred, want_pred != 0)


def csg_bf_round_kernel(
    n: Int32, cells: Int64, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32, tptr: _I32P, tent: _I32P,
    erow: _I32P, directed: Int32, unweighted: Int32, cur: _F32P, nxt: _F32P, pred: _I32P, want_pred: Int32, fell: _I32P,
):
    var t = _gid()
    if t < Int(cells):
        if csg_bf_round_node(t, Int(n), indptr, indices, data, has_data != 0, tptr, tent, erow, directed != 0,
                             unweighted != 0, cur, nxt, pred, want_pred != 0):
            fell.unsafe_store(0, Int32(1))


def csg_bf_cycle_kernel(
    n: Int32, cells: Int64, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Int32, tptr: _I32P, tent: _I32P,
    erow: _I32P, directed: Int32, unweighted: Int32, cur: _F32P, node: _I32P,
):
    var t = _gid()
    if t < Int(cells):
        if csg_bf_cycle_node(t, Int(n), indptr, indices, data, has_data != 0, tptr, tent, erow, directed != 0,
                             unweighted != 0, cur):
            _ = Atomic.min(node, Int32(t % Int(n)))


def csg_reweigh_kernel(n: Int32, rp: _I32P, adj: _I32P, wt: _F32P, h: _F32P):
    var u = _gid()
    if u < Int(n):
        csg_reweigh_node(u, rp, adj, wt, h)


def csg_unweigh_kernel(n: Int32, cells: Int64, srcs: _I32P, each: Int32, h: _F32P, dist: _F32P):
    var t = _gid()
    if t < Int(cells):
        csg_unweigh_cell(t, Int(n), srcs, each != 0, h, dist)


def _cycle_refused(node: Int) raises:
    """The refusal of a graph with a negative cycle, SciPy's NegativeCycleError."""
    raise Error("NegativeCycleError: Negative cycle detected on node " + String(node))


def _bellman_host(
    g: CsgGraph, tptr: List[Int32], tent: List[Int32], erow: List[Int32], directed: Bool, unweighted: Bool, form: Int,
    srcs: List[Int32], rows: Int, want_pred: Bool, mut dist: List[Float32], mut pred: List[Int32],
) raises:
    """The rounds on the host, each split over its cores by (source row, node); `dist` rows x n."""
    var n = g.n
    var cells = rows * n
    dist = List[Float32](length=cells, fill=Float32(0))
    pred = List[Int32](length=cells if want_pred else 1, fill=SP_NO_PRED)
    var other = List[Float32](length=cells, fill=Float32(0))
    var fell = List[Int32](length=1, fill=Int32(0))
    var ip = g.starts()
    var ix = g.columns()
    var dp = g.weights()
    var has_data = g.data != 0
    var tp = _ip(tptr)
    var te = _ip(tent)
    var er = _ip(erow)
    var ps = _ip(srcs)
    var pd = _fp(dist)
    var po = _fp(other)
    var pp = _ip(pred)
    var pf = _ip(fell)

    def start(t: Int) {imm n, imm ps, imm form, imm pd, imm pp, imm want_pred}:
        csg_bf_start_node(t, n, ps, form, pd, pp, want_pred)

    host_items(start, cells, cells)
    var per = max(1, g.nnz // n)
    var r = 0
    while r < n:  # driver-loop: over the rounds, two at a time (each reads the one before)
        for half in range(2):
            var cur = pd if half == 0 else po
            var nxt = po if half == 0 else pd
            pf.unsafe_store(0, Int32(0))

            def lower(t: Int) {imm n, imm ip, imm ix, imm dp, imm has_data, imm tp, imm te, imm er, imm directed,
                               imm unweighted, imm cur, imm nxt, imm pp, imm want_pred, imm pf}:
                if csg_bf_round_node(t, n, ip, ix, dp, has_data, tp, te, er, directed, unweighted, cur, nxt, pp,
                                     want_pred):
                    pf.unsafe_store(0, Int32(1))

            host_items(lower, cells, cells * (per + 1))
        r += 2
        if pf.unsafe_load(0) == Int32(0):
            break
    if pf.unsafe_load(0) != Int32(0):
        for t in range(cells):  # (only when n rounds did not settle the graph) the lowest node that could still fall
            if csg_bf_cycle_node(t, n, ip, ix, dp, has_data, tp, te, er, directed, unweighted, pd):
                _cycle_refused(t % n)
    _ = len(other)  # read and written through its address by every round
    _ = len(fell)


def _bellman_device(
    ctx: DeviceContext, mut dg: _DevGraph, directed: Bool, unweighted: Bool, form: Int,
    mut dsrc: DeviceBuffer[DType.int32], rows: Int, want_pred: Bool, mut dist: DeviceBuffer[DType.float32],
    mut pred: DeviceBuffer[DType.int32],
) raises:
    """The rounds on a device, one thread per (source row, node); the host reads one word per two rounds. `dg` was made
    with its transpose."""
    var n = dg.n
    var cells = rows * n
    var other = ctx.enqueue_create_buffer[DType.float32](cells)
    var word = ctx.enqueue_create_buffer[DType.int32](1)
    var d = Int32(1) if directed else Int32(0)
    var uw = Int32(1) if unweighted else Int32(0)
    var wp = Int32(1) if want_pred else Int32(0)
    ctx.enqueue_function[csg_bf_start_kernel](Int32(n), Int64(cells), dsrc.unsafe_ptr(), Int32(form),
                                              dist.unsafe_ptr(), pred.unsafe_ptr(), wp, grid_dim=_blocks(cells),
                                              block_dim=CSG_TPB)
    var r = 0
    var unsettled = True
    while r < n and unsettled:  # driver-loop: over the rounds, two at a time (each reads the one before)
        ctx.enqueue_function[csg_bf_round_kernel](
            Int32(n), Int64(cells), dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data,
            dg.tptr.unsafe_ptr(), dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), d, uw, dist.unsafe_ptr(),
            other.unsafe_ptr(), pred.unsafe_ptr(), wp, word.unsafe_ptr(), grid_dim=_blocks(cells), block_dim=CSG_TPB)
        ctx.enqueue_memset(word, Int32(0))
        ctx.enqueue_function[csg_bf_round_kernel](
            Int32(n), Int64(cells), dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data,
            dg.tptr.unsafe_ptr(), dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), d, uw, other.unsafe_ptr(),
            dist.unsafe_ptr(), pred.unsafe_ptr(), wp, word.unsafe_ptr(), grid_dim=_blocks(cells), block_dim=CSG_TPB)
        unsettled = _dev_word(ctx, word, 0) != 0
        r += 2
    if unsettled:
        ctx.enqueue_memset(word, CSG_LVL_UNSET)
        ctx.enqueue_function[csg_bf_cycle_kernel](
            Int32(n), Int64(cells), dg.indptr.unsafe_ptr(), dg.indices.unsafe_ptr(), dg.data.unsafe_ptr(), dg.has_data,
            dg.tptr.unsafe_ptr(), dg.tent.unsafe_ptr(), dg.erow.unsafe_ptr(), d, uw, dist.unsafe_ptr(),
            word.unsafe_ptr(), grid_dim=_blocks(cells), block_dim=CSG_TPB)
        var node = _dev_word(ctx, word, 0)
        if node != Int(CSG_LVL_UNSET):
            _cycle_refused(node)
    ctx.synchronize()
    _ = other^
    _ = word^


def _dev_paths_out(ctx: DeviceContext, g: CsgGraph, mut res: CsgPaths, dist: DeviceBuffer[DType.float32],
                   pred: DeviceBuffer[DType.int32], cells: Int, want_pred: Bool) raises:
    """The end of a paths run: its distances and, asked, its predecessors into the answer's lists, or for a graph lent on
    the device into its device answers (`CsgPaths.stay`)."""
    if g.lent():
        res.stay.keep(ctx, dist, cells)
        if want_pred:
            res.stay.keep_ids(ctx, pred, cells)
        return
    res.dist = transfer_download_list[DType.float32](ctx, dist, cells)
    if want_pred:
        res.pred = transfer_download_list[DType.int32](ctx, pred, cells)


@always_inline
def csg_level(d: Float32) -> Int64:
    """scikit-learn's length of an unweighted path: a level is an exact whole float32, its integer; an unreached node -1."""
    return Int64(-1) if d > Float32(3.0e38) else Int64(Int(d))


def csg_level_kernel(dist: _F32P, dst: MutPointer[Int64, MutAnyOrigin], n: Int32):
    var v = _gid()
    if v < Int(n):
        dst.unsafe_store(v, csg_level(dist.unsafe_load(v)))


def csg_levels_stay(mut paths: CsgPaths, n: Int) raises:
    """One more device answer of a run that left its n >= 1 distances in `paths.stay` (answer 0): their levels, int64.
    Waits."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var dst = paths.stay.answer(MEMBER_I64, n)
        var ctx = sequence_ctx()
        ctx.enqueue_function[csg_level_kernel](
            _F32P(unsafe_from_address=paths.stay.address(0)),
            MutPointer[Int64, MutAnyOrigin](unsafe_from_address=dst), Int32(n), grid_dim=_blocks(n), block_dim=CSG_TPB)
        ctx.synchronize()


def _dev_origins_out(ctx: DeviceContext, g: CsgGraph, mut res: CsgPaths, origin: DeviceBuffer[DType.int32], cells: Int,
                     want_pred: Bool, form: Int) raises:
    """The origins of min_only's one row, the third answer of a call that asks predecessors. (Lane w911a: the other forms'
    rows start each from one source, and no function answers their origins: rows x n int32 were downloaded for them.)"""
    if not want_pred or form != CSG_SOURCES_MIN_ONLY:
        return
    if g.lent():
        res.stay.keep_ids(ctx, origin, cells)
    else:
        res.origin = transfer_download_list[DType.int32](ctx, origin, cells)


def csg_bellman_ford(
    g: CsgGraph, directed: Bool, unweighted: Bool, form: Int, sources: List[Int32], want_pred: Bool,
) raises -> CsgPaths:
    """Bellman and Ford's shortest paths (the note above) from every node or from each listed source; `origin` is not
    filled. A cycle of negative weight that a source reaches is refused."""
    var n = g.n
    var res = CsgPaths()
    res.rows = n if form == CSG_SOURCES_ALL else len(sources)
    if n == 0 or res.rows == 0:
        return res^
    var srcs = sources.copy()
    if len(srcs) == 0:
        srcs.append(Int32(0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_check_columns(g)
        var tptr = List[Int32]()
        var tent = List[Int32]()
        var erow = List[Int32]()
        csg_transpose_host(g, tptr, tent, erow)
        _bellman_host(g, tptr, tent, erow, directed, unweighted, form, srcs, res.rows, want_pred, res.dist, res.pred)
        _ = tptr^
        _ = tent^
        _ = erow^
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, True)
        var cells = res.rows * n
        var dist = ctx.enqueue_create_buffer[DType.float32](cells)
        var pred = ctx.enqueue_create_buffer[DType.int32](cells if want_pred else 1)
        var dsrc = transfer_upload_list[DType.int32](ctx, srcs, len(srcs), len(srcs))
        _bellman_device(ctx, dg, directed, unweighted, form, dsrc, res.rows, want_pred, dist, pred)
        _dev_paths_out(ctx, g, res, dist, pred, cells, want_pred)
        ctx.synchronize()
        _ = dg^
        _ = dist^
        _ = pred^
        _ = dsrc^
    _ = len(srcs)  # read through its address above
    return res^


def csg_shortest_path(
    g: CsgGraph, directed: Bool, unweighted: Bool, form: Int, sources: List[Int32], want_pred: Bool,
    has_limit: Bool, limit: Float32, who: String, negative: Int = CSG_NEGATIVE_REFUSED,
) raises -> CsgPaths:
    """Shortest paths by the one Dijkstra body (module note) for one source form (CSG_SOURCES_*): `rows` x n
    distances (+inf unreached), and with `want_pred` the predecessors (SciPy's -9999 for none) and, for min_only, the origins (the
    source each path starts from: min_only's `sources`). A negative weight is refused in `who`'s words, or, with
    CSG_NEGATIVE_JOHNSON (lane w780; the ALL and ROWS forms, no limit), first taken out by Johnson's method: the
    distances h from one added node by Bellman and Ford's rounds, the weights w + h[u] - h[v], and the answer put back
    by h. Without a negative weight every h is 0, so Dijkstra's rows are Johnson's answer and h is not formed.

    Parallel plan: several rows run side by side, one row per worker or device thread. ONE weighted source set is a
    single Dijkstra row, serial by nature (AGENTS.md part 1: each settle step needs the minimum the steps before it
    left); ONE unweighted source set (one source, min_only's sources, scikit-learn's single source) runs the
    breadth-first form instead, parallel over each level's frontier, with the same words (module note)."""
    var n = g.n
    var k = len(sources)
    var res = CsgPaths()
    res.rows = n if form == CSG_SOURCES_ALL else (1 if form == CSG_SOURCES_MIN_ONLY else k)
    var rows = res.rows
    var lim = limit if has_limit else Float32(0)
    if n == 0 or rows == 0:  # nothing to compute (no launch of zero blocks)
        return res^
    # one source set by the breadth-first form: every unweighted single row, and min_only with no source at all (no
    # level: every node unreached, SciPy's answer for an empty `indices`; the Dijkstra row would read node 0 then)
    var bfs = rows == 1 and (unweighted or (form == CSG_SOURCES_MIN_ONLY and k == 0))
    var bsrc = List[Int32]()
    if form == CSG_SOURCES_ALL:
        bsrc.append(Int32(0))
    else:
        bsrc = sources.copy()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _host_check_columns(g)
        var tptr = List[Int32](length=n + 1, fill=Int32(0))
        var tent = List[Int32](length=1, fill=Int32(0))
        var erow = List[Int32](length=1, fill=Int32(0))
        if not directed:
            csg_transpose_host(g, tptr, tent, erow)
        var rp = List[Int32]()
        var adj = List[Int32]()
        var wt = List[Float32]()
        var potential = List[Float32]()  # Johnson's h, when the graph has a negative weight
        if _host_arcs(g, directed, False, unweighted, tptr, tent, erow, rp, adj, wt) > 0 and not unweighted:
            if negative == CSG_NEGATIVE_REFUSED:
                raise Error("ValueError: " + who + CSG_NEGATIVE_TEXT)
            if directed:
                csg_transpose_host(g, tptr, tent, erow)
            var none = List[Int32](length=1, fill=Int32(0))
            var unread = List[Int32]()
            _bellman_host(g, tptr, tent, erow, directed, False, CSG_SOURCES_MIN_ONLY, none, 1, False, potential, unread)
            var hp = _fp(potential)
            var wp = _fp(wt)
            var rq = _ip(rp)
            var aq = _ip(adj)

            def reweigh(u: Int) {imm rq, imm aq, imm wp, imm hp}:
                csg_reweigh_node(u, rq, aq, wp, hp)

            host_items(reweigh, n, len(adj) + n)
        res.dist = List[Float32](length=max(rows * n, 1), fill=Float32(0))
        if want_pred:
            res.pred = List[Int32](length=max(rows * n, 1), fill=SP_NO_PRED)
            res.origin = List[Int32](length=max(rows * n, 1), fill=SP_NO_PRED)
        else:
            res.pred = List[Int32](length=1, fill=SP_NO_PRED)
            res.origin = List[Int32](length=1, fill=SP_NO_PRED)
        if bfs:
            # one unweighted source set: the breadth-first form, parallel over each level's frontier
            _csg_bfs_host(rp, adj, bsrc, n, want_pred, has_limit, lim, res)
            _ = rp^
            _ = adj^
            _ = wt^
            _ = tptr^
            _ = tent^
            _ = erow^
            return res^
        var prp = _ip(rp)
        var pa = _ip(adj)
        var pw = _fp(wt)
        var pd = _fp(res.dist)
        var pp = _ip(res.pred)
        var po = _ip(res.origin)
        var srcs = sources.copy()
        if len(srcs) == 0:
            srcs.append(Int32(0))
        var psrc = _ip(srcs)
        var unreached = Float32.MAX * Float32(2)

        def row(r: Int) {imm prp, imm pa, imm pw, imm pd, imm pp, imm po, imm psrc, imm form, imm k, imm n,
                         imm want_pred, imm has_limit, imm lim, imm unreached}:
            var heap = List[Int32](length=max(n, 1), fill=Int32(0))
            var pos = List[Int32](length=max(n, 1), fill=Int32(0))
            var ph = _ip(heap)
            var pq = _ip(pos)
            var s0 = r
            var sc = 0
            if form == CSG_SOURCES_ROWS:
                s0 = Int(psrc.unsafe_load(r))
            elif form == CSG_SOURCES_MIN_ONLY:
                s0 = 0
                sc = k
            if want_pred:
                if has_limit:
                    _ = sp_row[True, True](prp, pa, pw, pd, pp, po, ph, pq, psrc, s0, sc, r * n, 0, 0, n, unreached,
                                           lim)
                else:
                    _ = sp_row[True, False](prp, pa, pw, pd, pp, po, ph, pq, psrc, s0, sc, r * n, 0, 0, n,
                                            unreached, lim)
            else:
                if has_limit:
                    _ = sp_row[False, True](prp, pa, pw, pd, pp, po, ph, pq, psrc, s0, sc, r * n, 0, 0, n,
                                            unreached, lim)
                else:
                    _ = sp_row[False, False](prp, pa, pw, pd, pp, po, ph, pq, psrc, s0, sc, r * n, 0, 0, n,
                                             unreached, lim)
            _ = heap^
            _ = pos^

        host_items(row, rows, rows * (len(adj) + n))
        if len(potential) > 0:
            var hq = _fp(potential)
            var each = form == CSG_SOURCES_ALL

            def unweigh(t: Int) {imm n, imm psrc, imm each, imm hq, imm pd}:
                csg_unweigh_cell(t, n, psrc, each, hq, pd)

            host_items(unweigh, rows * n, rows * n)
        _ = len(potential)  # read through its address above
        _ = srcs^
        _ = rp^
        _ = adj^
        _ = wt^
        _ = tptr^
        _ = tent^
        _ = erow^
        return res^
    else:
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, not directed)
        var arcs = _DevArcs(ctx, dg, directed, False, unweighted)
        # Johnson's h, when the graph has a negative weight (else one unread word)
        var johnson = arcs.negative and not unweighted
        var potential = ctx.enqueue_create_buffer[DType.float32](n if johnson else 1)
        if johnson:
            if negative == CSG_NEGATIVE_REFUSED:
                raise Error("ValueError: " + who + CSG_NEGATIVE_TEXT)
            if directed:
                dg = _DevGraph(ctx, g, True)  # (the arcs hold their own buffers)
            var none = ctx.enqueue_create_buffer[DType.int32](1)
            ctx.enqueue_memset(none, Int32(0))
            var unread = ctx.enqueue_create_buffer[DType.int32](1)
            _bellman_device(ctx, dg, directed, False, CSG_SOURCES_MIN_ONLY, none, 1, False, potential, unread)
            ctx.enqueue_function[csg_reweigh_kernel](Int32(n), arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(),
                                                     arcs.wt.unsafe_ptr(), potential.unsafe_ptr(),
                                                     grid_dim=_blocks(n), block_dim=CSG_TPB)
            _ = none^  # (`_bellman_device` ended with a wait)
            _ = unread^
        var cells = max(rows * n, 1)
        var dist = ctx.enqueue_create_buffer[DType.float32](cells)
        var pred = ctx.enqueue_create_buffer[DType.int32](cells if want_pred else 1)
        var origin = ctx.enqueue_create_buffer[DType.int32](cells if want_pred else 1)
        var srcs = sources.copy()
        if len(srcs) == 0:
            srcs.append(Int32(0))
        var dsrc = transfer_upload_list[DType.int32](ctx, srcs, len(srcs), len(srcs))
        if bfs:
            # one unweighted source set: the breadth-first form, parallel over each level's frontier
            _csg_bfs_device(ctx, arcs, dsrc, len(bsrc), n, want_pred, has_limit, lim, dist, pred, origin)
            _dev_paths_out(ctx, g, res, dist, pred, n, want_pred)
            _dev_origins_out(ctx, g, res, origin, n, want_pred, form)
            ctx.synchronize()
            _ = dg^
            _ = arcs^
            _ = dist^
            _ = pred^
            _ = origin^
            _ = dsrc^
            _ = srcs^
            return res^
        var chunk = max(1, min(max(rows, 1), CSG_SP_ROWS))
        var heap = ctx.enqueue_create_buffer[DType.int32](max(chunk * n, 1))
        var pos = ctx.enqueue_create_buffer[DType.int32](max(chunk * n, 1))
        var r0 = 0
        var f = Int32(form)
        while r0 < rows:  # driver-loop: over the launches of CSG_SP_ROWS source rows
            var nr = min(chunk, rows - r0)
            if want_pred and has_limit:
                ctx.enqueue_function[csg_sp_kernel[True, True]](
                    arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), arcs.wt.unsafe_ptr(), dist.unsafe_ptr(),
                    pred.unsafe_ptr(), origin.unsafe_ptr(), heap.unsafe_ptr(), pos.unsafe_ptr(), dsrc.unsafe_ptr(), f,
                    Int32(k), Int32(n), Int32(r0), Int32(nr), lim, grid_dim=_blocks(nr), block_dim=CSG_TPB)
            elif want_pred:
                ctx.enqueue_function[csg_sp_kernel[True, False]](
                    arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), arcs.wt.unsafe_ptr(), dist.unsafe_ptr(),
                    pred.unsafe_ptr(), origin.unsafe_ptr(), heap.unsafe_ptr(), pos.unsafe_ptr(), dsrc.unsafe_ptr(), f,
                    Int32(k), Int32(n), Int32(r0), Int32(nr), lim, grid_dim=_blocks(nr), block_dim=CSG_TPB)
            elif has_limit:
                ctx.enqueue_function[csg_sp_kernel[False, True]](
                    arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), arcs.wt.unsafe_ptr(), dist.unsafe_ptr(),
                    pred.unsafe_ptr(), origin.unsafe_ptr(), heap.unsafe_ptr(), pos.unsafe_ptr(), dsrc.unsafe_ptr(), f,
                    Int32(k), Int32(n), Int32(r0), Int32(nr), lim, grid_dim=_blocks(nr), block_dim=CSG_TPB)
            else:
                ctx.enqueue_function[csg_sp_kernel[False, False]](
                    arcs.rp.unsafe_ptr(), arcs.adj.unsafe_ptr(), arcs.wt.unsafe_ptr(), dist.unsafe_ptr(),
                    pred.unsafe_ptr(), origin.unsafe_ptr(), heap.unsafe_ptr(), pos.unsafe_ptr(), dsrc.unsafe_ptr(), f,
                    Int32(k), Int32(n), Int32(r0), Int32(nr), lim, grid_dim=_blocks(nr), block_dim=CSG_TPB)
            r0 += nr
        if johnson:
            ctx.enqueue_function[csg_unweigh_kernel](
                Int32(n), Int64(rows * n), dsrc.unsafe_ptr(), Int32(1 if form == CSG_SOURCES_ALL else 0),
                potential.unsafe_ptr(), dist.unsafe_ptr(), grid_dim=_blocks(rows * n), block_dim=CSG_TPB)
        _dev_paths_out(ctx, g, res, dist, pred, rows * n, want_pred)
        _dev_origins_out(ctx, g, res, origin, rows * n, want_pred, form)
        ctx.synchronize()
        _ = dg^
        _ = arcs^
        _ = dist^
        _ = pred^
        _ = origin^
        _ = dsrc^
        _ = srcs^
        _ = heap^
        _ = pos^
        _ = potential^
        return res^


# ---------------------------------------------------------------- minimum spanning tree


comptime _WP = MutPointer[Int, MutUntrackedOrigin]


@always_inline
def _mst_less(wk: _I32P, lo: _I32P, hi: _I32P, a: Int, b: Int) -> Bool:
    """THE MST order on candidates a and b (`triple_less` on (weight key, lower end, higher end)), equal triples (one
    pair stored twice with one weight) by candidate index: a strict total order, so a sort under it is one
    permutation whatever the task split."""
    var wa = wk.unsafe_load(a)
    var la = lo.unsafe_load(a)
    var ha = hi.unsafe_load(a)
    var wb = wk.unsafe_load(b)
    var lb = lo.unsafe_load(b)
    var hb = hi.unsafe_load(b)
    if triple_less(wa, la, ha, wb, lb, hb):
        return True
    if triple_less(wb, lb, hb, wa, la, ha):
        return False
    return a < b


def _mst_cut(wk: _I32P, lo: _I32P, hi: _I32P, data: _WP, left: Int, middle: Int, end: Int, diagonal: Int) -> Int:
    """The stable merge path (core/host_sort64.mojo `_merge_cut`, the same search under `_mst_less`): where an output
    span starting `diagonal` places into the merge of runs [left, middle) and [middle, end) begins in the left run."""
    var a = max(0, diagonal - (end - middle))
    var b = min(diagonal, middle - left)
    while a < b:
        var x = (a + b) // 2
        var y = diagonal - x
        if y > 0 and x < middle - left and not _mst_less(wk, lo, hi, data[unsafe_offset=middle + y - 1], data[unsafe_offset=left + x]):
            a = x + 1
        else:
            b = x
    return a


def csg_mst_sort(wk: _I32P, lo: _I32P, hi: _I32P, m: Int) -> List[Int]:
    """The candidates 0 .. m-1 in THE MST order (`_mst_less`), split over the host's workers: runs of one task each
    sorted, then merge rounds whose output spans are cut by the merge path, each task writing a disjoint span
    (core/host_sort64.mojo's form under this order). A total order: one permutation for any task count."""
    var rows = List[Int](length=max(m, 1), fill=0)
    if m < 1:
        return rows^
    var levels = 0
    var remaining = m
    while remaining > 1:  # small-loop(log2 m: the merge depth, a work estimate)
        levels += 1
        remaining = (remaining + 1) // 2
    var t = host_predict_task_count_work(m, m * (levels + 1))
    var units = t if t > 1 else 1
    var chunk = max(1, host_predict_chunk(m, units))
    units = (m + chunk - 1) // chunk
    var rp = _WP(unsafe_from_address=Int(rows.unsafe_ptr()))

    def initial(unit: Int) {imm chunk, imm m, imm rp, imm wk, imm lo, imm hi}:
        var a = unit * chunk
        var b = min(a + chunk, m)
        if a >= b:
            return
        for i in range(a, b):  # this task's run: its own indices
            rp[unsafe_offset=i] = i
        var part = Span(unsafe_ptr=rp.unsafe_offset(a), length=b - a)

        def less(x: Int, y: Int) {imm wk, imm lo, imm hi} -> Bool:
            return _mst_less(wk, lo, hi, x, y)

        sort(part, less)

    host_parallelize(initial, units, m * (levels + 1))
    var scratch = List[Int](length=m, fill=0)
    var sp = _WP(unsafe_from_address=Int(scratch.unsafe_ptr()))
    var width = chunk
    while width < m:  # small-loop(log2 of the run count: the merge rounds)
        var source = rp
        var target = sp
        var run_width = width

        def merge(unit: Int) {imm chunk, imm m, imm run_width, imm wk, imm lo, imm hi, imm source, imm target}:
            var a = unit * chunk
            var b = min(a + chunk, m)
            while a < b:
                var left = (a // (2 * run_width)) * (2 * run_width)
                var middle = min(left + run_width, m)
                var end = min(left + 2 * run_width, m)
                var stop = min(b, end)
                var x = left + _mst_cut(wk, lo, hi, source, left, middle, end, a - left)
                var y = middle + (a - left) - (x - left)
                for position in range(a, stop):  # this task's output span of one merge
                    if x < middle and (y >= end or not _mst_less(wk, lo, hi, source[unsafe_offset=y], source[unsafe_offset=x])):
                        target[unsafe_offset=position] = source[unsafe_offset=x]
                        x += 1
                    else:
                        target[unsafe_offset=position] = source[unsafe_offset=y]
                        y += 1
                a = stop

        host_parallelize(merge, units, m)
        var swap = rp
        rp = sp
        sp = swap
        width *= 2
    if Int(rp) != Int(rows.unsafe_ptr()):
        var final = _WP(unsafe_from_address=Int(rows.unsafe_ptr()))
        var src = rp

        def copy(unit: Int) {imm chunk, imm m, imm final, imm src}:
            for i in range(unit * chunk, min((unit + 1) * chunk, m)):  # this task's span
                final[unsafe_offset=i] = src[unsafe_offset=i]

        host_parallelize(copy, units, m)
    _ = len(scratch)
    return rows^


@always_inline
def csg_mst_count_node(u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool) -> Int:
    """Node u's spanning-tree candidates: its row's kept off-diagonal entries (a zero weight is no edge here)."""
    var c = 0
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
        if Int(indices.unsafe_load(e)) != u and csg_keep(csg_weight(data, has_data, e), True):
            c += 1
    return c


@always_inline
def csg_mst_fill_node(
    u: Int, indptr: _I32P, indices: _I32P, data: _F32P, has_data: Bool, off: _I32P, wk: _I32P, lo: _I32P, hi: _I32P,
    wv: _F32P,
):
    """Node u's candidates from off[u], in its row's stored order: (weight key, lower end, higher end, weight)."""
    var at = Int(off.unsafe_load(u))
    for e in range(Int(indptr.unsafe_load(u)), Int(indptr.unsafe_load(u + 1))):  # row u
        var v = Int(indices.unsafe_load(e))
        var w = csg_weight(data, has_data, e)
        if v != u and csg_keep(w, True):
            wk.unsafe_store(at, weight_order_key(w))
            lo.unsafe_store(at, Int32(min(u, v)))
            hi.unsafe_store(at, Int32(max(u, v)))
            wv.unsafe_store(at, w)
            at += 1


def _csg_mst_host(g: CsgGraph) raises -> CsgCsr:
    """The CPU column's spanning forest: every candidate (each kept off-diagonal entry as (lower, higher, weight); both
    directions of a pair are candidates and Kruskal takes the first in THE MST order, the smaller weight), built per
    node in parallel; the candidates sorted in THE MST order in parallel (`csg_mst_sort`); then Kruskal's acceptance
    walk. THE WALK IS SERIAL BY NATURE (AGENTS.md part 1, "a stage that cannot be split says why"): whether a
    candidate is taken depends on every acceptance before it (it is taken exactly when its ends are not yet joined by
    the earlier ones), one union-find find per candidate. Under the strict total order the forest is unique, so it is
    the GPU column's Boruvka forest edge for edge, with the same weight words; the output is sorted by (lower,
    higher) on both columns."""
    var n = g.n
    var res = CsgCsr()
    _host_check_columns(g)
    var ip = g.starts()
    var ix = g.columns()
    var dp = g.weights()
    var has_data = g.data != 0
    var cnt = List[Int32](length=max(n, 1), fill=Int32(0))
    var pc = _ip(cnt)

    def ccount(u: Int) {imm ip, imm ix, imm dp, imm has_data, imm pc}:
        pc.unsafe_store(u, Int32(csg_mst_count_node(u, ip, ix, dp, has_data)))

    host_items(ccount, n, g.nnz + n)
    var off = _offsets(cnt, n)
    var m = Int(off[n])
    var wk = List[Int32](length=max(m, 1), fill=Int32(0))
    var lo = List[Int32](length=max(m, 1), fill=Int32(0))
    var hi = List[Int32](length=max(m, 1), fill=Int32(0))
    var wv = List[Float32](length=max(m, 1), fill=Float32(0))
    var po = _ip(off)
    var pwk = _ip(wk)
    var plo = _ip(lo)
    var phi = _ip(hi)
    var pwv = _fp(wv)

    def cfill(u: Int) {imm ip, imm ix, imm dp, imm has_data, imm po, imm pwk, imm plo, imm phi, imm pwv}:
        csg_mst_fill_node(u, ip, ix, dp, has_data, po, pwk, plo, phi, pwv)

    host_items(cfill, n, g.nnz + n)
    var order = csg_mst_sort(pwk, plo, phi, m)
    # Kruskal's walk (serial by nature: the docstring): a union-find with path halving; the root a find returns does
    # not depend on the halving, so neither does an acceptance
    var parent = List[Int](capacity=max(n, 1))
    for u in range(n):  # the singleton sets
        parent.append(u)
    var take = List[Int](capacity=max(n, 1))
    for q in range(m):  # the acceptance walk (serial by nature)
        var e = order[q]
        var a = Int(lo[e])
        var b = Int(hi[e])
        while parent[a] != a:
            var ga = parent[parent[a]]
            parent[a] = ga
            a = ga
        while parent[b] != b:
            var gb = parent[parent[b]]
            parent[b] = gb
            b = gb
        if a == b:
            continue
        if a < b:
            parent[b] = a
        else:
            parent[a] = b
        take.append(e)
        if len(take) == n - 1:
            break
    # the tree as a CSR: rows by the lower end, columns ascending (the pairs are distinct: the same sort with every
    # weight key 0 orders them by (lower, higher))
    var t = len(take)
    var tk = List[Int32](length=max(t, 1), fill=Int32(0))
    var tlo = List[Int32](length=max(t, 1), fill=Int32(0))
    var thi = List[Int32](length=max(t, 1), fill=Int32(0))
    for q in range(t):  # the tree's edges (at most n - 1)
        tlo[q] = lo[take[q]]
        thi[q] = hi[take[q]]
    var by_pos = csg_mst_sort(_ip(tk), _ip(tlo), _ip(thi), t)
    var rcount = List[Int32](length=max(n, 1), fill=Int32(0))
    res.indices = List[Int32](length=max(t, 1), fill=Int32(0))
    res.data = List[Float32](length=max(t, 1), fill=Float32(0))
    for q in range(t):  # the tree's edges in (lower, higher) order
        var e = take[by_pos[q]]
        rcount[Int(lo[e])] += 1
        res.indices[q] = hi[e]
        res.data[q] = wv[e]
    res.indptr = _offsets(rcount, n)
    _ = cnt^
    _ = off^
    _ = wk^
    _ = lo^
    _ = hi^
    _ = wv^
    _ = tk^
    _ = tlo^
    _ = thi^
    return res^


def csg_minimum_spanning_tree(g: CsgGraph) raises -> CsgCsr:
    """`scipy.sparse.csgraph.minimum_spanning_tree(csgraph)` (module note): the spanning forest of the undirected
    graph (an edge's weight the smaller nonzero of its two stored directions), each tree edge stored once at (lower
    end, higher end), rows and columns ascending; ties by THE MST order (weight, lower end, higher end). The CPU
    column runs `_csg_mst_host` (Kruskal), a GPU column the hierarchy family's Boruvka solver: two algorithms, one
    order, one unique forest (the module note). The device solver is imported inside the GPU branch only: the CPU
    library never names device code."""
    var n = g.n
    var res = CsgCsr()
    if n == 0:  # an empty graph: an empty tree
        res.indptr = List[Int32](length=1, fill=Int32(0))
        return res^
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return _csg_mst_host(g)
    else:
        from hierarchy.impl.sparse.solver.mst_solver import mst
        var ctx = _dev_ctx()
        var dg = _DevGraph(ctx, g, True)
        var arcs = _DevArcs(ctx, dg, False, True, False)
        # the tree has at most n - 1 edges: its CSR buffers are sized by n before the solve
        var cap = max(n, 1)
        var rows = ctx.enqueue_create_buffer[DType.int32](cap)
        var cols = ctx.enqueue_create_buffer[DType.int32](cap)
        var vals = ctx.enqueue_create_buffer[DType.float32](cap)
        var rcount = ctx.enqueue_create_buffer[DType.int32](cap)
        ctx.enqueue_memset(rcount, Int32(0))
        var m = 0
        if n > 1 and arcs.count > 0:
            # the hierarchy family's Boruvka (its single-linkage and HDBSCAN trees'), every tie by THE MST order
            var color = ctx.enqueue_create_buffer[DType.int32](n)
            var tree = mst(ctx, arcs.rp, arcs.adj, arcs.wt, n, arcs.count, color, symmetrize_output=False,
                           initialize_colors=True, iterations=0, tpb=CSG_TPB)
            m = tree.n_edges
            if m > n - 1:
                raise Error("RuntimeError: mojolearn: minimum_spanning_tree: the solver returned " + String(m)
                    + " edges for " + String(n) + " nodes; please report it")
            if m > 0:
                var lo = ctx.enqueue_create_buffer[DType.uint32](m)
                var hi = ctx.enqueue_create_buffer[DType.uint32](m)
                var hkeys = ctx.enqueue_create_buffer[DType.uint32](m)
                var perm = ctx.enqueue_create_buffer[DType.uint32](m)
                var keys = ctx.enqueue_create_buffer[DType.uint32](m)
                var tkeys = ctx.enqueue_create_buffer[DType.uint32](m)
                var tperm = ctx.enqueue_create_buffer[DType.uint32](m)
                var sort_counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(m), 1))
                ctx.enqueue_function[csg_mst_key_kernel](tree.src.unsafe_ptr(), tree.dst.unsafe_ptr(),
                                                         lo.unsafe_ptr(), hi.unsafe_ptr(), perm.unsafe_ptr(),
                                                         Int32(m), grid_dim=_blocks(m), block_dim=CSG_TPB)
                # (lower, higher) order: a stable sort by the higher end, then a stable sort by the lower end
                ctx.enqueue_copy(dst_buf=hkeys, src_buf=hi)
                fast_radix_sort_pairs_u32(ctx, m, hkeys, perm, tkeys, tperm, sort_counts)
                ctx.enqueue_function[csg_mst_relo_kernel](lo.unsafe_ptr(), perm.unsafe_ptr(), keys.unsafe_ptr(),
                                                          Int32(m), grid_dim=_blocks(m), block_dim=CSG_TPB)
                fast_radix_sort_pairs_u32(ctx, m, keys, perm, tkeys, tperm, sort_counts)
                ctx.enqueue_function[csg_mst_out_kernel](lo.unsafe_ptr(), hi.unsafe_ptr(), tree.weights.unsafe_ptr(),
                                                         perm.unsafe_ptr(), rows.unsafe_ptr(), cols.unsafe_ptr(),
                                                         vals.unsafe_ptr(), rcount.unsafe_ptr(), Int32(m),
                                                         grid_dim=_blocks(m), block_dim=CSG_TPB)
                ctx.synchronize()
                _ = lo^
                _ = hi^
                _ = hkeys^
                _ = perm^
                _ = keys^
                _ = tkeys^
                _ = tperm^
                _ = sort_counts^
            ctx.synchronize()
            _ = tree^
            _ = color^
        var rptr = _dev_scan(ctx, rcount, n)
        res.nnz = m
        if g.lent():
            res.stay.keep_wide(ctx, rptr, n + 1)
            res.stay.keep_ids(ctx, cols, m)
            res.stay.keep(ctx, vals, m)
        else:
            res.indptr = transfer_download_list[DType.int32](ctx, rptr, n + 1)
            res.indices = transfer_download_list[DType.int32](ctx, cols, m)
            res.data = transfer_download_list[DType.float32](ctx, vals, m)
        ctx.synchronize()
        _ = dg^
        _ = arcs^
        _ = rows^
        _ = cols^
        _ = vals^
        _ = rcount^
        _ = rptr^
        return res^
