# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PhenoGraph (lane sc-cyto-2, 2026-11-29) through the door's RUN (neighbors/graph_fit_run.mojo `phenograph_run`;
x_neighbors/graph_par.mojo `ph_drive`, `sr_cut_drive`) on the host x_neighbors image.

    the Jaccard graph, hand-checked: six nodes with two neighbors each, N0 = {1, 2}, N1 = {0, 2}, N2 = {0, 3},
    N3 = {4, 5}, N4 = {3, 5}, N5 = {3, 4}: the mutual edges 0-1, 3-4, 3-5, 4-5 weigh s / (2k - s) = 1/3, the
    one-sided edge 1 -> 2 weighs 1/3 / 2, the edges 0-2 and 2-3 share no neighbor and are dropped; prune keeps the
    mutual edges at (1/3)^2; the same lists as a CSR with each node's self entry give the same graph bit for bit;
    a node listed twice and an index out of range are refused by name
    the size cut: labels by first occurrence [0 0 1 1 1 2] become [1 1 0 0 0 2] by size, then -1 for the
    communities of min_cluster_size members or fewer (phenograph's code, cluster.py:79-80), the kept count returned
    the whole fit on a data matrix: two far blobs of ten rows, k = 3: every kNN edge stays inside its blob, so no
    community spans the two
    jaccard=False and directed=True (lane w1010), each worked by hand in its test: the Gaussian kernel graph of three
    points in its three forms (the mean, the product, directed) and from squared distances; the directed Jaccard
    rows; a directed fit of five points under Louvain and Leiden from a neighbor graph's stored distances; Leiden's
    directed modularity, CPM, RBER, Surprise and Significance and the undirected reading of a four-node directed graph;
    a symmetric graph with a self-loop read as undirected and, when the caller says so, as directed; the n x k lists of
    another search with their distances

Nothing is read from a fixture pack: every input is written here.
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.graph_fit_run import PhenographRequest, PhenographOutcome, phenograph_run
from neighbors.graph_fit_run import LeidenRequest, leiden_fit_run
from neighbors.neighbors_graph_run import XN_PH_LOUVAIN, XN_PH_LEIDEN, xn_ph_graph_request, xn_ph_cut_request
from neighbors.neighbors_graph_run import XN_ASYM_REFUSE, XN_ASYM_DIRECTED, XN_ASYM_SYMMETRISED, XN_ASYM_DIGRAPH
from neighbors.xn_request_run import xn_request_run
from x_neighbors.native_descriptor_host import xn_native_v1
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def graph_of(ip: List[Int32], ix: List[Int32], n: Int, k_uniform: Int, prune: Bool, mut indptr: List[Int32],
             mut cols: List[Int32], mut vals: List[Float32]) raises -> Int:
    """The `phenograph_graph` operation on the host image; returns the entry count."""
    var nnz = len(ix)
    indptr = List[Int32](length=n + 1, fill=-1)
    cols = List[Int32](length=max(2 * nnz, 1), fill=-1)
    vals = List[Float32](length=max(2 * nnz, 1), fill=-1)
    var info = List[Int32](length=1, fill=-1)
    _ = xn_request_run(XnDriver(xn_native_v1), xn_ph_graph_request(Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()),
        Int(indptr.unsafe_ptr()), Int(cols.unsafe_ptr()), Int(vals.unsafe_ptr()), Int(info.unsafe_ptr()), n, nnz,
        k_uniform, prune))
    var m = Int(info[0])
    _ = info^
    return m


def weight(indptr: List[Int32], cols: List[Int32], vals: List[Float32], i: Int, j: Int) -> Float32:
    """Entry (i, j), -1 when absent."""
    for e in range(Int(indptr[i]), Int(indptr[i + 1])):  # small-loop: one row of the result
        if Int(cols[e]) == j:
            return vals[e]
    return Float32(-1)


def test_jaccard_graph_hand_checked() raises:
    var n = 6
    var idx: List[Int32] = [1, 2, 0, 2, 0, 3, 4, 5, 3, 5, 3, 4]
    var dummy = List[Int32](length=1, fill=0)
    var indptr = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    var m = graph_of(dummy, idx, n, 2, False, indptr, cols, vals)
    require(m == 10, "average: " + String(m) + " entries, expected 10")
    var third = Float32(1) / Float32(3)
    var half = third * Float32(0.5)
    var nine = third * third
    var want = List[Float32](length=n * n, fill=Float32(-1))
    want[0 * n + 1] = third
    want[1 * n + 0] = third
    want[1 * n + 2] = half
    want[2 * n + 1] = half
    for a in range(3, 6):  # small-loop: the mutual triangle 3-4-5
        for b in range(3, 6):
            if a != b:
                want[a * n + b] = third
    for i in range(n):  # small-loop: the 6 x 6 weights, the rows sorted
        var prev = -1
        for e in range(Int(indptr[i]), Int(indptr[i + 1])):
            require(Int(cols[e]) > prev, "row " + String(i) + ": columns not strictly ascending")
            prev = Int(cols[e])
        for j in range(n):
            var got = weight(indptr, cols, vals, i, j)
            require(got == want[i * n + j], "average (" + String(i) + ", " + String(j) + ") = " + String(got)
                    + ", expected " + String(want[i * n + j]))
    # prune: the mutual edges only, at the product of the two weights
    var pi = List[Int32]()
    var pc = List[Int32]()
    var pv = List[Float32]()
    var pm = graph_of(dummy, idx, n, 2, True, pi, pc, pv)
    require(pm == 8, "prune: " + String(pm) + " entries, expected 8")
    require(weight(pi, pc, pv, 0, 1) == nine and weight(pi, pc, pv, 1, 0) == nine, "prune: 0-1 is (1/3)^2")
    require(weight(pi, pc, pv, 1, 2) == Float32(-1), "prune: the one-sided edge 1 -> 2 is dropped")
    require(weight(pi, pc, pv, 4, 5) == nine, "prune: 4-5 is (1/3)^2")
    # the same lists as a CSR with every node's self entry: the same graph bit for bit
    var ip: List[Int32] = [0, 3, 6, 9, 12, 15, 18]
    var ix: List[Int32] = [0, 1, 2, 1, 0, 2, 2, 0, 3, 3, 4, 5, 4, 3, 5, 5, 3, 4]
    var si = List[Int32]()
    var sc = List[Int32]()
    var sv = List[Float32]()
    var sm = graph_of(ip, ix, n, 0, False, si, sc, sv)
    require(sm == m, "CSR with self entries: " + String(sm) + " entries, expected " + String(m))
    for e in range(n + 1):  # small-loop: the row offsets
        require(si[e] == indptr[e], "CSR with self entries: indptr[" + String(e) + "]")
    for e in range(m):  # small-loop: the entries
        require(sc[e] == cols[e] and sv[e] == vals[e], "CSR with self entries: entry " + String(e))
    # refusals
    var dup: List[Int32] = [1, 1, 0, 2, 0, 1]
    try:
        _ = graph_of(dummy, dup, 3, 2, False, si, sc, sv)
        require(False, "a node listed twice was accepted")
    except error:
        require(String(error).find("appears twice") >= 0, "duplicate refusal: " + String(error))
    var oor: List[Int32] = [1, 7, 0, 2, 0, 1]
    try:
        _ = graph_of(dummy, oor, 3, 2, False, si, sc, sv)
        require(False, "an index out of range was accepted")
    except error:
        require(String(error).find("outside [0, n)") >= 0, "range refusal: " + String(error))
    _ = idx^
    _ = dummy^
    _ = ip^
    _ = ix^


def cut(labels: List[Int32], c: Int, min_size: Int, mut out: List[Int32]) raises -> Int:
    out = labels.copy()
    var info = List[Int32](length=1, fill=-1)
    _ = xn_request_run(XnDriver(xn_native_v1), xn_ph_cut_request(Int(out.unsafe_ptr()), Int(info.unsafe_ptr()),
                                                                 len(out), c, min_size))
    var kept = Int(info[0])
    _ = info^
    return kept


def test_size_cut() raises:
    var labels: List[Int32] = [0, 0, 1, 1, 1, 2]
    var out = List[Int32]()
    var kept = cut(labels, 3, 0, out)
    var all3: List[Int32] = [1, 1, 0, 0, 0, 2]
    require(kept == 3, "min 0: kept " + String(kept))
    for i in range(6):  # small-loop: the six labels
        require(out[i] == all3[i], "min 0: node " + String(i) + " has " + String(out[i]))
    # api-gaps-sc: phenograph's code (cluster.py:79-80) keeps a community of MORE than min_cluster_size members
    # and labels one of min_cluster_size members or fewer -1
    kept = cut(labels, 3, 1, out)
    var two: List[Int32] = [1, 1, 0, 0, 0, -1]
    require(kept == 2, "min 1: kept " + String(kept))
    for i in range(6):  # small-loop: the six labels
        require(out[i] == two[i], "min 1: node " + String(i) + " has " + String(out[i]))
    kept = cut(labels, 3, 2, out)
    var one: List[Int32] = [-1, -1, 0, 0, 0, -1]
    require(kept == 1, "min 2: kept " + String(kept))
    for i in range(6):  # small-loop: the six labels
        require(out[i] == one[i], "min 2: node " + String(i) + " has " + String(out[i]))
    kept = cut(labels, 3, 3, out)
    require(kept == 0, "min 3: kept " + String(kept))
    for i in range(6):  # small-loop: the six labels
        require(out[i] == -1, "min 3: node " + String(i) + " has " + String(out[i]))


def test_fit_two_blobs() raises:
    var n = 20
    var d = 2
    var x = List[Float32](length=n * d, fill=Float32(0))
    for i in range(n):  # small-loop: the fixture rows
        var r = i % 10
        x[i * d] = Float32(r) * Float32(0.125) + (Float32(100) if i >= 10 else Float32(0))
        x[i * d + 1] = Float32((r * r) % 7) * Float32(0.0625)
    for algo in range(2):  # small-loop: Louvain, then Leiden
        var labels = List[Int32](length=n, fill=-7)
        var indptr = List[Int32](length=n + 1, fill=-1)
        var request = PhenographRequest(Int(x.unsafe_ptr()), d, 3, 0, 0, 0, n, Int(indptr.unsafe_ptr()),
                                        Int(labels.unsafe_ptr()), False, XN_PH_LOUVAIN if algo == 0 else XN_PH_LEIDEN,
                                        True, 1.0, 1.0e-3, -1, 0, 0, 0)
        var got = phenograph_run(XnDriver(xn_native_v1), request)
        require(got.status == 0, "finite data refused")
        require(got.nnz > 0 and Int(indptr[n]) == got.nnz, "the graph's entry count")
        require(got.communities >= 2, "two blobs give two communities at least, got " + String(got.communities))
        for i in range(10):  # small-loop: blob pairs
            require(Int(labels[i]) >= 0 and Int(labels[i]) < got.communities, "label in range")
            for j in range(10, 20):
                require(labels[i] != labels[j], "a community spans the blobs: " + String(i) + ", " + String(j))
        _ = got^
        _ = request
        _ = labels^
        _ = indptr^
    _ = x^


def kernel_graph_of(ip: List[Int32], ix: List[Int32], dist: List[Float32], n: Int, prune: Bool, directed: Bool,
                    squared: Bool, mut indptr: List[Int32], mut cols: List[Int32], mut vals: List[Float32]) raises -> Int:
    """The `phenograph_graph` operation with its form and distance words; `dist` empty: the Jaccard weights."""
    var nnz = len(ix)
    indptr = List[Int32](length=n + 1, fill=-1)
    cols = List[Int32](length=max(2 * nnz, 1), fill=-1)
    vals = List[Float32](length=max(2 * nnz, 1), fill=-1)
    var info = List[Int32](length=1, fill=-1)
    _ = xn_request_run(XnDriver(xn_native_v1), xn_ph_graph_request(Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()),
        Int(indptr.unsafe_ptr()), Int(cols.unsafe_ptr()), Int(vals.unsafe_ptr()), Int(info.unsafe_ptr()), n, nnz,
        0, prune, directed, Int(dist.unsafe_ptr()) if len(dist) > 0 else 0, squared))
    var m = Int(info[0])
    _ = info^
    _ = len(dist)  # read by the operation through the address above
    return m


def near(got: Float32, want: Float64, what: String) raises:
    var gap = Float64(got) - want
    require(gap < 1.0e-6 and gap > -1.0e-6, what + ": got " + String(got) + ", expected " + String(want))


def test_gaussian_kernel_graph_hand_checked() raises:
    # Three points on a line at 0, 1 and 3 with one neighbor each: 0 -> 1 (distance 1), 1 -> 0 (1), 2 -> 1 (2).
    # phenograph's kernel at sigma 1: w(d) = exp(-d^2 / 2) / sqrt(2 pi):
    #   w(1) = 0.6065306597 * 0.3989422804 = 0.2419707245,  w(2) = 0.1353352832 * 0.3989422804 = 0.0539909665.
    var w1 = 0.2419707245
    var w2 = 0.0539909665
    var ip: List[Int32] = [0, 1, 2, 3]
    var ix: List[Int32] = [1, 0, 1]
    var dist: List[Float32] = [1.0, 1.0, 2.0]
    var indptr = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    # prune False: (W + W^T) / 2: the mutual edge 0-1 stays w(1); the one-sided 2 -> 1 is w(2) / 2 on both sides
    var m = kernel_graph_of(ip, ix, dist, 3, False, False, False, indptr, cols, vals)
    require(m == 4, "mean: " + String(m) + " entries, expected 4")
    near(weight(indptr, cols, vals, 0, 1), w1, "mean (0, 1)")
    near(weight(indptr, cols, vals, 1, 0), w1, "mean (1, 0)")
    near(weight(indptr, cols, vals, 1, 2), w2 * 0.5, "mean (1, 2)")
    near(weight(indptr, cols, vals, 2, 1), w2 * 0.5, "mean (2, 1)")
    require(weight(indptr, cols, vals, 0, 1) == weight(indptr, cols, vals, 1, 0), "mean: 0-1 is not symmetric")
    require(weight(indptr, cols, vals, 1, 2) == weight(indptr, cols, vals, 2, 1), "mean: 1-2 is not symmetric")
    # the same distances given squared: the same graph bit for bit
    var squares: List[Float32] = [1.0, 1.0, 4.0]
    var qi = List[Int32]()
    var qc = List[Int32]()
    var qv = List[Float32]()
    var qm = kernel_graph_of(ip, ix, squares, 3, False, False, True, qi, qc, qv)
    require(qm == m, "squared distances: " + String(qm) + " entries")
    for e in range(m):  # small-loop: the four entries
        require(qc[e] == cols[e] and qv[e] == vals[e], "squared distances: entry " + String(e))
    # prune True: the mutual edge only, at the product w(1)^2 = 0.0585498315
    var pm = kernel_graph_of(ip, ix, dist, 3, True, False, False, indptr, cols, vals)
    require(pm == 2, "product: " + String(pm) + " entries, expected 2")
    near(weight(indptr, cols, vals, 0, 1), w1 * w1, "product (0, 1)")
    near(weight(indptr, cols, vals, 1, 0), w1 * w1, "product (1, 0)")
    # directed: every row as it is, nothing halved, no mirror entry
    var dm = kernel_graph_of(ip, ix, dist, 3, False, True, False, indptr, cols, vals)
    require(dm == 3, "directed: " + String(dm) + " entries, expected 3")
    near(weight(indptr, cols, vals, 0, 1), w1, "directed (0, 1)")
    near(weight(indptr, cols, vals, 1, 0), w1, "directed (1, 0)")
    near(weight(indptr, cols, vals, 2, 1), w2, "directed (2, 1)")
    require(weight(indptr, cols, vals, 1, 2) == Float32(-1), "directed: the edge 2 -> 1 has no mirror entry")
    # a distance that is not a number is refused by name
    var bad: List[Float32] = [1.0, bitcast[DType.float32](UInt32(0x7FC00000)), 2.0]
    try:
        _ = kernel_graph_of(ip, ix, bad, 3, False, False, False, indptr, cols, vals)
        require(False, "a distance that is not a number was accepted")
    except error:
        require(String(error).find("is not a number") >= 0, "distance refusal: " + String(error))
    _ = ip^
    _ = ix^


def test_jaccard_directed_graph_hand_checked() raises:
    # test_jaccard_graph_hand_checked's lists, N0 = {1, 2}, N1 = {0, 2}, N2 = {0, 3}, N3 = {4, 5}, N4 = {3, 5},
    # N5 = {3, 4}, kept directed: row i holds its own edges with a shared neighbor, each at the Jaccard index 1/3
    # (nothing halved): 0 -> 1, 1 -> 0, 1 -> 2 and the six edges of the triangle 3-4-5; 0 -> 2, 2 -> 0 and 2 -> 3
    # share no neighbor and are dropped, so row 2 is empty and the one-sided edge 1 -> 2 has no mirror.
    var n = 6
    var ip: List[Int32] = [0, 2, 4, 6, 8, 10, 12]
    var ix: List[Int32] = [1, 2, 0, 2, 0, 3, 4, 5, 3, 5, 3, 4]
    var none = List[Float32]()
    var indptr = List[Int32]()
    var cols = List[Int32]()
    var vals = List[Float32]()
    var m = kernel_graph_of(ip, ix, none, n, False, True, False, indptr, cols, vals)
    require(m == 9, "directed Jaccard: " + String(m) + " entries, expected 9")
    var third = Float32(1) / Float32(3)
    require(weight(indptr, cols, vals, 0, 1) == third and weight(indptr, cols, vals, 1, 0) == third, "0 <-> 1 is 1/3")
    require(weight(indptr, cols, vals, 1, 2) == third, "1 -> 2 is 1/3, not halved")
    require(weight(indptr, cols, vals, 2, 1) == Float32(-1), "2 -> 1 is no edge of the directed graph")
    require(indptr[2] == indptr[3], "row 2 holds no edge")
    for a in range(3, 6):  # small-loop: the mutual triangle 3-4-5
        for b in range(3, 6):
            if a != b:
                require(weight(indptr, cols, vals, a, b) == third, "the triangle's edges are 1/3")
    _ = ip^
    _ = ix^


def test_directed_fit_hand_checked() raises:
    # Five points on a line at 0, 1, 4, 10, 11 with one neighbor each and their distances: 0 <-> 1 (1), 2 -> 1 (3),
    # 3 <-> 4 (1). Kernel weights w1 = w(1) = 0.2419707245 and w3 = w(3) = exp(-4.5) / sqrt(2 pi) = 0.0044318484.
    # Directed: m = 4 w1 + w3 = 0.9723147465. Node 2 only points INTO {0, 1}, which receives the share
    # (2 w1 + w3) / m of all weight, so joining gains (w3 / m) (1 - (2 w1 + w3) / m) = (w3 / m) (2 w1 / m) > 0:
    # the communities are {0, 1, 2} and {3, 4}. A = {0, 1, 2} holds weight a = 2 w1 + w3 with K_out = K_in = a,
    # B = {3, 4} holds b = 2 w1 with K_out = K_in = b: Q = a/m - (a/m)^2 + b/m - (b/m)^2 = 2 x (1 - x),
    # x = a / m = 0.5022790189: Q = 0.4999896121. Louvain reads the same edges on both ends (2 w1, w3, 2 w1):
    # the same two communities, and K_A / 2m = a / m again, so the same modularity. By size: [0 0 0 1 1].
    var n = 5
    var ip: List[Int32] = [0, 1, 2, 3, 4, 5]
    var ix: List[Int32] = [1, 0, 1, 4, 3]
    var dist: List[Float32] = [1.0, 1.0, 3.0, 1.0, 1.0]
    var want: List[Int32] = [0, 0, 0, 1, 1]
    for algo in range(2):  # small-loop: Louvain, then Leiden
        var labels = List[Int32](length=n, fill=-7)
        var indptr = List[Int32](length=n + 1, fill=-1)
        var request = PhenographRequest(0, 0, 0, Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()), 5, n,
                                        Int(indptr.unsafe_ptr()), Int(labels.unsafe_ptr()), False,
                                        XN_PH_LOUVAIN if algo == 0 else XN_PH_LEIDEN, True, 1.0, 1.0e-3, -1, 0, 0, 1)
        var got = phenograph_run(XnDriver(xn_native_v1), request, True, True, Int(dist.unsafe_ptr()))
        require(got.nnz == 5 and Int(indptr[n]) == 5, "the directed graph holds the five edges, got " + String(got.nnz))
        require(got.communities == 2, "two communities, got " + String(got.communities))
        for i in range(n):  # small-loop: the five labels
            require(labels[i] == want[i], "node " + String(i) + " has label " + String(labels[i]))
        var gap = got.quality - 0.4999896121
        require(gap < 1.0e-5 and gap > -1.0e-5, "quality " + String(got.quality) + ", expected 0.4999896")
        _ = got^
        _ = request
        _ = labels^
        _ = indptr^
    # jaccard=False on a neighbor graph without values is refused in words
    var labels = List[Int32](length=n, fill=-7)
    var indptr = List[Int32](length=n + 1, fill=-1)
    var request = PhenographRequest(0, 0, 0, Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()), 5, n, Int(indptr.unsafe_ptr()),
                                    Int(labels.unsafe_ptr()), False, XN_PH_LOUVAIN, True, 1.0, 1.0e-3, -1, 0, 0, 1)
    try:
        _ = phenograph_run(XnDriver(xn_native_v1), request, False, True, 0)
        require(False, "a neighbor graph without values was accepted under the Gaussian kernel")
    except error:
        require(String(error).find("stores no values") >= 0, "missing distances refusal: " + String(error))
    _ = request
    _ = labels^  # written through the request's addresses: named after its last use
    _ = indptr^
    _ = len(dist)
    _ = ip^
    _ = ix^


def leiden_directed(asym: Int, quality: Int, resolution: Float64, mut labels: List[Int32]) raises -> Float64:
    """Leiden on the four-node directed graph 0 <-> 1, 1 -> 2, 2 <-> 3 (unit weights, a CSR with no values)."""
    var ip: List[Int32] = [0, 1, 3, 4, 5]
    var ix: List[Int32] = [1, 0, 2, 3, 2]
    labels = List[Int32](length=4, fill=-7)
    var got = leiden_fit_run(XnDriver(xn_native_v1), LeidenRequest(True, Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()), 0,
        5, 0, Int(labels.unsafe_ptr()), 4, -1, quality, 0, resolution), 0, asym)
    _ = ip^
    _ = ix^
    return got.quality


def test_leiden_directed_qualities_hand_checked() raises:
    # A: 0 -> 1, 1 -> 0, 1 -> 2, 2 -> 3, 3 -> 2, every weight 1: m = 5, k_out = [1, 2, 1, 1], k_in = [1, 1, 2, 1].
    # Directed modularity sum_c (e_c / m - K_out K_in / m^2):
    #   {0, 1}, {2, 3}: (2/5 - 3 * 2 / 25) + (2/5 - 2 * 3 / 25) = 0.8 - 0.48 = 0.32  (the maximum: one community
    #   gives 1 - 25 / 25 = 0, {0}, {1, 2}, {3} gives 1/5 - 9/25 - 1/25 - 1/25 = -0.24)
    #   singletons: -(1 * 1 + 2 * 1 + 1 * 2 + 1 * 1) / 25 = -0.24; at resolution 5 every join loses (0 with 1:
    #   2/5 - 5 * 3/25 = -0.2; 1 with 2: 1/5 - 5 * 5/25 = -0.8), so the singletons stay: 5 * -0.24 = -1.2
    # The undirected reading of the same edges (0-1 and 2-3 at 2, 1-2 at 1; degrees 2, 3, 3, 2):
    #   {0, 1}, {2, 3}: 2 (2/5 - (5/10)^2) = 0.30
    var labels = List[Int32]()
    var pairs: List[Int32] = [0, 0, 1, 1]
    var q = leiden_directed(XN_ASYM_DIRECTED, 0, 1.0, labels)
    require(q > 0.32 - 1.0e-6 and q < 0.32 + 1.0e-6, "directed modularity " + String(q) + ", expected 0.32")
    for i in range(4):  # small-loop: the four labels
        require(labels[i] == pairs[i], "directed modularity: node " + String(i) + " has " + String(labels[i]))
    q = leiden_directed(XN_ASYM_DIRECTED, 0, 5.0, labels)
    require(q > -1.2 - 1.0e-5 and q < -1.2 + 1.0e-5, "directed modularity at resolution 5: " + String(q))
    for i in range(4):  # small-loop: the four labels
        require(Int(labels[i]) == i, "resolution 5: node " + String(i) + " has " + String(labels[i]))
    q = leiden_directed(XN_ASYM_SYMMETRISED, 0, 1.0, labels)
    require(q > 0.30 - 1.0e-6 and q < 0.30 + 1.0e-6, "undirected reading " + String(q) + ", expected 0.30")
    # CPM, directed: sum_c (e_c - res N_c^2) / m. At res 1/4: {0, 1}, {2, 3} gives (2 - 1) + (2 - 1) = 2 over 5 =
    # 0.4 (joining the pairs would change it by 1 - 2 * 1/4 * 2 * 2 = -1; a node prefers its partner, 2 - 1/2,
    # to the other side, 1 - 1/2)
    q = leiden_directed(XN_ASYM_DIRECTED, 1, 0.25, labels)
    require(q > 0.4 - 1.0e-6 and q < 0.4 + 1.0e-6, "directed CPM " + String(q) + ", expected 0.4")
    for i in range(4):  # small-loop: the four labels
        require(labels[i] == pairs[i], "directed CPM: node " + String(i) + " has " + String(labels[i]))
    # Significance, directed: sum_c n_c (n_c - 1) D(m_c / (n_c (n_c - 1)) || m / (n (n - 1))). {0, 1} holds 2 of its
    # 2 possible directed edges, the graph 5 of 12: 2 D(1 || 5/12) = 2 ln(12/5) each, 4 ln 2.4 = 3.5018749 in all
    q = leiden_directed(XN_ASYM_DIRECTED, 3, 1.0, labels)
    require(q > 3.5018749 - 1.0e-5 and q < 3.5018749 + 1.0e-5, "directed Significance " + String(q))
    for i in range(4):  # small-loop: the four labels
        require(labels[i] == pairs[i], "directed Significance: node " + String(i) + " has " + String(labels[i]))
    # RBER, directed: CPM at res p, p = 5 / 12 the density of the ordered pairs: {0, 1}, {2, 3} gives 2 (2 - 4 * 5/12)
    # over 5 = (2/3) / 5 = 0.1333333 (joining the pairs changes the sum by 1 - 8 * 5/12 = -7/3)
    q = leiden_directed(XN_ASYM_DIRECTED, 2, 1.0, labels)
    require(q > 0.1333333 - 1.0e-6 and q < 0.1333333 + 1.0e-6, "directed RBER " + String(q) + ", expected 0.1333333")
    for i in range(4):  # small-loop: the four labels
        require(labels[i] == pairs[i], "directed RBER: node " + String(i) + " has " + String(labels[i]))
    # Surprise, directed: m D(q || <q>), q = 4/5 inside, <q> = (2 + 2) / 12 = 1/3: 5 (0.8 ln 2.4 + 0.2 ln 0.3) =
    # 5 (0.7003750 - 0.2407946) = 2.2979021
    q = leiden_directed(XN_ASYM_DIRECTED, 4, 1.0, labels)
    require(q > 2.2979021 - 1.0e-5 and q < 2.2979021 + 1.0e-5, "directed Surprise " + String(q) + ", expected 2.2979")
    for i in range(4):  # small-loop: the four labels
        require(labels[i] == pairs[i], "directed Surprise: node " + String(i) + " has " + String(labels[i]))
    # with no word the asymmetric adjacency is refused, as before
    try:
        _ = leiden_directed(XN_ASYM_REFUSE, 0, 1.0, labels)
        require(False, "an asymmetric adjacency was accepted with no word")
    except error:
        require(String(error).find("must be symmetric") >= 0, "asymmetric refusal: " + String(error))


def test_leiden_symmetric_graph_read_both_ways() raises:
    # The symmetric adjacency 0 <-> 1, 2 <-> 3 with a self-loop on 0, every weight 1. As an undirected graph: three
    # edges, m = 3, degrees 3, 1, 1, 1 (the loop counts twice): {0, 1}, {2, 3} = (2/3 - (4/6)^2) + (1/3 - (2/6)^2) =
    # 4/9 = 0.4444444. As a directed graph: five edges, m = 5, k_out = k_in = [2, 1, 1, 1]: (3/5 - 9/25) + (2/5 - 4/25)
    # = 0.48. XN_ASYM_DIRECTED reads a symmetric adjacency as undirected, XN_ASYM_DIGRAPH reads any as directed.
    var ip: List[Int32] = [0, 2, 3, 4, 5]
    var ix: List[Int32] = [0, 1, 0, 3, 2]
    var pairs: List[Int32] = [0, 0, 1, 1]
    for which in range(2):  # small-loop: the two words
        var labels = List[Int32](length=4, fill=-7)
        var got = leiden_fit_run(XnDriver(xn_native_v1), LeidenRequest(True, Int(ip.unsafe_ptr()), Int(ix.unsafe_ptr()),
            0, 5, 0, Int(labels.unsafe_ptr()), 4, -1, 0, 0, 1.0), 0, XN_ASYM_DIRECTED if which == 0 else XN_ASYM_DIGRAPH)
        var want = 0.4444444444 if which == 0 else 0.48
        require(got.quality > want - 1.0e-6 and got.quality < want + 1.0e-6, "word " + String(which) + ": quality "
                + String(got.quality) + ", expected " + String(want))
        for i in range(4):  # small-loop: the four labels
            require(labels[i] == pairs[i], "word " + String(which) + ": node " + String(i) + " has " + String(labels[i]))
    _ = ip^
    _ = ix^


def test_fit_from_another_search() raises:
    # The five points of test_directed_fit_hand_checked, their neighbors and distances handed over as another metric's
    # search hands them (n x k lists, no offsets): the same directed graph, labels and quality.
    var n = 5
    var ix: List[Int32] = [1, 0, 1, 4, 3]
    var dist: List[Float32] = [1.0, 1.0, 3.0, 1.0, 1.0]
    var want: List[Int32] = [0, 0, 0, 1, 1]
    var labels = List[Int32](length=n, fill=-7)
    var indptr = List[Int32](length=n + 1, fill=-1)
    var request = PhenographRequest(0, 1, 1, 0, Int(ix.unsafe_ptr()), 5, n, Int(indptr.unsafe_ptr()),
                                    Int(labels.unsafe_ptr()), False, XN_PH_LEIDEN, True, 1.0, 1.0e-3, -1, 0, 0, 1)
    var got = phenograph_run(XnDriver(xn_native_v1), request, True, True, Int(dist.unsafe_ptr()), True)
    require(got.nnz == 5 and got.communities == 2, "entries " + String(got.nnz) + ", communities "
            + String(got.communities))
    for i in range(n):  # small-loop: the five labels
        require(labels[i] == want[i], "node " + String(i) + " has label " + String(labels[i]))
    require(got.quality > 0.4999796 and got.quality < 0.4999996, "quality " + String(got.quality))
    _ = got^
    _ = request
    _ = labels^  # written through the request's addresses: named after its last use
    _ = indptr^
    _ = len(dist)
    _ = ix^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
