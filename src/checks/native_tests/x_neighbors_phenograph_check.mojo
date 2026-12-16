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

Nothing is read from a fixture pack: every input is written here.
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.graph_fit_run import PhenographRequest, PhenographOutcome, phenograph_run
from neighbors.neighbors_graph_run import XN_PH_LOUVAIN, XN_PH_LEIDEN, xn_ph_graph_request, xn_ph_cut_request
from neighbors.xn_request_run import xn_request_run
from x_neighbors.native_descriptor_host import xn_native_v1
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


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
