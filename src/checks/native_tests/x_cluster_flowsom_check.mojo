# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FlowSOM (lane flowsom-1, 2026-11-29; x_cluster/flowsom.mojo over x_cluster/flowsom_bodies.mojo) on the host
column's ops (HostOps, the same bodies the device kernels run).

    the default radius: R's type-7 quantile of the grid distances, from the sizes, equals the quantile of the
        sorted fs_grid matrix (4 x 3) and the hand values of a 3 x 1 grid
    the batch update by hand: radius 0 is the k-means mean of each code's rows; radius 1 on a 2 x 1 map is the mean
        of every row
    one online step by hand: the drawn row moves its nearest code by alpha (x - c) and leaves the far one
    Prim's tree of four collinear codes: the order, the parents, the lengths and the hop distances
    the consensus of two separated groups of codes: 1 inside a group, 0 across, 1 on the diagonal
    the PCA grid of rows on a line: the codes lie on the line, symmetric about the mean
    a full FlowSOM fit on three planted blobs: every blob is one metacluster, and a second fit gives the same words
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require
from x_cluster.host.host_ops import HostOps
from x_cluster.bodies import LINK_AVERAGE
from x_cluster.flowsom import SomParams, MetaParams, fs_grid_quantile, flowsom_fit, flowsom_som
from x_cluster.flowsom_bodies import FS_EUCLIDEAN, fs_draw, fs_sums_words
from x_cluster.flowsom_api import FLOWSOM_INIT_SAMPLE, FLOWSOM_INIT_PCA


def test_default_radius() raises:
    # 3 x 1: the nine distances 0,0,0,1,1,1,1,2,2; type 7 at 0.8: h = 6.4 -> 1 + 0.4 * (2 - 1)
    require(abs(fs_grid_quantile(3, 1, 0.8) - 1.4) < 1e-12, "3 x 1 quantile 0.8")
    require(fs_grid_quantile(3, 1, 0.67) == 1.0, "3 x 1 quantile 0.67")
    require(fs_grid_quantile(2, 2, 0.67) == 1.0, "2 x 2 quantile 0.67")
    # 4 x 3 against the sorted matrix
    var ops = HostOps()
    var m = 12
    var g = ops.zeros(m * m)
    ops.fs_grid(4, m, g)
    var words = ops.get(g, m * m)
    var vals = List[Float64]()
    for i in range(m * m):  # small-loop: the 144 grid distances
        vals.append(Float64(words[i]))
    for i in range(1, len(vals)):  # small-loop: insertion sort of 144 values
        var v = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > v:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = v
    var h = Float64(m * m - 1) * 0.67
    var lo = Int(h)
    var q = vals[lo] + (h - Float64(lo)) * (vals[lo + 1] - vals[lo])
    require(abs(fs_grid_quantile(4, 3, 0.67) - q) < 1e-12, "4 x 3 quantile " + String(fs_grid_quantile(4, 3, 0.67))
            + " vs " + String(q))
    # unit 5 is (1, 1), unit 11 is (3, 2): chebyshev 2
    require(words[5 * m + 11] == Float32(2), "grid distance of units 5 and 11")


def test_batch_update_by_hand() raises:
    var ops = HostOps()
    var x: List[Float32] = [0.0, 2.0, 8.0, 10.0]
    var c: List[Float32] = [1.5, 9.5]
    var xs = ops.put(x)
    var cs = ops.put(c)
    var nh = ops.zeros(4)
    ops.fs_grid(2, 2, nh)
    var labels = ops.zeros_i(4)
    var dist = ops.zeros(4)
    ops.fs_assign(xs, 4, 1, cs, 2, FS_EUCLIDEAN, labels, dist, True)
    var lab = ops.get_i(labels, 4)
    require(lab[0] == 0 and lab[1] == 0 and lab[2] == 1 and lab[3] == 1, "nearest codes")
    var dd = ops.get(dist, 4)
    require(dd[0] == Float32(1.5) and dd[3] == Float32(0.5), "reported euclidean distances")
    var sums = ops.zeros(2 * 2)
    var parts = ops.empty(fs_sums_words(4, 2, 1))
    ops.fs_code_sums(xs, 4, 1, labels, 2, sums, parts)
    var sw = ops.get(sums, 4)
    require(sw[0] == Float32(2) and sw[1] == Float32(2) and sw[2] == Float32(18) and sw[3] == Float32(2), "code sums")
    ops.fs_batch(sums, 2, 1, nh, Float32(0), False, cs)
    var c0 = ops.get(cs, 2)
    require(c0[0] == Float32(1) and c0[1] == Float32(9), "radius 0: the k-means means")
    ops.fs_batch(sums, 2, 1, nh, Float32(1), False, cs)
    var c1 = ops.get(cs, 2)
    require(c1[0] == Float32(5) and c1[1] == Float32(5), "radius 1: the mean of every row")


def test_online_step_by_hand() raises:
    var ops = HostOps()
    var x: List[Float32] = [0.0, 10.0]
    var c: List[Float32] = [1.0, 9.0]
    var xs = ops.put(x)
    var cs = ops.put(c)
    var nh = ops.zeros(4)
    ops.fs_grid(2, 2, nh)
    var seed = UInt64(11)
    var i = fs_draw(seed, 0, 2)
    # one step of niter 1: alpha 0.5, radius 0 (only the nearest code moves)
    ops.fs_online(xs, 2, 1, cs, 2, nh, FS_EUCLIDEAN, False, 0, 1, 1, seed, Float32(0.5), Float32(0.5), Float32(0),
                  Float32(0))
    var got = ops.get(cs, 2)
    if i == 0:
        require(got[0] == Float32(0.5) and got[1] == Float32(9), "row 0 moves code 0 halfway")
    else:
        require(got[0] == Float32(1) and got[1] == Float32(9.5), "row 1 moves code 1 halfway")


def test_tree_of_collinear_codes() raises:
    var ops = HostOps()
    var c: List[Float32] = [0.0, 1.0, 3.0, 6.0]
    var cs = ops.put(c)
    var parent = ops.zeros_i(4)
    var order = ops.zeros_i(4)
    var key = ops.zeros(4)
    var intree = ops.zeros_i(4)
    ops.fs_mst(cs, 4, 1, parent, order, key, intree)
    var po = ops.get_i(order, 4)
    var pp = ops.get_i(parent, 4)
    var pk = ops.get(key, 4)
    for v in range(4):  # small-loop: the four nodes
        require(Int(po[v]) == v, "order " + String(v))
        require(Int(pp[v]) == v - 1, "parent " + String(v))
    require(pk[1] == Float32(1) and pk[2] == Float32(4) and pk[3] == Float32(9), "squared edge lengths")
    var depth = ops.zeros_i(4)
    var hops = ops.zeros(16)
    ops.fs_hops(parent, 4, depth, hops)
    var hw = ops.get(hops, 16)
    for u in range(4):  # small-loop: the 4 x 4 hops
        for v in range(4):
            require(hw[u * 4 + v] == Float32(abs(u - v)), "hops " + String(u) + " " + String(v))


def test_consensus_of_two_groups() raises:
    var ops = HostOps()
    var c: List[Float32] = [0.0, 0.1, 0.2, 10.0, 10.1, 10.2]
    var cs = ops.put(c)
    var cons = ops.zeros(36)
    var dist = ops.zeros(36)
    ops.fs_consensus(cs, 6, 1, 10, 5, 2, LINK_AVERAGE, UInt64(3), cons, dist)
    var cw = ops.get(cons, 36)
    var dw = ops.get(dist, 36)
    for u in range(6):  # small-loop: the 6 x 6 consensus
        for v in range(6):
            var same = (u < 3) == (v < 3)
            var want = Float32(1) if same else Float32(0)
            require(cw[u * 6 + v] == want, "consensus " + String(u) + " " + String(v) + " = " + String(cw[u * 6 + v]))
            require(dw[u * 6 + v] == Float32(1) - want, "distance " + String(u) + " " + String(v))


def test_pca_grid_on_a_line() raises:
    # rows t (1, 1) for t = -2 .. 2 (repeated): the mean 0, the first axis (1, 1) / sqrt 2, the second none
    var ops = HostOps()
    var x = List[Float32]()
    for r in range(40):  # small-loop: the fixture rows
        var t = Float32(r % 5 - 2)
        x.append(t)
        x.append(t)
    var p = SomParams(40, 2, 3, 1, 1, 1, FS_EUCLIDEAN, False, False, FLOWSOM_INIT_PCA, UInt64(0), False, False,
                      0.05, 0.01, 0.0, 0.0, 0)  # history 0: none (store_history off)
    # rlen 1 with radius 0: one batch epoch; read the initial codes through a zero-epoch-like check instead: the
    # codes stay on the line after the k-means step too (every row and code is on it)
    var res = flowsom_som(ops, x, List[Float32](), List[Float32](), p)
    for u in range(3):  # small-loop: the three codes
        require(abs(res.codes[2 * u] - res.codes[2 * u + 1]) < Float32(1e-5), "code " + String(u) + " off the line")
    require(abs(res.codes[0] + res.codes[4]) < Float32(1e-4), "codes symmetric about the mean")


def _blobs() -> List[Float32]:
    var x = List[Float32]()
    for r in range(300):  # small-loop: three planted blobs of 100 rows
        var b = r % 3
        var jx = Float32((r * 37) % 17) / Float32(17) - Float32(0.5)
        var jy = Float32((r * 53) % 19) / Float32(19) - Float32(0.5)
        x.append(Float32(8 * b) + Float32(0.4) * jx)
        x.append(Float32(-6 * b) + Float32(0.4) * jy)
    return x^


def test_flowsom_three_blobs() raises:
    var x = _blobs()
    var p = SomParams(300, 2, 4, 4, 5, 1, FS_EUCLIDEAN, False, False, FLOWSOM_INIT_SAMPLE, UInt64(7), True, False,
                      0.05, 0.01, -1.0, 0.0, 0)  # history 0: none (store_history off)
    var q = MetaParams(3, 3, 20, 14, LINK_AVERAGE, UInt64(7))
    var ops = HostOps()
    var res = flowsom_fit(ops, x, List[Float32](), List[Float32](), p, q)
    require(len(res.meta_labels) == 300 and len(res.meta) == 16, "result sizes")
    for b in range(3):  # small-loop: each blob one metacluster
        var first = res.meta_labels[b]
        for r in range(b, 300, 3):
            require(res.meta_labels[r] == first, "blob " + String(b) + " split at row " + String(r))
    require(res.meta_labels[0] != res.meta_labels[1] and res.meta_labels[1] != res.meta_labels[2]
            and res.meta_labels[0] != res.meta_labels[2], "blobs merged")
    require(len(res.order) == 16 and Int(res.order[0]) == 0 and Int(res.parent[0]) == -1, "the tree's root")
    var ops2 = HostOps()
    var again = flowsom_fit(ops2, x, List[Float32](), List[Float32](), p, q)
    for i in range(len(res.codes)):  # small-loop: the same words
        require(again.codes[i] == res.codes[i], "a second fit differs at code word " + String(i))
    for i in range(256):  # small-loop: the same consensus
        require(again.consensus[i] == res.consensus[i], "a second fit differs at consensus word " + String(i))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
