# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Fingerprint similarity (lane chem-graph-1, 2026-11-29) through the door's RUN (neighbors/fp_run.mojo
`fp_pairs_run`, `fp_knn_run`, `fp_radius_run`; x_neighbors/fp_items.mojo) on the host x_neighbors image.

    Tanimoto, hand-checked: 0xF0 against 0xCC shares 2 of 6 set bits (1/3, distance 2/3); two empty rows give
    similarity 1 and distance 0; X against itself has a unit diagonal
    Tanimoto against a brute force over single bits on rows of 40, 36 and 37 bytes (the 8-byte, 4-byte and
    single-byte popcount words): every cell equal bit for bit to one float32 division of the exact counts
    MinMax, hand-checked: [1, 2, 0] against [2, 1, 1] is 2 / 5; a negative count is refused by name
    k-nearest: 3 queries against 700 rows (several index chunks and their merge) and 60 rows against themselves
    (self left out) equal a brute-force sort of the distance matrix by (distance, index), ties planted
    radius: the CSR equals the distance matrix filtered at the radius, columns ascending, self left out
    the refusals of n_neighbors, the metric name and the widths
    the estimators' route (lane chem-graph-3): metric codes, the fitted k-NN query, the RadiusNeighbors
    query in its three steps against `fp_radius_run`, the query admission

Nothing is read from a fixture pack: every fingerprint is generated here by a fixed integer recurrence.
"""
from neighbors.neighbors_native_driver import XnDriver
from neighbors.fp_run import (
    FpRows, FpRadiusOutcome, fp_pairs_run, fp_knn_run, fp_radius_run, fp_metric_word, fp_neighbors_check,
    fp_width_check, KNN_DIST_FP_TANIMOTO, KNN_DIST_FP_MINMAX, fp_knn_metric_code, fp_knn_metric_word,
    fp_knn_fitted_run, fp_query_admit_run, fp_radius_request_check, fp_radius_count_run, fp_radius_emit_run,
    fp_pairs_fitted_run,
)
from x_neighbors.fp_items import FP_TANIMOTO, FP_MINMAX
from x_neighbors.native_descriptor_host import xn_native_v1
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require


def _bytes(n: Int, nb: Int, seed: UInt64, sparse: Int) -> List[UInt8]:
    """n rows of nb packed bytes from a fixed LCG; each byte keeps the bits of
    `sparse` ANDed draws, so about 1 / 2^sparse of the bits are set."""
    var out = List[UInt8](length=max(n * nb, 1), fill=UInt8(0))
    var s = seed
    for e in range(n * nb):  # small-loop: the fixture's bytes
        var v = UInt8(0xFF)
        for _ in range(sparse):  # small-loop: the draws ANDed into one byte
            s = s * 6364136223846793005 + 1442695040888963407
            v = v & UInt8(Int((s >> 33) & 0xFF))
        out[e] = v
    return out^


def _popc(b: UInt8) -> Int:
    var c = 0
    for k in range(8):  # small-loop: the bits of one byte
        if (b >> UInt8(k)) & 1 == 1:
            c += 1
    return c


def _oracle(x: List[UInt8], i: Int, y: List[UInt8], j: Int, nb: Int, dist: Bool) -> Float32:
    """One cell from single bits: the exact counts, one float32 division."""
    var inter = 0
    var uni = 0
    for w in range(nb):  # small-loop: the row's bytes
        inter += _popc(x[i * nb + w] & y[j * nb + w])
        uni += _popc(x[i * nb + w] | y[j * nb + w])
    if uni == 0:
        return Float32(0) if dist else Float32(1)
    var num = uni - inter if dist else inter
    return Float32(num) / Float32(uni)


def _pairs(x: List[UInt8], y: List[UInt8], n: Int, m: Int, nb: Int, dist: Bool) raises -> List[Float32]:
    var res = List[Float32](length=n * m, fill=Float32(-1))
    fp_pairs_run(XnDriver(xn_native_v1), FpRows(Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), n, m, nb, FP_TANIMOTO),
                 Int(res.unsafe_ptr()), dist, "check")
    return res^


def test_tanimoto_hand_checked() raises:
    var x: List[UInt8] = [0xF0, 0x00]
    var y: List[UInt8] = [0xCC, 0x00]
    var s = _pairs(x, y, 2, 2, 1, False)
    require(s[0] == Float32(1) / Float32(3), "0xF0 vs 0xCC: " + String(s[0]))
    require(s[3] == Float32(1), "two empty rows: similarity " + String(s[3]))
    require(s[1] == Float32(0) and s[2] == Float32(0), "a set row against an empty one: " + String(s[1]))
    var d = _pairs(x, y, 2, 2, 1, True)
    require(d[0] == Float32(4) / Float32(6), "0xF0 vs 0xCC distance: " + String(d[0]))
    require(d[3] == Float32(0), "two empty rows: distance " + String(d[3]))
    var self_s = _pairs(x, x, 2, 2, 1, False)
    require(self_s[0] == Float32(1) and self_s[3] == Float32(1), "the diagonal of X against itself")


def test_tanimoto_against_bits() raises:
    var widths: List[Int] = [40, 36, 37]
    for w in range(3):  # small-loop: the three popcount words
        var nb = widths[w]
        var x = _bytes(23, nb, UInt64(11 + w), 2)
        var y = _bytes(31, nb, UInt64(97 + w), 2)
        for di in range(2):  # small-loop: similarity, then distance
            var got = _pairs(x, y, 23, 31, nb, di == 1)
            for i in range(23):  # small-loop: the matrix rows
                for j in range(31):
                    var want = _oracle(x, i, y, j, nb, di == 1)
                    require(got[i * 31 + j] == want, "width " + String(nb) + " cell (" + String(i) + ", "
                            + String(j) + "): " + String(got[i * 31 + j]) + " expected " + String(want))


def test_minmax() raises:
    var x: List[Float32] = [1, 2, 0, 0, 0, 0]
    var y: List[Float32] = [2, 1, 1]
    var res = List[Float32](length=2, fill=Float32(-1))
    fp_pairs_run(XnDriver(xn_native_v1), FpRows(Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), 2, 1, 3, FP_MINMAX),
                 Int(res.unsafe_ptr()), False, "check")
    require(res[0] == Float32(2) / Float32(5), "minmax [1,2,0] vs [2,1,1]: " + String(res[0]))
    require(res[1] == Float32(0), "minmax zeros vs [2,1,1]: " + String(res[1]))
    var bad: List[Float32] = [1, -1, 0]
    var refused = False
    try:
        fp_pairs_run(XnDriver(xn_native_v1), FpRows(Int(bad.unsafe_ptr()), Int(y.unsafe_ptr()), 1, 1, 3, FP_MINMAX),
                     Int(res.unsafe_ptr()), False, "check")
    except error:
        refused = String(error).find("finite non-negative counts") >= 0
    require(refused, "a negative count was not refused")
    # FpRows and the outputs carry addresses: each buffer stays alive past the calls that read it
    _ = x^
    _ = y^
    _ = bad^
    _ = res^


def _brute_knn(dm: List[Float32], n: Int, m: Int, k: Int, exclude: Bool,
               mut dist: List[Float32], mut idx: List[Int32]):
    """The k smallest (distance, index) pairs per row by selection."""
    dist = List[Float32](length=n * k, fill=Float32(0))
    idx = List[Int32](length=n * k, fill=Int32(-1))
    for r in range(n):  # small-loop: the oracle's rows
        var taken = List[Bool](length=m, fill=False)
        for s in range(k):  # small-loop: the k picks
            var best = -1
            for j in range(m):  # small-loop: one row of the matrix
                if taken[j] or (exclude and j == r):
                    continue
                if best < 0 or dm[r * m + j] < dm[r * m + best]:
                    best = j
            taken[best] = True
            dist[r * k + s] = dm[r * m + best]
            idx[r * k + s] = Int32(best)


def _knn_case(x: List[UInt8], y: List[UInt8], n: Int, m: Int, nb: Int, k: Int, exclude: Bool) raises:
    var dm = _pairs(x, y, n, m, nb, True)
    var want_d = List[Float32]()
    var want_i = List[Int32]()
    _brute_knn(dm, n, m, k, exclude, want_d, want_i)
    var got_d = List[Float32](length=n * k, fill=Float32(-1))
    var got_i = List[Int32](length=n * k, fill=Int32(-2))
    fp_knn_run(XnDriver(xn_native_v1), FpRows(Int(x.unsafe_ptr()), Int(y.unsafe_ptr()), n, m, nb, FP_TANIMOTO),
               Int(got_d.unsafe_ptr()), Int(got_i.unsafe_ptr()), k, exclude, "check")
    for e in range(n * k):  # small-loop: every slot
        require(got_i[e] == want_i[e] and got_d[e] == want_d[e], "knn slot " + String(e) + ": ("
                + String(got_d[e]) + ", " + String(got_i[e]) + ") expected (" + String(want_d[e]) + ", "
                + String(want_i[e]) + ")")


def test_knn_chunks_and_self() raises:
    var lib = _bytes(700, 16, UInt64(5), 3)
    # ties: rows 100 and 400 equal, so a query that reaches them lists 100 first
    for w in range(16):  # small-loop: one row's bytes
        lib[400 * 16 + w] = lib[100 * 16 + w]
    var q = _bytes(3, 16, UInt64(7), 3)
    for w in range(16):  # small-loop: query 0 is library row 100
        q[w] = lib[100 * 16 + w]
    _knn_case(q, lib, 3, 700, 16, 9, False)
    var x = _bytes(60, 16, UInt64(9), 2)
    _knn_case(x, x, 60, 60, 16, 5, True)


def test_radius() raises:
    var x = _bytes(50, 8, UInt64(3), 2)
    var radius = Float64(0.7)
    var dm = _pairs(x, x, 50, 50, 8, True)
    var indptr = List[Int32](length=51, fill=Int32(-1))
    var got = fp_radius_run(XnDriver(xn_native_v1), FpRows(Int(x.unsafe_ptr()), Int(x.unsafe_ptr()), 50, 50, 8,
                                                           FP_TANIMOTO), Int(indptr.unsafe_ptr()), radius, True,
                            "check")
    var at = 0
    for r in range(50):  # small-loop: the oracle's rows
        require(Int(indptr[r]) == at, "radius indptr[" + String(r) + "] = " + String(indptr[r]))
        for j in range(50):  # small-loop: one row of the matrix
            if j == r or not (dm[r * 50 + j] <= Float32(radius)):
                continue
            require(Int(got.indices[at]) == j and got.data[at] == dm[r * 50 + j],
                    "radius entry " + String(at) + " of row " + String(r))
            at += 1
    require(Int(indptr[50]) == at and got.nnz == at, "radius total " + String(got.nnz) + " expected " + String(at))
    _ = x^


def test_refusals() raises:
    var refused = 0
    try:
        _ = fp_metric_word("dice", "check")
    except error:
        refused += 1 if String(error).find("'tanimoto', 'minmax'") >= 0 else 0
    try:
        fp_neighbors_check("check", 0, 5)
    except error:
        refused += 1 if String(error).find("n_neighbors > 0") >= 0 else 0
    try:
        fp_neighbors_check("check", 6, 5)
    except error:
        refused += 1 if String(error).find("n_neighbors <= n_samples_fit") >= 0 else 0
    try:
        fp_width_check("check", 32, 16)
    except error:
        refused += 1 if String(error).find("same fingerprint length") >= 0 else 0
    require(refused == 4, "refusals: " + String(refused) + " of 4")
    require(fp_metric_word("jaccard", "check") == FP_TANIMOTO, "'jaccard' is 'tanimoto'")


def test_estimator_route() raises:
    """Lane chem-graph-3: the RUN the estimators call. The metric codes; the fitted k-NN query
    (`fp_knn_fitted_run`) equals `fp_knn_run` without self-exclusion; the RadiusNeighbors query (refusals,
    query admission, counting pass, emit straight into caller storage) equals `fp_radius_run` with self
    kept; the query admission checks MinMax queries but never the fitted rows again."""
    require(fp_knn_metric_code("tanimoto") == KNN_DIST_FP_TANIMOTO and fp_knn_metric_code("jaccard")
            == KNN_DIST_FP_TANIMOTO and fp_knn_metric_code("minmax") == KNN_DIST_FP_MINMAX
            and fp_knn_metric_code("euclidean") == -1, "k-NN fingerprint metric codes")
    require(fp_knn_metric_word(KNN_DIST_FP_MINMAX) == FP_MINMAX and fp_knn_metric_word(KNN_DIST_FP_TANIMOTO)
            == FP_TANIMOTO, "k-NN fingerprint metric words")
    var drv = XnDriver(xn_native_v1)
    var lib = _bytes(300, 16, UInt64(41), 2)
    var q = _bytes(7, 16, UInt64(43), 2)
    var rows = FpRows(Int(q.unsafe_ptr()), Int(lib.unsafe_ptr()), 7, 300, 16, FP_TANIMOTO)
    var k = 6
    var a_d = List[Float32](length=7 * k, fill=Float32(-1))
    var a_i = List[Int32](length=7 * k, fill=Int32(-2))
    var b_d = List[Float32](length=7 * k, fill=Float32(-1))
    var b_i = List[Int32](length=7 * k, fill=Int32(-2))
    fp_knn_run(drv, rows, Int(a_d.unsafe_ptr()), Int(a_i.unsafe_ptr()), k, False, "check")
    fp_knn_fitted_run(drv, rows, Int(b_d.unsafe_ptr()), Int(b_i.unsafe_ptr()), k, "check")
    for e in range(7 * k):  # small-loop: every slot
        require(a_i[e] == b_i[e] and a_d[e] == b_d[e], "fitted k-NN slot " + String(e))
    # the SVM cross-kernel (fp_pairs_fitted_run) is fp_pairs_run's similarity matrix, cell for cell
    var s1 = List[Float32](length=7 * 300, fill=Float32(-1))
    var s2 = List[Float32](length=7 * 300, fill=Float32(-2))
    fp_pairs_run(drv, rows, Int(s1.unsafe_ptr()), False, "check")
    fp_pairs_fitted_run(drv, rows, Int(s2.unsafe_ptr()), False, "check")
    for e in range(7 * 300):  # small-loop: every cell
        require(s1[e] == s2[e], "fitted pairs cell " + String(e))
    var radius = Float64(0.75)
    var p1 = List[Int32](length=8, fill=Int32(-1))
    var whole = fp_radius_run(drv, rows, Int(p1.unsafe_ptr()), radius, False, "check")
    var p2 = List[Int32](length=8, fill=Int32(-1))
    fp_radius_request_check("check", rows, radius)
    fp_query_admit_run(drv, rows, "check")
    var plan = fp_radius_count_run(drv, rows, Int(p2.unsafe_ptr()), radius, False)
    require(plan.nnz == whole.nnz and plan.nnz > 0, "radius counts " + String(plan.nnz) + " vs " + String(whole.nnz))
    var ids = List[Int32](length=plan.nnz, fill=Int32(-1))
    var dist = List[Float32](length=plan.nnz, fill=Float32(-1))
    fp_radius_emit_run(drv, rows, plan, Int(ids.unsafe_ptr()), Int(dist.unsafe_ptr()))
    for r in range(8):  # small-loop: the row offsets
        require(p1[r] == p2[r], "radius indptr " + String(r))
    for e in range(plan.nnz):  # small-loop: every entry
        require(ids[e] == whole.indices[e] and dist[e] == whole.data[e], "radius entry " + String(e))
    _ = plan^
    # the query admission: a negative MinMax query is refused; the fitted rows as queries are not re-read
    var counts: List[Float32] = [1, 2, 0, -1, 0, 0]
    var good: List[Float32] = [1, 2, 0]
    var refused = False
    try:
        fp_query_admit_run(drv, FpRows(Int(counts.unsafe_ptr()), Int(good.unsafe_ptr()), 2, 1, 3, FP_MINMAX), "check")
    except error:
        refused = String(error).find("finite non-negative counts") >= 0
    require(refused, "a negative MinMax query count was not refused")
    fp_query_admit_run(drv, FpRows(Int(counts.unsafe_ptr()), Int(counts.unsafe_ptr()), 2, 2, 3, FP_MINMAX), "check")
    var size_refused = False
    try:
        fp_radius_request_check("check", rows, Float64(-0.5))
    except error:
        size_refused = String(error).find("radius") >= 0
    require(size_refused, "a negative radius was not refused")
    # rows (FpRows) holds the addresses of q and lib through the last call above
    _ = q^
    _ = lib^
    _ = counts^
    _ = good^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
