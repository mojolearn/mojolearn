# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sample generators' defining properties on drawn data (lane w743; randstreams/datasets_run.mojo), each recomputed
here in float64 from the returned arrays: the formulas of the Friedman, Hastie, S-curve and swiss-roll rows, y = X w +
bias, data = code x dictionary with the stated number of nonzero words, the energy of a low-rank matrix, a symmetric
positive matrix, nested shells of equal size, one bicluster a row, the words and labels of a sample, a permutation that
keeps the class counts. The forced answers (a spread of 0 and the like) are verify's.

Host column (`# native-check: cpu`): the generators are host functions. Serial, a few hundred rows."""
from std.math import exp, sin, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from randstreams.datasets_run import (
    DS_FRIEDMAN1, DS_HASTIE, DS_S_CURVE, DS_SWISS_HOLE, DS_SWISS_ROLL, ds_b, ds_biclusters, ds_blobs,
    ds_classification, ds_f, ds_feature_order, ds_formula, ds_i, ds_low_rank, ds_multilabel, ds_quantiles,
    ds_regression, ds_sparse_codes, ds_sparse_spd, ds_spd, ds_starts,
)


def _near(a: Float64, b: Float64, tolerance: Float64, what: String) raises:
    require(abs(a - b) <= tolerance, what + ": " + String(a) + " against " + String(b))


def _formula[KIND: Int](n: Int, d: Int, mut x: List[Float32], mut y: List[Float32], seed: UInt64) raises:
    x = List[Float32](length=n * d, fill=Float32(0.0))
    y = List[Float32](length=n, fill=Float32(0.0))
    ds_formula[KIND](ds_f(Int(x.unsafe_ptr())), ds_f(Int(y.unsafe_ptr())), n, d, Float32(0.0), seed)


def test_formulas() raises:
    var n = 200
    var x = List[Float32]()
    var y = List[Float32]()
    _formula[DS_FRIEDMAN1](n, 6, x, y, 3)
    for i in range(n):
        var a = Float64(x[6 * i])
        var b = Float64(x[6 * i + 1])
        var c = Float64(x[6 * i + 2]) - 0.5
        var want = (10.0 * sin(3.141592653589793 * a * b) + 20.0 * c * c + 10.0 * Float64(x[6 * i + 3])
                    + 5.0 * Float64(x[6 * i + 4]))
        _near(Float64(y[i]), want, 1e-4, "make_friedman1")
        require(a >= 0.0 and a <= 1.0, "make_friedman1: a feature outside [0, 1]")
    _formula[DS_HASTIE](n, 10, x, y, 3)
    var above = 0
    for i in range(n):
        var squares = Float64(0.0)
        for j in range(10):
            squares += Float64(x[10 * i + j]) * Float64(x[10 * i + j])
        if abs(squares - 9.34) > 1e-4:
            require((y[i] == Float32(1.0)) == (squares > 9.34), "make_hastie_10_2: a class on the wrong side")
        above += 1 if y[i] > Float32(0.0) else 0
    # 9.34 is the median of the chi-square law of 10 degrees: 100 of 200, standard deviation 7.1
    require(above > 60 and above < 140, "make_hastie_10_2: " + String(above) + " of 200 in class 1")
    _formula[DS_S_CURVE](n, 3, x, y, 3)
    for i in range(n):
        var a = Float64(x[3 * i])
        var c = 1.0 - abs(Float64(x[3 * i + 2]))
        _near(a * a + c * c, 1.0, 1e-5, "make_s_curve: a point off the curve")
        _near(a, sin(Float64(y[i])), 1e-5, "make_s_curve: x against its position")
    _formula[DS_SWISS_ROLL](n, 3, x, y, 3)
    for i in range(n):
        var r = sqrt(Float64(x[3 * i]) * Float64(x[3 * i]) + Float64(x[3 * i + 2]) * Float64(x[3 * i + 2]))
        _near(r, Float64(y[i]), 1e-4, "make_swiss_roll: the radius against the position")
    _formula[DS_SWISS_HOLE](n, 3, x, y, 3)
    for i in range(n):
        var turn = Float64(y[i]) / 3.141592653589793 - 1.5
        var height = Float64(x[3 * i + 1]) / 7.0
        require(not (turn > 1.0001 and turn < 1.9999 and height > 1.0001 and height < 1.9999),
                "make_swiss_roll: a point in the hole")


def test_regression_is_linear() raises:
    var n = 60
    var d = 7
    for form in range(2):
        var x = List[Float32](length=n * d, fill=Float32(0.0))
        var y = List[Float32](length=2 * n, fill=Float32(0.0))
        var w = List[Float32](length=2 * d, fill=Float32(0.0))
        ds_regression(ds_f(Int(x.unsafe_ptr())), ds_f(Int(y.unsafe_ptr())), ds_f(Int(w.unsafe_ptr())), n, d, 3, 2,
                      Float32(2.0), 3 if form == 1 else -1, Float32(0.5), Float32(0.0), True, 11)
        for t in range(2):
            var used = 0
            for j in range(d):
                used += 1 if w[2 * j + t] != Float32(0.0) else 0
            require(used == 3, "make_regression: " + String(used) + " coefficients of 3")
            for i in range(n):
                var total = Float64(2.0)
                for j in range(d):
                    total += Float64(x[i * d + j]) * Float64(w[2 * j + t])
                _near(Float64(y[2 * i + t]), total, 1e-3, "make_regression: y against X w + bias")


def test_matrices() raises:
    var n = 30
    var d = 12
    var x = List[Float32](length=n * d, fill=Float32(0.0))
    ds_low_rank(ds_f(Int(x.unsafe_ptr())), n, d, 4, Float32(0.25), 5)
    var energy = Float64(0.0)
    for k in range(n * d):
        energy += Float64(x[k]) * Float64(x[k])
    var want = Float64(0.0)
    for k in range(d):
        var at = Float64(k) / 4.0
        var s = 0.75 * exp(-at * at) + 0.25 * exp(-0.1 * at)
        want += s * s
    _near(energy, want, 1e-4, "make_low_rank_matrix: the sum of the squared singular values")
    var p = List[Float32](length=d * d, fill=Float32(0.0))
    ds_spd(ds_f(Int(p.unsafe_ptr())), d, 5)
    _positive(p, d, "make_spd_matrix")
    var q = List[Float32](length=d * d, fill=Float32(0.0))
    ds_sparse_spd(ds_f(Int(q.unsafe_ptr())), d, 0.7, True, Float32(0.1), Float32(0.9), 5)
    _positive(q, d, "make_sparse_spd_matrix")
    var zeros = 0
    for i in range(d):
        require(q[i * d + i] == Float32(1.0), "make_sparse_spd_matrix: norm_diag leaves the diagonal 1")
        for j in range(d):
            zeros += 1 if q[i * d + j] == Float32(0.0) else 0
    require(zeros > 0, "make_sparse_spd_matrix: no zero at alpha 0.7")


def _positive(p: List[Float32], d: Int, name: String) raises:
    """Symmetric to the bit, and Cholesky's pivots positive in float64."""
    var a = List[Float64](length=d * d, fill=0.0)
    for i in range(d):
        for j in range(d):
            require(p[i * d + j] == p[j * d + i], name + ": not symmetric")
            a[i * d + j] = Float64(p[i * d + j])
    for k in range(d):
        require(a[k * d + k] > 0.0, name + ": pivot " + String(k) + " is " + String(a[k * d + k]))
        for i in range(k + 1, d):
            var f = a[i * d + k] / a[k * d + k]
            for j in range(k, d):
                a[i * d + j] -= f * a[k * d + j]


def test_sparse_codes() raises:
    var n = 20
    var atoms = 9
    var d = 5
    var y = List[Float32](length=n * d, fill=Float32(0.0))
    var a = List[Float32](length=atoms * d, fill=Float32(0.0))
    var c = List[Float32](length=n * atoms, fill=Float32(0.0))
    ds_sparse_codes(ds_f(Int(y.unsafe_ptr())), ds_f(Int(a.unsafe_ptr())), ds_f(Int(c.unsafe_ptr())), n, atoms, d, 3, 8)
    for k in range(atoms):
        var squares = Float64(0.0)
        for j in range(d):
            squares += Float64(a[k * d + j]) * Float64(a[k * d + j])
        _near(squares, 1.0, 1e-5, "make_sparse_coded_signal: an atom's length")
    for i in range(n):
        var used = 0
        for k in range(atoms):
            used += 1 if c[i * atoms + k] != Float32(0.0) else 0
        require(used == 3, "make_sparse_coded_signal: " + String(used) + " words of 3")
        for j in range(d):
            var total = Float64(0.0)
            for k in range(atoms):
                total += Float64(c[i * atoms + k]) * Float64(a[k * d + j])
            _near(Float64(y[i * d + j]), total, 1e-5, "make_sparse_coded_signal: data against code x dictionary")


def test_shells_and_blobs() raises:
    var n = 95
    var x = List[Float32](length=n * 3, fill=Float32(0.0))
    var y = List[Int64](length=n, fill=Int64(0))
    var mean: List[Float32] = [1.0, -2.0, 0.5]
    ds_quantiles(ds_f(Int(x.unsafe_ptr())), ds_i(Int(y.unsafe_ptr())), n, 3, 4, mean, Float32(4.0), True, 2)
    var nearest = List[Float64](length=4, fill=1e30)
    var farthest = List[Float64](length=4, fill=0.0)
    var counts = List[Int](length=4, fill=0)
    for i in range(n):
        var squares = Float64(0.0)
        for j in range(3):
            var v = Float64(x[3 * i + j]) - Float64(mean[j])
            squares += v * v
        var k = Int(y[i])
        counts[k] += 1
        nearest[k] = min(nearest[k], squares)
        farthest[k] = max(farthest[k], squares)
    require(counts[0] == 23 and counts[1] == 23 and counts[2] == 23 and counts[3] == 26,
            "make_gaussian_quantiles: the shells' sizes")
    for k in range(3):
        require(farthest[k] <= nearest[k + 1] + 1e-4, "make_gaussian_quantiles: shells " + String(k) + " overlap")
    # a blob's mean and spread: 4000 draws, the mean's standard deviation 0.5 / 63
    var rows = 4000
    var b = List[Float32](length=rows, fill=Float32(0.0))
    var z = List[Int64](length=rows, fill=Int64(0))
    var sizes: List[Int] = [rows]
    var center: List[Float32] = [3.0]
    var std: List[Float32] = [0.5]
    ds_blobs(ds_f(Int(b.unsafe_ptr())), ds_i(Int(z.unsafe_ptr())), rows, 1, ds_starts(sizes), center, std, True, 9)
    var total = Float64(0.0)
    var squares = Float64(0.0)
    for i in range(rows):
        total += Float64(b[i])
        squares += Float64(b[i]) * Float64(b[i])
    var average = total / Float64(rows)
    _near(average, 3.0, 0.05, "make_blobs: the mean")
    _near(sqrt(squares / Float64(rows) - average * average), 0.5, 0.04, "make_blobs: the spread")


def test_labels() raises:
    # the class counts survive the shuffle, and a seed gives the same rows twice, another seed others
    var n = 50
    var d = 6
    var sizes: List[Int] = [20, 10, 15, 5]
    var first = List[Float32]()
    for turn in range(3):
        var x = List[Float32](length=n * d, fill=Float32(0.0))
        var y = List[Int64](length=n, fill=Int64(0))
        var seed = UInt64(4) if turn < 2 else UInt64(5)
        ds_classification(ds_f(Int(x.unsafe_ptr())), ds_i(Int(y.unsafe_ptr())), n, d, 3, 1, 1, 2, 2, ds_starts(sizes),
                          Float32(0.0), Float32(1.0), True, List[Float32](), List[Float32](),
                          ds_feature_order(d, True, seed), True, seed)
        var ones = 0
        for i in range(n):
            ones += Int(y[i])
        require(ones == 15, "make_classification: " + String(ones) + " samples of class 1, not 10 + 5")
        if turn == 0:
            first = x.copy()
        else:
            var same = 0
            for k in range(n * d):
                same += 1 if x[k] == first[k] else 0
            require((same == n * d) == (turn == 1), "make_classification: one seed, one answer")
    var x = List[Float32](length=n * 7, fill=Float32(0.0))
    var labels = List[Int64](length=n * 4, fill=Int64(0))
    var prior = List[Float32](length=4, fill=Float32(0.0))
    var law = List[Float32](length=28, fill=Float32(0.0))
    ds_multilabel(ds_f(Int(x.unsafe_ptr())), ds_i(Int(labels.unsafe_ptr())), ds_f(Int(prior.unsafe_ptr())),
                  ds_f(Int(law.unsafe_ptr())), n, 7, 4, 2, 6, False, 4)
    var weight = Float64(0.0)
    for k in range(4):
        weight += Float64(prior[k])
        var column = Float64(0.0)
        for j in range(7):
            column += Float64(law[4 * j + k])
        _near(column, 1.0, 1e-5, "make_multilabel_classification: a class' word law")
    _near(weight, 1.0, 1e-5, "make_multilabel_classification: the class probabilities")
    for i in range(n):
        var held = 0
        for k in range(4):
            held += Int(labels[4 * i + k])
        require(held >= 1 and held <= 4, "make_multilabel_classification: " + String(held) + " labels")
        var words = Float32(0.0)
        for j in range(7):
            words += x[7 * i + j]
        require(words >= Float32(1.0), "make_multilabel_classification: a sample without a word")


def test_biclusters() raises:
    var n = 40
    var d = 30
    for board in range(2):
        var count = 6 if board == 1 else 3
        var x = List[Float32](length=n * d, fill=Float32(0.0))
        var r = List[UInt8](length=count * n, fill=UInt8(0))
        var c = List[UInt8](length=count * d, fill=UInt8(0))
        ds_biclusters(ds_f(Int(x.unsafe_ptr())), ds_b(Int(r.unsafe_ptr())), ds_b(Int(c.unsafe_ptr())), n, d, 3,
                      2 if board == 1 else 3, board == 1, Float32(0.0), Float32(10.0), Float32(100.0), True, 6)
        for i in range(n):
            for j in range(d):
                # the biclusters that hold (i, j): one of a checkerboard, at most one of the diagonal blocks
                var holds = 0
                for b in range(count):
                    holds += Int(r[b * n + i]) * Int(c[b * d + j])
                require(holds == 1 if board == 1 else holds <= 1, "biclusters: an entry in " + String(holds))
                require((x[i * d + j] != Float32(0.0)) == (holds == 1), "biclusters: a value outside its bicluster")
        for b in range(count):
            # every bicluster has one value
            var value = Float32(-1.0)
            for i in range(n):
                for j in range(d):
                    if r[b * n + i] == 1 and c[b * d + j] == 1:
                        if value < Float32(0.0):
                            value = x[i * d + j]
                        require(x[i * d + j] == value, "biclusters: two values in one bicluster")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
