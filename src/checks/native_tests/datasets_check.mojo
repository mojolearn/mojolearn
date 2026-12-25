# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The sample generators' defining properties on drawn data (lane w743, both columns since audit w743a;
randstreams/datasets_run.mojo), each recomputed here in float64 from the returned arrays: the formulas of the Friedman,
Hastie, S-curve and swiss-roll rows, y = X w + bias, data = code x dictionary with the stated number of nonzero words,
the energy of a low-rank matrix, a symmetric positive matrix, nested shells of equal size, one bicluster a row, the
words and labels of a sample, a permutation that keeps the class counts, the CSR form of a dense answer. The forced
answers (a spread of 0 and the like) are verify's.

A CPU build checks the host column, a GPU build the device column and, word for word, the host column against it
(`test_the_columns_agree`). A few hundred rows."""
from std.math import exp, sin, sqrt
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require
from randstreams.datasets_cells import (
    ClassPlan, DS_FRIEDMAN1, DS_HASTIE, DS_S_CURVE, DS_SWISS_HOLE, DS_SWISS_ROLL,
)
from randstreams.datasets_column import DS_RAN_DEVICE, DS_RAN_HOST, DsAnswer, DsColumn, DsWords, ds_kept
from randstreams.datasets_device import DsDevice
from randstreams.datasets_host import DsHost
from randstreams.datasets_run import (
    ds_biclusters, ds_blobs, ds_class_prior, ds_classification, ds_formula, ds_label_count_law, ds_low_rank,
    ds_multilabel, ds_quantiles, ds_regression, ds_rings, ds_sparse_codes, ds_sparse_spd, ds_spd, ds_starts, ds_surface,
)


def _near(a: Float64, b: Float64, tolerance: Float64, what: String) raises:
    require(abs(a - b) <= tolerance, what + ": " + String(a) + " against " + String(b))


def _to(x: List[Float32]) -> DsWords:
    """A list as a float32 answer; its owner names it after the generator."""
    return DsWords(Int(x.unsafe_ptr()), len(x))


def _to_l(y: List[Int64]) -> DsWords:
    return DsWords(Int(y.unsafe_ptr()), len(y))


def _finish[C: DsColumn](mut c: C) raises:
    var ran = c.finish()
    require(ran == (DS_RAN_HOST if CPU_COLUMN_BUILD else DS_RAN_DEVICE), "a generator ran on the other column")


def _formula[C: DsColumn, KIND: Int](n: Int, d: Int, mut x: List[Float32], mut y: List[Float32], seed: UInt64) raises:
    x = List[Float32](length=n * d, fill=Float32(0.0))
    y = List[Float32](length=n, fill=Float32(0.0))
    var answer = DsAnswer(_to(x))
    answer.y = _to(y)
    comptime if KIND >= DS_S_CURVE:
        var c = ds_surface[C, KIND](answer, n, Float32(0.0), seed)
        _finish(c)
    else:
        var c = ds_formula[C, KIND](answer, n, d, Float32(0.0), seed)
        _finish(c)
    _ = len(x) + len(y)


def _formulas[C: DsColumn]() raises:
    var n = 200
    var x = List[Float32]()
    var y = List[Float32]()
    _formula[C, DS_FRIEDMAN1](n, 6, x, y, 3)
    for i in range(n):
        var a = Float64(x[6 * i])
        var b = Float64(x[6 * i + 1])
        var c = Float64(x[6 * i + 2]) - 0.5
        var want = (10.0 * sin(3.141592653589793 * a * b) + 20.0 * c * c + 10.0 * Float64(x[6 * i + 3])
                    + 5.0 * Float64(x[6 * i + 4]))
        _near(Float64(y[i]), want, 1e-4, "make_friedman1")
        require(a >= 0.0 and a <= 1.0, "make_friedman1: a feature outside [0, 1]")
    _formula[C, DS_HASTIE](n, 10, x, y, 3)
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
    _formula[C, DS_S_CURVE](n, 3, x, y, 3)
    for i in range(n):
        var a = Float64(x[3 * i])
        var c = 1.0 - abs(Float64(x[3 * i + 2]))
        _near(a * a + c * c, 1.0, 1e-5, "make_s_curve: a point off the curve")
        _near(a, sin(Float64(y[i])), 1e-5, "make_s_curve: x against its position")
        require(Float64(x[3 * i + 2]) * Float64(y[i]) <= 0.0, "make_s_curve: sign(t) (cos t - 1) against t")
    _formula[C, DS_SWISS_ROLL](n, 3, x, y, 3)
    for i in range(n):
        var r = sqrt(Float64(x[3 * i]) * Float64(x[3 * i]) + Float64(x[3 * i + 2]) * Float64(x[3 * i + 2]))
        _near(r, Float64(y[i]), 1e-4, "make_swiss_roll: the radius against the position")
    _formula[C, DS_SWISS_HOLE](n, 3, x, y, 3)
    for i in range(n):
        var turn = Float64(y[i]) / 3.141592653589793 - 1.5
        var height = Float64(x[3 * i + 1]) / 7.0
        require(not (turn > 1.0001 and turn < 1.9999 and height > 1.0001 and height < 1.9999),
                "make_swiss_roll: a point in the hole")


def _rings[C: DsColumn]() raises:
    # a circle of 7 points: each on the unit circle at the angle 2 pi k / 7, in order
    var x = List[Float32](length=24, fill=Float32(0.0))
    var y = List[Int64](length=12, fill=Int64(0))
    var answer = DsAnswer(_to(x))
    answer.l = _to_l(y)
    var c = ds_rings[C](answer, 7, 5, False, Float32(0.25), Float32(0.0), False, 1)
    _finish(c)
    for k in range(12):
        var angle = 2.0 * 3.141592653589793 * (Float64(k) / 7.0 if k < 7 else Float64(k - 7) / 5.0)
        var radius = 1.0 if k < 7 else 0.25
        _near(Float64(x[2 * k]), radius * sin(angle + 1.5707963267948966), 1e-6, "make_circles: x of a point")
        _near(Float64(x[2 * k + 1]), radius * sin(angle), 1e-6, "make_circles: y of a point")
        require(y[k] == Int64(0 if k < 7 else 1), "make_circles: a point's circle")


def _regression_is_linear[C: DsColumn]() raises:
    var n = 60
    var d = 7
    for form in range(2):
        var x = List[Float32](length=n * d, fill=Float32(0.0))
        var y = List[Float32](length=2 * n, fill=Float32(0.0))
        var w = List[Float32](length=2 * d, fill=Float32(0.0))
        var answer = DsAnswer(_to(x))
        answer.y = _to(y)
        answer.z = _to(w)
        var c = ds_regression[C](answer, n, d, 3, 2, Float32(2.0), 3 if form == 1 else -1, Float32(0.5), Float32(0.0),
                                 True, 11)
        _finish(c)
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


def _matrices[C: DsColumn]() raises:
    var n = 30
    var d = 12
    var x = List[Float32](length=n * d, fill=Float32(0.0))
    var c = ds_low_rank[C](DsAnswer(_to(x)), n, d, 4, Float32(0.25), 5)
    _finish(c)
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
    var spd = ds_spd[C](DsAnswer(_to(p)), d, 5)
    _finish(spd)
    _positive(p, d, "make_spd_matrix")
    # the trace of U (1 1' + diag(u)) U' is d + sum(u), u uniform on [0, 1)
    var trace = Float64(0.0)
    for i in range(d):
        trace += Float64(p[i * d + i])
    require(trace > Float64(d) and trace < Float64(2 * d), "make_spd_matrix: the trace " + String(trace))
    var q = List[Float32](length=d * d, fill=Float32(0.0))
    # 43 = round(0.3 x 144) places
    var sparse = ds_sparse_spd[C](DsAnswer(_to(q)), d, 43, True, Float32(0.1), Float32(0.9), 5)
    _finish(sparse)
    _positive(q, d, "make_sparse_spd_matrix")
    var zeros = 0
    for i in range(d):
        require(q[i * d + i] == Float32(1.0), "make_sparse_spd_matrix: norm_diag leaves the diagonal 1")
        for j in range(d):
            zeros += 1 if q[i * d + j] == Float32(0.0) else 0
    require(zeros > 0, "make_sparse_spd_matrix: no zero at alpha 0.7")
    _compressed[C](q, d, zeros)


def _compressed[C: DsColumn](q: List[Float32], d: Int, zeros: Int) raises:
    """The CSR form of the same matrix against the dense one."""
    var c = ds_sparse_spd[C](DsAnswer(ds_kept(d * d)), d, 43, True, Float32(0.1), Float32(0.9), 5)
    var entries = c.x_entries(d, d)
    require(entries == d * d - zeros, "a CSR answer: " + String(entries) + " entries")
    var starts = List[Int64](length=d + 1, fill=Int64(0))
    var columns = List[Int32](length=entries, fill=Int32(0))
    var values = List[Float32](length=entries, fill=Float32(0.0))
    c.x_compress(d, d, entries, Int(starts.unsafe_ptr()), Int(columns.unsafe_ptr()), Int(values.unsafe_ptr()))
    _finish(c)
    var at = 0
    for i in range(d):
        require(starts[i] == Int64(at), "a CSR answer: a row's first entry")
        for j in range(d):
            if q[i * d + j] != Float32(0.0):
                require(columns[at] == Int32(j) and values[at] == q[i * d + j], "a CSR answer: an entry")
                at += 1
    require(starts[d] == Int64(entries), "a CSR answer: the last offset")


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


def _sparse_codes[C: DsColumn]() raises:
    var n = 20
    var atoms = 9
    var d = 5
    var y = List[Float32](length=n * d, fill=Float32(0.0))
    var a = List[Float32](length=atoms * d, fill=Float32(0.0))
    var c = List[Float32](length=n * atoms, fill=Float32(0.0))
    var answer = DsAnswer(_to(y))
    answer.y = _to(c)
    answer.z = _to(a)
    var column = ds_sparse_codes[C](answer, n, atoms, d, 3, 8)
    _finish(column)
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


def _shells_and_blobs[C: DsColumn]() raises:
    var n = 95
    var x = List[Float32](length=n * 3, fill=Float32(0.0))
    var y = List[Int64](length=n, fill=Int64(0))
    var mean: List[Float32] = [1.0, -2.0, 0.5]
    var answer = DsAnswer(_to(x))
    answer.l = _to_l(y)
    var c = ds_quantiles[C](answer, n, 4, mean, Float32(2.0), True, 2)
    _finish(c)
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
    var blob = DsAnswer(_to(b))
    blob.l = _to_l(z)
    var drawn = ds_blobs[C](blob, rows, 1, ds_starts(sizes), center, std, Float32(0.0), Float32(0.0), True, 9)
    _finish(drawn)
    var total = Float64(0.0)
    var squares = Float64(0.0)
    for i in range(rows):
        # (the labels are read here: the entry writes them through `blob.l`, and draws each row by its label, so the list
        # must live past the call; it was freed at `_to_l(z)`, its last use, and the rows were drawn from other words)
        require(z[i] == Int64(0), "make_blobs: a row's blob")
        total += Float64(b[i])
        squares += Float64(b[i]) * Float64(b[i])
    var average = total / Float64(rows)
    _near(average, 3.0, 0.05, "make_blobs: the mean")
    _near(sqrt(squares / Float64(rows) - average * average), 0.5, 0.04, "make_blobs: the spread")


def _classes[C: DsColumn](n: Int, d: Int, sizes: List[Int], seed: UInt64, mut x: List[Float32],
                          mut y: List[Int64]) raises:
    x = List[Float32](length=n * d, fill=Float32(0.0))
    y = List[Int64](length=n, fill=Int64(0))
    var answer = DsAnswer(_to(x))
    answer.l = _to_l(y)
    var c = ds_classification[C](answer, ClassPlan(n, d, 3, 1, 1, 4), 2, ds_starts(sizes), Float32(0.0), Float32(1.0),
                                 True, List[Float32](), List[Float32](), True, seed)
    _ = c.finish()
    _ = len(x) + len(y)


def _multilabel[C: DsColumn](n: Int, seed: UInt64, mut x: List[Float32], mut labels: List[Int64],
                             mut law: List[Float32]) raises:
    x = List[Float32](length=n * 7, fill=Float32(0.0))
    labels = List[Int64](length=n * 4, fill=Int64(0))
    law = List[Float32](length=28, fill=Float32(0.0))
    var answer = DsAnswer(_to(x))
    answer.l = _to_l(labels)
    answer.z = _to(law)
    var c = ds_multilabel[C](answer, ds_class_prior(4, seed), n, 7, 2, 6, False, seed)
    _ = c.finish()
    _ = len(x) + len(labels) + len(law)


def _labels[C: DsColumn]() raises:
    # the class counts survive the shuffle, and a seed gives the same rows twice, another seed others
    var n = 50
    var d = 6
    var sizes: List[Int] = [20, 10, 15, 5]
    var first = List[Float32]()
    for turn in range(3):
        var x = List[Float32]()
        var y = List[Int64]()
        _classes[C](n, d, sizes, UInt64(4) if turn < 2 else UInt64(5), x, y)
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
    var x = List[Float32]()
    var labels = List[Int64]()
    var law = List[Float32]()
    _multilabel[C](n, 4, x, labels, law)
    for k in range(4):
        var column = Float64(0.0)
        for j in range(7):
            column += Float64(law[4 * j + k])
        _near(column, 1.0, 1e-5, "make_multilabel_classification: a class' word law")
    for i in range(n):
        var held = 0
        for k in range(4):
            held += Int(labels[4 * i + k])
        require(held >= 1 and held <= 4, "make_multilabel_classification: " + String(held) + " labels")
        var words = Float32(0.0)
        for j in range(7):
            words += x[7 * i + j]
        require(words >= Float32(1.0), "make_multilabel_classification: a sample without a word")


def _words_follow_the_labels[C: DsColumn]() raises:
    """The mean count of a word over many samples is 6.0 (the mean length, kept positive: 6 / (1 - exp(-6))) times the
    mean of its samples' word laws, each the average of the sample's labels' laws."""
    var n = 4000
    var x = List[Float32]()
    var labels = List[Int64]()
    var law = List[Float32]()
    _multilabel[C](n, 9, x, labels, law)
    var length = 6.0 / (1.0 - exp(Float64(-6.0)))
    for j in range(7):
        var got = Float64(0.0)
        var want = Float64(0.0)
        for i in range(n):
            got += Float64(x[7 * i + j])
            var held = Float64(0.0)
            var weight = Float64(0.0)
            for k in range(4):
                if labels[4 * i + k] != 0:
                    held += 1.0
                    weight += Float64(law[4 * j + k])
            want += length * weight / held
        # a count's variance is below its mean's 1.5 fold, at most 9: five standard deviations of the mean of 4000
        _near(got / Float64(n), want / Float64(n), 0.24, "make_multilabel_classification: word " + String(j))


def _biclusters[C: DsColumn]() raises:
    var n = 40
    var d = 30
    for board in range(2):
        var count = 6 if board == 1 else 3
        var x = List[Float32](length=n * d, fill=Float32(0.0))
        var r = List[UInt8](length=count * n, fill=UInt8(0))
        var c = List[UInt8](length=count * d, fill=UInt8(0))
        var column = ds_biclusters[C](DsAnswer(_to(x)), Int(r.unsafe_ptr()), Int(c.unsafe_ptr()), n, d, 3,
                                      2 if board == 1 else 3, board == 1, Float32(0.0), Float32(10.0), Float32(100.0),
                                      True, 6)
        _finish(column)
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


def test_formulas() raises:
    comptime if CPU_COLUMN_BUILD:
        _formulas[DsHost]()
    else:
        _formulas[DsDevice]()


def test_rings() raises:
    comptime if CPU_COLUMN_BUILD:
        _rings[DsHost]()
    else:
        _rings[DsDevice]()


def test_regression_is_linear() raises:
    comptime if CPU_COLUMN_BUILD:
        _regression_is_linear[DsHost]()
    else:
        _regression_is_linear[DsDevice]()


def test_matrices() raises:
    comptime if CPU_COLUMN_BUILD:
        _matrices[DsHost]()
    else:
        _matrices[DsDevice]()


def test_sparse_codes() raises:
    comptime if CPU_COLUMN_BUILD:
        _sparse_codes[DsHost]()
    else:
        _sparse_codes[DsDevice]()


def test_shells_and_blobs() raises:
    comptime if CPU_COLUMN_BUILD:
        _shells_and_blobs[DsHost]()
    else:
        _shells_and_blobs[DsDevice]()


def test_labels() raises:
    comptime if CPU_COLUMN_BUILD:
        _labels[DsHost]()
    else:
        _labels[DsDevice]()


def test_words_follow_the_labels() raises:
    comptime if CPU_COLUMN_BUILD:
        _words_follow_the_labels[DsHost]()
    else:
        _words_follow_the_labels[DsDevice]()


def test_biclusters() raises:
    comptime if CPU_COLUMN_BUILD:
        _biclusters[DsHost]()
    else:
        _biclusters[DsDevice]()


def test_the_label_count_law() raises:
    # Poisson(2) kept to 1 .. 3: masses 2, 2, 4/3 over 16/3
    var law = ds_label_count_law(2, 3, 1)
    var want: List[Float64] = [0.0, 0.375, 0.75, 1.0]
    for k in range(4):
        _near(Float64(law[k]), want[k], 1e-7, "make_multilabel_classification: the law of the label count")


def _same(a: List[Float32], b: List[Float32], what: String) raises:
    for k in range(len(a)):
        require(a[k] == b[k], what + ": the columns differ at word " + String(k) + ": " + String(a[k]) + " and "
                + String(b[k]))


def _matrix_words[C: DsColumn](which: Int, n: Int, d: Int) raises -> List[Float32]:
    """A low-rank, a positive or a sparse positive matrix, through the library's QR, eigensolver and product."""
    var x = List[Float32](length=n * d, fill=Float32(0.0))
    if which == 0:
        var c = ds_low_rank[C](DsAnswer(_to(x)), n, d, 3, Float32(0.5), 7)
        _ = c.finish()
    elif which == 1:
        var c = ds_spd[C](DsAnswer(_to(x)), n, 7)
        _ = c.finish()
    else:
        var c = ds_sparse_spd[C](DsAnswer(_to(x)), n, n * n // 4, False, Float32(0.1), Float32(0.9), 7)
        _ = c.finish()
    return x^


def test_the_columns_agree() raises:
    """A GPU build: the host column's words against the device's, for every family of launches."""
    comptime if not CPU_COLUMN_BUILD:
        var names: List[String] = [String("make_low_rank_matrix"), String("make_spd_matrix"),
                                   String("make_sparse_spd_matrix")]
        for which in range(3):
            var d = 11 if which == 0 else 40
            _same(_matrix_words[DsHost](which, 40, d), _matrix_words[DsDevice](which, 40, d), names[which])
        var sizes: List[Int] = [20, 10, 15, 5]
        var xh = List[Float32]()
        var xd = List[Float32]()
        var yh = List[Int64]()
        var yd = List[Int64]()
        _classes[DsHost](50, 6, sizes, 4, xh, yh)
        _classes[DsDevice](50, 6, sizes, 4, xd, yd)
        _same(xh, xd, "make_classification")
        var lh = List[Float32]()
        var ld = List[Float32]()
        _multilabel[DsHost](300, 4, xh, yh, lh)
        _multilabel[DsDevice](300, 4, xd, yd, ld)
        _same(xh, xd, "make_multilabel_classification")
        for k in range(len(yh)):
            require(yh[k] == yd[k], "make_multilabel_classification: the columns' labels differ")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
