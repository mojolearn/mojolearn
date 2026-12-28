# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAMPLE GENERATORS OF sklearn.datasets (lane w743, 2026-12-23; written over a column by audit w743a; scikit-learn
1.9.1 sklearn/datasets/_samples_generator.py): each generator as the sequence of its launches, once for the host column
and the device column (randstreams/datasets_column.mojo). What a launch writes is randstreams/datasets_cells.mojo's. The
entry that reads the call and makes the answer's fields is randstreams/datasets_fn_entry.mojo.

EVERY VALUE OF AN ANSWER IS MADE ON THE COLUMN ASKED FOR. The host prepares a call's few sizes and tables only (the
groups' first rows, the singular values, the class probabilities and the law of the label count): work over groups,
classes or singular values, never over rows or elements.

A generator returns its column: the caller finishes it (`DsColumn.finish`), which hands the answers over and says where
the launches ran. No state.

RAISED WITH LAUNCHES QUEUED. The column owns its work words, tables and buffers, and they are freed when it is dropped.
A generator that raises after its first launch would drop the column with launches still reading them, so every
generator's launches are inside a `try` whose `except` arm waits for the queue (`DsColumn.settle`) and raises the
error again; only then is the column dropped. A call that does not raise executes nothing of it: an `except` arm
is reached only by an error, and no flag, destructor or wait is added to the way a call normally takes."""
from checks.numerics import ftz, identical_div, identical_mul64
from gemm.contract import OP_NT, OP_TN
from randstreams.datasets_cells import (
    ClassPlan, DS_CELL_ATOM_LENGTH, DS_CELL_ATOM_UNIT, DS_CELL_BLOB_LABEL, DS_CELL_BLOB_WORD, DS_CELL_BLOCK_WORD,
    DS_CELL_CLASS_CENTER, DS_CELL_CLASS_COPY, DS_CELL_CLASS_INFORMATIVE, DS_CELL_CLASS_LABEL, DS_CELL_CLASS_NORMAL,
    DS_CELL_CLASS_REDUNDANT, DS_CELL_CLASS_WORD, DS_CELL_CLEAR_X, DS_CELL_CLEAR_Y, DS_CELL_CODE_DATA,
    DS_CELL_CODE_PICK, DS_CELL_FORMULA_TARGET, DS_CELL_FORMULA_WORD, DS_CELL_GROUP, DS_CELL_INVERSE,
    DS_CELL_LABEL_SAMPLE, DS_CELL_LAW_RUNNING, DS_CELL_LAW_SUM, DS_CELL_LAW_UNIT, DS_CELL_MIRROR, DS_CELL_NORMAL,
    DS_CELL_NORMAL_Z, DS_CELL_PLACED, DS_CELL_REGRESSION_COEF, DS_CELL_REGRESSION_TARGET, DS_CELL_REGRESSION_WORD,
    DS_CELL_RING, DS_CELL_SCALE, DS_CELL_SHELL_KEY, DS_CELL_SHELL_LABEL, DS_CELL_SHELL_WORD, DS_CELL_SPARSE_ENTRY,
    DS_CELL_SPARSE_KEY, DS_CELL_SPARSE_ROOT, DS_CELL_SPARSE_ROW, DS_CELL_SPARSE_START, DS_CELL_SPARSE_UNIT,
    DS_CELL_SPD_ROOT, DS_CELL_SURFACE, DS_CELL_UNIFORM, DS_CELL_UNIFORM_Z, DS_P_CENTERS, DS_P_COEF, DS_P_COLS,
    DS_P_COL_SIZES, DS_P_LEFT, DS_P_MAPS, DS_P_MIX, DS_P_RIGHT, DS_P_ROWS, DS_P_ROW_SIZES, DS_P_SCALE, DS_P_SHIFT,
    DS_P_X, DsArgs, LabelPlan, RegressionPlan, SparsePlan, ds_args, ds_singular_value, ds_stream,
)
from randstreams.datasets_column import DS_MOST_CELLS, DsAnswer, DsColumn
from randstreams.stream import (
    RS_MAX_PERMUTATION, RandStream, rs_binomial_at, rs_permutation_half, rs_poisson_consts, rs_uniform_at,
)

#: a cell's operations, for the host's task sizes: one drawn word, one permuted place, one word read
comptime _DRAW = 32
comptime _PLACE = 128
comptime _READ = 2


def ds_half(n: Int, shuffle: Bool) raises -> Int:
    """The permutation word of `ds_placed`: 0 for rows left in order."""
    if not shuffle or n < 2:
        return 0
    if UInt64(n) > RS_MAX_PERMUTATION:
        raise Error("ValueError: at most 4294967296 rows or features can be permuted, got " + String(n))
    return rs_permutation_half(UInt64(n))


def ds_starts(sizes: List[Int]) -> List[Int64]:
    """The first row of each group and, last, the row count."""
    var starts = List[Int64](capacity=len(sizes) + 1)
    var at = 0
    starts.append(Int64(0))
    for k in range(len(sizes)):  # driver-loop: over the groups
        at += sizes[k]
        starts.append(Int64(at))
    return starts^


def _bounded(rows: Int, cols: Int) raises:
    """A sort, a scan or a matrix product counts its words in int32."""
    if rows > 0 and cols > DS_MOST_CELLS // rows:
        raise Error("ValueError: a matrix of shape (" + String(rows) + ", " + String(cols) + ") has more than "
                    + String(DS_MOST_CELLS) + " elements")


# ---------------------------------------------------------------- blobs, circles, moons


def ds_blobs[C: DsColumn](answer: DsAnswer, n: Int, d: Int, starts: List[Int64], centers: List[Float32],
                          stds: List[Float32], low: Float32, high: Float32, shuffle: Bool, seed: UInt64) raises -> C:
    """make_blobs: row i of group k is centers[k] + stds[k] z. `centers` empty: drawn uniform on [low, high). The first
    len(stds) x d float32 work words hold the centers."""
    var groups = len(stds)
    var order_at = groups + 1
    var c = C(answer, groups * d + groups, order_at + n)
    try:
        c.put_longs(0, starts.copy())
        if len(centers) > 0:
            c.put_floats(0, centers.copy())
        else:
            c.run[DS_CELL_UNIFORM](groups, d, _DRAW, ds_args(seed, 0, d, DS_P_CENTERS, f0=low, f1=ftz(high - low)))
        c.put_floats(groups * d, stds.copy())
        c.run[DS_CELL_BLOB_LABEL](n, 1, _PLACE, ds_args(seed, n, ds_half(n, shuffle), groups, order_at))
        c.run[DS_CELL_BLOB_WORD](n, d, _DRAW, ds_args(seed, d, groups, order_at))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note): the wait before the column and its words go
        raise error^
    return c^


def ds_rings[C: DsColumn](answer: DsAnswer, outer: Int, inner: Int, moons: Bool, factor: Float32, noise: Float32,
                          shuffle: Bool, seed: UInt64) raises -> C:
    """make_circles and make_moons: one point a cell."""
    var n = outer + inner
    var c = C(answer, 0, 0)
    try:
        c.run[DS_CELL_RING](n, 1, 2 * _PLACE, ds_args(seed, n, outer, ds_half(n, shuffle), 1 if moons else 0,
                                                      f0=factor, f1=noise))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- the closed-form regressions and surfaces


def ds_formula[C: DsColumn, KIND: Int](answer: DsAnswer, n: Int, d: Int, noise: Float32, seed: UInt64) raises -> C:
    """The generators whose target is a formula of the row (DS_FRIEDMAN1 .. DS_UNCORRELATED)."""
    var c = C(answer, 0, 0)
    try:
        c.run[DS_CELL_FORMULA_WORD + KIND](n, d, _DRAW, ds_args(seed, d))
        c.run[DS_CELL_FORMULA_TARGET + KIND](n, 1, _PLACE, ds_args(seed, d, f0=noise))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


def ds_surface[C: DsColumn, KIND: Int](answer: DsAnswer, n: Int, noise: Float32, seed: UInt64) raises -> C:
    """make_s_curve and make_swiss_roll (DS_S_CURVE .. DS_SWISS_HOLE): one point a cell."""
    var c = C(answer, 0, 0)
    try:
        c.run[DS_CELL_SURFACE + KIND](n, 1, 2 * _PLACE, ds_args(seed, f0=noise))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- matrices


def _low_rank_words(n: Int, d: Int) -> Int:
    """The work words of `_low_rank`: a normal matrix, U, V and the singular values."""
    var m = min(n, d)
    return (max(n, d) + n + d + 1) * m


def _low_rank[C: DsColumn](mut c: C, at: Int, to: Int, n: Int, d: Int, rank: Int, tail: Float32, seed: UInt64) raises:
    """U diag(s) V' into the work words at `to` (the answer x at -1), in work words from `at`: U and V the orthonormal
    factors of two normal matrices, s the profile of `ds_singular_value`."""
    _bounded(n, d)
    var m = min(n, d)
    var left = at + max(n, d) * m
    var right = left + n * m
    var values = right + d * m
    c.run[DS_CELL_NORMAL](n, m, _DRAW, ds_args(seed, at, m, DS_P_LEFT, f0=0.0, f1=1.0))
    c.orthonormal(at, left, n, m)
    c.run[DS_CELL_NORMAL](d, m, _DRAW, ds_args(seed, at, m, DS_P_RIGHT, f0=0.0, f1=1.0))
    c.orthonormal(at, right, d, m)
    var s = List[Float32](capacity=m)
    for k in range(m):  # driver-loop: over the singular values
        s.append(ds_singular_value(k, rank, tail))
    c.put_floats(values, s^)
    c.run[DS_CELL_SCALE](n, m, _READ, ds_args(seed, left, m, values))
    c.product(OP_NT, left, right, to, n, d, m)


def ds_low_rank[C: DsColumn](answer: DsAnswer, n: Int, d: Int, rank: Int, tail: Float32, seed: UInt64) raises -> C:
    """make_low_rank_matrix."""
    _bounded(n, d)
    var c = C(answer, _low_rank_words(n, d), 0)
    try:
        _low_rank(c, 0, -1, n, d, rank, tail, seed)
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


def ds_spd[C: DsColumn](answer: DsAnswer, n: Int, seed: UInt64) raises -> C:
    """make_spd_matrix: U (1 1' + diag(u)) U' = G G' with U the eigenvectors of A' A (its singular vectors), A uniform on
    [0, 1), and G of `ds_spd_root`."""
    _bounded(n, n + 1)
    var cells = n * n
    var c = C(answer, 3 * cells + n * (n + 1), 0)
    try:
        if n == 1:
            c.put_floats(2 * cells, List[Float32](length=1, fill=Float32(1.0)))  # the eigenvector of a 1 x 1 matrix
        else:
            c.run[DS_CELL_UNIFORM](n, n, _DRAW, ds_args(seed, 0, n, DS_P_X, f0=0.0, f1=1.0))
            c.product(OP_TN, 0, 0, cells, n, n, n)
            c.eigenvectors(cells, 2 * cells, n)
        c.run[DS_CELL_SPD_ROOT](n, n + 1, _DRAW, ds_args(seed, n, 2 * cells, 3 * cells))
        c.product(OP_NT, 3 * cells, 3 * cells, -1, n, n, n + 1)
        c.run[DS_CELL_MIRROR](n, n, _READ, ds_args(seed, n))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


def ds_sparse_spd[C: DsColumn](answer: DsAnswer, n: Int, count: Int, unit_diagonal: Bool, low: Float32, high: Float32,
                               seed: UInt64) raises -> C:
    """make_sparse_spd_matrix: P A A' P' with A = -I plus the strictly lower ones of `count` words uniform on [low, high)
    at distinct places of an n x n matrix, P a permutation. A is listed by rows and by columns (two sorts), so a row of
    the product costs its entries' columns, not n^2."""
    _bounded(n, n)
    var p = SparsePlan(n, n + count)
    _bounded(p.m, 1)
    var c = C(answer, p.floats(), p.longs())
    try:
        c.run[DS_CELL_PLACED](n, 1, _PLACE, ds_args(seed, p.rows(), n, DS_P_ROWS, ds_half(n, True)))
        c.run[DS_CELL_INVERSE](n, 1, _READ, ds_args(seed, p.rows(), p.places()))
        c.run[DS_CELL_SPARSE_KEY](p.m, 1, _PLACE, ds_args(seed, n, p.m, rs_permutation_half(UInt64(n * n))))
        for side in range(2):  # small-loop(by rows, by columns)
            c.order(p.m, p.key(side), p.order(side))
        c.run[DS_CELL_SPARSE_START](n + 1, 2, _DRAW, ds_args(seed, n, p.m))
        c.run[DS_CELL_SPARSE_ENTRY](p.m, 2, _DRAW, ds_args(seed, n, p.m, f0=low, f1=ftz(high - low)))
        c.run[DS_CELL_CLEAR_X](n, n, _READ, ds_args(seed, n))
        var line = p.m // n + 1  # the entries of a line, on average
        c.run[DS_CELL_SPARSE_ROW](n, 1, _READ * line * line, ds_args(seed, n, p.m))
        if unit_diagonal:
            c.run[DS_CELL_SPARSE_ROOT](n, 1, _DRAW, ds_args(seed, n, p.m))
            c.run[DS_CELL_SPARSE_UNIT](n, n, _READ, ds_args(seed, n, p.m))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- regression, sparse codes


def ds_regression[C: DsColumn](answer: DsAnswer, n: Int, d: Int, informative: Int, targets: Int, bias: Float32,
                               rank: Int, tail: Float32, noise: Float32, shuffle: Bool, seed: UInt64) raises -> C:
    """make_regression: X normal (rank < 1) or of low rank, coefficients 100 u on the first `informative` features,
    y = X w + bias + noise z; the rows and the features permuted. The coefficients are written when z has words."""
    var p = RegressionPlan(n, d, informative, targets)
    var given = rank > 0
    var words = p.base()
    if given:
        _bounded(n, d)
        words += n * d + _low_rank_words(n, d)
    var c = C(answer, words, p.longs())
    try:
        c.run[DS_CELL_UNIFORM](informative, targets, _DRAW, ds_args(seed, 0, targets, DS_P_COEF, f0=0.0, f1=100.0))
        if given:
            _low_rank(c, p.base() + n * d, p.base(), n, d, rank, tail, seed)
        c.run[DS_CELL_PLACED](n, 1, _PLACE, ds_args(seed, 0, n, DS_P_ROWS, ds_half(n, shuffle)))
        c.run[DS_CELL_PLACED](d, 1, _PLACE, ds_args(seed, p.features(), d, DS_P_COLS, ds_half(d, shuffle)))
        c.run[DS_CELL_INVERSE](d, 1, _READ, ds_args(seed, p.features(), p.places()))
        c.run[DS_CELL_REGRESSION_WORD](n, d, _DRAW, ds_args(seed, n, d, informative, targets, 1 if given else 0))
        c.run[DS_CELL_REGRESSION_TARGET](n, targets, _READ * informative + _DRAW,
                                         ds_args(seed, n, d, informative, targets, f0=bias, f1=noise))
        if answer.z.count > 0:
            c.run[DS_CELL_REGRESSION_COEF](d, targets, _READ, ds_args(seed, n, d, informative, targets))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


def ds_sparse_codes[C: DsColumn](answer: DsAnswer, n: Int, components: Int, d: Int, nonzero: Int,
                                 seed: UInt64) raises -> C:
    """make_sparse_coded_signal: `components` normal atoms of unit length (z, components x d), one code a row with
    `nonzero` normal words at distinct places (y, n x components), the data x = y z."""
    var c = C(answer, components + n * nonzero, n * nonzero)
    try:
        c.run[DS_CELL_NORMAL_Z](components, d, _DRAW, ds_args(seed, d, DS_P_COEF))
        c.run[DS_CELL_ATOM_LENGTH](components, 1, _READ * d, ds_args(seed, d))
        c.run[DS_CELL_ATOM_UNIT](components, d, _READ, ds_args(seed, d))
        c.run[DS_CELL_CLEAR_Y](n, components, _READ, ds_args(seed, components))
        c.run[DS_CELL_CODE_PICK](n, nonzero, _PLACE, ds_args(seed, n, components, nonzero,
                                                             rs_permutation_half(UInt64(components))))
        c.run[DS_CELL_CODE_DATA](n, d, _READ * nonzero, ds_args(seed, d, components, nonzero))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- classification


def _class_args(seed: UInt64, p: ClassPlan, i6: Int = 0, i7: Int = 0, f0: Float32 = 0.0) -> DsArgs:
    return ds_args(seed, p.n, p.d, p.informative, p.redundant, p.repeated, p.clusters, i6, i7, f0)


def ds_classification[C: DsColumn](answer: DsAnswer, p: ClassPlan, classes: Int, starts: List[Int64], flip: Float32,
                                   sep: Float32, hypercube: Bool, shift: List[Float32], scale: List[Float32],
                                   shuffle: Bool, seed: UInt64) raises -> C:
    """make_classification: clusters around the vertices of a cube, each stretched by its own random matrix; then the
    redundant (random combinations), repeated and useless features; labels replaced with probability `flip`; every
    feature (x + shift) scale; rows and features permuted. `starts` the clusters' first rows, `shift` / `scale` one word a
    feature (empty: drawn). The int64 work words from p.features() hold the features' order."""
    var c = C(answer, p.floats(), p.longs())
    try:
        c.put_longs(0, starts.copy())
        var squares = p.informative * p.informative
        c.run[DS_CELL_CLASS_CENTER](p.clusters, p.informative, _PLACE, _class_args(
            seed, p, rs_permutation_half(UInt64(1) << UInt64(min(p.informative, 30))), 1 if hypercube else 0, sep))
        c.run[DS_CELL_UNIFORM](p.clusters, squares, _DRAW,
                               ds_args(seed, p.maps(), squares, DS_P_MAPS, f0=-1.0, f1=2.0))
        c.run[DS_CELL_UNIFORM](p.informative, p.redundant, _DRAW,
                               ds_args(seed, p.mix(), p.redundant, DS_P_MIX, f0=-1.0, f1=2.0))
        c.run[DS_CELL_CLASS_COPY](p.repeated, 1, _DRAW, _class_args(seed, p))
        if len(shift) > 0:
            c.put_floats(p.shift(), shift.copy())
        else:
            c.run[DS_CELL_UNIFORM](p.d, 1, _DRAW,
                                   ds_args(seed, p.shift(), 1, DS_P_SHIFT, f0=-sep, f1=ftz(sep + sep)))
        if len(scale) > 0:
            c.put_floats(p.scale(), scale.copy())
        else:
            c.run[DS_CELL_UNIFORM](p.d, 1, _DRAW, ds_args(seed, p.scale(), 1, DS_P_SCALE, f0=1.0, f1=100.0))
        c.run[DS_CELL_PLACED](p.d, 1, _PLACE, ds_args(seed, p.features(), p.d, DS_P_COLS, ds_half(p.d, shuffle)))
        c.run[DS_CELL_CLASS_LABEL](p.n, 1, _PLACE, _class_args(seed, p, classes, ds_half(p.n, shuffle), flip))
        c.run[DS_CELL_CLASS_NORMAL](p.n, p.informative, _DRAW, _class_args(seed, p))
        c.run[DS_CELL_CLASS_INFORMATIVE](p.n, p.informative, _READ * p.informative, _class_args(seed, p))
        c.run[DS_CELL_CLASS_REDUNDANT](p.n, p.redundant, _READ * p.informative, _class_args(seed, p))
        c.run[DS_CELL_CLASS_WORD](p.n, p.d, _DRAW, _class_args(seed, p))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- multilabel


def ds_class_prior(classes: Int, seed: UInt64) -> List[Float32]:
    """make_multilabel_classification's class probabilities: uniform draws over their sum."""
    var draws = ds_stream(seed, DS_P_COEF)
    var prior = List[Float32](capacity=classes)
    var total = Float32(0.0)
    for k in range(classes):  # driver-loop: over the classes
        prior.append(rs_uniform_at(draws, UInt64(k), Float32(0.0), Float32(1.0)))
        total = ftz(total + prior[k])
    for k in range(classes):  # driver-loop: over the classes
        prior[k] = ftz(identical_div(prior[k], total))
    return prior^


def ds_label_count_law(expected: Int, classes: Int, least: Int) -> List[Float32]:
    """The cumulative law of a Poisson(expected) count given that it is in [least, classes] (scikit-learn draws until it
    is): the masses relative to the largest by the ratio of neighbours, in float64, over their sum."""
    var mass = List[Float64](length=classes + 1, fill=0.0)
    var top = min(max(expected, least), classes)
    var mean = Float64(expected)
    mass[top] = 1.0
    for k in range(top, least, -1):  # small-loop(the label counts below the largest mass)
        mass[k - 1] = identical_mul64(mass[k], Float64(k)) / mean if expected > 0 else 0.0
    for k in range(top, classes):  # small-loop(the label counts above it)
        mass[k + 1] = identical_mul64(mass[k], mean) / Float64(k + 1)
    var total = Float64(0.0)
    for k in range(classes + 1):  # small-loop(the label counts)
        total += mass[k]
    var law = List[Float32](capacity=classes + 1)
    var passed = Float64(0.0)
    for k in range(classes + 1):  # small-loop(the label counts)
        passed += mass[k]
        law.append(Float32(passed / total))
    return law^


def ds_multilabel[C: DsColumn](answer: DsAnswer, prior: List[Float32], n: Int, d: Int, expected: Int, length: Int,
                               unlabeled: Bool, seed: UInt64) raises -> C:
    """make_multilabel_classification (`ds_label_sample`): the word law z (d x classes, each column summing to 1), then a
    sample a cell: its row of counts x and its row of indicators l."""
    var classes = len(prior)
    var p = LabelPlan(d, classes)
    var c = C(answer, p.floats(), 0)
    try:
        c.put_floats(0, prior.copy())
        c.put_floats(p.counts(), ds_label_count_law(expected, classes, 0 if unlabeled else 1))
        var constants = rs_poisson_consts(Float32(length))
        var words = List[Float32](capacity=8)
        for k in range(8):  # small-loop(the eight words of the length's law)
            words.append(constants[k])
        c.put_floats(p.lengths(), words^)
        c.run[DS_CELL_UNIFORM_Z](d, classes, _DRAW, ds_args(seed, classes, DS_P_MIX))
        c.run[DS_CELL_LAW_SUM](classes, 1, _READ * d, ds_args(seed, d, classes))
        c.run[DS_CELL_LAW_UNIT](d, classes, _READ, ds_args(seed, d, classes))
        c.run[DS_CELL_LAW_RUNNING](classes, 1, _READ * d, ds_args(seed, d, classes))
        c.run[DS_CELL_LABEL_SAMPLE](n, 1, d + length * (2 * _DRAW + classes) + classes * (expected + 1),
                                    ds_args(seed, d, classes, f0=Float32(length)))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- nested normal shells


def ds_quantiles[C: DsColumn](answer: DsAnswer, n: Int, classes: Int, mean: List[Float32], std: Float32, shuffle: Bool,
                              seed: UInt64) raises -> C:
    """make_gaussian_quantiles: normal rows sorted by their squared distance from the mean (ties by the draw's own
    number); class k is the k-th run of n // classes of them, the last class taking the rest."""
    _bounded(n, 1)
    var d = len(mean)
    var c = C(answer, d, 3 * n)
    try:
        c.put_floats(0, mean.copy())
        c.run[DS_CELL_SHELL_KEY](n, 1, _DRAW * d, ds_args(seed, d))
        c.order(n, 0, n)
        c.run[DS_CELL_SHELL_LABEL](n, 1, _PLACE, ds_args(seed, n, ds_half(n, shuffle), n // classes, classes))
        c.run[DS_CELL_SHELL_WORD](n, d, _DRAW, ds_args(seed, n, d, f0=std))
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^


# ---------------------------------------------------------------- biclusters


def _multinomial(total: Int, groups: Int, s: RandStream) -> List[Int]:
    """The sizes of `groups` equally likely groups of `total`: each is binomial of what is left."""
    var sizes = List[Int](length=groups, fill=0)
    var left = total
    for k in range(groups - 1):  # driver-loop: over the groups
        var taken = Int(rs_binomial_at(s, UInt64(k), Int64(left), identical_div(Float32(1.0), Float32(groups - k))))
        sizes[k] = taken
        left -= taken
    sizes[groups - 1] = left
    return sizes^


def ds_biclusters[C: DsColumn](answer: DsAnswer, rows_to: Int, cols_to: Int, n: Int, d: Int, row_groups: Int,
                               col_groups: Int, checkerboard: Bool, noise: Float32, low: Float32, high: Float32,
                               shuffle: Bool, seed: UInt64) raises -> C:
    """make_biclusters (a value on each diagonal block, 0 elsewhere) and make_checkerboard (a value on every block):
    the data, and one 0 / 1 row per bicluster over the rows and over the columns at the addresses `rows_to` and
    `cols_to`."""
    var count = row_groups * col_groups if checkerboard else row_groups
    var row_starts = 0
    var col_starts = row_groups + 1
    var rows_at = col_starts + col_groups + 1
    var cols_at = rows_at + n
    var c = C(answer, count, cols_at + d)
    try:
        c.put_longs(row_starts, ds_starts(_multinomial(n, row_groups, ds_stream(seed, DS_P_ROW_SIZES))))
        c.put_longs(col_starts, ds_starts(_multinomial(d, col_groups, ds_stream(seed, DS_P_COL_SIZES))))
        c.run[DS_CELL_GROUP](n, 1, _PLACE,
                             ds_args(seed, rows_at, n, DS_P_ROWS, ds_half(n, shuffle), row_starts, row_groups))
        c.run[DS_CELL_GROUP](d, 1, _PLACE,
                             ds_args(seed, cols_at, d, DS_P_COLS, ds_half(d, shuffle), col_starts, col_groups))
        c.run[DS_CELL_UNIFORM](count, 1, _DRAW, ds_args(seed, 0, 1, DS_P_CENTERS, f0=low, f1=ftz(high - low)))
        c.run[DS_CELL_BLOCK_WORD](n, d, _DRAW if noise > Float32(0.0) else _READ, ds_args(
            seed, d, col_groups, 1 if checkerboard else 0, rows_at, cols_at, f0=noise))
        # bicluster c of a checkerboard is the pair (c // col_groups, c % col_groups), of a diagonal (c, c)
        c.members(rows_to, count, n, rows_at, col_groups if checkerboard else 1, row_groups)
        c.members(cols_to, count, d, cols_at, 1, col_groups)
    except error:
        c.settle()  # RAISED WITH LAUNCHES QUEUED (module note)
        raise error^
    return c^
