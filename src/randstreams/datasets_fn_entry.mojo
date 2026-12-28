# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SAMPLE GENERATORS' TYPED ENTRY "mojolearn.datasets.functions.v1" (lane w743, 2026-12-23): the twenty `make_*`
functions of sklearn.datasets (scikit-learn 1.9.1), described by core/schema/functions/datasets.json and computed by
randstreams/datasets_run.mojo. This file reads the call's words, makes scikit-learn's checks that need more than one
value (in its words), and mints the answer's fields in its order. `datasets_fn_entry_v1[DEVICE]`: False the host column
(randstreams/datasets_host.mojo), True this library's GPU (randstreams/datasets_device.mojo); the generator answers where
its launches ran, and a call whose launches ran elsewhere than asked is refused (`_served`), never answered.

THE REQUEST (descriptor; every word borrowed until return):
  addresses (DATASETS_FN_ADDRESSES = 4): the list values, float64 words: 0 n_samples (or shape), 1 centers, weights,
    n_clusters or mean, 2 cluster_std or shift, 3 center_box or scale
  ints (DATASETS_FN_INTS = 32): 0 random_state (0 for None), 1 n_samples (n_dim), 2 its form (0 an int, 1 a list),
    3 its count, 4 n_features, 5 shuffle, 6 n_informative / n_labels / n_components, 7 n_redundant / length /
    n_nonzero_coefs, 8 n_repeated / allow_unlabeled / norm_diag, 9 n_classes, 10 n_clusters_per_class / n_targets,
    11 the form of address 1's value (0 None, 1 an int, 2 a list), 12 the int, 13 the count, 14 its columns (0 a
    vector), 15 the form of address 2's value (0 None, 1 a number, 2 a list), 16 its count, 17 the form of address 3's
    value, 18 its count, 19 effective_rank (-1 None), 20 the answer's extra fields asked (return_centers, coef,
    return_distributions, hole), 21 hypercube, 22 return_X_y, 23 the X (or the matrix) asked as a CSR matrix, 24 the Y,
    25 return_indicator given as a bool, 26 that bool
  floats (DATASETS_FN_FLOATS = 6): 0 noise (-1 None), 1 factor / flip_y / bias / alpha / cov, 2 class_sep /
    tail_strength / smallest_coef / minval, 3 largest_coef / maxval, 4 cluster_std or shift given as a number,
    5 scale given as a number"""
from std.math import isfinite
from checks.numerics import identical_mul64, identical_sqrt
from core.fn_entry_kit import fn_numbers
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_field, f5_floats, f5_ints, f5_mint, f5_text_field
from core.member_abi import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from randstreams.datasets_cells import (
    ClassPlan, DS_FRIEDMAN1, DS_FRIEDMAN2, DS_FRIEDMAN3, DS_HASTIE, DS_S_CURVE, DS_SWISS_HOLE, DS_SWISS_ROLL,
    DS_UNCORRELATED, DsF,
)
from randstreams.datasets_column import DS_RAN_DEVICE, DS_RAN_HOST, DsAnswer, DsColumn, ds_kept, ds_to
from randstreams.datasets_device import DsDevice
from randstreams.datasets_host import DsHost
from randstreams.datasets_run import (
    ds_biclusters, ds_blobs, ds_class_prior, ds_classification, ds_formula, ds_low_rank, ds_multilabel, ds_quantiles,
    ds_regression, ds_rings, ds_sparse_codes, ds_sparse_spd, ds_spd, ds_starts, ds_surface,
)
from randstreams.stream import RS_COUNT_MAX

comptime DATASETS_FN_ABI = "mojolearn.datasets.functions.v1"
comptime DATASETS_FN_BLOBS = 0
comptime DATASETS_FN_CIRCLES = 1
comptime DATASETS_FN_MOONS = 2
comptime DATASETS_FN_CLASSIFICATION = 3
comptime DATASETS_FN_REGRESSION = 4
comptime DATASETS_FN_QUANTILES = 5
comptime DATASETS_FN_HASTIE = 6
comptime DATASETS_FN_FRIEDMAN1 = 7
comptime DATASETS_FN_FRIEDMAN2 = 8
comptime DATASETS_FN_FRIEDMAN3 = 9
comptime DATASETS_FN_S_CURVE = 10
comptime DATASETS_FN_SWISS_ROLL = 11
comptime DATASETS_FN_LOW_RANK = 12
comptime DATASETS_FN_SPARSE_CODED = 13
comptime DATASETS_FN_UNCORRELATED = 14
comptime DATASETS_FN_SPD = 15
comptime DATASETS_FN_SPARSE_SPD = 16
comptime DATASETS_FN_MULTILABEL = 17
comptime DATASETS_FN_BICLUSTERS = 18
comptime DATASETS_FN_CHECKERBOARD = 19
comptime DATASETS_FN_OPERATION_COUNT = 20
comptime DATASETS_FN_OPERATIONS = "0 make_blobs -;1 make_circles -;2 make_moons -;3 make_classification -;4 make_regression -;5 make_gaussian_quantiles -;6 make_hastie_10_2 -;7 make_friedman1 -;8 make_friedman2 -;9 make_friedman3 -;10 make_s_curve -;11 make_swiss_roll -;12 make_low_rank_matrix -;13 make_sparse_coded_signal -;14 make_sparse_uncorrelated -;15 make_spd_matrix -;16 make_sparse_spd_matrix -;17 make_multilabel_classification -;18 make_biclusters -;19 make_checkerboard -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime DATASETS_FN_ADDRESSES = 4
comptime DATASETS_FN_INTS = 32
comptime DATASETS_FN_FLOATS = 6

comptime _SEED = 0
comptime _N = 1
comptime _N_FORM = 2
comptime _N_COUNT = 3
comptime _D = 4
comptime _SHUFFLE = 5
comptime _I6 = 6
comptime _I7 = 7
comptime _I8 = 8
comptime _CLASSES = 9
comptime _I10 = 10
comptime _L1_FORM = 11
comptime _L1_INT = 12
comptime _L1_COUNT = 13
comptime _L1_COLS = 14
comptime _L2_FORM = 15
comptime _L2_COUNT = 16
comptime _L3_FORM = 17
comptime _L3_COUNT = 18
comptime _RANK = 19
comptime _EXTRA = 20
comptime _HYPERCUBE = 21
comptime _PAIR = 22
comptime _X_SPARSE = 23
comptime _Y_SPARSE = 24
comptime _Y_GIVEN = 25

#: the most elements an answer's matrix may have
comptime _MOST = 1 << 40


def _matrix(rows: Int, cols: Int) raises -> List[Int]:
    if rows > 0 and cols > _MOST // rows:
        raise Error("ValueError: Maximum allowed dimension exceeded: (" + String(rows) + ", " + String(cols) + ")")
    return [rows, cols]


def _product(rows: Int, cols: Int) raises -> Int:
    """The words of a matrix `_matrix` allows."""
    _ = _matrix(rows, cols)
    return rows * cols


def _f32(name: String, shape: List[Int]) -> ResultArray:
    return f5_field(name, MEMBER_F32, shape, False)


def _i64(name: String, shape: List[Int]) -> ResultArray:
    return f5_field(name, MEMBER_I64, shape, False)


def _csr_fields(name: String, data_type: Int, rows: Int, cols: Int, entries: Int, mut fields: List[ResultArray]):
    """The four fields of a CSR answer, the library's one sparse form (image/patches_result.mojo): the last four of
    `fields`, the shape written here."""
    fields.append(_i64(name + ".indptr", [rows + 1]))
    fields.append(f5_field(name + ".indices", MEMBER_I32, [entries], False))
    fields.append(f5_field(name + ".data", data_type, [entries], False))
    var words = List[Int64](length=2, fill=Int64(rows))
    words[1] = Int64(cols)
    var shape = _i64(name + ".shape", [2])
    for k in range(2):  # small-loop(the two extents)
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(shape))[unsafe_offset=k] = words[k]
    fields.append(shape^)


def _x_csr[C: DsColumn](mut c: C, name: String, rows: Int, cols: Int, mut fields: List[ResultArray]) raises:
    """The column's answer x as the CSR fields of `name`."""
    var entries = c.x_entries(rows, cols)
    _csr_fields(name, MEMBER_F32, rows, cols, entries, fields)
    var at = len(fields) - 4
    c.x_compress(rows, cols, entries, f5_addr(fields[at]), f5_addr(fields[at + 1]), f5_addr(fields[at + 2]))


def _l_csr[C: DsColumn](mut c: C, name: String, rows: Int, cols: Int, mut fields: List[ResultArray]) raises:
    var entries = c.l_entries(rows, cols)
    _csr_fields(name, MEMBER_I64, rows, cols, entries, fields)
    var at = len(fields) - 4
    c.l_compress(rows, cols, entries, f5_addr(fields[at]), f5_addr(fields[at + 1]), f5_addr(fields[at + 2]))


def _invalid(function: String, parameter: String, what: String, given: String) -> Error:
    return Error("InvalidParameterError: The '" + parameter + "' parameter of " + function + " must be " + what
                 + ". Got " + given + " instead.")


def _wholes(address: Int, count: Int, function: String, parameter: String, least: Int,
            what: String) raises -> List[Int]:
    """A list value's integers, each at least `least`."""
    var given = fn_numbers(address, count)
    var values = List[Int](capacity=count)
    for k in range(count):  # small-loop(a list value's elements)
        if not (given[k] >= Float64(least)) or given[k] > Float64(_MOST) or given[k] != Float64(Int(given[k])):
            raise _invalid(function, parameter, what, String(given[k]))
        values.append(Int(given[k]))
    return values^


def _singles(address: Int, count: Int, function: String, parameter: String) raises -> List[Float32]:
    """A list value's numbers as float32 words, all finite."""
    var given = fn_numbers(address, count)
    var values = List[Float32](capacity=max(count, 1))
    for k in range(count):  # small-loop(a list value's elements)
        var word = Float32(given[k])
        if not isfinite(word):
            raise Error("ValueError: " + function + ": " + parameter + " contains NaN, infinity or a value too large "
                        + "for dtype('float32').")
        values.append(word)
    return values^


def _squeezed(shape: List[Int]) -> List[Int]:
    """numpy.squeeze's shape."""
    var kept = List[Int]()
    for k in range(len(shape)):  # small-loop(an array's axes)
        if shape[k] != 1:
            kept.append(shape[k])
    return kept^


# ---------------------------------------------------------------- the functions, on the column C; each answers where it ran


def _blobs[C: DsColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                        mut fields: List[ResultArray]) raises -> Int:
    var who = String("make_blobs")
    var d = q[unsafe_offset=_D]
    var groups: Int
    var sizes = List[Int]()
    var form = q[unsafe_offset=_L1_FORM]
    if q[unsafe_offset=_N_FORM] == 0:
        groups = 3 if form == 0 else q[unsafe_offset=_L1_INT]
        if q[unsafe_offset=_N] < 1:
            raise _invalid(who, "n_samples", "an int in the range [1, inf) or an array-like", String(q[unsafe_offset=_N]))
        if form == 1 and groups < 1:
            raise _invalid(who, "centers", "an int in the range [1, inf), an array-like or None", String(groups))
    else:
        sizes = _wholes(a[unsafe_offset=0], q[unsafe_offset=_N_COUNT], who, "n_samples", 0, "an int in the range [1, inf) or an array-like")
        groups = len(sizes)
        if groups < 1:
            raise Error("ValueError: make_blobs: n_samples is empty")
        if form == 1:
            raise Error("ValueError: Parameter `centers` must be array-like. Got " + String(q[unsafe_offset=_L1_INT]) + " instead")
    var centers = List[Float32]()  # none: drawn in the box
    var box = List[Float32](length=2, fill=Float32(0.0))
    if form == 2:
        if q[unsafe_offset=_L1_COLS] < 1:
            raise Error("ValueError: Expected 2D array, got 1D array instead: centers must have shape (n_centers, "
                        + "n_features)")
        d = q[unsafe_offset=_L1_COLS]
        var rows = q[unsafe_offset=_L1_COUNT] // d
        if q[unsafe_offset=_N_FORM] != 0 and rows != groups:
            raise Error("ValueError: Length of `n_samples` not consistent with number of centers. Got n_samples with "
                        + String(groups) + " elements and " + String(rows) + " centers")
        groups = rows
        if groups < 1:
            raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(d) + ")) while a minimum of 1 "
                        + "is required.")
        centers = _singles(a[unsafe_offset=1], q[unsafe_offset=_L1_COUNT], who, "centers")
    else:
        box = _singles(a[unsafe_offset=3], 2, who, "center_box")
        if box[1] < box[0]:
            raise Error("ValueError: high - low < 0")
        _ = _matrix(groups, d)
    var stds: List[Float32]
    if q[unsafe_offset=_L2_FORM] == 2:
        if q[unsafe_offset=_L2_COUNT] != groups:
            raise Error("ValueError: Length of `clusters_std` not consistent with number of centers. Got "
                        + String(groups) + " centers and " + String(q[unsafe_offset=_L2_COUNT]) + " values in cluster_std")
        stds = _singles(a[unsafe_offset=2], groups, who, "cluster_std")
    else:
        stds = List[Float32](length=groups, fill=Float32(f[unsafe_offset=4]))
    for k in range(groups):  # driver-loop: over the groups
        if not (stds[k] >= Float32(0.0)) or not isfinite(stds[k]):
            raise _invalid(who, "cluster_std", "a float in the range [0.0, inf) or an array-like of them",
                           String(stds[k]))
    if q[unsafe_offset=_N_FORM] == 0:
        for k in range(groups):  # driver-loop: over the groups
            sizes.append(q[unsafe_offset=_N] // groups + (1 if k < q[unsafe_offset=_N] % groups else 0))
    var starts = ds_starts(sizes)
    var n = Int(starts[groups])
    var x = _f32("X", _matrix(n, d))
    var y = _i64("y", [n])
    var answer = DsAnswer(ds_to(x, n * d))
    answer.l = ds_to(y, n)
    var c = ds_blobs[C](answer, n, d, starts, centers, stds, box[0], box[1], q[unsafe_offset=_SHUFFLE] != 0, seed)
    fields.append(x^)
    fields.append(y^)
    if q[unsafe_offset=_EXTRA] != 0:
        var table = _f32("centers", [groups, d])
        c.take_floats(0, groups * d, DsF(unsafe_from_address=f5_addr(table)))
        fields.append(table^)
    return c.finish()


def _rings[C: DsColumn](moons: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                        mut fields: List[ResultArray]) raises -> Int:
    var who = String("make_moons") if moons else String("make_circles")
    var outer = q[unsafe_offset=_N] // 2
    var inner = q[unsafe_offset=_N] - outer
    if q[unsafe_offset=_N_FORM] != 0:
        if q[unsafe_offset=_N_COUNT] != 2:
            if moons:
                raise Error("ValueError: `n_samples` can be either an int or a two-element tuple.")
            raise Error("ValueError: When a tuple, n_samples must have exactly two elements.")
        var both = _wholes(a[unsafe_offset=0], 2, who, "n_samples", 0, "an int or a tuple of two ints of at least 0")
        outer = both[0]
        inner = both[1]
    elif q[unsafe_offset=_N] < (1 if moons else 0):
        raise _invalid(who, "n_samples", String("an int in the range [") + ("1" if moons else "0")
                       + ", inf) or an instance of 'tuple'", String(q[unsafe_offset=_N]))
    var n = outer + inner
    var x = _f32("X", _matrix(n, 2))
    var y = _i64("y", [n])
    var answer = DsAnswer(ds_to(x, 2 * n))
    answer.l = ds_to(y, n)
    var c = ds_rings[C](answer, outer, inner, moons, Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=0]), q[unsafe_offset=_SHUFFLE] != 0, seed)
    fields.append(x^)
    fields.append(y^)
    return c.finish()


def _per_feature(address: Int, form: Int, count: Int, number: Float64, d: Int, n: Int,
                 name: String) raises -> List[Float32]:
    """make_classification's shift or scale: one word a feature, or no word when it is to be drawn (None)."""
    if form == 0:
        return List[Float32]()
    if form == 1:
        return List[Float32](length=d, fill=Float32(number))
    if count != d and count != 1:
        raise Error("ValueError: operands could not be broadcast together with shapes (" + String(n) + "," + String(d)
                    + ") (" + String(count) + ",): " + name + " is one number or one per feature")
    var given = _singles(address, count, "make_classification", name)
    if count == d:
        return given^
    return List[Float32](length=d, fill=given[0])


def _classification[C: DsColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                                 mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var informative = q[unsafe_offset=_I6]
    var redundant = q[unsafe_offset=_I7]
    var repeated = q[unsafe_offset=_I8]
    var classes = q[unsafe_offset=_CLASSES]
    var per_class = q[unsafe_offset=_I10]
    if informative > d or redundant > d - informative or repeated > d - informative - redundant:
        raise Error("ValueError: Number of informative, redundant and repeated features must sum to less than the "
                    + "number of total features")
    if classes > _MOST // per_class or (informative < 40 and classes * per_class > (1 << informative)):
        raise Error("ValueError: n_classes(" + String(classes) + ") * n_clusters_per_class(" + String(per_class)
                    + ") must be smaller or equal 2**n_informative(" + String(informative) + ")="
                    + String(1 << min(informative, 62)))
    var weights = List[Float64]()
    if q[unsafe_offset=_L1_FORM] == 2:
        weights = fn_numbers(a[unsafe_offset=1], q[unsafe_offset=_L1_COUNT])
        if len(weights) != classes and len(weights) != classes - 1:
            raise Error("ValueError: Weights specified but incompatible with number of classes.")
        if len(weights) == classes - 1:
            var held = Float64(0.0)
            for k in range(classes - 1):  # small-loop(the class weights)
                held += weights[k]
            weights.append(1.0 - held)
    else:
        weights = List[Float64](length=classes, fill=1.0 / Float64(classes))
    var clusters = classes * per_class
    var sizes = List[Int](length=clusters, fill=0)
    var placed = 0
    for k in range(clusters):  # driver-loop: over the clusters
        # scikit-learn's own float64 expression, so the counts are its counts
        var share = identical_mul64(Float64(n), weights[k % classes]) / Float64(per_class)
        if not isfinite(share) or share < 0.0:
            raise Error("ValueError: make_classification: weights must be finite numbers of at least 0")
        sizes[k] = Int(min(share, Float64(n)))
        placed += sizes[k]
    if placed < n:
        var rest = n - placed
        for k in range(clusters):  # driver-loop: over the clusters
            sizes[k] += rest // clusters + (1 if k < rest % clusters else 0)
    var starts = ds_starts(sizes)  # (weights that sum to more than 1 fill the rows in the clusters' order)
    var shift = _per_feature(a[unsafe_offset=2], q[unsafe_offset=_L2_FORM], q[unsafe_offset=_L2_COUNT], f[unsafe_offset=4], d, n, "shift")
    var scale = _per_feature(a[unsafe_offset=3], q[unsafe_offset=_L3_FORM], q[unsafe_offset=_L3_COUNT], f[unsafe_offset=5], d, n, "scale")
    for j in range(len(scale)):  # small-loop(one word a feature)
        if q[unsafe_offset=_L3_FORM] == 1 and not (scale[j] > Float32(0.0)):
            raise _invalid("make_classification", "scale", "a float in the range (0.0, inf), an array-like or None",
                           String(scale[j]))
    var x = _f32("X", _matrix(n, d))
    var y = _i64("y", [n])
    var plan = ClassPlan(n, d, informative, redundant, repeated, clusters)
    var answer = DsAnswer(ds_to(x, n * d))
    answer.l = ds_to(y, n)
    var c = ds_classification[C](answer, plan, classes, starts, Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), q[unsafe_offset=_HYPERCUBE] != 0,
                                 shift, scale, q[unsafe_offset=_SHUFFLE] != 0, seed)
    fields.append(x^)
    fields.append(y^)
    if q[unsafe_offset=_PAIR] == 0:
        var features = c.take_longs(plan.features(), d)
        var words = List[String](capacity=d)
        for j in range(d):  # driver-loop: over the features' names
            var at = Int(features[j])
            if at < informative:
                words.append(String("informative"))
            elif at < informative + redundant:
                words.append(String("redundant"))
            elif at < informative + redundant + repeated:
                words.append(String("repeated"))
            else:
                words.append(String("random"))
        fields.append(f5_text_field("feature_info", words, 1))
    return c.finish()


def _regression[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var targets = q[unsafe_offset=_I10]
    var x = _f32("X", _matrix(n, d))
    var y = _f32("y", _squeezed(_matrix(n, targets)))
    var answer = DsAnswer(ds_to(x, n * d))
    answer.y = ds_to(y, n * targets)
    fields.append(x^)
    fields.append(y^)
    if q[unsafe_offset=_EXTRA] != 0:
        var coef = _f32("coef", _squeezed(_matrix(d, targets)))
        answer.z = ds_to(coef, d * targets)
        fields.append(coef^)
    var c = ds_regression[C](answer, n, d, min(d, q[unsafe_offset=_I6]), targets, Float32(f[unsafe_offset=1]), q[unsafe_offset=_RANK], Float32(f[unsafe_offset=2]),
                             Float32(f[unsafe_offset=0]), q[unsafe_offset=_SHUFFLE] != 0, seed)
    return c.finish()


def _quantiles[C: DsColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                            mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    if n < q[unsafe_offset=_CLASSES]:
        raise Error("ValueError: n_samples must be at least n_classes")
    var mean: List[Float32]
    if q[unsafe_offset=_L1_FORM] == 2:
        if q[unsafe_offset=_L1_COUNT] != d or q[unsafe_offset=_L1_COLS] > 0:
            raise Error("ValueError: mean and cov must have same length")
        mean = _singles(a[unsafe_offset=1], d, "make_gaussian_quantiles", "mean")
    else:
        mean = List[Float32](length=d, fill=Float32(0.0))
    var x = _f32("X", _matrix(n, d))
    var y = _i64("y", [n])
    var answer = DsAnswer(ds_to(x, n * d))
    answer.l = ds_to(y, n)
    var c = ds_quantiles[C](answer, n, q[unsafe_offset=_CLASSES], mean, identical_sqrt(Float32(f[unsafe_offset=1])), q[unsafe_offset=_SHUFFLE] != 0, seed)
    fields.append(x^)
    fields.append(y^)
    return c.finish()


def _formula[C: DsColumn, KIND: Int](n: Int, d: Int, noise: Float64, target: String, seed: UInt64,
                                     mut fields: List[ResultArray]) raises -> Int:
    var x = _f32("X", _matrix(n, d))
    var y = _f32(target, [n])
    var answer = DsAnswer(ds_to(x, n * d))
    answer.y = ds_to(y, n)
    fields.append(x^)
    fields.append(y^)
    comptime if KIND >= DS_S_CURVE:
        var c = ds_surface[C, KIND](answer, n, Float32(noise), seed)
        return c.finish()
    else:
        var c = ds_formula[C, KIND](answer, n, d, Float32(noise), seed)
        return c.finish()


def _low_rank[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var x = _f32("X", _matrix(q[unsafe_offset=_N], q[unsafe_offset=_D]))
    var c = ds_low_rank[C](DsAnswer(ds_to(x, q[unsafe_offset=_N] * q[unsafe_offset=_D])), q[unsafe_offset=_N], q[unsafe_offset=_D], q[unsafe_offset=_RANK], Float32(f[unsafe_offset=2]), seed)
    fields.append(x^)
    return c.finish()


def _sparse_coded[C: DsColumn](q: F5IntPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var components = q[unsafe_offset=_I6]
    if q[unsafe_offset=_I7] > components:
        raise Error("ValueError: n_nonzero_coefs (" + String(q[unsafe_offset=_I7]) + ") must be at most n_components ("
                    + String(components) + ")")
    var data = _f32("data", _squeezed(_matrix(n, d)))
    var atoms = _f32("dictionary", _squeezed(_matrix(components, d)))
    var codes = _f32("code", _squeezed(_matrix(n, components)))
    var answer = DsAnswer(ds_to(data, n * d))
    answer.y = ds_to(codes, n * components)
    answer.z = ds_to(atoms, components * d)
    var c = ds_sparse_codes[C](answer, n, components, d, q[unsafe_offset=_I7], seed)
    fields.append(data^)
    fields.append(atoms^)
    fields.append(codes^)
    return c.finish()


def _spd[C: DsColumn](q: F5IntPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var x = _f32("X", _matrix(n, n))
    var c = ds_spd[C](DsAnswer(ds_to(x, n * n)), n, seed)
    fields.append(x^)
    return c.finish()


def _places(alpha: Float64, n: Int) -> Int:
    """SciPy's count of a random sparse n x n matrix's entries: Python's round((1 - alpha) n^2), a half to the even."""
    var exact = identical_mul64(1.0 - alpha, Float64(n * n))
    var count = Int(exact)
    var rest = exact - Float64(count)
    if rest > 0.5 or (rest == 0.5 and count % 2 == 1):
        count += 1
    return count


def _sparse_spd[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    if f[unsafe_offset=3] < f[unsafe_offset=2]:
        raise Error("ValueError: high - low < 0")
    var count = _places(f[unsafe_offset=1], _matrix(n, n)[0])
    if q[unsafe_offset=_X_SPARSE] != 0:
        var c = ds_sparse_spd[C](DsAnswer(ds_kept(n * n)), n, count, q[unsafe_offset=_I8] != 0, Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]), seed)
        _x_csr(c, "precision", n, n, fields)
        return c.finish()
    var x = _f32("precision", [n, n])
    var c = ds_sparse_spd[C](DsAnswer(ds_to(x, n * n)), n, count, q[unsafe_offset=_I8] != 0, Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]), seed)
    fields.append(x^)
    return c.finish()


def _multilabel[C: DsColumn](q: F5IntPtr, seed: UInt64, mut fields: List[ResultArray]) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var classes = q[unsafe_offset=_CLASSES]
    if q[unsafe_offset=_I6] == 0 and q[unsafe_offset=_I8] == 0:
        raise Error("ValueError: make_multilabel_classification: allow_unlabeled=False needs n_labels of at least 1 "
                    + "(a count with mean 0 is always 0)")
    if q[unsafe_offset=_Y_GIVEN] != 0 and q[unsafe_offset=_Y_GIVEN + 1] == 0:
        raise Error("NotImplementedError: make_multilabel_classification: return_indicator=False (a list of label "
                    + "lists) is not carried; use 'dense' or 'sparse'")
    if q[unsafe_offset=_I7] > Int(RS_COUNT_MAX):
        raise Error("ValueError: make_multilabel_classification: length must be at most 16777216")
    var prior = ds_class_prior(classes, seed)
    var answer = DsAnswer(ds_kept(_product(n, d)))
    answer.l = ds_kept(_product(n, classes))
    answer.z = ds_kept(_product(d, classes))
    if q[unsafe_offset=_X_SPARSE] == 0:
        var x = _f32("X", [n, d])
        answer.x = ds_to(x, n * d)
        fields.append(x^)
    if q[unsafe_offset=_Y_SPARSE] == 0:
        var y = _i64("Y", [n, classes])
        answer.l = ds_to(y, n * classes)
        fields.append(y^)
    if q[unsafe_offset=_EXTRA] != 0:
        var weights = _f32("p_c", [classes])
        var words = DsF(unsafe_from_address=f5_addr(weights))
        for k in range(classes):  # driver-loop: over the classes
            words[unsafe_offset=k] = prior[k]
        fields.append(weights^)
        var law = _f32("p_w_c", [d, classes])
        answer.z = ds_to(law, d * classes)
        fields.append(law^)
    var c = ds_multilabel[C](answer, prior, n, d, q[unsafe_offset=_I6], q[unsafe_offset=_I7], q[unsafe_offset=_I8] != 0, seed)
    if q[unsafe_offset=_X_SPARSE] != 0:
        _x_csr(c, "X", n, d, fields)
    if q[unsafe_offset=_Y_SPARSE] != 0:
        _l_csr(c, "Y", n, classes, fields)
    return c.finish()


def _biclusters[C: DsColumn](checkerboard: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                             mut fields: List[ResultArray]) raises -> Int:
    var who = String("make_checkerboard") if checkerboard else String("make_biclusters")
    var shape = _wholes(a[unsafe_offset=0], 2, who, "shape", 1, "a tuple of two ints of at least 1")
    var row_groups = q[unsafe_offset=_L1_INT]
    var col_groups = row_groups
    if q[unsafe_offset=_L1_FORM] == 2:
        if q[unsafe_offset=_L1_COUNT] != 2:
            raise Error("ValueError: make_checkerboard: n_clusters is an int or (n_row_clusters, n_column_clusters), "
                        + "got " + String(q[unsafe_offset=_L1_COUNT]) + " values")
        var both = _wholes(a[unsafe_offset=1], 2, who, "n_clusters", 1, "an int in the range [1, inf) or an array-like of two")
        row_groups = both[0]
        col_groups = both[1]
    elif row_groups < 1:
        raise _invalid(who, "n_clusters", String("an int in the range [1, inf)")
                       + (" or an array-like" if checkerboard else ""), String(row_groups))
    if shape[0] > Int(RS_COUNT_MAX) or shape[1] > Int(RS_COUNT_MAX):
        raise Error("ValueError: " + who + ": each side of shape must be at most 16777216")
    var count = row_groups
    if checkerboard:
        _ = _matrix(row_groups, col_groups)
        count = row_groups * col_groups
    var x = _f32("X", _matrix(shape[0], shape[1]))
    var rows = f5_field("rows", MEMBER_U8, _matrix(count, shape[0]), False)
    var cols = f5_field("cols", MEMBER_U8, _matrix(count, shape[1]), False)
    var c = ds_biclusters[C](DsAnswer(ds_to(x, shape[0] * shape[1])), f5_addr(rows), f5_addr(cols), shape[0], shape[1],
                             row_groups, col_groups, checkerboard, Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]),
                             q[unsafe_offset=_SHUFFLE] != 0, seed)
    fields.append(x^)
    fields.append(rows^)
    fields.append(cols^)
    return c.finish()


def _generated[C: DsColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr,
                            mut fields: List[ResultArray]) raises -> Int:
    """The generator of `operation` on the column C: its fields, and where its launches ran."""
    var seed = UInt64(q[unsafe_offset=_SEED])
    if operation == DATASETS_FN_BLOBS:
        return _blobs[C](a, q, f, seed, fields)
    if operation == DATASETS_FN_CIRCLES or operation == DATASETS_FN_MOONS:
        return _rings[C](operation == DATASETS_FN_MOONS, a, q, f, seed, fields)
    if operation == DATASETS_FN_CLASSIFICATION:
        return _classification[C](a, q, f, seed, fields)
    if operation == DATASETS_FN_REGRESSION:
        return _regression[C](q, f, seed, fields)
    if operation == DATASETS_FN_QUANTILES:
        return _quantiles[C](a, q, f, seed, fields)
    if operation == DATASETS_FN_HASTIE:
        return _formula[C, DS_HASTIE](q[unsafe_offset=_N], 10, 0.0, "y", seed, fields)
    if operation == DATASETS_FN_FRIEDMAN1:
        return _formula[C, DS_FRIEDMAN1](q[unsafe_offset=_N], q[unsafe_offset=_D], f[unsafe_offset=0], "y", seed, fields)
    if operation == DATASETS_FN_FRIEDMAN2:
        return _formula[C, DS_FRIEDMAN2](q[unsafe_offset=_N], 4, f[unsafe_offset=0], "y", seed, fields)
    if operation == DATASETS_FN_FRIEDMAN3:
        return _formula[C, DS_FRIEDMAN3](q[unsafe_offset=_N], 4, f[unsafe_offset=0], "y", seed, fields)
    if operation == DATASETS_FN_UNCORRELATED:
        if q[unsafe_offset=_D] < 4:
            raise Error("ValueError: make_sparse_uncorrelated: n_features must be at least 4 (y reads the first four)")
        return _formula[C, DS_UNCORRELATED](q[unsafe_offset=_N], q[unsafe_offset=_D], 1.0, "y", seed, fields)
    if operation == DATASETS_FN_S_CURVE:
        return _formula[C, DS_S_CURVE](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, fields)
    if operation == DATASETS_FN_SWISS_ROLL:
        if q[unsafe_offset=_EXTRA] != 0:
            return _formula[C, DS_SWISS_HOLE](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, fields)
        return _formula[C, DS_SWISS_ROLL](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, fields)
    if operation == DATASETS_FN_LOW_RANK:
        return _low_rank[C](q, f, seed, fields)
    if operation == DATASETS_FN_SPARSE_CODED:
        return _sparse_coded[C](q, seed, fields)
    if operation == DATASETS_FN_SPD:
        return _spd[C](q, seed, fields)
    if operation == DATASETS_FN_SPARSE_SPD:
        return _sparse_spd[C](q, f, seed, fields)
    if operation == DATASETS_FN_MULTILABEL:
        return _multilabel[C](q, seed, fields)
    return _biclusters[C](operation == DATASETS_FN_CHECKERBOARD, a, q, f, seed, fields)


def _run[DEVICE: Bool](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var fields = List[ResultArray]()
    var ran: Int
    comptime if DEVICE:
        ran = _generated[DsDevice](operation, a, q, f, fields)
    else:
        ran = _generated[DsHost](operation, a, q, f, fields)
    _served[DEVICE](ran)
    f5_mint(fields^, result)


def _served[DEVICE: Bool](ran: Int) raises:
    """A generator whose launches ran elsewhere than on the column asked for is refused (AGENTS.md part 2 "a GPU request
    is never silently served on the CPU"). One compare a call."""
    if ran != (DS_RAN_DEVICE if DEVICE else DS_RAN_HOST):
        raise Error(String("RuntimeError: a mojolearn.datasets generator was asked to run on the ")
                    + ("GPU and ran on the CPU" if DEVICE else "CPU and ran on the GPU") + ": refused")


def datasets_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.datasets.functions.v1" on the column DEVICE names (module note)."""
    try:
        if (na != DATASETS_FN_ADDRESSES or np != DATASETS_FN_INTS or nf != DATASETS_FN_FLOATS or not aa or not pp
                or not ff or not result):
            raise Error("RuntimeError: mojolearn datasets entry: the request layout differs")
        if operation < 0 or operation >= DATASETS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn datasets entry: unknown operation " + String(operation))
        _run[DEVICE](operation, f5_ints(aa), f5_ints(pp), f5_floats(ff), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
