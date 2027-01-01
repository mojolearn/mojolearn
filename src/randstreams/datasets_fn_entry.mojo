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
    return_distributions, hole), 21 hypercube, 22 return_X_y, 23 the X asked as a CSR matrix (or the matrix' format + 1),
    24 the Y, 26 the Y is an indicator matrix (0: a list of labels a sample), 27 the caller keeps device answers (the schema's
    "device_answers": core/function_call.mojo writes 1 for a device Session's function node, 0 for every other caller)
  floats (DATASETS_FN_FLOATS = 6): 0 noise (-1 None), 1 factor / flip_y / bias / alpha / cov, 2 class_sep /
    tail_strength / smallest_coef / minval, 3 largest_coef / maxval, 4 cluster_std or shift given as a number,
    5 scale given as a number

THE ANSWERS OF A CALLER THAT KEEPS THEM ON ITS DEVICE (lane w1009, 2026-12-28; int 27; the device column only). Each
answer array of at least one element is then DEVICE memory this entry makes BEFORE its generator's column exists
(`DsOut.words`: core/device_lent.mojo `LentAnswers.make`, on the session's context), which the column writes through a
view and never owns (randstreams/datasets_device.mojo), and which the RESULT owns after `_run` handed it over
(`LentAnswers.give_into`, after the column's `finish` waited and the column is gone). ONE owner at every moment; a raise
between the mint and the hand-over frees the words once, by the drop of `DsOut.stay`, after the queue drained
(core/device_result.mojo `DeviceAnswer.__deinit__`). Nothing is brought to the host but what cannot live on a device:
a text (make_classification's feature_info: the features' order, d int64 words, counted in the Session's record) and
the one count that sizes a CSR answer. The next node of the session reads the answers where they lie: no upload. Who
owns each buffer of each of the twenty generators, launch by launch: ~/mojolearn-evidence/w1009/owners.tsv. Every other
caller: host fields, written by the column's `finish`, as before."""
from std.math import isfinite
from checks.numerics import identical_mul64, identical_sqrt
from core.device_lent import LentAnswers, lent_home_counted  # lane w1009: the answers a caller keeps on its device
from core.fn_entry_kit import field_i64, fn_numbers
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_text_field,
)
from core.member_dtypes import MEMBER_F32, MEMBER_I32, MEMBER_I64, MEMBER_U8
from core.member_dtypes import member_dtype_bytes
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_store import ResultArray
from core.sparse_admit import SPARSE_CANONICAL, SPARSE_CSR
from formats.seam_sparse_make import seam_sparse_formatted  # make_sparse_spd_matrix in the formats beside csr
from randstreams.datasets_cells import (
    ClassPlan, DS_FRIEDMAN1, DS_FRIEDMAN2, DS_FRIEDMAN3, DS_HASTIE, DS_S_CURVE, DS_SWISS_HOLE, DS_SWISS_ROLL,
    DS_UNCORRELATED, DsF,
)
from randstreams.datasets_column import DS_RAN_DEVICE, DS_RAN_HOST, DsAnswer, DsColumn, DsWords, ds_kept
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
comptime _Y_MATRIX = 26
#: lane w1009: 1 when the caller keeps device answers (module note)
comptime _KEEPS = 27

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


struct DsOut(Movable):
    """THE ANSWER OF ONE CALL WHILE ITS GENERATOR FILLS IT (lane w1009; module note): the host fields in the RESULT's
    order, and, for a caller that keeps device answers (`there`), the ONE owner of each answer made on the device
    until `_run` hands it to the RESULT.

      fields  the host fields made so far, in the order they were asked for
      stay    the device answers made so far (core/device_lent.mojo `LentAnswers`: each remembers its place among the
              RESULT's fields, the number of fields, host and device, made before it)
      there   the caller keeps device answers. False in the host entry and for every caller but a device Session's
              node: `words` is then the host field the entry made before this lane, and `stay` stays empty

    A field's bytes do not move when the field does (its `data` is a list: the buffer stays where it was made), so the
    address `words` answers holds while later fields are appended."""
    var fields: List[ResultArray]
    var stay: LentAnswers
    var there: Bool
    #: the RESULT another entry made that is this call's whole answer (`_x_formatted`); 0: the fields above are it
    var handle: Int

    def __init__(out self, there: Bool):
        self.fields = List[ResultArray]()
        self.stay = LentAnswers(there)
        self.there = there
        self.handle = 0

    def words(mut self, var name: String, dtype: Int, shape: List[Int]) raises -> DsWords:
        """One more numeric field of the answer, of `dtype` and `shape`, after the fields made so far: where a column
        writes its words and how many there are. `there` and at least one element: device words `stay` owns (the
        address is a device address); else a host field (an answer of no element has no word to keep on a device)."""
        var count = f5_count(shape)
        if self.there and count > 0:
            var before = len(self.fields)
            var address = self.stay.make(name^, dtype, shape, count * member_dtype_bytes(dtype), before)
            return DsWords(address, count)
        return DsWords(self.home(name^, dtype, shape), count)

    def home(mut self, var name: String, dtype: Int, shape: List[Int]) raises -> Int:
        """One more numeric field in host memory whatever the caller keeps: its address."""
        self.fields.append(f5_field(name^, dtype, shape, False))
        return f5_addr(self.fields[len(self.fields) - 1])

    def stays(self, given: DsWords) -> Bool:
        """Whether `given`, which `words` answered, are device words that stay (else a host field's)."""
        return self.there and given.count > 0

    def answer(self, x: DsWords) -> DsAnswer:
        """A generator's answer over `x`, marked for the column when this caller keeps device answers."""
        var over = DsAnswer(x)
        over.there = self.there
        return over

    def text(mut self, var name: String, texts: List[String]):
        """One more field of texts (a list of str): host bytes always."""
        self.fields.append(f5_text_field(name^, texts, 1))

    def extents(mut self, var name: String, rows: Int, cols: Int):
        """One more int64 field of two words, (rows, cols): a CSR answer's shape, host words always."""
        var pair: List[Int] = [2]
        var shape = f5_field(name^, MEMBER_I64, pair, False)
        var to = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=f5_addr(shape))
        to[unsafe_offset=0] = Int64(rows)
        to[unsafe_offset=1] = Int64(cols)
        self.fields.append(shape^)


def _x_csr[C: DsColumn](mut c: C, name: String, rows: Int, cols: Int, mut made: DsOut) raises:
    """The column's answer x as the four fields of a CSR answer `name`, the library's one sparse form
    (image/patches_result.mojo): int64 offsets, int32 columns, float32 values, and the shape. The offsets, and with at
    least one entry the columns and the values, stay on the device for a caller that keeps device answers
    (`DsColumn.x_compress` decides by the same two words: `DsAnswer.there` and `entries`)."""
    var entries = c.x_entries(rows, cols)
    var indptr = made.words(name + ".indptr", MEMBER_I64, [rows + 1])
    var indices = made.words(name + ".indices", MEMBER_I32, [entries])
    var data = made.words(name + ".data", MEMBER_F32, [entries])
    made.extents(name + ".shape", rows, cols)
    c.x_compress(rows, cols, entries, indptr.to, indices.to, data.to)


def _x_matrix[C: DsColumn](mut c: C, rows: Int, cols: Int, mut made: DsOut) raises:
    """`_x_csr` as the record mojolearn.sparse's constructors answer (formats/sparse_make_entry.mojo `_answer`): the format,
    the shape and the count of entries, then the three arrays by scipy.sparse's names."""
    var entries = c.x_entries(rows, cols)
    made.fields.append(f5_text_field("format", [String("csr")], 0))
    made.extents("shape", rows, cols)
    made.fields.append(field_i64("nnz", entries))
    var data = made.words("data", MEMBER_F32, [entries])
    var indices = made.words("indices", MEMBER_I32, [entries])
    var indptr = made.words("indptr", MEMBER_I64, [rows + 1])
    c.x_compress(rows, cols, entries, indptr.to, indices.to, data.to)


def _x_formatted[C: DsColumn](mut c: C, rows: Int, cols: Int, format: Int, mut made: DsOut) raises -> Int:
    """The column's answer x (a column over words it keeps, for host answers) in another of scipy.sparse's formats, by the
    constructors' one conversion (formats/seam_sparse_make.mojo): the entries come out of the column as `_x_matrix`'s, and
    the RESULT the conversion made is the call's. Where the launches ran."""
    var entries = c.x_entries(rows, cols)
    var indptr = List[Int64](length=rows + 1, fill=Int64(0))
    var indices = List[Int32](length=max(entries, 1), fill=Int32(0))
    var data = List[Float32](length=max(entries, 1), fill=Float32(0))
    c.x_compress(rows, cols, entries, Int(indptr.unsafe_ptr()), Int(indices.unsafe_ptr()), Int(data.unsafe_ptr()))
    var ran = c.finish()  # (it waits: the entries are here)
    # the descriptor of a CSR matrix (core/sparse_admit.mojo `sparse_csr_descriptor`'s words, int64 offsets)
    var words: List[Int64] = [Int64(SPARSE_CSR), Int64(rows), Int64(cols), Int64(entries), Int64(Int(data.unsafe_ptr())),
                              Int64(MEMBER_F32), Int64(Int(indices.unsafe_ptr())), Int64(MEMBER_I32),
                              Int64(Int(indptr.unsafe_ptr())), Int64(MEMBER_I64), Int64(SPARSE_CANONICAL), Int64(0)]
    made.handle = seam_sparse_formatted(Int(words.unsafe_ptr()), rows, cols, format)
    _ = len(words) + len(indptr) + len(indices) + len(data)  # read through their addresses above
    return ran


def _l_csr[C: DsColumn](mut c: C, name: String, rows: Int, cols: Int, mut made: DsOut) raises:
    """The column's answer l (int64 values) as the four fields of a CSR answer `name` (`_x_csr`)."""
    var entries = c.l_entries(rows, cols)
    var indptr = made.words(name + ".indptr", MEMBER_I64, [rows + 1])
    var indices = made.words(name + ".indices", MEMBER_I32, [entries])
    var data = made.words(name + ".data", MEMBER_I64, [entries])
    made.extents(name + ".shape", rows, cols)
    c.l_compress(rows, cols, entries, indptr.to, indices.to, data.to)


def _l_lists[C: DsColumn](mut c: C, name: String, rows: Int, cols: Int, mut made: DsOut) raises:
    """The column's answer l (0 or 1) as each row's list of the columns it holds: the lists one after another, and where
    each begins. They are cut into fields of unequal lengths on the host (core/function_call.mojo `_nest_outputs`), so
    they are host words: of a session that keeps the other answers on its device two crossings, counted."""
    var entries = c.l_entries(rows, cols)
    var items = made.home(name, MEMBER_I32, [entries])
    var starts = made.home(name + "_starts", MEMBER_I64, [rows + 1])
    c.l_lists(rows, cols, entries, starts, items)
    if made.there:
        lent_home_counted()
        lent_home_counted()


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


def _blobs[C: DsColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut made: DsOut) raises -> Int:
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
    # (owners.tsv, make_blobs: X and y are made before the column exists and outlive it in `made`; the centers are a
    # table of the column's work words, copied out, or, for a caller that keeps device answers, left in device words
    # `made.stay` owns, before `finish` waits)
    var x = made.words("X", MEMBER_F32, _matrix(n, d))
    var answer = made.answer(x)
    answer.l = made.words("y", MEMBER_I64, [n])
    var c = ds_blobs[C](answer, n, d, starts, centers, stds, box[0], box[1], q[unsafe_offset=_SHUFFLE] != 0, seed)
    if q[unsafe_offset=_EXTRA] != 0:
        try:
            var table = made.words("centers", MEMBER_F32, [groups, d])
            if made.stays(table):
                c.leave_floats(0, groups * d, table.to)
            else:
                c.take_floats(0, groups * d, DsF(unsafe_from_address=table.to))
        except error:
            c.settle()  # (owners.tsv D2: a raise with the generator's launches queued waits before the column goes)
            raise error^
    return c.finish()


def _rings[C: DsColumn](moons: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                        mut made: DsOut) raises -> Int:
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
    # (owners.tsv, make_circles / make_moons: X and y made before the column; n = 0 gives host fields of no element)
    var x = made.words("X", MEMBER_F32, _matrix(n, 2))
    var answer = made.answer(x)
    answer.l = made.words("y", MEMBER_I64, [n])
    var c = ds_rings[C](answer, outer, inner, moons, Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=0]), q[unsafe_offset=_SHUFFLE] != 0, seed)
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
                                 mut made: DsOut) raises -> Int:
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
    # (owners.tsv, make_classification: X and y made before the column; the features' order comes home for the texts)
    var x = made.words("X", MEMBER_F32, _matrix(n, d))
    var plan = ClassPlan(n, d, informative, redundant, repeated, clusters)
    var answer = made.answer(x)
    answer.l = made.words("y", MEMBER_I64, [n])
    var c = ds_classification[C](answer, plan, classes, starts, Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), q[unsafe_offset=_HYPERCUBE] != 0,
                                 shift, scale, q[unsafe_offset=_SHUFFLE] != 0, seed)
    if q[unsafe_offset=_PAIR] == 0:
        var features = List[Int64]()  # (empty: no allocation)
        try:
            features = c.take_longs(plan.features(), d)
            if made.there:
                # lane w1009: a text lives on the host, so the d int64 words of the features' order are brought home
                # for it: one crossing, counted in the record of a session that keeps the other answers on its device
                lent_home_counted()
        except error:
            c.settle()  # (owners.tsv D2: a raise with the generator's launches queued waits before the column goes)
            raise error^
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
        made.text("feature_info", words)
    return c.finish()


def _regression[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var targets = q[unsafe_offset=_I10]
    # (owners.tsv, make_regression: X, y and, asked for, coef, all made before the column: the generator writes the
    # coefficients when `answer.z` has words)
    var x = made.words("X", MEMBER_F32, _matrix(n, d))
    var answer = made.answer(x)
    answer.y = made.words("y", MEMBER_F32, _squeezed(_matrix(n, targets)))
    if q[unsafe_offset=_EXTRA] != 0:
        answer.z = made.words("coef", MEMBER_F32, _squeezed(_matrix(d, targets)))
    var c = ds_regression[C](answer, n, d, min(d, q[unsafe_offset=_I6]), targets, Float32(f[unsafe_offset=1]), q[unsafe_offset=_RANK], Float32(f[unsafe_offset=2]),
                             Float32(f[unsafe_offset=0]), q[unsafe_offset=_SHUFFLE] != 0, seed)
    return c.finish()


def _quantiles[C: DsColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                            mut made: DsOut) raises -> Int:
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
    # (owners.tsv, make_gaussian_quantiles: X and y made before the column)
    var x = made.words("X", MEMBER_F32, _matrix(n, d))
    var answer = made.answer(x)
    answer.l = made.words("y", MEMBER_I64, [n])
    var c = ds_quantiles[C](answer, n, q[unsafe_offset=_CLASSES], mean, identical_sqrt(Float32(f[unsafe_offset=1])), q[unsafe_offset=_SHUFFLE] != 0, seed)
    return c.finish()


def _formula[C: DsColumn, KIND: Int](n: Int, d: Int, noise: Float64, target: String, seed: UInt64,
                                     mut made: DsOut) raises -> Int:
    # (owners.tsv, the five formula generators and the two surfaces: X and the target made before the column)
    var x = made.words("X", MEMBER_F32, _matrix(n, d))
    var answer = made.answer(x)
    answer.y = made.words(target.copy(), MEMBER_F32, [n])
    comptime if KIND >= DS_S_CURVE:
        var c = ds_surface[C, KIND](answer, n, Float32(noise), seed)
        return c.finish()
    else:
        var c = ds_formula[C, KIND](answer, n, d, Float32(noise), seed)
        return c.finish()


def _low_rank[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    # (owners.tsv, make_low_rank_matrix: X made before the column; the product writes it through the column's view)
    var x = made.words("X", MEMBER_F32, _matrix(q[unsafe_offset=_N], q[unsafe_offset=_D]))
    var c = ds_low_rank[C](made.answer(x), q[unsafe_offset=_N], q[unsafe_offset=_D], q[unsafe_offset=_RANK], Float32(f[unsafe_offset=2]), seed)
    return c.finish()


def _sparse_coded[C: DsColumn](q: F5IntPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var components = q[unsafe_offset=_I6]
    if q[unsafe_offset=_I7] > components:
        raise Error("ValueError: n_nonzero_coefs (" + String(q[unsafe_offset=_I7]) + ") must be at most n_components ("
                    + String(components) + ")")
    # (owners.tsv, make_sparse_coded_signal: the data, the dictionary and the codes, in the RESULT's order, all made
    # before the column)
    var data = made.words("data", MEMBER_F32, _squeezed(_matrix(n, d)))
    var answer = made.answer(data)
    answer.z = made.words("dictionary", MEMBER_F32, _squeezed(_matrix(components, d)))
    answer.y = made.words("code", MEMBER_F32, _squeezed(_matrix(n, components)))
    var c = ds_sparse_codes[C](answer, n, components, d, q[unsafe_offset=_I7], seed)
    return c.finish()


def _spd[C: DsColumn](q: F5IntPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    var n = q[unsafe_offset=_N]
    # (owners.tsv, make_spd_matrix: X made before the column; the product writes it through the column's view)
    var x = made.words("X", MEMBER_F32, _matrix(n, n))
    var c = ds_spd[C](made.answer(x), n, seed)
    return c.finish()


def _places(alpha: Float64, n: Int) -> Int:
    """SciPy's count of a random sparse n x n matrix's entries: Python's round((1 - alpha) n^2), a half to the even."""
    var exact = identical_mul64(1.0 - alpha, Float64(n * n))
    var count = Int(exact)
    var rest = exact - Float64(count)
    if rest > 0.5 or (rest == 0.5 and count % 2 == 1):
        count += 1
    return count


def _sparse_spd[C: DsColumn](q: F5IntPtr, f: F5FloatPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    var n = q[unsafe_offset=_N]
    if f[unsafe_offset=3] < f[unsafe_offset=2]:
        raise Error("ValueError: high - low < 0")
    var count = _places(f[unsafe_offset=1], _matrix(n, n)[0])
    var format = q[unsafe_offset=_X_SPARSE]  # 1 csr, 2 csc, 3 coo, 4 dia, 5 bsr: formats/sparse_make_run.mojo's codes + 1
    if format != 0:
        # (owners.tsv, make_sparse_spd_matrix as CSR: the dense matrix is the column's own and dies with it; the CSR
        # arrays are made by `_x_matrix` once the entries are counted. Another format is made on the host's entries: the
        # column then answers to the host whatever the caller keeps)
        var over = made.answer(ds_kept(n * n)) if format == 1 else DsAnswer(ds_kept(n * n))
        var c = ds_sparse_spd[C](over, n, count, q[unsafe_offset=_I8] != 0, Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]), seed)
        try:
            if format != 1:
                return _x_formatted(c, n, n, format - 1, made)
            _x_matrix(c, n, n, made)
        except error:
            c.settle()  # (owners.tsv D2: a raise with the generator's launches queued waits before the column goes)
            raise error^
        return c.finish()
    # (owners.tsv, make_sparse_spd_matrix, dense: the matrix made before the column)
    var x = made.words("precision", MEMBER_F32, [n, n])
    var c = ds_sparse_spd[C](made.answer(x), n, count, q[unsafe_offset=_I8] != 0, Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]), seed)
    return c.finish()


def _multilabel[C: DsColumn](q: F5IntPtr, seed: UInt64, mut made: DsOut) raises -> Int:
    var n = q[unsafe_offset=_N]
    var d = q[unsafe_offset=_D]
    var classes = q[unsafe_offset=_CLASSES]
    if q[unsafe_offset=_I6] == 0 and q[unsafe_offset=_I8] == 0:
        raise Error("ValueError: make_multilabel_classification: allow_unlabeled=False needs n_labels of at least 1 "
                    + "(a count with mean 0 is always 0)")
    var lists = q[unsafe_offset=_Y_MATRIX] == 0  # return_indicator=False
    if q[unsafe_offset=_I7] > Int(RS_COUNT_MAX):
        raise Error("ValueError: make_multilabel_classification: length must be at most 16777216")
    var prior = ds_class_prior(classes, seed)
    # (owners.tsv, make_multilabel_classification: a dense X, a dense Y and the word law p_w_c are made before the
    # column; a CSR X or Y is the column's own dense matrix, compressed by `_x_csr` / `_l_csr` after the launches; the
    # class probabilities p_c are host words written here, or, for a caller that keeps device answers, a device copy
    # of the table the generator uploaded into the first `classes` work words, which no launch writes)
    var answer = made.answer(ds_kept(_product(n, d)))
    answer.l = ds_kept(_product(n, classes))
    answer.z = ds_kept(_product(d, classes))
    if q[unsafe_offset=_X_SPARSE] == 0:
        answer.x = made.words("X", MEMBER_F32, [n, d])
    if q[unsafe_offset=_Y_SPARSE] == 0 and not lists:
        answer.l = made.words("Y", MEMBER_I64, [n, classes])
    var weights = DsWords(0, 0)
    if q[unsafe_offset=_EXTRA] != 0:
        weights = made.words("p_c", MEMBER_F32, [classes])
        if not made.stays(weights):
            var words = DsF(unsafe_from_address=weights.to)
            for k in range(classes):  # driver-loop: over the classes
                words[unsafe_offset=k] = prior[k]
        answer.z = made.words("p_w_c", MEMBER_F32, [d, classes])
    var c = ds_multilabel[C](answer, prior, n, d, q[unsafe_offset=_I6], q[unsafe_offset=_I7], q[unsafe_offset=_I8] != 0, seed)
    try:
        if made.stays(weights):
            c.leave_floats(0, classes, weights.to)
        if q[unsafe_offset=_X_SPARSE] != 0:
            _x_csr(c, "X", n, d, made)
        if q[unsafe_offset=_Y_SPARSE] != 0:
            _l_csr(c, "Y", n, classes, made)
        if lists:
            _l_lists(c, "Y_lists", n, classes, made)
    except error:
        c.settle()  # (owners.tsv D2: a raise with the generator's launches queued waits before the column goes)
        raise error^
    return c.finish()


def _biclusters[C: DsColumn](checkerboard: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, seed: UInt64,
                             mut made: DsOut) raises -> Int:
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
    # (owners.tsv, make_biclusters / make_checkerboard: X and the two member matrices, bytes, made before the column,
    # which is given the members' addresses)
    var x = made.words("X", MEMBER_F32, _matrix(shape[0], shape[1]))
    var rows = made.words("rows", MEMBER_U8, _matrix(count, shape[0]))
    var cols = made.words("cols", MEMBER_U8, _matrix(count, shape[1]))
    var c = ds_biclusters[C](made.answer(x), rows.to, cols.to, shape[0], shape[1],
                             row_groups, col_groups, checkerboard, Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]),
                             q[unsafe_offset=_SHUFFLE] != 0, seed)
    return c.finish()


def _generated[C: DsColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, mut made: DsOut) raises -> Int:
    """The generator of `operation` on the column C: its fields, and where its launches ran."""
    var seed = UInt64(q[unsafe_offset=_SEED])
    if operation == DATASETS_FN_BLOBS:
        return _blobs[C](a, q, f, seed, made)
    if operation == DATASETS_FN_CIRCLES or operation == DATASETS_FN_MOONS:
        return _rings[C](operation == DATASETS_FN_MOONS, a, q, f, seed, made)
    if operation == DATASETS_FN_CLASSIFICATION:
        return _classification[C](a, q, f, seed, made)
    if operation == DATASETS_FN_REGRESSION:
        return _regression[C](q, f, seed, made)
    if operation == DATASETS_FN_QUANTILES:
        return _quantiles[C](a, q, f, seed, made)
    if operation == DATASETS_FN_HASTIE:
        return _formula[C, DS_HASTIE](q[unsafe_offset=_N], 10, 0.0, "y", seed, made)
    if operation == DATASETS_FN_FRIEDMAN1:
        return _formula[C, DS_FRIEDMAN1](q[unsafe_offset=_N], q[unsafe_offset=_D], f[unsafe_offset=0], "y", seed, made)
    if operation == DATASETS_FN_FRIEDMAN2:
        return _formula[C, DS_FRIEDMAN2](q[unsafe_offset=_N], 4, f[unsafe_offset=0], "y", seed, made)
    if operation == DATASETS_FN_FRIEDMAN3:
        return _formula[C, DS_FRIEDMAN3](q[unsafe_offset=_N], 4, f[unsafe_offset=0], "y", seed, made)
    if operation == DATASETS_FN_UNCORRELATED:
        if q[unsafe_offset=_D] < 4:
            raise Error("ValueError: make_sparse_uncorrelated: n_features must be at least 4 (y reads the first four)")
        return _formula[C, DS_UNCORRELATED](q[unsafe_offset=_N], q[unsafe_offset=_D], 1.0, "y", seed, made)
    if operation == DATASETS_FN_S_CURVE:
        return _formula[C, DS_S_CURVE](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, made)
    if operation == DATASETS_FN_SWISS_ROLL:
        if q[unsafe_offset=_EXTRA] != 0:
            return _formula[C, DS_SWISS_HOLE](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, made)
        return _formula[C, DS_SWISS_ROLL](q[unsafe_offset=_N], 3, f[unsafe_offset=0], "t", seed, made)
    if operation == DATASETS_FN_LOW_RANK:
        return _low_rank[C](q, f, seed, made)
    if operation == DATASETS_FN_SPARSE_CODED:
        return _sparse_coded[C](q, seed, made)
    if operation == DATASETS_FN_SPD:
        return _spd[C](q, seed, made)
    if operation == DATASETS_FN_SPARSE_SPD:
        return _sparse_spd[C](q, f, seed, made)
    if operation == DATASETS_FN_MULTILABEL:
        return _multilabel[C](q, seed, made)
    return _biclusters[C](operation == DATASETS_FN_CHECKERBOARD, a, q, f, seed, made)


def _run[DEVICE: Bool](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """One call: the generator on its column, then the RESULT. Lane w1009 (module note; ~/mojolearn-evidence/w1009/
    owners.tsv): `made` holds the host fields and OWNS every answer made on the device from before the generator's
    column exists until the hand-over below, which comes after the column's `finish` waited and the column is gone.
    A raise before the hand-over drops `made`, which frees each device answer once, after the queue drained."""
    var keeps = False
    comptime if DEVICE:
        keeps = q[unsafe_offset=_KEEPS] != 0  # (one compare of a request word a call of the device column)
    var made = DsOut(keeps)
    var ran: Int
    comptime if DEVICE:
        ran = _generated[DsDevice](operation, a, q, f, made)
    else:
        ran = _generated[DsHost](operation, a, q, f, made)
    _served[DEVICE](ran)
    if made.handle != 0:  # (one compare a call)
        f5_ints(result)[unsafe_offset=0] = made.handle
        return
    # the hand-over: the host fields are moved out of `made` (AGENTS.md part 6: an owned field is transferred by a swap
    # with an empty value), then each device answer becomes the RESULT field that owns its words from here on, in its
    # place among them. Nothing is given for a call that made none (one length test)
    var fields = List[ResultArray]()
    swap(fields, made.fields)
    made.stay.give_into(fields)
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
