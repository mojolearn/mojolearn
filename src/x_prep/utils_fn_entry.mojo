# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF SCIKIT-LEARN'S NUMERICAL UTILITIES (lane w818, 2026-12-24): the table "mojolearn.utils.functions.v1"
(x_prep/function_rows_utils.mojo routes it; core/schema/functions/utils.json, utils_extmath.json, utils_sparsefuncs.json
and metrics_reduced.json describe its functions). scikit-learn 1.9.1: sklearn/utils/_chunking.py, class_weight.py,
extmath.py, sparsefuncs.py, and DistanceMetric's two conversions (metrics/_dist_metrics.pyx.tp).

Each function of data is ONE program on this library's x_prep transport (x_prep/fn_prog_run.mojo), whose units are
x_prep/utils_units.mojo's and the scalers': the CPU's cores on the CPU library, the device's threads on a GPU library,
the same words. Arithmetic is float32 (scikit-learn: the input's dtype, or float64); the docstrings say so.

THE OPERATIONS: UTILS_FN_* below.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (UTILS_FN_ADDRESSES): 0 the first array (or the list's table), 1 the second, 2 a vector (weights, last_mean,
    scale, indices), 3 last_var or class_weight's numbers, 4 last_n or class_weight's text keys joined by chr(31)
  ints (UTILS_FN_INTS): 0 the first array's dtype word, 1 its rank, 2 .. 9 its extents (a matrix: 2 n, 3 d), 10 the
    second's dtype word, 11 its rank, 12 .. 19 its extents, 20, 21 the lengths at addresses 2 and 3, 22 the byte length of
    the text keys, 23 axis, 24 axis given, 25 the function's flag (squared, u_based_decision, return_sum_weights,
    ignore_nan), 26 class_weight's form (0 None, 1 'balanced', 2 a dict) or the metric's code, 27 .. 29 n, batch_size /
    n_packs, min_batch_size / n_samples, 30 n_samples given, 31 last_n's rank, 32 .. 39 its extents
  floats (UTILS_FN_FLOATS): 0 min_value or p
THE RESULT: the fields each schema row names, minted here (core/fn_entry_kit.mojo FnResult).

A SPARSE FIRST ARRAY is the C library's descriptor, admitted once to CSR (core/member_csr_input.mojo). An elementwise
function works on its stored values and answers a CSR matrix; a reduction lays it out as a dense block in the program's own
device words first (`csr_dense_unit`, the count models' stage), so a line's answer is the dense matrix's, word for word.

AN ARRAY LENT ON THE DEVICE (lane w891; the schema's "device_read": its dtype word, or the descriptor's word of a sparse
matrix's values, carries core/device_write.mojo DEVICE_ARRAY_BIT) is read there by the program and the float32 answers are
device fields (x_prep/fn_prog_lent.mojo). A sparse matrix's index parts are checked on the host, its values are not read
there; the values of a CSC or COO matrix come to the host to be grouped by row, which the function says. One number and
whole counts are host values.

CARE: once per call: the request's checks, one program of a few stages, the answer's copy. The host loops here are over
axes, classes, outputs and batches; labels are encoded on the host as every estimator's are, and those lent on the device there (x_prep/lent_labels.mojo). No
state."""
from std.math import isfinite, isinf
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.class_weight_plan import class_weight_absent_values, class_weight_absent_words
from core.csr_structure_check import csr_structure_code_of, csr_structure_words, CSR_STRUCTURE_OK
from core.device_lent import LentAnswers, lent_home, on_device_array
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_sparse import HomeSparse, sparse_values_lent
from core.env_switches import xprep_r3
from core.fn_array_list import fn_array_list
from core.fn_entry_kit import (
    FnArray, FnIntPtr, FnF64Ptr, FnResult, fn_lent, fn_numbers, fn_shape_text, fn_text, FN_F32, FN_F64, FN_I32, FN_I64,
)
from core.fn_words import fn_word_int
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.abi.abi_core import MemberMatrix
from core.member_csr_input import MemberCsr, member_csr_admit, member_csr_offsets_check, MEMBER_LAYOUT_SPARSE
from core.member_labels import MEMBER_LABELS_TEXT
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append, result_ran_on_cpu
from core.result_store import result_at
from core.sparse_admit import SPARSE_COO, SPARSE_CSR, sparse_admit_csr32, sparse_desc_read
from decomposition.seam_sparse_product import seam_sparse_product  # the decomposition unit's product of two sparse matrices
from x_prep.blocked import XB
from x_prep.fn_prog_lent import FnProgLent
from x_prep.fn_prog_run import FnProgRun, fn_prog_run_kept, fn_select_plan
from x_prep.prep_encode_prog_run import EncProgram, enc_input
from x_prep.prep_fn_entry import (
    SPARSE_GROUPING_PART, SPARSE_GROUPING_WHY, _Labels, _copy_f32, _encode, _encode_there, _offsets_i32,
)
from x_prep.lent_labels import lent_codes_at, lent_label_column, lent_table_rows
from x_prep.prep_scprep_run import sp_rank_pairs_stages
from x_prep.preprocessing_program import prep_program_stage
from x_prep.order_quantile import ORDER_MEDIAN
from x_prep.sc_prep import (
    SP_DENSIFY, SP_GROUP_START, SP_ORDER_GATHER, SP_ORDER_QUANTILE, SP_SCATTER, SP_UT_BASE, SP_ZERO,
)
from x_prep.utils_units import (
    UT_CARTESIAN, UT_FOLD, UT_FORM_COUNT, UT_FORM_COUNT_FLOAT, UT_FORM_ROOT, UT_FORM_SUM, UT_MERGE, UT_MINMAX,
    UT_MINMAX_FOLD, UT_MODE, UT_MODE_FOLD, UT_RDIST, UT_RD_HAVERSINE, UT_RD_HAVERSINE_BACK, UT_RD_POWER,
    UT_RD_POWER_ROOT, UT_RD_ROOT, UT_RD_SAME, UT_RD_SQUARE, UT_ROW_OF, UT_SCALE, UT_SHIFT, UT_SIGN, UT_SIGN_FOLD, UT_SS,
    UT_SUM, UT_SWAP, UT_TAKE_NONZERO, UT_TAKE_VALUES, UT_VAR,
)

comptime UTILS_FN_ABI = "mojolearn.utils.functions.v1"
comptime UTILS_FN_GEN_BATCHES = 0
comptime UTILS_FN_GEN_EVEN_SLICES = 1
comptime UTILS_FN_CLASS_WEIGHT = 2
comptime UTILS_FN_SAMPLE_WEIGHT = 3
comptime UTILS_FN_SAFE_SQR = 4
comptime UTILS_FN_ROW_NORMS = 5
comptime UTILS_FN_SQUARED_NORM = 6
comptime UTILS_FN_DENSITY = 7
comptime UTILS_FN_NONNEGATIVE = 8
comptime UTILS_FN_SVD_FLIP = 9
comptime UTILS_FN_WEIGHTED_MODE = 10
comptime UTILS_FN_CARTESIAN = 11
comptime UTILS_FN_MEAN_VARIANCE = 12
comptime UTILS_FN_INCR_MEAN_VARIANCE = 13
comptime UTILS_FN_MIN_MAX = 14
comptime UTILS_FN_COUNT_NONZERO = 15
comptime UTILS_FN_COLUMN_SCALE = 16
comptime UTILS_FN_ROW_SCALE = 17
comptime UTILS_FN_DIST_TO_RDIST = 18
comptime UTILS_FN_RDIST_TO_DIST = 19
comptime UTILS_FN_SPARSE_DOT = 20
comptime UTILS_FN_MEDIAN_COLUMNS = 21
comptime UTILS_FN_SWAP_ROW = 22
comptime UTILS_FN_SWAP_COLUMN = 23
comptime UTILS_FN_OPERATION_COUNT = 24
comptime UTILS_FN_OPERATIONS = "0 gen_batches -;1 gen_even_slices -;2 compute_class_weight -;3 compute_sample_weight -;4 safe_sqr -;5 row_norms -;6 squared_norm -;7 density -;8 make_nonnegative min_value;9 svd_flip -;10 weighted_mode -;11 cartesian -;12 mean_variance_axis -;13 incr_mean_variance_axis -;14 min_max_axis -;15 count_nonzero -;16 inplace_column_scale -;17 inplace_row_scale -;18 dist_to_rdist p;19 rdist_to_dist p;20 safe_sparse_dot -;21 csc_median_axis_0 -;22 inplace_swap_row -;23 inplace_swap_column -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime UTILS_FN_ADDRESSES = 5
comptime UTILS_FN_INTS = 40
comptime UTILS_FN_FLOATS = 1

comptime _Q_DTYPE = 0
comptime _Q_RANK = 1
comptime _Q_N = 2
comptime _Q_D = 3
comptime _Q_DTYPE2 = 10
comptime _Q_RANK2 = 11
comptime _Q_N2 = 12
comptime _Q_D2 = 13
#: the dtype words (lent on the device or not) of a call's weights or scales, and of the statistics so far
comptime _Q_WEIGHTS_DTYPE = 14
comptime _Q_LAST_MEAN_DTYPE = 15
comptime _Q_LAST_VAR_DTYPE = 16
comptime _Q_LAST_N_DTYPE = 17
comptime _Q_COUNT2 = 20
comptime _Q_COUNT3 = 21
comptime _Q_KEY_BYTES = 22
comptime _Q_AXIS = 23
comptime _Q_AXIS_GIVEN = 24
comptime _Q_FLAG = 25
comptime _Q_FORM = 26
comptime _Q_A = 27
comptime _Q_B = 28
comptime _Q_C = 29
comptime _Q_C_GIVEN = 30
comptime _Q_RANK_N = 31

#: class_weight's forms
comptime _CW_NONE = 0
comptime _CW_BALANCED = 1
comptime _CW_DICT = 2

#: a metric's reduced distance (core/schema/functions/metrics_reduced.json): itself, its square, its p-th power, haversine
comptime _RD_SAME = 0
comptime _RD_SQUARE = 1
comptime _RD_MINKOWSKI = 2
comptime _RD_HAVERSINE = 3

#: x_prep/units.mojo's kinds this file stages: int words as floats, a matrix product, and the per-class sums of a block
comptime _OP_I2F = 10
comptime _OP_MATMUL = 13
comptime _OP_CSB_PART = 129


# ---------------------------------------------------------------- the program's pieces


struct _Program(Movable):
    """One call's program and the addresses of the caller's arrays it reads (owner k is `owners[k]`)."""
    var prog: EncProgram
    var owners: List[Int]
    #: lane w891: the arrays a caller lent on the device and the answers that stay there (x_prep/fn_prog_lent.mojo)
    var lent: FnProgLent
    #: a lent CSC or COO matrix whose values came to the host to be grouped by row: the function says so
    var grouped: Bool

    def __init__(out self):
        self.prog = EncProgram(xprep_r3("work"))
        self.owners = List[Int]()
        self.lent = FnProgLent()
        self.grouped = False

    def given(mut self, address: Int, words: Int) -> Int:
        """`words` 4-byte words of the caller's (or a list the entry holds past the run)."""
        self.owners.append(address)
        return enc_input(self.prog, words, len(self.owners) - 1)

    def there(mut self, address: Int, words: Int) raises -> Int:
        """`given`, of words lent at device `address`."""
        if words > 0:
            self.lent.source(len(self.owners), address, words)
        return self.given(address, words)

    def handed(mut self, address: Int, words: Int, dtype: Int) raises -> Int:
        """`there` or `given`, as the array's dtype word says."""
        return self.there(address, words) if on_device(dtype) else self.given(address, words)

    def run(mut self) raises -> FnProgRun:
        """The run of a program whose answer is read on the host (a count, a class's weight)."""
        return fn_prog_run_kept(fn_select_plan().route, self.prog, self.owners, self.lent.sources, self.lent.kept)

    def answer(mut self, mut fields: FnResult, which: Int, shape: List[Int], at: Int) raises -> Int:
        """Field `which` (4-byte elements), the program's words at `at`: its address, for `land` after the run."""
        return self.lent.answer(fields, which, shape, at)

    def say(self, mut fields: FnResult):
        """The notice of a lent matrix grouped on the host."""
        comptime if HOST_RAN_REPORTS:
            if self.grouped:
                fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text("utils", String(SPARSE_GROUPING_PART),
                                                                         String(SPARSE_GROUPING_WHY)))

    def run_into(mut self, mut fields: FnResult) raises -> FnProgRun:
        """The run, whose answers were named by `answer`."""
        self.say(fields)
        return self.lent.run(fn_select_plan().route, self.prog, self.owners, fields)

    def land(self, ran: FnProgRun, at: Int, to: Int, words: Int):
        self.lent.land(ran, at, to, words)


@fieldwise_init
struct _Lines(ImplicitlyCopyable, Movable):
    """L lines of m elements in an array (x_prep/utils_units.mojo THE LINES)."""
    var se: Int
    var sl: Int
    var m: Int
    var lines: Int

    def blocks(self) -> Int:
        return max(1, (self.m + XB - 1) // XB)


def _lines_of(axis: Int, n: Int, d: Int) -> _Lines:
    """The lines an axis of an n x d matrix is reduced along: 0 its columns, 1 its rows."""
    if axis == 0:
        return _Lines(d, 1, n, d)
    return _Lines(1, d, d, n)


struct _Matrix(Movable):
    """The first array of a call in its program: `values` its words (a CSR matrix's stored values), `count` of them; the
    CSR parts when `csr`, and what holds them."""
    var csr: Bool
    var n: Int
    var d: Int
    var count: Int
    var values: Int
    var indptr: Int
    var indices: Int
    var held: MemberCsr
    var offsets: List[Int32]

    def __init__(out self):
        self.csr = False
        self.n = 0
        self.d = 0
        self.count = 0
        self.values = -1
        self.indptr = -1
        self.indices = -1
        self.held = MemberCsr()
        self.offsets = List[Int32]()


def _matrix(mut p: _Program, a: FnIntPtr, q: FnIntPtr, who: String, which: Int = 0) raises -> _Matrix:
    """The first array of the call (`which` 1: the second), dense of any rank or CSR."""
    var x = _Matrix()
    var at = which * _Q_DTYPE2  # (the second array's words are the first's, ten further on)
    x.n = q[unsafe_offset=at + _Q_N]
    x.d = q[unsafe_offset=at + _Q_D]
    if (q[unsafe_offset=at + _Q_DTYPE] & MEMBER_LAYOUT_SPARSE) == 0:
        x.count = 1
        for k in range(q[unsafe_offset=at + _Q_RANK]):  # small-loop(the axes: at most 8)
            x.count *= q[unsafe_offset=at + _Q_N + k]
        x.values = p.there(a[unsafe_offset=which], x.count) if on_device(q[unsafe_offset=at + _Q_DTYPE]) else p.given(a[unsafe_offset=which], x.count)
        return x^
    x.csr = True
    # (lane w891) the values may be lent on the device: the structure is checked here, the values are never read here
    var lent = sparse_values_lent(a[unsafe_offset=which])
    if lent and Int(fn_lent[DType.int64](a[unsafe_offset=which], 1)[0]) != SPARSE_CSR:
        _grouped(p, x, a[unsafe_offset=which], q[unsafe_offset=at + _Q_DTYPE], who)
        lent = False
    else:
        x.held = member_csr_admit(MemberMatrix(a[unsafe_offset=which], x.n, x.d, q[unsafe_offset=at + _Q_DTYPE]), who)
    member_csr_offsets_check(x.held, who)
    x.count = x.held.nnz
    var structure = csr_structure_code_of[DType.int64, DType.int32](x.held.words[0], x.held.words[1], x.n, x.d, x.count)
    if structure != CSR_STRUCTURE_OK:
        raise Error("ValueError: " + csr_structure_words(structure, x.n, x.d, x.count))
    x.offsets = _offsets_i32(x.held, x.n)
    x.indptr = p.given(Int(x.offsets.unsafe_ptr()), x.n + 1)
    x.indices = p.given(x.held.words[1], x.count)
    x.values = p.there(x.held.words[2], x.count) if lent else p.given(x.held.words[2], x.count)
    return x^


def _grouped(mut p: _Program, mut x: _Matrix, address: Int, dtype: Int, who: String) raises:
    """A CSC or COO matrix whose float32 values are lent on the device: they come to the host, where the core's one
    admission groups the matrix by row and sums its repeated entries. `run_into` says so."""
    var home = HomeSparse()
    x.held = member_csr_admit(MemberMatrix(home.address_of(address), x.n, x.d, dtype), who)
    _ = home^  # read through its address above
    p.grouped = True


def _dense(mut p: _Program, x: _Matrix) -> Int:
    """The matrix's n x d dense words (laid out by a stage where it is CSR)."""
    if not x.csr:
        return x.values
    var block = p.prog.work(x.n * x.d)
    if x.n > 0 and x.d > 0:
        prep_program_stage(p.prog.program, SP_DENSIFY, x.n, x.indptr, x.indices, x.values, x.d, block)
    return block


def _fold(mut p: _Program, part: Int, g: _Lines, form: Int, den: Int = -1) -> Int:
    var to = p.prog.alloc(g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_FOLD, g.lines, part, g.blocks(), g.lines, to, form, den)
    return to


def _sums(mut p: _Program, x: Int, g: _Lines, weights: Int, take: Int) -> Int:
    """The blocks' two rows of partials: the weighted sums, then the weights (or counts) summed."""
    var nb = g.blocks()
    var part = p.prog.work(2 * nb * g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_SUM, nb * g.lines, x, g.se, g.sl, g.m, g.lines, weights, take, part,
                       nb)
    return part


def _squares(mut p: _Program, x: Int, g: _Lines, weights: Int, mean: Int) -> Int:
    var nb = g.blocks()
    var part = p.prog.work(2 * nb * g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_SS, nb * g.lines, x, g.se, g.sl, g.m, g.lines, weights, mean, part,
                       nb)
    return part


def _mean_variance(mut p: _Program, x: Int, g: _Lines, weights: Int) -> Tuple[Int, Int, Int]:
    """(mean, variance, weight) of each line, over its values that are not NaN."""
    var part = _sums(p, x, g, weights, UT_TAKE_VALUES)
    var weight = _fold(p, part + g.blocks() * g.lines, g, UT_FORM_COUNT_FLOAT if weights < 0 else UT_FORM_SUM)
    var mean = _fold(p, part, g, UT_FORM_SUM, weight)
    var squares = _squares(p, x, g, weights, mean)
    var variance = p.prog.alloc(g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_VAR, g.lines, squares, g.blocks(), g.lines, weight, variance)
    return (mean, variance, weight)


def _minmax(mut p: _Program, x: Int, g: _Lines, skip: Bool) -> Tuple[Int, Int]:
    var nb = g.blocks()
    var part = p.prog.work(3 * nb * g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_MINMAX, nb * g.lines, x, g.se, g.sl, g.m, g.lines, part, nb)
    var lo = p.prog.alloc(g.lines)
    var hi = p.prog.alloc(g.lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_MINMAX_FOLD, g.lines, part, nb, g.lines, lo, hi, 1 if skip else 0)
    return (lo, hi)


def _scaled(mut p: _Program, x: Int, count: Int, factor: Int, div: Int, mod: Int, more: Int = -1, at: Int = -1) -> Int:
    """`count` words: x times factor[(t // div) % mod], or factor[at[t]]; plus the one word at `more`."""
    var to = p.prog.alloc(count)
    if count > 0:
        prep_program_stage(p.prog.program, SP_UT_BASE + UT_SCALE, count, x, factor, div, mod, more, to, at)
    return to


def _answered(mut p: _Program, var fields: FnResult, shape: List[Int], at: Int) raises -> Int:
    """The program run and `fields` minted, field 0 of `shape` the program's words at `at`."""
    var to = p.answer(fields, 0, shape, at)
    var ran = p.run_into(fields)
    p.land(ran, at, to, _product(shape))
    _ = ran^  # read above
    return fields.mint()


def _named(var names: List[String], var dtypes: List[Int]) -> FnResult:
    return FnResult(names^, dtypes^)


def _extents(q: FnIntPtr, rank_slot: Int) -> List[Int]:
    var dims = List[Int]()
    for k in range(q[unsafe_offset=rank_slot]):  # small-loop(the axes: at most 8)
        dims.append(q[unsafe_offset=rank_slot + 1 + k])
    return dims^


def _product(dims: List[Int]) -> Int:
    var count = 1
    for k in range(len(dims)):  # small-loop(the axes)
        count *= dims[k]
    return count


def _elementwise_answer(mut p: _Program, name: String, x: _Matrix, dims: List[Int], at: Int) raises -> Int:
    """The run of an elementwise function and its answer, minted: an array of the input's shape, or the CSR matrix of the
    input's structure."""
    if not x.csr:
        return _answered(p, _named([name], [FN_F32]), dims, at)
    var fields = _named([name + ".indptr", name + ".indices", name + ".data", name + ".shape"],
                        [FN_I64, FN_I32, FN_F32, FN_I64])
    var offsets = fn_lent[DType.int64](fields.alloc(0, [x.n + 1]), x.n + 1)
    for i in range(x.n + 1):  # driver-loop: over the CSR row offsets (structure)
        offsets[i] = Int64(x.offsets[i])
    _copy_f32(x.held.words[1], fields.alloc(1, [x.count]), x.count)  # int32 words, moved as their bytes
    var values = p.answer(fields, 2, [x.count], at)
    var ran = p.run_into(fields)
    p.land(ran, at, values, x.count)
    _ = ran^  # read above
    fields.alloc_ints(3, [2], [x.n, x.d])
    return fields.mint()


# ---------------------------------------------------------------- gen_batches, gen_even_slices


def _slices(even: Bool, q: FnIntPtr) raises -> Int:
    """The (start, stop) pairs of scikit-learn's two slice generators, in order (sklearn/utils/_chunking.py)."""
    var n = q[unsafe_offset=_Q_A]
    var pairs = List[Int]()
    var start = 0
    if even:
        var packs = q[unsafe_offset=_Q_B]
        for pack in range(min(packs, n)):  # driver-loop: over the slices (an empty one is not given)
            var end = start + n // packs + (1 if pack < n % packs else 0)
            var stop = min(end, q[unsafe_offset=_Q_C]) if q[unsafe_offset=_Q_C_GIVEN] != 0 else end
            pairs.append(start)
            pairs.append(stop)
            start = stop
    else:
        var size = q[unsafe_offset=_Q_B]
        for _ in range(n // size):  # driver-loop: over the batches
            var end = start + size
            if end + q[unsafe_offset=_Q_C] > n:
                continue
            pairs.append(start)
            pairs.append(end)
            start = end
        if start < n:
            pairs.append(start)
            pairs.append(n)
    var fields = _named([String("slices")], [FN_I64])
    fields.alloc_ints(0, [len(pairs) // 2, 2], pairs)
    comptime if HOST_RAN_REPORTS:
        result_ran_on_cpu(fields.fields, "the slices are a few integers, each made from the one before it")
    return fields.mint()


# ---------------------------------------------------------------- compute_class_weight, compute_sample_weight


struct _ClassWeight(Movable):
    """class_weight as the call gives it: its form, and a dict's keys (numbers, or texts) with their values."""
    var form: Int
    var numbers: List[Float64]
    var texts: List[String]
    var weights: List[Float64]

    def __init__(out self, a: FnIntPtr, q: FnIntPtr) raises:
        self.form = fn_word_int(q, _Q_FORM)
        self.numbers = List[Float64]()
        self.texts = List[String]()
        self.weights = List[Float64]()
        if self.form != _CW_DICT:
            return
        var lent = fn_numbers(a[unsafe_offset=3], q[unsafe_offset=_Q_COUNT3])
        if q[unsafe_offset=_Q_KEY_BYTES] > 0:
            var joined = fn_text(a[unsafe_offset=4], q[unsafe_offset=_Q_KEY_BYTES])
            for part in joined.split("\x1f"):  # small-loop(the dict's keys)
                self.texts.append(String(part))
            self.weights = lent^
            return
        var n = len(lent) // 2
        for k in range(n):  # small-loop(the dict's keys, then their values)
            self.numbers.append(lent[k])
            self.weights.append(lent[n + k])

    def size(self) -> Int:
        return len(self.weights)

    def at(self, labels: _Labels, c: Int) -> Int:
        """The dict's entry for class c, or -1: a numeric class by its number, a text class by its text."""
        if labels.is_text():
            if len(self.texts) == 0:
                return -1
            var name = labels.label_text(c)
            for k in range(len(self.texts)):  # small-loop(the dict's keys)
                if self.texts[k] == name:
                    return k
            return -1
        var value = _class_number(labels, c)
        for k in range(len(self.numbers)):  # small-loop(the dict's keys)
            if self.numbers[k] == value:
                return k
        return -1

    def of(self, labels: _Labels) raises -> List[Float64]:
        """One weight per class of `labels`: the dict's, 1 where it names none; scikit-learn's refusal when a class has
        none and a key names no class."""
        var k = labels.count()
        var found = List[Float64](length=k, fill=1.0)
        var bare = List[Int]()
        for c in range(k):  # driver-loop: over the classes
            var at = self.at(labels, c)
            if at < 0:
                bare.append(c)
            else:
                found[c] = self.weights[at]
        if len(bare) > 0 and k - len(bare) != self.size():
            if not labels.is_text():
                var values = List[Float64]()
                for i in range(len(bare)):  # small-loop(the classes without a weight, a refusal's words)
                    values.append(_class_number(labels, bare[i]))
                raise Error("ValueError: " + class_weight_absent_values(values))
            var listed = String("[")
            for i in range(len(bare)):  # small-loop(the classes without a weight, a refusal's words)
                listed += (", '" if i > 0 else "'") + labels.label_text(bare[i]) + "'"
            raise Error("ValueError: " + class_weight_absent_words(listed + "]"))
        return found^


def _class_number(labels: _Labels, c: Int) -> Float64:
    return Float64(labels.int_value(c)) if labels.kind == 0 else labels.float_value(c)


def _class_order(x: _Labels, i: Int, y: _Labels, j: Int) raises -> Int:
    """-1, 0 or 1: class i of x against class j of y, in the order both lists are sorted in."""
    if x.is_text() != y.is_text():
        raise Error("ValueError: y contains previously unseen labels: the labels of y and of classes are of two kinds "
                    + "(text and numbers)")
    if x.is_text():
        var one = x.label_text(i)
        var two = y.label_text(j)
        return 0 if one == two else (-1 if one < two else 1)
    if x.kind == 0 and y.kind == 0:
        var one = x.int_value(i)
        var two = y.int_value(j)
        return 0 if one == two else (-1 if one < two else 1)
    var one = _class_number(x, i)
    var two = _class_number(y, j)
    return 0 if one == two else (-1 if one < two else 1)


def _one_column(q: FnIntPtr, dtype_slot: Int, name: String) raises:
    """A label array "[m] or [m,t]" of numbers has one column (t: a text array's byte count)."""
    if q[unsafe_offset=dtype_slot] != MEMBER_LABELS_TEXT and q[unsafe_offset=dtype_slot + 3] != 1:
        raise Error("ValueError: " + name + " should be a 1d array, got an array of shape (" + String(q[unsafe_offset=dtype_slot + 2])
                    + ", " + String(q[unsafe_offset=dtype_slot + 3]) + ") instead.")


def _balanced(codes: Int, there: Bool, n: Int, k: Int, weights: Int, weights_dtype: Int) raises -> List[Float64]:
    """scikit-learn's balanced weight of each of the k classes: the samples' total weight over k times the class's. The
    per-class weights are one program (`csb_part_unit`'s blocks, the naive Bayes counts, folded); a class of no sample is
    given -1. `codes`: the address of the samples' n int32 classes, on the device where `there`; `weights`: that of their
    float32 weights, or 0, with its dtype word."""
    var p = _Program()
    var words = p.there(codes, n) if there else p.given(codes, n)
    var w = p.handed(weights, n, weights_dtype) if weights != 0 else -1
    var g = _Lines(1, 0, n, k)
    var nb = g.blocks()
    var labels = p.prog.work(n)
    var sums = p.prog.work(nb * k)
    var parts = p.prog.work(nb * k)
    prep_program_stage(p.prog.program, _OP_I2F, n, words, labels)
    prep_program_stage(p.prog.program, _OP_CSB_PART, nb * k, labels, n, 1, labels, k, sums, parts, nb, w)
    var at = _fold(p, parts, g, UT_FORM_SUM if weights != 0 else UT_FORM_COUNT)
    var ran = p.run()
    var found = List[Float64](length=k, fill=-1.0)
    var total = Float64(n)
    if weights != 0:
        var summed = fn_lent[DType.float32](ran.address() + 4 * at, k)
        total = 0.0
        for c in range(k):  # driver-loop: over the classes
            found[c] = Float64(summed[c])
            total += found[c]
    else:
        var counted = fn_lent[DType.int32](ran.address() + 4 * at, k)
        for c in range(k):  # driver-loop: over the classes
            found[c] = Float64(counted[c])
    _ = ran^  # read above
    var present = 0
    for c in range(k):  # driver-loop: over the classes
        if weights != 0 or found[c] > 0.0:
            present += 1
    for c in range(k):  # driver-loop: over the classes
        found[c] = total / identical_mul64(Float64(present), found[c]) if weights != 0 or found[c] > 0.0 else -1.0
    return found^


def _coded(address: Int, dtype: Int, n: Int, mut rooms: LentAnswers, mut codes_at: Int) raises -> _Labels:
    """The classes of n labels, and into `codes_at` where their codes lie: on the device, in a room of `rooms`, for labels lent
    there, else in the value itself."""
    if on_device(dtype) and n > 0:
        return _encode_there(address, dtype, n, rooms, codes_at)
    var held = _encode(address, dtype & ~DEVICE_ARRAY_BIT, n)
    codes_at = Int(held.codes.unsafe_ptr())
    return held^


def _compute_class_weight(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`compute_class_weight(class_weight, *, classes, y, sample_weight=None)`: one weight per entry of `classes`."""
    var given = _ClassWeight(a, q)
    _one_column(q, _Q_DTYPE, "y")
    _one_column(q, _Q_DTYPE2, "classes")
    var n = q[unsafe_offset=_Q_N]
    if n < 1:
        raise Error("ValueError: y contains no labels")
    if a[unsafe_offset=2] != 0 and q[unsafe_offset=_Q_COUNT2] != n:
        raise Error("ValueError: sample_weight.shape == (" + String(q[unsafe_offset=_Q_COUNT2]) + ",), expected (" + String(n) + ",)!")
    # labels lent on the device are sorted and coded there; their classes, a list of names as in every other call, come home
    var rooms = LentAnswers(True)
    var y_there = on_device(q[unsafe_offset=_Q_DTYPE])
    var u = q[unsafe_offset=_Q_N2]
    var asked_there = on_device(q[unsafe_offset=_Q_DTYPE2]) and u > 0
    var held_at = 0
    var asked_at = 0
    var held = _coded(a[unsafe_offset=0], q[unsafe_offset=_Q_DTYPE], n, rooms, held_at)
    var asked = _coded(a[unsafe_offset=1], q[unsafe_offset=_Q_DTYPE2], u, rooms, asked_at)
    # each class asked for among y's classes (both sorted, walked once together)
    var place = List[Int](length=asked.count(), fill=-1)
    var c = 0
    var all_asked = True
    for s in range(asked.count()):  # driver-loop: over the classes asked for
        while c < held.count():  # small-loop(y's classes, once in all)
            var order = _class_order(held, c, asked, s)
            if order > 0:
                break
            if order == 0:
                place[s] = c
            else:
                all_asked = False
            c += 1
            if order == 0:
                break
    if c < held.count() or not all_asked:
        raise Error("ValueError: classes should include all valid labels that can be in y")
    var weights = List[Float64](length=asked.count(), fill=1.0)
    if given.form == _CW_BALANCED:
        for s in range(asked.count()):  # driver-loop: over the classes asked for
            if place[s] < 0:
                raise Error("ValueError: classes should have valid labels that are in y")
        var balanced = _balanced(held_at, y_there, n, held.count(), a[unsafe_offset=2], q[unsafe_offset=_Q_WEIGHTS_DTYPE])
        _ = len(held.codes)  # read through its address above
        for s in range(asked.count()):  # driver-loop: over the classes asked for
            weights[s] = balanced[place[s]]
    elif given.form == _CW_DICT and given.size() > 0:
        weights = given.of(asked)
    var fields = _named([String("weight")], [FN_F64])
    if u > 0 and (y_there or asked_there or (a[unsafe_offset=2] != 0 and on_device(q[unsafe_offset=_Q_WEIGHTS_DTYPE]))):
        var left = LentAnswers(True)
        lent_table_rows(weights, asked_at, asked_there, u, left.alloc(fields, 0, [u]))
        left.give(fields)
        _ = len(asked.codes)  # read through its address above
        _ = rooms^
        return fields.mint()
    var to = fn_lent[DType.float64](fields.alloc(0, [q[unsafe_offset=_Q_N2]]), q[unsafe_offset=_Q_N2])
    for i in range(q[unsafe_offset=_Q_N2]):  # driver-loop: over `classes` as the caller lists them
        to[i] = weights[Int(asked.codes[i])]
    comptime if HOST_RAN_REPORTS:
        # (lane w925: the whole call is a pass over y's labels there, and the record said the GPU ran it)
        fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text("utils.compute_class_weight",
                      "the sorting and counting of the labels", "labels of any dtype, text too, are told apart by the host's pass"))
    return fields.mint()


def _label_column(address: Int, dtype: Int, n: Int, cols: Int, k: Int) -> List[UInt64]:
    """Column k of an n x cols label matrix, contiguous (4- or 8-byte elements), over the host's cores."""
    var held = List[UInt64](length=max(n, 1), fill=UInt64(0))
    var tasks = host_predict_task_count_work(n, 2 * n)  # a row: one label read and stored in its own place
    var chunk = host_predict_chunk(n, tasks)
    if dtype == FN_F64 or dtype == FN_I64:
        var src = fn_lent[DType.uint64](address, n * cols)
        var dst = fn_lent[DType.uint64](Int(held.unsafe_ptr()), n)

        def _wide(t: Int) {imm src, imm dst, imm n, imm cols, imm k, imm chunk}:
            for i in range(t * chunk, min(n, (t + 1) * chunk)):  # native input marshaling: this task's labels
                dst[i] = src[i * cols + k]

        host_parallelize(_wide, tasks)
        return held^
    var src = fn_lent[DType.uint32](address, n * cols)
    var dst = fn_lent[DType.uint32](Int(held.unsafe_ptr()), n)

    def _narrow(t: Int) {imm src, imm dst, imm n, imm cols, imm k, imm chunk}:
        for i in range(t * chunk, min(n, (t + 1) * chunk)):  # native input marshaling: this task's labels
            dst[i] = src[i * cols + k]

    host_parallelize(_narrow, tasks)
    return held^


def _codes_at(codes: List[Int32], indices: Int, count: Int) raises -> List[Int32]:
    """codes[indices], an index counted from the end when negative (NumPy's), over the host's cores."""
    var n = len(codes)
    var held = List[Int32](length=max(count, 1), fill=Int32(-1))
    # a position: its index read, tested twice, the code read there and stored in the position's own place
    var tasks = host_predict_task_count_work(count, 4 * count)
    var chunk = host_predict_chunk(count, tasks)
    var src = fn_lent[DType.int32](Int(codes.unsafe_ptr()), n)
    var at = fn_lent[DType.int64](indices, count)
    var dst = fn_lent[DType.int32](Int(held.unsafe_ptr()), count)

    def _take(t: Int) {imm src, imm at, imm dst, imm n, imm count, imm chunk}:
        for i in range(t * chunk, min(count, (t + 1) * chunk)):  # native input marshaling: this task's positions
            var j = Int(at[i])
            if j < 0:
                j += n
            if j >= 0 and j < n:
                dst[i] = src[j]

    host_parallelize(_take, tasks)
    for i in range(count):  # driver-loop: over the positions given (admission: the first that names no sample)
        if held[i] < 0:
            raise Error("IndexError: index " + String(at[i]) + " is out of bounds for axis 0 with size " + String(n))
    _ = len(codes)  # read through its view above
    return held^


def _places_of(indices: Int, count: Int, n: Int) raises -> List[Int32]:
    """The caller's positions counted from the start, for codes that lie on the device (`_codes_at`'s rule and refusal)."""
    var at = fn_lent[DType.int64](indices, count)
    var held = List[Int32](length=max(count, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the positions given (admission: a host list, each tested once)
        var j = Int(at[i])
        if j < -n or j >= n:
            raise Error("IndexError: index " + String(at[i]) + " is out of bounds for axis 0 with size " + String(n))
        held[i] = Int32(j + n if j < 0 else j)
    return held^


def _compute_sample_weight(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`compute_sample_weight(class_weight, y, *, indices=None)`: each output's class weights laid over its samples and
    multiplied, one program for the samples."""
    var given = _ClassWeight(a, q)
    var n = q[unsafe_offset=_Q_N]
    var text = q[unsafe_offset=_Q_DTYPE] == MEMBER_LABELS_TEXT  # (a text is never lent on the device)
    var outputs = 1 if text else q[unsafe_offset=_Q_D]
    var subsample = a[unsafe_offset=2] != 0
    if subsample and given.form != _CW_BALANCED:
        raise Error("ValueError: The only valid class_weight for subsampling is 'balanced'. Given "
                    + ("None." if given.form == _CW_NONE else "a dict."))
    if outputs > 1 and given.form != _CW_BALANCED:
        raise Error("ValueError: For multi-output, class_weight should be a list of dicts, or the string 'balanced'.")
    if n < 1:
        raise Error("ValueError: y contains no labels")
    var p = _Program()
    var ones = p.prog.work(n)
    prep_program_stage(p.prog.program, SP_ZERO, n, ones, 1)
    var weight = ones
    var codes = List[List[Int32]](capacity=outputs)  # alive past the run
    var rooms = LentAnswers(True)  # (the codes of a y lent on the device, alive past the run; nothing for a host one)
    var there = on_device(q[unsafe_offset=_Q_DTYPE])
    for k in range(outputs):  # driver-loop: over the outputs (columns of y)
        var held: _Labels
        var at = 0  # where this output's codes lie
        if outputs == 1:
            held = _coded(a[unsafe_offset=0], q[unsafe_offset=_Q_DTYPE], n, rooms, at)
        elif there:
            held = _encode_there(lent_label_column(rooms, a[unsafe_offset=0], n, outputs, k), q[unsafe_offset=_Q_DTYPE], n, rooms, at)
        else:
            var column = _label_column(a[unsafe_offset=0], q[unsafe_offset=_Q_DTYPE], n, outputs, k)
            held = _encode(Int(column.unsafe_ptr()), q[unsafe_offset=_Q_DTYPE], n)
            _ = len(column)  # read through its address above
        if not there:
            at = Int(held.codes.unsafe_ptr())  # (the list goes to `codes` below, its words where they are)
        var classes = List[Float64](length=held.count(), fill=1.0)
        if given.form == _CW_BALANCED:
            if subsample:
                # a class that the subsample does not hold weighs nothing
                var count = q[unsafe_offset=_Q_COUNT2]
                if there:
                    var places = _places_of(a[unsafe_offset=2], count, n)
                    classes = _balanced(lent_codes_at(rooms, at, places, count), True, count, held.count(), 0, 0)
                else:
                    var taken = _codes_at(held.codes, a[unsafe_offset=2], count)
                    classes = _balanced(Int(taken.unsafe_ptr()), False, len(taken), held.count(), 0, 0)
                    _ = len(taken)  # read through its address above
                for c in range(len(classes)):  # driver-loop: over the classes
                    classes[c] = max(classes[c], 0.0)
            else:
                classes = _balanced(at, there, n, held.count(), 0, 0)
        elif given.form == _CW_DICT and given.size() > 0:
            classes = given.of(held)
        var table = p.prog.put_floats(classes)
        var place = p.there(at, n) if there else p.given(at, n)
        weight = _scaled(p, weight, n, table, 1, 1, -1, place)
        var own = List[Int32]()
        swap(own, held.codes)
        codes.append(own^)
    var fields = _named([String("sample_weight")], [FN_F32])
    comptime if HOST_RAN_REPORTS:
        # (lane w923: a data-sized pass over the labels ran on the CPU; the program lays the weights out after it)
        if not there:
            fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text("utils.compute_sample_weight",
                          "the encoding of the labels", "labels are sorted into classes by the CPU's encoder"))
    var word = _answered(p, fields^, [n], weight)
    _ = rooms^
    _ = len(codes)  # read through the owners' addresses above
    return word


# ---------------------------------------------------------------- extmath


def _elementwise(operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> Int:
    """safe_sqr, make_nonnegative, the two scales by column or row, and the reduced distances: one word an element."""
    var p = _Program()
    var x = _matrix(p, a, q, "sparsefuncs")
    var dims = _extents(q, _Q_RANK)
    var name = String("X")
    var to = -1
    if operation == UTILS_FN_SAFE_SQR:
        to = _scaled(p, x.values, x.count, x.values, 1, max(x.count, 1))
    elif operation == UTILS_FN_NONNEGATIVE:
        if x.count == 0:
            raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")
        var least = p.prog.put_floats([f[unsafe_offset=0]])
        var ends = _minmax(p, x.values, _Lines(1, 0, x.count, 1), False)
        var more = p.prog.work(1)
        prep_program_stage(p.prog.program, SP_UT_BASE + UT_SHIFT, 1, ends[0], least, more)
        to = _scaled(p, x.values, x.count, -1, 1, 1, more)
    elif operation == UTILS_FN_COLUMN_SCALE or operation == UTILS_FN_ROW_SCALE:
        var columns = operation == UTILS_FN_COLUMN_SCALE
        var want = x.d if columns else x.n
        if q[unsafe_offset=_Q_COUNT2] != want:
            raise Error("ValueError: " + ("inplace_column_scale" if columns else "inplace_row_scale") + ": scale has "
                        + String(q[unsafe_offset=_Q_COUNT2]) + " values, X has " + String(want) + (" columns" if columns else " rows"))
        var scale = p.handed(a[unsafe_offset=2], want, q[unsafe_offset=_Q_WEIGHTS_DTYPE])
        if not x.csr:
            to = _scaled(p, x.values, x.count, scale, 1 if columns else x.d, x.d if columns else x.n)
        else:
            var at = x.indices
            if not columns:
                at = p.prog.work(x.count)
                if x.n > 0:
                    prep_program_stage(p.prog.program, SP_UT_BASE + UT_ROW_OF, x.n, x.indptr, at)
            to = _scaled(p, x.values, x.count, scale, 1, 1, -1, at)
    else:
        name = String("rdist") if operation == UTILS_FN_DIST_TO_RDIST else String("dist")
        var back = operation == UTILS_FN_RDIST_TO_DIST
        var power = f[unsafe_offset=0]
        var code = UT_RD_SAME
        if q[unsafe_offset=_Q_FORM] == _RD_SQUARE or (q[unsafe_offset=_Q_FORM] == _RD_MINKOWSKI and power == 2.0):
            code = UT_RD_ROOT if back else UT_RD_SQUARE
        elif q[unsafe_offset=_Q_FORM] == _RD_HAVERSINE:
            code = UT_RD_HAVERSINE_BACK if back else UT_RD_HAVERSINE
        elif q[unsafe_offset=_Q_FORM] == _RD_MINKOWSKI and power != 1.0 and not isinf(power):
            code = UT_RD_POWER_ROOT if back else UT_RD_POWER
            if back:
                power = 1.0 / power
        var word = p.prog.put_floats([power if isfinite(power) else 1.0])
        to = p.prog.alloc(x.count)
        if x.count > 0:
            prep_program_stage(p.prog.program, SP_UT_BASE + UT_RDIST, x.count, x.values, code, word, to)
    if x.count == 0:
        # nothing to compute: the empty answer (an empty program is not run)
        to = p.prog.alloc(1)
        prep_program_stage(p.prog.program, SP_ZERO, 1, to, 0)
    var word = _elementwise_answer(p, name, x, dims, to)
    _ = x^  # its words were the program's owners
    return word


def _row_norms(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var p = _Program()
    var x = _matrix(p, a, q, "row_norms")
    var fields = _named([String("norms")], [FN_F32])
    if x.n == 0:
        _ = fields.alloc(0, [0])
        return fields.mint()
    var g = _lines_of(1, x.n, x.d)
    var dense = _dense(p, x)
    var part = _squares(p, dense, g, -1, -1)
    var at = _fold(p, part, g, UT_FORM_SUM if q[unsafe_offset=_Q_FLAG] != 0 else UT_FORM_ROOT)
    var word = _answered(p, fields^, [x.n], at)
    _ = x^  # its words were the program's owners
    return word


def _squared_norm(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var p = _Program()
    var x = _matrix(p, a, q, "squared_norm")
    var g = _Lines(1, 0, x.count, 1)
    var part = _squares(p, x.values, g, -1, -1)
    var at = _fold(p, part, g, UT_FORM_SUM)
    var word = _answered(p, _named([String("norm")], [FN_F32]), List[Int](), at)
    _ = x^  # its words were the program's owners
    return word


def _density(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The nonzero share: a CSR matrix's stored entries over its size, as scikit-learn counts them."""
    var p = _Program()
    var x = _matrix(p, a, q, "density")
    var size = x.n * x.d if x.csr else x.count
    if size == 0:
        raise Error("ZeroDivisionError: division by zero")
    var held = x.count
    if not x.csr:
        var g = _Lines(1, 0, x.count, 1)
        var counts = _sums(p, x.values, g, -1, UT_TAKE_NONZERO) + g.blocks()
        var at = _fold(p, counts, g, UT_FORM_COUNT)
        var ran = p.run()
        held = Int(fn_lent[DType.int32](ran.address() + 4 * at, 1)[0])
        _ = ran^  # read above
    _ = x^  # its words were the program's owners
    var fields = _named([String("density")], [FN_F64])
    p.say(fields)
    var to = fn_lent[DType.float64](fields.alloc(0, List[Int]()), 1)
    to[0] = Float64(held) / Float64(size)
    return fields.mint()


def _svd_flip(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`svd_flip(u, v, u_based_decision=True)`: u's columns and v's rows times the sign of the entry of the largest
    absolute value of u's column (or of v's row)."""
    var by_u = q[unsafe_offset=_Q_FLAG] != 0
    var has_u = a[unsafe_offset=0] != 0
    var has_v = a[unsafe_offset=1] != 0
    if (by_u and not has_u) or (not by_u and not has_v):
        raise Error("TypeError: svd_flip: " + ("u cannot be None with u_based_decision=True" if by_u
                                               else "v cannot be None with u_based_decision=False"))
    var m = q[unsafe_offset=_Q_N]
    var k = q[unsafe_offset=_Q_D] if has_u else q[unsafe_offset=_Q_N2]
    var n = q[unsafe_offset=_Q_D2]
    if has_u and has_v and q[unsafe_offset=_Q_N2] != k:
        raise Error("ValueError: operands could not be broadcast together: u has " + String(k) + " columns, v has "
                    + String(q[unsafe_offset=_Q_N2]) + " rows")
    var g = _lines_of(0, m, k) if by_u else _lines_of(1, k, n)
    if g.m == 0 or k == 0:
        raise Error("ValueError: attempt to get argmax of an empty sequence")
    var p = _Program()
    var u = -1
    if has_u:
        u = p.there(a[unsafe_offset=0], m * k) if on_device(q[unsafe_offset=_Q_DTYPE]) else p.given(a[unsafe_offset=0], m * k)
    var v = -1
    if has_v:
        v = p.there(a[unsafe_offset=1], k * n) if on_device(q[unsafe_offset=_Q_DTYPE2]) else p.given(a[unsafe_offset=1], k * n)
    var nb = g.blocks()
    var part = p.prog.work(nb * k)
    var signs = p.prog.work(k)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_SIGN, nb * k, u if by_u else v, g.se, g.sl, g.m, k, part)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_SIGN_FOLD, k, part, nb, k, signs)
    var to_u = _scaled(p, u, m * k, signs, 1, k) if has_u else -1
    var to_v = _scaled(p, v, k * n, signs, max(n, 1), k) if has_v else -1
    var fields = _named([String("u_adjusted"), String("v_adjusted")], [FN_F32, FN_F32])
    var u_at = p.answer(fields, 0, [m, k], to_u) if has_u else 0
    var v_at = p.answer(fields, 1, [k, n], to_v) if has_v else 0
    var ran = p.run_into(fields)
    if has_u:
        p.land(ran, to_u, u_at, m * k)
    if has_v:
        p.land(ran, to_v, v_at, k * n)
    _ = ran^  # read above
    return fields.mint()


def _strides_over(own: List[Int], shape: List[Int], what: String) raises -> List[Int]:
    """The strides an array of extents `own` is read with over `shape` (NumPy's broadcast: 0 along an axis it repeats)."""
    var lead = len(shape) - len(own)
    var strides = List[Int](length=len(shape), fill=0)
    var step = 1
    for b in range(len(own)):  # small-loop(the axes)
        var k = len(own) - 1 - b
        if lead < 0 or (own[k] != shape[lead + k] and own[k] != 1):
            raise Error("ValueError: could not broadcast input array from shape " + fn_shape_text(own) + " into shape "
                        + fn_shape_text(shape) + " (" + what + ")")
        if own[k] != 1:
            strides[lead + k] = step
        step *= own[k]
    return strides^


def _planned(mut p: _Program, src: Int, shape: List[Int], strides: List[Int], order: List[Int], total: Int) -> Int:
    """The array of `shape` read with `strides`, its axes in `order`, contiguous (`sp_order_gather_unit`)."""
    var words: List[Int] = [len(order)]
    for k in range(len(order)):  # small-loop(the axes)
        words.append(shape[order[k]])
    for k in range(len(order)):  # small-loop(the axes)
        words.append(strides[order[k]])
    var plan = p.prog.put_ints(words)
    var to = p.prog.work(total)
    prep_program_stage(p.prog.program, SP_ORDER_GATHER, total, src, plan, to)
    return to


def _weighted_mode(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`weighted_mode(a, w, *, axis=0)`: each line's value of the largest total weight. The lines are sorted by the rank
    stages every order statistic of the library uses (x_prep/sc_prep.mojo THE RANK), the weights scattered to the same
    places, and the equal values' weights added in that order."""
    var shape = _extents(q, _Q_RANK)
    var own = _extents(q, _Q_RANK2)
    var total = _product(shape)
    var rank = len(shape)
    var flat = q[unsafe_offset=_Q_AXIS_GIVEN] == 0
    var axis = q[unsafe_offset=_Q_AXIS] + (rank if q[unsafe_offset=_Q_AXIS] < 0 else 0)
    if not flat and (axis < 0 or axis >= rank):
        raise Error("AxisError: axis " + String(q[unsafe_offset=_Q_AXIS]) + " is out of bounds for array of dimension " + String(rank))
    if flat:  # (both are flattened first)
        var held = _product(own)
        if held != total and held != 1:
            raise Error("ValueError: could not broadcast input array from shape (" + String(held) + ",) into shape ("
                        + String(total) + ",) (w)")
        own = shape.copy() if held == total else List[Int]()
    if total == 0:
        raise Error("ValueError: weighted_mode: a holds no value")
    var order = List[Int]()
    for k in range(rank):  # small-loop(the axes: the lines' own first, the reduced one last)
        if flat or k != axis:
            order.append(k)
    if not flat:
        order.append(axis)
    var line = total if flat else shape[axis]
    var lines = total // line
    var p = _Program()
    var x = p.there(a[unsafe_offset=0], total) if on_device(q[unsafe_offset=_Q_DTYPE]) else p.given(a[unsafe_offset=0], total)
    var w = p.there(a[unsafe_offset=1], _product(own)) if on_device(q[unsafe_offset=_Q_DTYPE2]) else p.given(a[unsafe_offset=1], _product(own))
    var key = _planned(p, x, shape, _strides_over(shape, shape, "a"), order, total) if rank > 0 else x
    var weights = _planned(p, w, shape, _strides_over(own, shape, "w"), order, total) if rank > 0 else w
    var ranks = p.prog.work(total)
    var start = p.prog.work(2 * lines)
    var zero = p.prog.work(total)
    var seg = p.prog.work(total)
    var beside = p.prog.work(total)
    var pairs = sp_rank_pairs_stages(p.prog, key, -1, line, lines, 0, ranks)
    prep_program_stage(p.prog.program, SP_GROUP_START, 2 * lines, key, -1, line, 1, start, pairs)
    prep_program_stage(p.prog.program, SP_ZERO, total, zero, 0)
    prep_program_stage(p.prog.program, SP_SCATTER, total, key, zero, ranks, line, 1, start, seg)
    prep_program_stage(p.prog.program, SP_SCATTER, total, weights, zero, ranks, line, 1, start, beside)
    var nb = _Lines(1, line, line, lines).blocks()
    var part = p.prog.work(5 * nb * lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_MODE, nb * lines, seg, beside, line, lines, start, part, nb)
    var vals = p.prog.alloc(lines)
    var score = p.prog.alloc(lines)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_MODE_FOLD, lines, seg, line, lines, start, part, nb, vals, score)
    var kept = shape.copy()
    if flat:
        kept = [1]
    else:
        kept[axis] = 1
    var fields = _named([String("vals"), String("score")], [FN_F32, FN_F32])
    var vals_at = p.answer(fields, 0, kept, vals)
    var score_at = p.answer(fields, 1, kept, score)
    var ran = p.run_into(fields)
    p.land(ran, vals, vals_at, lines)
    p.land(ran, score, score_at, lines)
    _ = ran^  # read above
    return fields.mint()


def _element(x: FnArray, i: Int) -> Float64:
    if x.dtype == FN_F32:
        return Float64(fn_lent[DType.float32](x.address, i + 1)[i])
    if x.dtype == FN_F64:
        return fn_lent[DType.float64](x.address, i + 1)[i]
    if x.dtype == FN_I32:
        return Float64(fn_lent[DType.int32](x.address, i + 1)[i])
    return Float64(fn_lent[DType.int64](x.address, i + 1)[i])


def _cartesian(a: FnIntPtr) raises -> Int:
    """`cartesian(arrays)`: one row per choice of an element of each array, the last array's running fastest. The
    elements are moved as they are; arrays of several dtypes are one of NumPy's common one first (int64 for integers,
    else float64). An array lent on the device is read there, and the product stays there, when the arrays are of one
    dtype; arrays to convert come to the host first."""
    var arrays = fn_array_list(a[unsafe_offset=0])
    var k = len(arrays)
    var there = List[Bool](capacity=k)
    var any_there = False
    for j in range(k):  # small-loop(the arrays)
        there.append(on_device_array(arrays[j]))
        any_there = any_there or there[j]
    var same = True
    var whole = True
    var rows = 1
    for j in range(k):  # small-loop(the arrays)
        if arrays[j].rank() != 1:
            raise Error("ValueError: cartesian: array " + String(j) + " must be 1-D, got shape "
                        + fn_shape_text(arrays[j].dims))
        same = same and arrays[j].dtype == arrays[0].dtype
        whole = whole and (arrays[j].dtype == FN_I32 or arrays[j].dtype == FN_I64)
        if arrays[j].count() > 0 and rows > 2147483647 // arrays[j].count():
            raise Error("ValueError: cartesian: the product has more than 2147483647 rows")
        rows *= arrays[j].count()
    var dtype = arrays[0].dtype if same else (FN_I64 if whole else FN_F64)
    var fields = _named([String("product")], [dtype])
    if rows == 0:
        _ = fields.alloc(0, [0, k])
        return fields.mint()
    var words = 2 if dtype == FN_F64 or dtype == FN_I64 else 1
    var home = List[List[Float32]]()  # the lent arrays a conversion reads, alive to its end (4-byte words, moved whole)
    if any_there and not same:
        for j in range(k):  # small-loop(the arrays)
            if there[j]:
                home.append(lent_home(arrays[j].address, arrays[j].count()))
                arrays[j].address = Int(home[len(home) - 1].unsafe_ptr())
        any_there = False
    # the arrays end to end (their axes, not the product): each one's first element, length, and rows an element fills
    var plan = List[Int]()
    var before = 0
    var fills = rows
    var p = _Program()
    var first = -1  # with an array on the device each is an input of its own, laid out in order from here
    var joined = List[UInt64]()  # several dtypes, or 8-byte elements: one list of the common dtype's bits
    var narrow = List[UInt32]()
    for j in range(k):  # driver-loop: over the arrays
        var count = arrays[j].count()
        fills //= count
        plan.append(before)
        plan.append(count)
        plan.append(fills)
        before += count
        if any_there:
            var at = (p.there(arrays[j].address, count * words) if there[j]
                      else p.given(arrays[j].address, count * words))
            if j == 0:
                first = at
        elif words == 1:
            var src = fn_lent[DType.uint32](arrays[j].address, count)
            for i in range(count):  # driver-loop: over one axis of the grid
                narrow.append(src[i])
        elif same:
            var src = fn_lent[DType.uint64](arrays[j].address, count)
            for i in range(count):  # driver-loop: over one axis of the grid
                joined.append(src[i])
        else:
            for i in range(count):  # driver-loop: over one axis of the grid
                joined.append(_common_bits(arrays[j], i, whole))
    _ = len(home)  # read into `joined` above
    var src = first if any_there else p.given(Int(narrow.unsafe_ptr()) if words == 1 else Int(joined.unsafe_ptr()),
                                              before * words)
    var desc = p.prog.put_ints(plan)
    var total = rows * k * words
    var to = p.prog.alloc(total)
    prep_program_stage(p.prog.program, SP_UT_BASE + UT_CARTESIAN, total, src, desc, k, words, to)
    var product = p.answer(fields, 0, [rows, k], to)
    var ran = p.run_into(fields)
    _ = len(narrow)  # read through the owner's address above
    _ = len(joined)
    p.land(ran, to, product, total)
    _ = ran^  # read above
    return fields.mint()


def _common_bits(x: FnArray, i: Int, whole: Bool) -> UInt64:
    """Element i as the bits of the arrays' common dtype: int64 (integers alone) or float64."""
    if whole:
        if x.dtype == FN_I32:
            return bitcast[DType.uint64](Int64(fn_lent[DType.int32](x.address, i + 1)[i]))
        return fn_lent[DType.uint64](x.address, i + 1)[i]
    return bitcast[DType.uint64](_element(x, i))


def _safe_sparse_dot(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`safe_sparse_dot(a, b, *, dense_output=False)`. Two sparse operands: their sparse product (the decomposition
    family's, decomposition/seam_sparse_product.mojo), a CSR matrix, unless dense_output. Else the operands are laid out
    by the program and multiplied by its product unit (`matmul_unit`: a cell a unit, its terms ascending). It departs from
    linalg.matmul's leaves on purpose: the operands are the program's own device words, never a second upload."""
    if (q[unsafe_offset=_Q_DTYPE] & MEMBER_LAYOUT_SPARSE) != 0 and (q[unsafe_offset=_Q_DTYPE2] & MEMBER_LAYOUT_SPARSE) != 0 and q[unsafe_offset=_Q_FLAG] == 0:
        if q[unsafe_offset=_Q_N2] != q[unsafe_offset=_Q_D]:
            raise Error("ValueError: dimension mismatch: the left operand has " + String(q[unsafe_offset=_Q_D])
                        + " columns, the right one " + String(q[unsafe_offset=_Q_N2]) + " rows")
        if not sparse_values_lent(a[unsafe_offset=0]) and not sparse_values_lent(a[unsafe_offset=1]):
            return seam_sparse_product(a[unsafe_offset=0], q[unsafe_offset=_Q_DTYPE], a[unsafe_offset=1], q[unsafe_offset=_Q_DTYPE2], q[unsafe_offset=_Q_N], q[unsafe_offset=_Q_D], q[unsafe_offset=_Q_D2])
        # (lane w925) the product's admission sorts and sums each matrix's entries on the host: lent values come home
        var x_home = HomeSparse()
        var y_home = HomeSparse()
        var word = seam_sparse_product(x_home.address_of(a[unsafe_offset=0]), q[unsafe_offset=_Q_DTYPE], y_home.address_of(a[unsafe_offset=1]), q[unsafe_offset=_Q_DTYPE2],
                                       q[unsafe_offset=_Q_N], q[unsafe_offset=_Q_D], q[unsafe_offset=_Q_D2])
        _ = x_home^  # read by the product through their addresses
        _ = y_home^
        comptime if HOST_RAN_REPORTS:
            if word != 0:
                var said: List[String] = [host_ran_text("utils.extmath.safe_sparse_dot",
                    "the ordering of the entries of two sparse matrices",
                    "their product's pattern is found from host words; dense_output=True multiplies them on the device")]
                var kinds: List[Int] = [MEMBER_NOTICE_CATEGORY_USER]
                result_notices_append(result_at(word)[].arrays, said, kinds)
        return word
    var p = _Program()
    var x = _matrix(p, a, q, "safe_sparse_dot")
    var y = _matrix(p, a, q, "safe_sparse_dot", 1)
    var left = _extents(q, _Q_RANK)
    var right = _extents(q, _Q_RANK2)
    if len(left) < 1 or len(right) < 1 or len(left) > 2 or len(right) > 2:
        raise Error("ValueError: safe_sparse_dot: a and b must have 1 or 2 dimensions, got " + fn_shape_text(left) + " and "
                    + fn_shape_text(right) + " (linalg.matmul multiplies stacks)")
    # (a 1-D a is a row, a 1-D b a column; the axis is left out of the answer)
    var m = left[0] if len(left) == 2 else 1
    var k = left[len(left) - 1]
    var n = right[1] if len(right) == 2 else 1
    if right[0] != k:
        raise Error("ValueError: shapes " + fn_shape_text(left) + " and " + fn_shape_text(right) + " not aligned: "
                    + String(k) + " (dim " + String(len(left) - 1) + ") != " + String(right[0]) + " (dim 0)")
    var shape = List[Int]()
    if len(left) == 2:
        shape.append(m)
    if len(right) == 2:
        shape.append(n)
    var fields = _named([String("dot_product")], [FN_F32])
    if m == 0 or n == 0:
        _ = fields.alloc(0, shape)
        return fields.mint()
    var u = _dense(p, x)
    var v = _dense(p, y)
    var to = p.prog.alloc(m * n)
    prep_program_stage(p.prog.program, _OP_MATMUL, m * n, u, k, 1, v, n, 1, to, n, k, -1, -1)
    var word = _answered(p, fields^, shape, to)
    _ = x^  # their words were the program's owners
    _ = y^
    return word


# ---------------------------------------------------------------- sparsefuncs


def _axis_01(q: FnIntPtr) raises -> Int:
    var axis = q[unsafe_offset=_Q_AXIS]
    if axis != 0 and axis != 1:
        raise Error("ValueError: Unknown axis value: " + String(axis)
                    + ". Use 0 for rows, or 1 for columns")
    return axis


def _weights(mut p: _Program, address: Int, count: Int, want: Int, dtype: Int) raises -> Int:
    """The optional weights of a reduction's elements, in the program."""
    if address == 0:
        return -1
    if count != want:
        raise Error("ValueError: sample_weight.shape == (" + String(count) + ",), expected (" + String(want) + ",)!")
    return p.handed(address, count, dtype)


def _mean_variance_axis(incremental: Bool, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var axis = _axis_01(q)
    var p = _Program()
    var x = _matrix(p, a, q, "mean_variance_axis")
    var g = _lines_of(axis, x.n, x.d)
    var names: List[String] = [String("means"), String("variances"), String("n") if incremental else String("sum_weights")]
    var fields = _named(names^, [FN_F32, FN_F32, FN_F32])
    if incremental:
        var last = _product(_extents(q, _Q_RANK_N))
        if last == 1:
            last = q[unsafe_offset=_Q_COUNT2]
        if q[unsafe_offset=_Q_COUNT2] != q[unsafe_offset=_Q_COUNT3] or last != q[unsafe_offset=_Q_COUNT2]:
            raise Error("ValueError: last_mean, last_var, last_n do not have the same shapes.")
        if q[unsafe_offset=_Q_COUNT2] != g.lines:
            raise Error("ValueError: If axis=" + String(axis) + ", then last_mean, last_n, last_var should be of size "
                        + ("n_samples " if axis == 1 else "n_features ") + String(g.lines) + " (Got "
                        + String(q[unsafe_offset=_Q_COUNT2]) + ").")
    var w = _weights(p, a[unsafe_offset=1 if incremental else 2], q[unsafe_offset=_Q_N2 if incremental else _Q_COUNT2], g.m,
                     q[unsafe_offset=_Q_WEIGHTS_DTYPE])
    if g.lines == 0:
        for k in range(3 if incremental or q[unsafe_offset=_Q_FLAG] != 0 else 2):  # small-loop(the answer's fields)
            _ = fields.alloc(k, [0])
        return fields.mint()
    var dense = _dense(p, x)
    var found = _mean_variance(p, dense, g, w)
    var mean = found[0]
    var variance = found[1]
    var weight = found[2]
    var filled = List[Float32]()  # last_n given as one number; alive past the run
    if incremental:
        var lm = p.handed(a[unsafe_offset=2], g.lines, q[unsafe_offset=_Q_LAST_MEAN_DTYPE])
        var lv = p.handed(a[unsafe_offset=3], g.lines, q[unsafe_offset=_Q_LAST_VAR_DTYPE])
        var ln: Int
        if on_device(q[unsafe_offset=_Q_LAST_N_DTYPE]):
            var one = _product(_extents(q, _Q_RANK_N)) == 1
            ln = p.there(a[unsafe_offset=4], 1 if one else g.lines)
            if one and g.lines > 1:  # (the one number for every line)
                var ones = p.prog.work(g.lines)
                prep_program_stage(p.prog.program, SP_ZERO, g.lines, ones, 1)
                ln = _scaled(p, ones, g.lines, ln, 1, 1)
        elif _product(_extents(q, _Q_RANK_N)) == 1:
            filled = List[Float32](length=g.lines, fill=fn_lent[DType.float32](a[unsafe_offset=4], 1)[0])
            ln = p.given(Int(filled.unsafe_ptr()), g.lines)
        else:
            ln = p.given(a[unsafe_offset=4], g.lines)
        var om = p.prog.alloc(g.lines)
        var ov = p.prog.alloc(g.lines)
        var on = p.prog.alloc(g.lines)
        prep_program_stage(p.prog.program, SP_UT_BASE + UT_MERGE, g.lines, lm, lv, ln, mean, variance, weight, om, ov, on)
        mean = om
        variance = ov
        weight = on
    var weighs = incremental or q[unsafe_offset=_Q_FLAG] != 0
    var mean_at = p.answer(fields, 0, [g.lines], mean)
    var variance_at = p.answer(fields, 1, [g.lines], variance)
    var weight_at = p.answer(fields, 2, [g.lines], weight) if weighs else 0
    var ran = p.run_into(fields)
    _ = len(filled)
    p.land(ran, mean, mean_at, g.lines)
    p.land(ran, variance, variance_at, g.lines)
    if weighs:
        p.land(ran, weight, weight_at, g.lines)
    _ = ran^  # read above
    _ = x^  # its words were the program's owners
    return fields.mint()


def _min_max_axis(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    var axis = _axis_01(q)
    var p = _Program()
    var x = _matrix(p, a, q, "min_max_axis")
    var g = _lines_of(axis, x.n, x.d)
    if g.m == 0:
        raise Error("ValueError: zero-size array to reduction operation")
    var fields = _named([String("mins"), String("maxs")], [FN_F32, FN_F32])
    if g.lines == 0:
        _ = fields.alloc(0, [0])
        _ = fields.alloc(1, [0])
        return fields.mint()
    var dense = _dense(p, x)
    var ends = _minmax(p, dense, g, q[unsafe_offset=_Q_FLAG] != 0)
    var least = p.answer(fields, 0, [g.lines], ends[0])
    var most = p.answer(fields, 1, [g.lines], ends[1])
    var ran = p.run_into(fields)
    p.land(ran, ends[0], least, g.lines)
    p.land(ran, ends[1], most, g.lines)
    _ = ran^  # read above
    _ = x^  # its words were the program's owners
    return fields.mint()


def _count_nonzero(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """The nonzero values of the matrix, of each row (axis 1 or -1) or of each column (0 or -2); with sample_weight each
    row's values weigh its weight."""
    var given = q[unsafe_offset=_Q_AXIS_GIVEN] != 0
    var axis = q[unsafe_offset=_Q_AXIS] + (2 if q[unsafe_offset=_Q_AXIS] < 0 else 0)
    if given and axis != 0 and axis != 1:
        raise Error("ValueError: Unsupported axis: " + String(q[unsafe_offset=_Q_AXIS]))
    var p = _Program()
    var x = _matrix(p, a, q, "count_nonzero")
    var weighted = a[unsafe_offset=2] != 0
    var w = _weights(p, a[unsafe_offset=2], q[unsafe_offset=_Q_COUNT2], x.n, q[unsafe_offset=_Q_WEIGHTS_DTYPE])
    var g = _lines_of(0, x.n, x.d) if given and axis == 0 else _lines_of(1, x.n, x.d)
    var shape = List[Int]()
    if given:
        shape.append(g.lines)
    var fields = _named([String("nnz")], [FN_F32 if weighted else FN_I64])
    if g.lines == 0 or g.m == 0:
        var none = max(g.lines, 1) if given else 1
        if weighted:
            var to = fn_lent[DType.float32](fields.alloc(0, shape), none)
            for i in range(none if g.lines > 0 or not given else 0):  # small-loop(an empty matrix's counts)
                to[i] = Float32(0)
        else:
            fields.alloc_ints(0, shape, List[Int](length=none if g.lines > 0 or not given else 0, fill=0))
        return fields.mint()
    var dense = _dense(p, x)
    var at: Int
    if weighted and given and axis == 0:
        var part = _sums(p, dense, g, w, UT_TAKE_NONZERO)
        at = _fold(p, part, g, UT_FORM_SUM)
    else:
        if not given and not weighted:
            g = _Lines(1, 0, x.n * x.d, 1)
        var counts = _sums(p, dense, g, -1, UT_TAKE_NONZERO) + g.blocks() * g.lines
        at = _fold(p, counts, g, UT_FORM_COUNT_FLOAT if weighted else UT_FORM_COUNT)
        if weighted:
            at = _scaled(p, at, g.lines, w, 1, g.lines)
            if not given:
                g = _Lines(1, 0, g.lines, 1)
                var part = _sums(p, at, g, -1, UT_TAKE_VALUES)
                at = _fold(p, part, g, UT_FORM_SUM)
    if weighted:
        var word = _answered(p, fields^, shape, at)
        _ = x^  # its words were the program's owners
        return word
    # whole counts, int32 words answered as int64: a host field (they are widened here)
    var ran = p.run_into(fields)
    var found = fn_lent[DType.int32](ran.address() + 4 * at, g.lines)
    var to = fn_lent[DType.int64](fields.alloc(0, shape), g.lines)
    for i in range(g.lines):  # driver-loop: over the counts answered (int32 words as int64)
        to[i] = Int64(found[i])
    _ = ran^  # read above
    _ = x^  # its words were the program's owners
    return fields.mint()


def _median_columns(a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`csc_median_axis_0(X)`: the median of each column, the entries a sparse matrix does not store among them as zeros.
    The matrix laid out by the program, then median's own stages (x_prep/order_stats_entry.mojo): the rank of each
    column's values and the one median body (`SP_ORDER_QUANTILE`, ORDER_MEDIAN)."""
    var p = _Program()
    var x = _matrix(p, a, q, "csc_median_axis_0")
    var fields = _named([String("result")], [FN_F32])
    var total = x.n * x.d
    if total == 0:
        var nothing = fn_lent[DType.uint32](fields.alloc(0, [x.d]), x.d)
        for j in range(x.d):  # driver-loop: over the columns (the median of no value is NaN, as NumPy's)
            nothing[j] = UInt32(0x7FC00000)
        return fields.mint()
    var shape: List[Int] = [x.n, x.d]
    var dense = _dense(p, x)
    var by_column = _planned(p, dense, shape, _strides_over(shape, shape, "X"), [1, 0], total)
    var ranks = p.prog.work(total)
    var start = p.prog.work(2 * x.d)
    var zero = p.prog.work(total)
    var seg = p.prog.work(total)
    var pairs = sp_rank_pairs_stages(p.prog, by_column, -1, x.n, x.d, 0, ranks)
    prep_program_stage(p.prog.program, SP_GROUP_START, 2 * x.d, by_column, -1, x.n, 1, start, pairs)
    prep_program_stage(p.prog.program, SP_ZERO, total, zero, 0)
    prep_program_stage(p.prog.program, SP_SCATTER, total, by_column, zero, ranks, x.n, 1, start, seg)
    var no_q = p.prog.put_ints(List[Int]())
    var to = p.prog.alloc(x.d)
    prep_program_stage(p.prog.program, SP_ORDER_QUANTILE, x.d, seg, x.n, start, x.d, no_q, ORDER_MEDIAN, to)
    var word = _answered(p, fields^, [x.d], to)
    _ = x^  # its words were the program's owners
    return word


def _swap(columns: Bool, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """`inplace_swap_row(X, m, n)` / `inplace_swap_column(X, m, n)`: the CSR matrix with two of its rows, or columns,
    exchanged, its values the caller's own words in the caller's dtype. The entries move in one unit a word (x_prep/
    utils_units.mojo UT_SWAP: where an entry comes from follows from the two rows' four offsets alone), on the column's
    device; the entries keep their order inside a row, as scikit-learn's."""
    var who = String("inplace_swap_column" if columns else "inplace_swap_row")
    if (q[unsafe_offset=_Q_DTYPE] & MEMBER_LAYOUT_SPARSE) == 0:
        raise Error("TypeError: Expected a CSR or CSC sparse matrix, got a dense array. (" + who + ")")
    var rows = q[unsafe_offset=_Q_N]
    var cols = q[unsafe_offset=_Q_D]
    var axis = cols if columns else rows
    var one = q[unsafe_offset=_Q_A] + (axis if q[unsafe_offset=_Q_A] < 0 else 0)
    var two = q[unsafe_offset=_Q_B] + (axis if q[unsafe_offset=_Q_B] < 0 else 0)
    if one < 0 or one >= axis or two < 0 or two >= axis:
        raise Error("IndexError: " + who + ": m = " + String(q[unsafe_offset=_Q_A]) + " and n = " + String(q[unsafe_offset=_Q_B])
                    + " must lie within the " + String(axis) + (" columns" if columns else " rows"))
    var d = sparse_desc_read(a[unsafe_offset=0], rows, cols, who)
    if d.layout == SPARSE_COO or d.data == 0:
        raise Error("TypeError: Expected a CSR or CSC sparse matrix with values, got another. (" + who + ")")
    var words = 1  # the 4-byte words of a stored value
    if d.data_dtype == FN_F64 or d.data_dtype == FN_I64:
        words = 2
    elif d.data_dtype != FN_F32 and d.data_dtype != FN_I32:
        raise Error("TypeError: " + who + ": the matrix' values are float32, float64, int32 or int64")
    var held = sparse_admit_csr32(d, who, False, True, False)
    var indptr = fn_lent[DType.int32](held.block[0], rows + 1)
    var fields = _named([String("X.indptr"), String("X.indices"), String("X.data"), String("X.shape")],
                        [FN_I64, FN_I32, d.data_dtype, FN_I64])
    var offsets = fn_lent[DType.int64](fields.alloc(0, [rows + 1]), rows + 1)
    var minor = fields.alloc(1, [d.nnz])
    # the two rows' entries, the earlier row first; all 0 where no row moves
    var runs: List[Int] = [0, 0, 0, 0]
    var lo = min(one, two)
    var hi = max(one, two)
    if not columns and lo != hi:
        runs = [Int(indptr[lo]), Int(indptr[lo + 1]), Int(indptr[hi]), Int(indptr[hi + 1])]
    var longer = Int64((runs[3] - runs[2]) - (runs[1] - runs[0]))
    for r in range(rows + 1):  # driver-loop: over the CSR row offsets (structure)
        offsets[r] = Int64(indptr[r]) + (longer if r > lo and r <= hi else Int64(0))
    if d.nnz > 0:
        var p = _Program()
        var numbers = p.given(held.block[1], d.nnz)
        # (lane w891: float32 values may be lent on the device; the admission above reads the structure alone)
        var lent = on_device(Int(fn_lent[DType.int64](a[unsafe_offset=0], 6)[5]))
        var stored = p.there(d.data, words * d.nnz) if lent else p.given(d.data, words * d.nnz)
        var places = p.given(Int(held.pos.unsafe_ptr()), d.nnz) if len(held.pos) > 0 else -1
        var minor_at = p.prog.alloc(d.nnz)
        var values_at = p.prog.alloc(words * d.nnz)
        prep_program_stage(p.prog.program, SP_UT_BASE + UT_SWAP, d.nnz, numbers, 1, runs[0], runs[1], runs[2], runs[3], -1,
                           one if columns else -1, two if columns else -1, minor_at)
        prep_program_stage(p.prog.program, SP_UT_BASE + UT_SWAP, words * d.nnz, stored, words, runs[0], runs[1], runs[2],
                           runs[3], places, -1, -1, values_at)
        var values = p.answer(fields, 2, [d.nnz], values_at)
        var ran = p.run_into(fields)
        _copy_f32(ran.address() + 4 * minor_at, minor, d.nnz)
        p.land(ran, values_at, values, words * d.nnz)
        _ = ran^  # read above
    else:
        _ = fields.alloc(2, [0])
    _ = held^  # its words were the program's owners
    fields.alloc_ints(3, [2], [rows, cols])
    return fields.mint()


# ---------------------------------------------------------------- the entry


def utils_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                      sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.utils.functions.v1" (module note)."""
    try:
        if (na != UTILS_FN_ADDRESSES or np != UTILS_FN_INTS or nf != UTILS_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn utilities entry: the request layout differs")
        if operation < 0 or operation >= UTILS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn utilities entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var word: Int
        if operation <= UTILS_FN_GEN_EVEN_SLICES:
            word = _slices(operation == UTILS_FN_GEN_EVEN_SLICES, q)
        elif operation == UTILS_FN_CLASS_WEIGHT:
            word = _compute_class_weight(a, q)
        elif operation == UTILS_FN_SAMPLE_WEIGHT:
            word = _compute_sample_weight(a, q)
        elif operation == UTILS_FN_ROW_NORMS:
            word = _row_norms(a, q)
        elif operation == UTILS_FN_SQUARED_NORM:
            word = _squared_norm(a, q)
        elif operation == UTILS_FN_DENSITY:
            word = _density(a, q)
        elif operation == UTILS_FN_SVD_FLIP:
            word = _svd_flip(a, q)
        elif operation == UTILS_FN_WEIGHTED_MODE:
            word = _weighted_mode(a, q)
        elif operation == UTILS_FN_CARTESIAN:
            word = _cartesian(a)
        elif operation == UTILS_FN_MEAN_VARIANCE or operation == UTILS_FN_INCR_MEAN_VARIANCE:
            word = _mean_variance_axis(operation == UTILS_FN_INCR_MEAN_VARIANCE, a, q)
        elif operation == UTILS_FN_MIN_MAX:
            word = _min_max_axis(a, q)
        elif operation == UTILS_FN_COUNT_NONZERO:
            word = _count_nonzero(a, q)
        elif operation == UTILS_FN_SPARSE_DOT:
            word = _safe_sparse_dot(a, q)
        elif operation == UTILS_FN_MEDIAN_COLUMNS:
            word = _median_columns(a, q)
        elif operation == UTILS_FN_SWAP_ROW or operation == UTILS_FN_SWAP_COLUMN:
            word = _swap(operation == UTILS_FN_SWAP_COLUMN, a, q)
        else:
            word = _elementwise(operation, a, q, FnF64Ptr(unsafe_from_address=ff))
        FnIntPtr(unsafe_from_address=result)[] = word
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
