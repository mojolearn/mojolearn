# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF mojolearn.dmd (lane w1293, 2026-12-31): the table "mojolearn.dmd.functions.v1", one `NativeDescriptorCall` per
column (`dmd_fn_v1[DEVICE]`; dmd/function_rows_dmd.mojo names the instance of the column). core/schema/functions/dmd.json describes the
public functions over the operations below, and the objects (DMD, FbDMD, ..) over the functions.

THE REQUEST begins as the linalg table's (gemm/linalg_fn_entry.mojo THE REQUEST), whose helpers and kit are called: the three
companions at addresses 0 to 2, input j at address 3 + j, its dtype at int 8 + j and its rank and extents at ints 16 + 9 j .. 24 + 9 j;
a list a caller gives for rescale_mode at address 14 and one for compression_matrix or test_matrix at address 23, float64 (of
bopdmd_fit the texts of varpro_opts_dict and eig_constraints, their bytes at ints 98 and 99). The settings follow it, at
the ints _Q_* and the floats _F_* below; a function that has not one of them leaves its word 0, which each reads as "not asked".

  op  inputs                                      answers
   0  -                                           what an object holds before a fit: every array empty
   1  X, Y                                        modes, eigs, amplitudes, n_samples (dmd/fit.mojo)
   2  modes, eigs, amplitudes, t                  the snapshots at the times t, or at the n_samples first ones
   3  eigs, amplitudes, t                         the dynamics there
   4  modes, eigs, X                              X a step later
   5  eigs                                        the frequencies, or the growth rates
   6  X, I, B                                     modes, eigs, amplitudes, B, start (dmd/forced.mojo)
   7  modes, eigs, B, start, I                    the response to the inputs I
   8  X                                           modes, eigs, amplitudes, levels, windows, n_samples (dmd/levels.mojo)
   9  modes, eigs, amplitudes, windows, levels    the snapshots
  10  X, t                                        modes, eigs, amplitudes (dmd/exponents.mojo)
  11  X                                           the delay embedding
  12  X                                           X less its mean over time, and the mean
  13  X                                           U, s and V to a rank, or (one flag) the rank alone
  14  X, Y                                        the two projected (tlsq_rank)
  (reduced models, real: dmd/reduced.mojo)
  15  X, weight                                   basis, s, mean, energy
  16  X, basis, mean, weight                      the snapshots in the basis
  17  Z, basis, mean                              the snapshots again
  18  basis, A, H, H_index, mean, test_basis, B, c   c, A, H, B of the reduced model; A a matrix or the uint32 words of a linear operator.
                                                  Inputs 6 and 7, which this operation alone has: their addresses at 9 and 10, their dtypes at
                                                  ints 105 and 115, their ranks and extents at 106 .. 114 and 116 .. 124 (_MORE)
  19  states, ddts, inputs                        c, A, H, B fitted
  20  U                                           the interpolation's rows and its matrix

THE CALL'S NUMBERS (lane S10e): int 95 is 2 for dtype='float64', else float32. The kit of the call holds numbers of that format
(x_decomp/linalg_ops_kit_run.mojo `wide`), its arrays are float64 and complex128, and an array of the other format is copied into it once,
where it lies (`_Words`). Refused in words: complex arrays where a singular value decomposition is asked, and deim, whose rows are an LU's
or a pivoted QR's choice: those kernels are float32's.

THE RESULT: a RESULT this entry mints. AN ARRAY LENT ON THE DEVICE is read where it lies and every array answered stays there; the
counts, the levels and the windows are host fields, a number a mode.
CARE: once per call. No state: a second binary compiling this file holds nothing."""
from std.math import isfinite
from checks.numerics import pinned_mul_f64
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I64, FN_U32, fn_lent
from core.fn_f5_shared import f5_lent_text
from core.host_parallel import host_parallelize
from core.json_schema_value import json_number_value
from core.lent_call import LentCall, lent_inputs
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.native_json_value import JSON_FALSE, JSON_NUMBER, JSON_TRUE, JsonDoc, json_count, json_item, json_kind, json_parse
from core.result_store import ResultArray
from core.result_words import result_bytes
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.tensor_view import shape_text
from decomposition.eig_general_fn_entry import EigGiven, _finite as _finite_words_of
from decomposition.planar_kit import KitPair, MxF32Ptr, MxIntPtr, StackOut, mx_cols, mx_ew, mx_mul, mx_on, mx_operand
from decomposition.tri_wave_run import Planar
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.cells import DM_GRID, DM_SHIFTED, DM_TIMES, DM_WINDOWS, dm_powers, dm_rates
from dmd.exponents import DM_CONJUGATE, DM_FREE, DM_IMAGINARY, DM_STABLE, DmPath, dm_exponents
from dmd.fit import (
    DM_AT, DM_FACTORS, DM_GIVEN, DM_RANDOMIZED, DM_SAMPLE, DM_SKETCH_GIVEN, DM_SPARSE, DM_WHOLE, DmAsk, dm_embedded, dm_fit, dm_projected,
)
from dmd.forced import dm_forced_fit, dm_forced_response
from dmd.levels import dm_levels, dm_levels_modes
from dmd.reduced import (
    RD_B, RdQuadratic, rd_basis, rd_block, rd_entries, rd_inferred, rd_interpolator, rd_points, rd_projected, rd_weighed, rd_widths,
)
from dmd.steps import (
    DmPenalty, dm_by, dm_each, dm_finite, dm_least, dm_numbers, dm_pair_of, dm_rank, dm_refused, dm_sums, dm_svd,
)
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_CALL, LINALG_FN_DTYPE0, LINALG_FN_IN0, LINALG_FN_LENT, LINALG_FN_OWN_WORDS, LINALG_FN_SHAPE0,
    _finite_or_refuse, _kit, _lent_call, linalg_fn_count, linalg_fn_field, linalg_fn_given, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape,
)
from interpolative.decompose import ip_pairs
from operators.words import OW_FORWARD, OperatorView, operator_admit, operator_widened
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, I32_MAX, LinKit, OP_ADD, OP_SUB

comptime DF_ABI = "mojolearn.dmd.functions.v1"
comptime DF_OPERATION_COUNT = 21
comptime DF_OPERATIONS = "0 dmd_new -;1 dmd_fit -;2 dmd_forecast -;3 dmd_dynamics -;4 dmd_predict -;5 dmd_rates -;6 dmdc_fit -;7 dmdc_reconstruct -;8 mrdmd_fit -;9 mrdmd_reconstruct -;10 bopdmd_fit -;11 pseudo_hankel_matrix -;12 zero_mean -;13 compute_svd -;14 compute_tlsq -;15 pod -;16 pod_project -;17 pod_reconstruct -;18 galerkin_operators -;19 operator_inference -;20 deim -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime DF_ADDRESSES = LINALG_FN_ADDRESSES
comptime DF_INTS = 125
comptime DF_FLOATS = 24

comptime DF_NEW = 0
comptime DF_FIT = 1
comptime DF_FORECAST = 2
comptime DF_DYNAMICS = 3
comptime DF_PREDICT = 4
comptime DF_RATES = 5
comptime DF_FORCED_FIT = 6
comptime DF_FORCED = 7
comptime DF_LEVELS_FIT = 8
comptime DF_LEVELS = 9
comptime DF_EXPONENTS = 10
comptime DF_HANKEL = 11
comptime DF_ZERO_MEAN = 12
comptime DF_SVD = 13
comptime DF_TLSQ = 14
comptime DF_POD = 15
comptime DF_POD_PROJECT = 16
comptime DF_POD_RECONSTRUCT = 17
comptime DF_GALERKIN = 18
comptime DF_INFERENCE = 19
comptime DF_DEIM = 20

# the settings' ints
comptime _Q_EXACT = 71
comptime _Q_OPT = 72
comptime _Q_AT = 73
comptime _Q_RESCALE = 74
comptime _Q_RESCALE_COUNT = 75
comptime _Q_BOTH = 76
comptime _Q_ORDER = 77
comptime _Q_DELAYS = 78
comptime _Q_EMBED = 79  # fixed: the function has d
comptime _Q_REDUCE = 80  # fixed: the function has svd_rank_extra
comptime _Q_COMPRESS = 81
comptime _Q_SEED = 82
comptime _Q_SEED_GIVEN = 83
comptime _Q_OVERSAMPLING = 84
comptime _Q_POWER = 85
comptime _Q_OPTIMAL = 86  # fixed
comptime _Q_SPARSE = 87  # fixed
comptime _Q_MOST = 88
comptime _Q_TLSQ = 89
comptime _Q_SAMPLES = 90
comptime _Q_RATE = 91  # fixed: eigs are exponents
comptime _Q_LEVEL = 92
comptime _Q_CYCLES = 93
comptime _Q_PROJECTED = 94
comptime _Q_WORD = 95  # dtype: 0 None, 1 'float32', 2 'float64'
comptime _FLOAT64 = 2
comptime _Q_PART = 96  # fixed: which of two answers
comptime _Q_ONE_LEVEL = 97
comptime _Q_GIVEN_COLS = 98  # (bopdmd_fit: the bytes of varpro_opts_dict)
comptime _Q_GIVEN_COUNT = 99  # (bopdmd_fit: the bytes of eig_constraints)
comptime _Q_KEEP = 100  # a recording call whose gradient reads the random or given numbers of cdmd_fit and rdmd_fit
comptime _Q_CENTER = 101
comptime _Q_SQUARES = 102  # pod's method of snapshots
comptime _Q_FORM = 103  # the operators fitted, dmd/reduced.mojo RD_* added up
comptime _Q_GREEDY = 104  # deim's method
#: galerkin_operators' inputs 6 and 7: ten ints each, the dtype, the rank and the extents
comptime _MORE = 105
comptime _INPUTS = 6  # those the linalg table's request holds
# the settings' floats
comptime _F_RANK = 8
comptime _F_TIKHONOV = 9
comptime _F_GAMMA = 10
comptime _F_RHO = 11
comptime _F_ABSOLUTE = 12
comptime _F_RELATIVE = 13
comptime _F_T0 = 14
comptime _F_DT = 15
comptime _F_OTHER_RANK = 16
comptime _F_TOL = 17
comptime _F_STALL = 18
comptime _F_LIFT = 19
comptime _F_WEIGHTS = 20  # the four of c, A, H and B

comptime _GIVEN = 23  # the address of compression_matrix's list
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


# ---------------------------------------------------------------- the arguments


@always_inline
def _dtype(q: MxIntPtr, which: Int) -> Int:
    var at = LINALG_FN_DTYPE0 + which if which < _INPUTS else _MORE + 10 * (which - _INPUTS)
    return q[unsafe_offset=at] & ~DEVICE_ARRAY_BIT


@always_inline
def _pairs(q: MxIntPtr, which: Int) -> Bool:
    """Input `which` is complex."""
    var dtype = _dtype(q, which)
    return dtype == FN_C64 or dtype == FN_C128


struct _Words(Movable):
    """The arrays of a call that are not of its numbers' format, copied into it, as long as this value."""
    var single: List[EigGiven[DType.float32]]
    var double: List[EigGiven[DType.uint64]]

    def __init__(out self):
        self.single = List[EigGiven[DType.float32]]()
        self.double = List[EigGiven[DType.uint64]]()

    def take[DEVICE: Bool](mut self, a: MxIntPtr, q: MxIntPtr, inputs: Int, wide: Bool) raises:
        """Each of the first `inputs` arrays as the call reads it: its address in the entry's own words is the copy's. One launch or one
        pass over the host's cores an array."""
        var waits = False
        for j in range(inputs):  # small-loop(a call's inputs: eight at most)
            if not linalg_fn_given(a, j):
                continue
            var dtype = _dtype(q, j)
            var double = dtype == FN_F64 or dtype == FN_C128
            var count = linalg_fn_count(linalg_fn_shape(a, j)) * (2 if _pairs(q, j) else 1)
            if double == wide or count < 1 or not (double or dtype == FN_F32 or dtype == FN_C64):
                continue
            var there = _lies(a, j)
            var word = (FN_F64 if double else FN_F32) | (DEVICE_ARRAY_BIT if there else 0)
            var address = a[unsafe_offset=LINALG_FN_IN0 + j]
            if wide:
                self.double.append(EigGiven[DType.uint64](address, count, word))
                a[unsafe_offset=LINALG_FN_IN0 + j] = self.double[len(self.double) - 1].address
            else:
                self.single.append(EigGiven[DType.float32](address, count, word))
                a[unsafe_offset=LINALG_FN_IN0 + j] = self.single[len(self.single) - 1].address
            waits = waits or there
        comptime if DEVICE:
            if waits:  # (the kit's copies may be asked of another queue)
                process_ctx[TD_CTX_SLOT]().synchronize()


def _fine(a: MxIntPtr, which: Int, count: Int, wide: Bool) raises:
    """Refuses an input with a NaN or an infinity."""
    if not wide:
        _finite_or_refuse(a, which, count)
    elif not _finite_words_of[DType.uint64](a[unsafe_offset=LINALG_FN_IN0 + which], count, _lies(a, which)):
        raise Error("ValueError: array must not contain infs or NaNs")


def _single_only(who: String, why: String) -> Error:
    return Error("NotImplementedError: mojolearn.dmd." + who + ": dtype='float64': " + why + " works in float32: leave dtype to its default")


def _more_inputs(pp: Int, mut own: List[Int]) -> Int:
    """Inputs 6 and 7 of galerkin_operators laid out as the six before them, in the entry's own words: their addresses stand there, their
    shape blocks are named here (gemm/linalg_fn_entry.mojo `linalg_fn_own_words`). Which of them lie on the device, as bits 6 and 7."""
    var q = MxIntPtr(unsafe_from_address=pp)
    for j in range(2):  # small-loop(the two inputs)
        var block = _MORE + 10 * j + 1
        var rank = q[unsafe_offset=block]
        var given = rank > 0 or (rank == 0 and own[LINALG_FN_IN0 + _INPUTS + j] != 0)
        own[LINALG_FN_SHAPE0 + _INPUTS + j] = pp + 8 * block if given else 0
    return lent_inputs(q[unsafe_offset=_MORE], q[unsafe_offset=_MORE + 10], own[LINALG_FN_IN0 + _INPUTS],
                       own[LINALG_FN_IN0 + _INPUTS + 1]) << _INPUTS


@always_inline
def _lies(a: MxIntPtr, which: Int) -> Bool:
    """Input `which` lies on the device."""
    return a[unsafe_offset=LINALG_FN_CALL] != 0 and _lent_call(a)[].lies(which)


def _loaded(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, cols: Int) raises -> KitPair:
    """Array `which`, of an element or more, as a rows x cols matrix; a NaN or an infinity is refused."""
    var at = a[unsafe_offset=LINALG_FN_IN0 + which]
    if _pairs(q, which):
        _fine(a, which, 2 * rows * cols, kit.wide)
        return mx_operand[True](kit, at, rows, cols, _lies(a, which))
    _fine(a, which, rows * cols, kit.wide)
    return mx_operand[False](kit, at, rows, cols, _lies(a, which))


def _matrix(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, name: String, who: String) raises -> KitPair:
    """The 2-D array `which`, of a row and a column or more."""
    var shape = linalg_fn_shape(a, which)
    if len(shape) != 2 or shape[0] < 1 or shape[1] < 1:
        raise dm_refused(who, name + " must be a 2-D array with a row and a column or more, got shape " + shape_text(shape))
    if shape[1] >= F32_INDEX_MAX or shape[0] > I32_MAX // shape[1]:
        raise dm_refused(who, name + " has shape " + shape_text(shape) + ": fewer than 16777216 columns and 2^31 elements are taken")
    return _loaded(a, q, kit, which, shape[0], shape[1])


def _numbers(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, count: Int, name: String, who: String) raises -> Int:
    """The vector `which` of `count` complex numbers (-1: any count), as its (re, im) pairs, (count, 2)."""
    var shape = linalg_fn_shape(a, which)
    if len(shape) != 1 or shape[0] < 1 or (count >= 0 and shape[0] != count):
        raise dm_refused(who, name + " has shape " + shape_text(shape) + (String(": one number a mode, ") + String(count) if count >= 0
            else String(": a 1-D array with a number or more")))
    var r = shape[0]
    if _pairs(q, which):
        _fine(a, which, 2 * r, kit.wide)
        return mx_on(kit, a[unsafe_offset=LINALG_FN_IN0 + which], r, 2, _lies(a, which))
    var real = _loaded(a, q, kit, which, r, 1).re
    var none = kit.zeros(r, 1)
    return kit.hstack2(real, none)


def _fitted(a: MxIntPtr, which: Int, who: String) raises:
    """The object was fitted: its eigenvalues are there."""
    if linalg_fn_count(linalg_fn_shape(a, which)) == 0:
        raise dm_refused(who, "there are no modes yet: call fit first")


def _positive(value: Float64, name: String, who: String) raises -> Float64:
    if not isfinite(value) or value <= 0.0:
        raise dm_refused(who, name + " must be a positive number, got " + String(value))
    return value


def _tolerance(value: Float64, name: String, who: String) raises -> Float64:
    """A weight or a tolerance: a finite number of at least 0."""
    if not isfinite(value) or value < 0.0:
        raise dm_refused(who, name + " must be a number of at least 0, got " + String(value))
    return value


def _at_least(value: Int, least: Int, name: String, who: String) raises -> Int:
    if value < least:
        raise dm_refused(who, name + " must be at least " + String(least) + ", got " + String(value))
    return value


def _answer_fits(rows: Int, times: Int, who: String) raises:
    """Refuses rows x times numbers that a 32-bit index does not reach."""
    if rows > I32_MAX // times:
        raise dm_refused(who, String(rows) + " rows at " + String(times) + " times pass 2^31 - 1 elements: ask for fewer times at once")


def _seed(q: MxIntPtr, who: String) raises -> UInt64:
    if q[unsafe_offset=_Q_SEED_GIVEN] == 0:
        return seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.dmd.") + who)
    return UInt64(q[unsafe_offset=_Q_SEED])


def _ask(a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, rows: Int, who: String) raises -> DmAsk:
    """The settings of a linear fit of snapshots of `rows` numbers."""
    var ask = DmAsk(who)
    ask.svd_rank = f[unsafe_offset=_F_RANK]
    ask.tlsq_rank = q[unsafe_offset=_Q_TLSQ]
    ask.exact = q[unsafe_offset=_Q_EXACT] != 0
    ask.both_ways = q[unsafe_offset=_Q_BOTH] != 0
    ask.order = q[unsafe_offset=_Q_ORDER]
    ask.optimal = q[unsafe_offset=_Q_OPTIMAL] != 0
    ask.tikhonov = _tolerance(f[unsafe_offset=_F_TIKHONOV], String("tikhonov_regularization"), who)
    ask.amplitudes = q[unsafe_offset=_Q_OPT]
    if ask.amplitudes == DM_AT:
        ask.at = q[unsafe_offset=_Q_AT]
    ask.rescale = q[unsafe_offset=_Q_RESCALE]
    if ask.rescale == DM_FACTORS:
        var factors = fn_lent[DType.float64](a[unsafe_offset=LINALG_FN_LENT], q[unsafe_offset=_Q_RESCALE_COUNT])
        for i in range(len(factors)):  # small-loop(a number a mode)
            ask.factors.append(_positive(factors[i], String("a factor of rescale_mode"), who))
    if q[unsafe_offset=_Q_EMBED] != 0:
        ask.delays = _at_least(q[unsafe_offset=_Q_DELAYS], 1, String("d"), who)
    if q[unsafe_offset=_Q_REDUCE] != 0:
        ask.reduce = True
        ask.reduce_rank = f[unsafe_offset=_F_OTHER_RANK]
    ask.compress = q[unsafe_offset=_Q_COMPRESS]
    if ask.compress != DM_WHOLE:
        ask.seed = _seed(q, who)
        ask.oversampling = _at_least(q[unsafe_offset=_Q_OVERSAMPLING], 0, String("oversampling"), who)
        ask.power_iters = _at_least(q[unsafe_offset=_Q_POWER], 0, String("power_iters"), who)
    if ask.compress == DM_GIVEN:
        ask.compressor = _given_matrix(a, q, kit, rows, who)
    if q[unsafe_offset=_Q_SPARSE] != 0:
        ask.amplitudes = DM_SPARSE
        ask.penalty = DmPenalty(_tolerance(f[unsafe_offset=_F_GAMMA], String("gamma"), who),
                                _positive(f[unsafe_offset=_F_RHO], String("rho"), who),
                                _tolerance(f[unsafe_offset=_F_ABSOLUTE], String("abs_tolerance"), who),
                                _tolerance(f[unsafe_offset=_F_RELATIVE], String("rel_tolerance"), who),
                                _at_least(q[unsafe_offset=_Q_MOST], 1, String("max_iterations"), who))
    return ask^


def _given_matrix(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, rows: Int, who: String) raises -> Int:
    """compression_matrix as the caller gave it, (k, rows)."""
    var cols = q[unsafe_offset=_Q_GIVEN_COLS]
    var count = q[unsafe_offset=_Q_GIVEN_COUNT]
    if cols != rows or count < cols:
        raise dm_refused(who, "compression_matrix must have a column for each of the " + String(rows) + " rows of the snapshots")
    return _lent_matrix(a, kit, count // cols, cols, who, String("compression_matrix"))


def _given_sketch(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, m: Int, n: Int, who: String) raises -> Int:
    """test_matrix as the caller gave it, (n, l), a row a snapshot: l columns from 1 to the most the snapshots' rank can need."""
    var cols = q[unsafe_offset=_Q_GIVEN_COLS]
    if cols < 1 or cols > min(m, n) or q[unsafe_offset=_Q_GIVEN_COUNT] != n * cols:
        raise dm_refused(who, "test_matrix must have a row for each of the " + String(n) + " snapshots and from 1 to " + String(min(m, n))
            + " columns")
    return _lent_matrix(a, kit, n, cols, who, String("test_matrix"))


def _lent_matrix(a: MxIntPtr, mut kit: LinKit, k: Int, cols: Int, who: String, name: String) raises -> Int:
    """The k x cols numbers at address _GIVEN, rounded to the kit's once, the rows over the host's cores."""
    var made = kit.zeros(k, cols)
    var dst = kit.addr(made)
    var wide = kit.wide
    var src = _F64P(unsafe_from_address=a[unsafe_offset=_GIVEN])

    def row(i: Int) {imm src, imm dst, imm wide, imm cols}:
        for t in range(i * cols, (i + 1) * cols):  # parallel: this task's row
            if wide:
                _F64P(unsafe_from_address=dst).unsafe_store(t, src.unsafe_load(t))
            else:
                MxF32Ptr(unsafe_from_address=dst).unsafe_store(t, Float32(src.unsafe_load(t)))

    host_parallelize(row, k, k * cols)
    dm_finite(kit, KitPair(made, -1), who, name)
    return made


# ---------------------------------------------------------------- the fields


def _field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], x: KitPair, complex: Bool = True) raises:
    """The field `name` of the matrix x's words, by rows: complex, or x's real part, on the device where an array was lent there."""
    var made = StackOut(a, name^, shape, complex, kit.matrices[x.re].wide)
    if linalg_fn_count(shape) > 0:
        var words = ip_pairs(kit, x) if complex else x.re
        made.put(kit, words, 0)
    made.end(a)


def _pairs_field(a: MxIntPtr, mut kit: LinKit, var name: String, pairs: Int) raises:
    """The complex vector whose (re, im) pairs are the rows of `pairs`."""
    var made = StackOut(a, name^, [kit.r(pairs)], True, kit.wide)
    made.put(kit, pairs, 0)
    made.end(a)


def _none(a: MxIntPtr, var name: String, shape: List[Int], wide: Bool = False) raises:
    linalg_fn_field(a, name^, FN_C128 if wide else FN_C64, shape, List[UInt8](length=8, fill=UInt8(0)))


def _whole(a: MxIntPtr, var name: String, shape: List[Int], words: List[Int64]) raises:
    var bytes = result_bytes(words.unsafe_ptr(), len(words))
    linalg_fn_field(a, name^, FN_I64, shape, bytes^)


def _modes_fields(a: MxIntPtr, mut kit: LinKit, modes: KitPair, eigs: Int, amplitudes: Int) raises:
    _field(a, kit, String("modes"), [kit.r(modes.re), kit.c(modes.re)], modes)
    _pairs_field(a, kit, String("eigs"), eigs)
    _pairs_field(a, kit, String("amplitudes"), amplitudes)


# ---------------------------------------------------------------- the functions


def _fit[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("fit")
    var x = _matrix(a, q, kit, 0, String("X"), who)
    var ask = _ask(a, q, f, kit, kit.r(x.re), who)
    if ask.compress == DM_SKETCH_GIVEN:
        ask.compressor = _given_sketch(a, q, kit, kit.r(x.re), kit.c(x.re), who)
        ask.compress = DM_RANDOMIZED
    var second = KitPair(-1, -1)
    if linalg_fn_given(a, 1):
        second = _matrix(a, q, kit, 1, String("Y"), who)
        if kit.r(second.re) != kit.r(x.re) or kit.c(second.re) != kit.c(x.re):
            raise dm_refused(who, "X has shape " + shape_text(linalg_fn_shape(a, 0)) + " and Y " + shape_text(linalg_fn_shape(a, 1))
                + ": a column of Y is the snapshot after the same column of X")
        if ask.delays > 1 or ask.reduce:
            raise dm_refused(who, "a delay embedding takes one array of snapshots, X alone")
    elif kit.c(x.re) < 2:
        raise dm_refused(who, "X must hold two snapshots or more, a column each")
    var made = dm_fit[DEVICE](a, kit, x, second, ask, held)
    var r = len(made.eigs) // 2
    var eigs = dm_numbers(kit, made.eigs, r, 2)
    var amplitudes = dm_numbers(kit, made.amplitudes, r, 2)
    _modes_fields(a, kit, made.modes, eigs, amplitudes)
    _whole(a, String("n_samples"), List[Int](), [Int64(kit.c(x.re))])
    if q[unsafe_offset=_Q_KEEP] != 0 and made.numbers >= 0:
        # the kept output (core/function_call.mojo FUNCTION_KEEPS_OUTPUT): the matrix, or the row of the rows it drew
        var shape: List[Int] = [kit.c(made.numbers)]
        if ask.compress != DM_SAMPLE:
            shape = [kit.r(made.numbers), kit.c(made.numbers)]
        _field(a, kit, String("numbers"), shape, KitPair(made.numbers, -1), False)


def _dynamics[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, eigs: Int, amplitudes: Int, times: Int, who: String,
                            mut held: List[Planar]) raises -> KitPair:
    """The dynamics at the times of input `times`, or at the n_samples first ones; of a fit whose opt named a snapshot, counted from it."""
    var t0 = f[unsafe_offset=_F_T0]
    var from_ = 0
    if q[unsafe_offset=_Q_OPT] == DM_AT:
        from_ = q[unsafe_offset=_Q_AT]
        if from_ < 0:
            from_ += q[unsafe_offset=_Q_SAMPLES]
        if from_ < 0:
            raise dm_refused(who, "opt counts snapshot " + String(q[unsafe_offset=_Q_AT]) + " from the end of "
                + String(q[unsafe_offset=_Q_SAMPLES]) + " (n_samples)")
    if linalg_fn_given(a, times):
        var shape = linalg_fn_shape(a, times)
        var count = linalg_fn_count(shape)
        if len(shape) > 1 or count < 1:
            raise dm_refused(who, "t must be a time or a 1-D array of them, got shape " + shape_text(shape))
        _answer_fits(kit.r(eigs), count, who)
        var t = _loaded(a, q, kit, times, 1, count).re
        if q[unsafe_offset=_Q_RATE] != 0:
            return dm_powers[DEVICE, DM_TIMES, True](kit, eigs, amplitudes, t, count, 0.0, 1.0, held)
        if not isfinite(t0):
            raise dm_refused(who, "t0 must be a finite number")
        var dt = _positive(f[unsafe_offset=_F_DT], String("dt"), who)
        return dm_powers[DEVICE, DM_TIMES, False](kit, eigs, amplitudes, t, count, t0 + pinned_mul_f64(Float64(from_), dt), dt, held)
    var count = q[unsafe_offset=_Q_SAMPLES]
    if count < 1 or count >= F32_INDEX_MAX:
        raise dm_refused(who, "give the times t, or n_samples, from 1 to 16777215; got n_samples = " + String(count))
    _answer_fits(kit.r(eigs), count, who)
    if from_ > 0:
        return dm_powers[DEVICE, DM_SHIFTED, False](kit, eigs, amplitudes, eigs, count, Float64(from_), 1.0, held)
    return dm_powers[DEVICE, DM_GRID, False](kit, eigs, amplitudes, eigs, count, 0.0, 1.0, held)


def _forecast[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("forecast")
    _fitted(a, 1, who)
    var modes = _matrix(a, q, kit, 0, String("modes"), who)
    var r = kit.c(modes.re)
    var eigs = _numbers(a, q, kit, 1, r, String("eigs"), who)
    var amplitudes = _numbers(a, q, kit, 2, r, String("amplitudes"), who)
    var moved = _dynamics[DEVICE](a, q, f, kit, eigs, amplitudes, 3, who, held)
    _answer_fits(kit.r(modes.re), kit.c(moved.re), who)
    var made = mx_mul(kit, modes, moved)
    _field(a, kit, String("snapshots"), [kit.r(made.re), kit.c(made.re)], made)


def _dynamics_only[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("dynamics")
    _fitted(a, 0, who)
    var eigs = _numbers(a, q, kit, 0, -1, String("eigs"), who)
    var amplitudes = _numbers(a, q, kit, 1, kit.r(eigs), String("amplitudes"), who)
    var made = _dynamics[DEVICE](a, q, f, kit, eigs, amplitudes, 2, who, held)
    _field(a, kit, String("dynamics"), [kit.r(made.re), kit.c(made.re)], made)


def _predict[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("predict")
    _fitted(a, 1, who)
    var modes = _matrix(a, q, kit, 0, String("modes"), who)
    var eigs = _numbers(a, q, kit, 1, kit.c(modes.re), String("eigs"), who)
    var x = _matrix(a, q, kit, 2, String("X"), who)
    if kit.r(x.re) != kit.r(modes.re):
        raise dm_refused(who, "X has " + String(kit.r(x.re)) + " rows and the modes " + String(kit.r(modes.re)))
    var inside = dm_least[DEVICE](a, kit, modes, x, held)
    var moved = dm_each(kit, inside, dm_pair_of(kit, eigs))
    var made = mx_mul(kit, modes, moved)
    _field(a, kit, String("Y"), [kit.r(made.re), kit.c(made.re)], made)


def _rates[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var turn = q[unsafe_offset=_Q_PART] == 0
    var who = String("frequency") if turn else String("growth_rate")
    _fitted(a, 0, who)
    var eigs = _numbers(a, q, kit, 0, -1, String("eigs"), who)
    var rate = q[unsafe_offset=_Q_RATE] != 0
    var dt = 1.0 if rate else _positive(f[unsafe_offset=_F_DT], String("dt"), who)
    var made: Int
    if rate:
        made = dm_rates[DEVICE, True, True](kit, eigs, dt, held) if turn else dm_rates[DEVICE, False, True](kit, eigs, dt, held)
    else:
        made = dm_rates[DEVICE, True, False](kit, eigs, dt, held) if turn else dm_rates[DEVICE, False, False](kit, eigs, dt, held)
    _field(a, kit, String("rates"), [kit.r(eigs)], KitPair(made, -1), False)


def _forced_fit[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("DMDc.fit")
    var x = _matrix(a, q, kit, 0, String("X"), who)
    var m = kit.r(x.re)
    var n = kit.c(x.re)
    var inputs = _matrix(a, q, kit, 1, String("I"), who)
    if n < 2 or kit.c(inputs.re) != n - 1:
        raise dm_refused(who, "X holds " + String(n) + " snapshots and I " + String(kit.c(inputs.re)) + " inputs: I has a column for "
            + "each step, one fewer than snapshots, and there is a step or more")
    var known = KitPair(-1, -1)
    if linalg_fn_given(a, 2):
        known = _matrix(a, q, kit, 2, String("B"), who)
        if kit.r(known.re) != m or kit.c(known.re) != kit.r(inputs.re):
            raise dm_refused(who, "B has shape " + shape_text(linalg_fn_shape(a, 2)) + ": it has the snapshots' " + String(m)
                + " rows and a column for each of the " + String(kit.r(inputs.re)) + " inputs")
    var ask = _ask(a, q, f, kit, m, who)
    var b = KitPair(-1, -1)
    var made = dm_forced_fit[DEVICE](a, kit, x, inputs, known, ask, f[unsafe_offset=_F_OTHER_RANK], b, held)
    var r = len(made.eigs) // 2
    var eigs = dm_numbers(kit, made.eigs, r, 2)
    var amplitudes = dm_numbers(kit, made.amplitudes, r, 2)
    _modes_fields(a, kit, made.modes, eigs, amplitudes)
    _field(a, kit, String("B"), [m, kit.c(b.re)], b)
    _field(a, kit, String("start"), [m], mx_cols(kit, x, 0, 1))


def _forced[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("DMDc.reconstructed_data")
    _fitted(a, 1, who)
    var modes = _matrix(a, q, kit, 0, String("modes"), who)
    var m = kit.r(modes.re)
    var eigs = _numbers(a, q, kit, 1, kit.c(modes.re), String("eigs"), who)
    var b = _matrix(a, q, kit, 2, String("B"), who)
    var start = dm_pair_of(kit, _numbers(a, q, kit, 3, m, String("start"), who))
    var inputs = _matrix(a, q, kit, 4, String("control_input"), who)
    if kit.r(b.re) != m or kit.c(b.re) != kit.r(inputs.re):
        raise dm_refused(who, "B has shape " + shape_text(linalg_fn_shape(a, 2)) + " and control_input "
            + shape_text(linalg_fn_shape(a, 4)) + ": B has a column for each row of the inputs")
    var made = dm_forced_response[DEVICE](a, kit, modes, eigs, b, start, inputs, held)
    _field(a, kit, String("snapshots"), [m, kit.c(made.re)], made)


def _levels_fit[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit) raises:
    var who = String("MrDMD.fit")
    var x = _matrix(a, q, kit, 0, String("X"), who)
    var m = kit.r(x.re)
    var ask = _ask(a, q, f, kit, m, who)
    ask.taken_back = True  # (mrdmd_reconstruct counts every mode from the beginning of its window)
    var made = dm_levels[DEVICE](a, kit, x, ask, q[unsafe_offset=_Q_LEVEL],
                                 _at_least(q[unsafe_offset=_Q_CYCLES], 1, String("max_cycles"), who))
    var r = len(made.level)
    var windows = List[Int64](capacity=2 * r)
    for i in range(2 * r):  # small-loop(two numbers a mode)
        windows.append(Int64(made.windows[i]))
    if r == 0:
        _none(a, String("modes"), [m, 0], kit.wide)
        _none(a, String("eigs"), [0], kit.wide)
        _none(a, String("amplitudes"), [0], kit.wide)
    else:
        var modes = dm_levels_modes(kit, made)
        var eigs = dm_numbers(kit, made.eigs, r, 2)
        var amplitudes = dm_numbers(kit, made.amplitudes, r, 2)
        _modes_fields(a, kit, modes, eigs, amplitudes)
    _whole(a, String("levels"), [r], made.level)
    _whole(a, String("windows"), [r, 2], windows)
    _whole(a, String("n_samples"), List[Int](), [Int64(kit.c(x.re))])
    _ = len(made.modes)  # lent to the kit above


def _levels[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("MrDMD.reconstructed_data")
    _fitted(a, 1, who)
    var modes = _matrix(a, q, kit, 0, String("modes"), who)
    var r = kit.c(modes.re)
    var eigs = _numbers(a, q, kit, 1, r, String("eigs"), who)
    var amplitudes = _numbers(a, q, kit, 2, r, String("amplitudes"), who)
    var shape = linalg_fn_shape(a, 3)
    var by = linalg_fn_shape(a, 4)
    if len(shape) != 2 or shape[0] != r or shape[1] != 2 or len(by) != 1 or by[0] != r:
        raise dm_refused(who, "windows has shape " + shape_text(shape) + " and levels " + shape_text(by) + ": two numbers and one for each "
            + "of the " + String(r) + " modes")
    var given = fn_lent[DType.int64](a[unsafe_offset=LINALG_FN_IN0 + 3], 2 * r)
    var level = fn_lent[DType.int64](a[unsafe_offset=LINALG_FN_IN0 + 4], r)
    var only = q[unsafe_offset=_Q_ONE_LEVEL]
    var windows = List[Float64](capacity=2 * r)
    for i in range(r):  # small-loop(two numbers a mode)
        var taken = only < 0 or Int(level[i]) == only
        windows.append(Float64(Int(given[2 * i])))
        windows.append(Float64(Int(given[2 * i + 1])) if taken else 0.0)  # (a window that is over before it begins: 0)
    var count = q[unsafe_offset=_Q_SAMPLES]
    if count < 1 or count >= F32_INDEX_MAX:
        raise dm_refused(who, "n_samples is from 1 to 16777215, got " + String(count))
    _answer_fits(max(r, kit.r(modes.re)), count, who)
    var moved = dm_powers[DEVICE, DM_WINDOWS, False](kit, eigs, amplitudes, dm_numbers(kit, windows, r, 2), count, 0.0, 1.0, held)
    var made = mx_mul(kit, modes, moved)
    _field(a, kit, String("snapshots"), [kit.r(modes.re), count], made)


def _constraints(a: MxIntPtr, q: MxIntPtr, who: String) raises -> Int:
    """eig_constraints: a word or a list of them, chr(31) between two, as dmd/exponents.mojo's DM_* added up."""
    var form = DM_FREE
    var length = q[unsafe_offset=_Q_GIVEN_COUNT]
    if a[unsafe_offset=_GIVEN] == 0 or length <= 0:
        return form
    var text = f5_lent_text(a[unsafe_offset=_GIVEN], length)
    for part in text.split("\x1f"):  # small-loop(the words given)
        var word = String(part)
        if word == "stable":
            form |= DM_STABLE
        elif word == "imag":
            form |= DM_IMAGINARY
        elif word == "conjugate_pairs":
            form |= DM_CONJUGATE
        else:
            raise dm_refused(who, "eig_constraints holds words out of 'stable', 'imag' and 'conjugate_pairs', got '" + word + "'")
    return form


def _path(a: MxIntPtr, q: MxIntPtr, f: _F64P, who: String) raises -> DmPath:
    """The iteration's settings: the arguments, and over them the entries of varpro_opts_dict, a JSON object."""
    var maxiter = q[unsafe_offset=_Q_MOST]
    var tol = f[unsafe_offset=_F_TOL]
    var stall = f[unsafe_offset=_F_STALL]
    var lift = f[unsafe_offset=_F_LIFT]
    var raise_by = 2.0
    var tries = 52
    var length = q[unsafe_offset=_Q_GIVEN_COLS]
    if a[unsafe_offset=LINALG_FN_LENT] != 0 and length > 0:
        var doc = JsonDoc()
        var text = f5_lent_text(a[unsafe_offset=LINALG_FN_LENT], length)
        var root = json_parse(doc, List[UInt8](text.as_bytes()))
        for k in range(json_count(doc, root)):  # small-loop(the options given)
            var name = doc.names[root][k].copy()
            var at = json_item(doc, root, k)
            var kind = json_kind(doc, at)
            if name == "use_levmarq" or name == "use_fulljac" or name == "verbose":
                if kind != JSON_TRUE and kind != JSON_FALSE:
                    raise dm_refused(who, "varpro_opts_dict: " + name + " must be True or False")
                if name == "use_levmarq" and kind == JSON_FALSE:
                    raise Error("NotImplementedError: mojolearn.dmd." + who + ": varpro_opts_dict: use_levmarq must be True: the damping "
                        + "is Marquardt's, by the diagonal of the normal equations")
                if name == "verbose" and kind == JSON_TRUE:
                    raise Error("NotImplementedError: mojolearn.dmd." + who + ": varpro_opts_dict: verbose must be False: nothing is printed")
                continue
            if kind != JSON_NUMBER:
                raise dm_refused(who, "varpro_opts_dict: " + name + (String(" must be a number") if name == "init_lambda" or name == "maxlam"
                    or name == "lamup" or name == "maxiter" or name == "tol" or name == "eps_stall" else String(" is no option")))
            var value = json_number_value(doc.text[at])
            if name == "init_lambda":
                lift = value
            elif name == "lamup":
                raise_by = value
            elif name == "tol":
                tol = value
            elif name == "eps_stall":
                stall = value
            elif name == "maxiter" or name == "maxlam":
                if not (value >= 0.0 and value <= 2147483647.0) or value != Float64(Int(value)):
                    raise dm_refused(who, "varpro_opts_dict: " + name + " must be a whole number of at least 0, got " + String(value))
                if name == "maxiter":
                    maxiter = Int(value)
                else:
                    tries = Int(value)
            else:
                raise dm_refused(who, "varpro_opts_dict: " + name + " is no option: init_lambda, maxlam, lamup, use_levmarq, maxiter, tol, "
                    + "eps_stall, use_fulljac and verbose are")
    if not isfinite(raise_by) or raise_by <= 1.0:
        raise dm_refused(who, "lamup must be a number above 1, got " + String(raise_by))
    return DmPath(_at_least(maxiter, 0, String("maxiter"), who), _tolerance(tol, String("tol"), who),
                  _tolerance(stall, String("eps_stall"), who), _positive(lift, String("init_lambda"), who), raise_by,
                  _at_least(tries, 1, String("maxlam"), who))


def _exponents[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("BOPDMD.fit")
    var x = _matrix(a, q, kit, 0, String("X"), who)
    var n = kit.c(x.re)
    var shape = linalg_fn_shape(a, 1)
    if len(shape) != 1 or shape[0] != n or n < 2:
        raise dm_refused(who, "t has shape " + shape_text(shape) + " and X " + String(n) + " snapshots: t is a time each, of two or more")
    var t = _loaded(a, q, kit, 1, 1, n).re
    var gaps = mx_ew(kit, OP_SUB, mx_cols(kit, KitPair(t, -1), 0, n - 1), mx_cols(kit, KitPair(t, -1), 1, n)).re
    if not (kit.max_number(gaps) < 0.0):
        raise dm_refused(who, "the times t must rise")
    var eigs = List[Float64]()
    if linalg_fn_given(a, 2):
        eigs = kit.numbers(_numbers(a, q, kit, 2, -1, String("init_alpha"), who))
    var made = dm_exponents[DEVICE](a, kit, x, t, f[unsafe_offset=_F_RANK], eigs^, q[unsafe_offset=_Q_PROJECTED] != 0,
                                    _constraints(a, q, who), _path(a, q, f, who), held)
    var r = len(made.eigs) // 2
    _modes_fields(a, kit, made.modes, dm_numbers(kit, made.eigs, r, 2), made.amplitudes)
    _field(a, kit, String("t"), [n], KitPair(t, -1), False)
    _whole(a, String("n_iter"), List[Int](), [Int64(made.steps)])


def _tools[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    """pseudo_hankel_matrix, zero_mean, compute_svd, compute_rank and compute_tlsq: a real answer of real arrays."""
    var names: List[String] = [String("pseudo_hankel_matrix"), String("zero_mean"), String("compute_svd"), String("compute_tlsq")]
    var who = names[operation - DF_HANKEL].copy()
    var x = _matrix(a, q, kit, 0, String("X"), who)
    var m = kit.r(x.re)
    var n = kit.c(x.re)
    var complex = _pairs(q, 0)
    if operation == DF_HANKEL:
        var made = dm_embedded(kit, x, _at_least(q[unsafe_offset=_Q_DELAYS], 1, String("d"), who), who)
        _field(a, kit, String("H"), [kit.r(made.re), kit.c(made.re)], made, complex)
        return
    if operation == DF_ZERO_MEAN:
        var sums = dm_sums(kit, x, False)
        var part = dm_numbers(kit, [1.0 / Float64(n)], 1, 1)
        var mean = dm_by(kit, sums, part)
        var im = kit.ew(OP_SUB, x.im, mean.im) if x.im >= 0 else -1
        _field(a, kit, String("snapshots"), [m, n], KitPair(kit.ew(OP_SUB, x.re, mean.re), im), complex)
        _field(a, kit, String("mean"), [m], mean, complex)
        return
    if operation == DF_SVD:
        var g = dm_svd[DEVICE](a, kit, x, held)
        var k = dm_rank(g.values, f[unsafe_offset=_F_RANK], m, n, who, kit.wide)
        if q[unsafe_offset=_Q_PART] != 0:
            _whole(a, String("rank"), List[Int](), [Int64(k)])
            return
        g.cut(kit, k)
        _field(a, kit, String("U"), [m, k], g.u, complex)
        _field(a, kit, String("s"), [k], KitPair(g.s, -1), False)
        _field(a, kit, String("V"), [n, k], g.v, complex)
        return
    var y = _matrix(a, q, kit, 1, String("Y"), who)
    if kit.c(y.re) != n:
        raise dm_refused(who, "X has " + String(n) + " columns and Y " + String(kit.c(y.re)))
    var rows = kit.r(y.re)
    var either = complex or _pairs(q, 1)
    dm_projected[DEVICE](a, kit, x, y, q[unsafe_offset=_Q_TLSQ], who, held)
    _field(a, kit, String("X"), [m, n], x, either)
    _field(a, kit, String("Y"), [rows, n], y, either)


# ---------------------------------------------------------------- reduced models


def _real_field(a: MxIntPtr, mut kit: LinKit, var name: String, shape: List[Int], x: Int) raises:
    _field(a, kit, name^, shape, KitPair(x, -1), False)


def _columns(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, name: String, who: String) raises -> Int:
    """Argument `which`, real: a matrix of `rows` rows (-1: any), or one column of them, (rows,)."""
    var shape = linalg_fn_shape(a, which)
    if len(shape) == 1 and shape[0] >= 1:
        if rows >= 0 and shape[0] != rows:
            raise dm_refused(who, name + " has shape " + shape_text(shape) + ": it has " + String(rows) + " rows")
        return _loaded(a, q, kit, which, shape[0], 1).re
    var x = _matrix(a, q, kit, which, name, who).re
    if rows >= 0 and kit.r(x) != rows:
        raise dm_refused(who, name + " has shape " + shape_text(shape) + ": it has " + String(rows) + " rows")
    return x


def _mean(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, who: String) raises -> Int:
    """The mean state (rows,), argument `which`, as a column; -1 where it was not given."""
    if not linalg_fn_given(a, which):
        return -1
    var shape = linalg_fn_shape(a, which)
    if len(shape) != 1 or shape[0] != rows:
        raise dm_refused(who, "mean has shape " + shape_text(shape) + ": it is one state, (" + String(rows) + ",)")
    return _loaded(a, q, kit, which, rows, 1).re


def _weight(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit, which: Int, rows: Int, who: String) raises -> Int:
    """The inner product's weight, argument `which`: (rows,) or (rows, rows); -1 where it was not given."""
    if not linalg_fn_given(a, which):
        return -1
    var shape = linalg_fn_shape(a, which)
    if (len(shape) != 1 and len(shape) != 2) or shape[0] != rows or (len(shape) == 2 and shape[1] != rows):
        raise dm_refused(who, "weight has shape " + shape_text(shape) + ": it is a number for each of the " + String(rows)
            + " rows of a state, or their symmetric matrix")
    return _loaded(a, q, kit, which, rows, 1 if len(shape) == 1 else rows).re


def _pod[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("pod")
    var x = _matrix(a, q, kit, 0, String("X"), who).re
    var m = kit.r(x)
    var weight = _weight(a, q, kit, 1, m, who)
    var made = rd_basis[DEVICE](a, kit, x, q[unsafe_offset=_Q_CENTER] != 0, f[unsafe_offset=_F_RANK], q[unsafe_offset=_Q_SQUARES] != 0, weight,
                                who, held)
    var r = kit.c(made.basis)
    _real_field(a, kit, String("basis"), [m, r], made.basis)
    _real_field(a, kit, String("s"), [r], made.s)
    _real_field(a, kit, String("mean"), [m], made.mean)
    _real_field(a, kit, String("energy"), List[Int](), dm_numbers(kit, [made.energy], 1, 1))


def _pod_project(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    var who = String("pod_project")
    var basis = _matrix(a, q, kit, 1, String("basis"), who).re
    var m = kit.r(basis)
    var x = _columns(a, q, kit, 0, m, String("X"), who)
    var mean = _mean(a, q, kit, 2, m, who)
    var weight = _weight(a, q, kit, 3, m, who)
    if mean >= 0:
        x = kit.ew(OP_SUB, x, mean)
    var made = kit.mm(rd_weighed(kit, weight, basis), x, ta=True)
    var shape: List[Int] = [kit.r(made)]
    if len(linalg_fn_shape(a, 0)) == 2:
        shape.append(kit.c(made))
    _real_field(a, kit, String("Z"), shape, made)


def _pod_reconstruct(a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    var who = String("pod_reconstruct")
    var basis = _matrix(a, q, kit, 1, String("basis"), who).re
    var z = _columns(a, q, kit, 0, kit.c(basis), String("Z"), who)
    _answer_fits(kit.r(basis), kit.c(z), who)
    var mean = _mean(a, q, kit, 2, kit.r(basis), who)
    var made = kit.mm(basis, z)
    if mean >= 0:
        made = kit.ew(OP_ADD, made, mean)
    var shape: List[Int] = [kit.r(made)]
    if len(linalg_fn_shape(a, 0)) == 2:
        shape.append(kit.c(made))
    _real_field(a, kit, String("X"), shape, made)


def _galerkin[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    var who = String("galerkin_operators")
    var basis = _matrix(a, q, kit, 0, String("basis"), who).re
    var m = kit.r(basis)
    var r = kit.c(basis)
    var full = -1
    var view = List[OperatorView]()
    var doubled = List[UInt32]()  # the operator's words in float64, where the one given is not
    if linalg_fn_given(a, 1):
        var shape = linalg_fn_shape(a, 1)
        if _dtype(q, 1) == FN_U32:
            if len(shape) != 1:
                raise Error("TypeError: mojolearn.dmd." + who + ": A is a uint32 array of shape " + shape_text(shape)
                    + "; it is a real matrix or a LinearOperator")
            view.append(operator_admit(a[unsafe_offset=LINALG_FN_IN0 + 1], shape[0], who, String("A"), kit.wide))
            if kit.wide and not view[0].wide:  # (its float32 numbers are float64 numbers as they are)
                doubled = operator_widened(view[0])
                view[0] = operator_admit(Int(doubled.unsafe_ptr()), len(doubled), who, String("A"), True)
            if view[0].rows != m or view[0].cols != m:
                raise dm_refused(who, "A has shape (" + String(view[0].rows) + ", " + String(view[0].cols) + "): it maps a state of "
                    + String(m) + " numbers to its derivative")
            if view[0].ways & OW_FORWARD == 0:
                raise dm_refused(who, "the products with A are asked, and this LinearOperator has no matvec")
        else:
            full = _matrix(a, q, kit, 1, String("A"), who).re
            if kit.r(full) != m or kit.c(full) != m:
                raise dm_refused(who, "A has shape " + shape_text(shape) + ": it maps a state of " + String(m) + " numbers to its derivative")
    var h = RdQuadratic()
    if linalg_fn_given(a, 2) != linalg_fn_given(a, 3):
        raise dm_refused(who, "H is given by its entries: H, their values, and H_index, the row, i and j of each, together")
    if linalg_fn_given(a, 2):
        var shape = linalg_fn_shape(a, 2)
        var places = linalg_fn_shape(a, 3)
        if len(shape) != 1 or shape[0] < 1 or len(places) != 2 or places[0] != 3 or places[1] != shape[0]:
            raise dm_refused(who, "H has shape " + shape_text(shape) + " and H_index " + shape_text(places)
                + ": (entries,), one or more, and (3, entries)")
        if shape[0] >= F32_INDEX_MAX or m >= F32_INDEX_MAX:
            raise dm_refused(who, "H has fewer than 16777216 entries and a state as many numbers: give H in parts, whose projections add up")
        var fine = False
        h = rd_entries(a[unsafe_offset=LINALG_FN_IN0 + 3], shape[0], kit, m, m, fine)
        if not fine:
            raise Error("IndexError: mojolearn.dmd." + who + ": H_index holds numbers from 0 to " + String(m - 1))
        h.values = _loaded(a, q, kit, 2, shape[0], 1).re
    var b = -1
    if linalg_fn_given(a, 6):
        b = _matrix(a, q, kit, 6, String("B"), who).re
        if kit.r(b) != m:
            raise dm_refused(who, "B has shape " + shape_text(linalg_fn_shape(a, 6)) + ": it has " + String(m) + " rows, and a column for each input")
    var constant = -1
    if linalg_fn_given(a, 7):
        var shape = linalg_fn_shape(a, 7)
        if len(shape) != 1 or shape[0] != m:
            raise dm_refused(who, "c has shape " + shape_text(shape) + ": it is a number for each number of a state, (" + String(m) + ",)")
        constant = _loaded(a, q, kit, 7, m, 1).re
    if full < 0 and len(view) == 0 and h.values < 0 and b < 0 and constant < 0:
        raise dm_refused(who, "give an operator: A, H with H_index, B or c")
    var mean = _mean(a, q, kit, 4, m, who)
    var test = -1
    if linalg_fn_given(a, 5):
        test = _matrix(a, q, kit, 5, String("test_basis"), who).re
        if kit.r(test) != m or kit.c(test) != r:
            raise dm_refused(who, "test_basis has shape " + shape_text(linalg_fn_shape(a, 5)) + " and basis " + shape_text(linalg_fn_shape(a, 0))
                + ": they have one shape")
    var made = rd_projected[DEVICE](kit, basis, full, view, h, b, constant, mean, test, who)
    _ = len(doubled)  # read through the view above
    _real_field(a, kit, String("c"), [r], made.c)
    _real_field(a, kit, String("A"), [r, r], made.a)
    if made.h >= 0:
        _real_field(a, kit, String("H"), [r, kit.c(made.h)], made.h)
    if made.b >= 0:
        _real_field(a, kit, String("B"), [r, kit.c(made.b)], made.b)


def _inference[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, mut kit: LinKit, mut held: List[Planar]) raises:
    var who = String("operator_inference")
    var states = _matrix(a, q, kit, 0, String("states"), who).re
    var ddts = _matrix(a, q, kit, 1, String("ddts"), who).re
    var r = kit.r(states)
    var n = kit.c(states)
    if kit.r(ddts) != r or kit.c(ddts) != n:
        raise dm_refused(who, "states has shape " + shape_text(linalg_fn_shape(a, 0)) + " and ddts " + shape_text(linalg_fn_shape(a, 1))
            + ": a column of ddts is the derivative of the same column of states")
    var form = q[unsafe_offset=_Q_FORM]
    var inputs = -1
    if linalg_fn_given(a, 2) != (form & RD_B != 0):
        raise dm_refused(who, "modelform has a B where inputs are given, and none where they are not")
    if linalg_fn_given(a, 2):
        inputs = _matrix(a, q, kit, 2, String("inputs"), who).re
        if kit.c(inputs) != n:
            raise dm_refused(who, "inputs has shape " + shape_text(linalg_fn_shape(a, 2)) + ": it has a column for each of the " + String(n)
                + " snapshots")
    var names: List[String] = [String("regularizer_c"), String("regularizer_A"), String("regularizer_H"), String("regularizer_B")]
    var weights = List[Float64](capacity=len(names))
    for k in range(len(names)):  # small-loop(the four operators)
        weights.append(_tolerance(f[unsafe_offset=_F_WEIGHTS + k], names[k], who))
    var found = rd_inferred[DEVICE](a, kit, states, ddts, inputs, form, weights, who, held)
    var widths = rd_widths(form, r, kit.r(inputs) if inputs >= 0 else 0)
    var fields: List[String] = [String("c"), String("A"), String("H"), String("B")]
    var first = 0
    for k in range(len(fields)):  # small-loop(the four operators)
        if widths[k] == 0:
            continue
        var shape: List[Int] = [r]
        if k > 0:
            shape.append(widths[k])
        _real_field(a, kit, fields[k].copy(), shape, rd_block(kit, found, first, widths[k]))
        first += widths[k]


def _deim[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut kit: LinKit) raises:
    var who = String("deim")
    if kit.wide:
        raise _single_only(who, String("the choice of the rows, an LU with partial pivoting or a pivoted QR,"))
    var u = _matrix(a, q, kit, 0, String("U"), who).re
    var m = kit.r(u)
    var k = kit.c(u)
    if k > m or m >= F32_INDEX_MAX:
        raise dm_refused(who, "U has shape " + shape_text(linalg_fn_shape(a, 0)) + ": it has a row or more for each column, and fewer than 16777216")
    var rows = rd_points[DEVICE](kit, u, q[unsafe_offset=_Q_GREEDY] != 0)
    var made = rd_interpolator(kit, u, rows, who)
    var words = List[Int64](capacity=k)
    for i in range(k):  # small-loop(the points, one a mode)
        words.append(Int64(rows[i]))
    _whole(a, String("indices"), [k], words)
    _real_field(a, kit, String("interpolator"), [m, k], made)


def _new(a: MxIntPtr) raises:
    """An object before its fit: every array one of the objects holds, empty."""
    _none(a, String("modes"), [0, 0])
    _none(a, String("eigs"), [0])
    _none(a, String("amplitudes"), [0])
    _none(a, String("B"), [0, 0])
    _none(a, String("control_input"), [0, 0])
    _none(a, String("start"), [0])
    linalg_fn_field(a, String("t"), FN_F32, [0], List[UInt8](length=8, fill=UInt8(0)))
    _whole(a, String("levels"), [0], List[Int64](length=1, fill=Int64(0)))
    _whole(a, String("windows"), [0, 2], List[Int64](length=1, fill=Int64(0)))
    _whole(a, String("n_samples"), List[Int](), [Int64(0)])


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    if operation == DF_NEW:
        _new(a)
        return
    var held = List[Planar]()
    var wide = q[unsafe_offset=_Q_WORD] == _FLOAT64
    var words = _Words()
    words.take[DEVICE](a, q, _INPUTS + 2 if operation == DF_GALERKIN else _INPUTS, wide)
    var kit = _kit(a)
    kit.wide = wide
    try:
        if operation == DF_FIT:
            _fit[DEVICE](a, q, f, kit, held)
        elif operation == DF_FORECAST:
            _forecast[DEVICE](a, q, f, kit, held)
        elif operation == DF_DYNAMICS:
            _dynamics_only[DEVICE](a, q, f, kit, held)
        elif operation == DF_PREDICT:
            _predict[DEVICE](a, q, kit, held)
        elif operation == DF_RATES:
            _rates[DEVICE](a, q, f, kit, held)
        elif operation == DF_FORCED_FIT:
            _forced_fit[DEVICE](a, q, f, kit, held)
        elif operation == DF_FORCED:
            _forced[DEVICE](a, q, kit, held)
        elif operation == DF_LEVELS_FIT:
            _levels_fit[DEVICE](a, q, f, kit)
        elif operation == DF_LEVELS:
            _levels[DEVICE](a, q, kit, held)
        elif operation == DF_EXPONENTS:
            _exponents[DEVICE](a, q, f, kit, held)
        elif operation == DF_POD:
            _pod[DEVICE](a, q, f, kit, held)
        elif operation == DF_POD_PROJECT:
            _pod_project(a, q, kit)
        elif operation == DF_POD_RECONSTRUCT:
            _pod_reconstruct(a, q, kit)
        elif operation == DF_GALERKIN:
            _galerkin[DEVICE](a, q, kit)
        elif operation == DF_INFERENCE:
            _inference[DEVICE](a, q, f, kit, held)
        elif operation == DF_DEIM:
            _deim[DEVICE](a, q, kit)
        else:
            _tools[DEVICE](operation, a, q, f, kit, held)
    finally:
        kit.close()
    _ = len(held)  # its words were read in place by the kit
    _ = words^  # as these


def dmd_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                             sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.dmd.functions.v1" on the column DEVICE names (module note)."""
    try:
        if na != DF_ADDRESSES or np != DF_INTS or nf != DF_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn.dmd entry: the request layout differs")
        if operation < 0 or operation >= DF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.dmd entry: unknown operation " + String(operation))
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = MxIntPtr(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var there = 0
        for k in range(0, 6, 2):  # small-loop(the six inputs)
            there |= lent_inputs(q[unsafe_offset=LINALG_FN_DTYPE0 + k], q[unsafe_offset=LINALG_FN_DTYPE0 + k + 1],
                                 a[unsafe_offset=LINALG_FN_IN0 + k], a[unsafe_offset=LINALG_FN_IN0 + k + 1]) << k
        if operation == DF_GALERKIN:
            there |= _more_inputs(pp, own)
        if there != 0:
            var call = LentCall(there)
            a[unsafe_offset=LINALG_FN_CALL] = Int(MutPointer(to=call))
            _run[DEVICE](operation, a, q, f)
            call.give(fields)
        else:
            _run[DEVICE](operation, a, q, f)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
