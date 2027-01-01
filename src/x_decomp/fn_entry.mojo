# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DECOMPOSITION FUNCTIONS' ENTRY (lane P3-F3b, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F3b and
section 4): `mojolearn.decomposition.functions.v1`, one Python-free `NativeDescriptorCall` for the seven top-level
decomposition functions (lu_factor, lu_solve, solve, lstsq, randomized_svd: bindings/mojolearn/_decomp_linalg.py;
sparse_encode: bindings/mojolearn/_decomp_dl.py; johnson_lindenstrauss_min_dim: bindings/mojolearn/_decomp_jl.py): the
typed entry of the sequences their Python doors hold today (bindings/linalg_decomp_native_pack.mojo `lu_factor_call`,
`lu_solve_call`, `solve_call`, `lstsq_call`, `randomized_svd_call` with bindings/linalg_decomp_dev_door.mojo
`rsvd_params`; bindings/dict_learning_native_unpack.mojo `sparse_encode_call` / `_encode_words`;
bindings/jl_native_pack.mojo `jl_c` with bindings/jl_scalar_pyapi_unpack.mojo). It CALLS the RUN pieces those doors call
(core/linalg_decomp_run.mojo `ld_*`, core/dict_learning_run.mojo `dl_sparse_encode` / `dl_encode_budget`,
x_decomp/jl_run.mojo `jl_bound`) over the typed kit (core/decomp_kit_run.mojo `DKit`), never copies them, with the same
x_decomp words in the same order on the same column: the bits are the door's. The doors keep their own UNPACK until the
Python pass, which switches each to this entry (their Python object reads stay; the decisions below go).

THE KIT. The x_decomp table of this library's column is the COMPANION the route row names (core/function_rows_f3b.mojo:
x_decomp/descriptor_host.mojo `x_decomp_host_v1` on the CPU column, x_decomp/descriptor_device.mojo
`x_decomp_device_v1` on a GPU column, the tables `decomp_kit_unpack` resolves for the Python door), with its layout
word and its DK_HAS_* / resident bits OR-ed into ints 0 and 1 by the route (the words core/member_route_rows_fam2e.mojo
gives the XDecomp kit kinds). The kit is made once per call and closed on every path (its device buffers return to the
pool).

THE OPERATION WORD: DECOMP_FN_OP_* below (lane w530-t13: 7 linalg.inv, 8 linalg.det, 9 linalg.slogdet on lu_factor's and
solve's route; audit w530-t13a: 10 linalg.cond, whose inverse is linalg.inv's; lane w729: 11 linalg.lu (`_lu`); the
request of 7 .. 10: the section "linalg.inv,
linalg.det, linalg.slogdet and linalg.cond" below).
THE REQUEST (borrowed until return; DECOMP_FN_ADDRESSES / _INTS / _FLOATS):
  addresses 0 in0 (a, M, X, or lu: 0 when lu_solve is given lu_factor's RESULT), 1 in1 (b, piv or dictionary), 2 in2
            (lu_solve's b; sparse_encode's init: 0 when not given), 3 out0 (sparse_encode's code; the jl scalar's frame
            word), 4 lu_solve's a (the pair's float32 A as an array: THE PAIR AS ARRAYS in `_lu_solve`; 0 when not
            given) or sparse_encode's gram, 7 sparse_encode's cov (each 0 when not given), 5 the x_decomp table entry (the address of a
            `NativeDescriptorCall`), 6 the column's linalg table (gemm's `linalg_native_v1`, the route's second
            companion, audit w530-t13a: linalg.inv(assume_a='pos') factors and solves on the Cholesky estimator's
            body there, LIN_OP_CHOL_FACTOR / LIN_OP_CHOL_SOLVE, as linalg.cho_factor and cho_solve do; linalg.cond
            reads the svdvals body there, LIN_OP_SVDVALS), 7 sparse_encode's cov (its gram is at 4;
            0 when not given)
  ints      0 the table's layout word (route), 1 the kit bits (route: bit 0 resident, DK_HAS_* << 8),
            2, 3 in0's rows and cols, 4, 5 in1's, 6, 7 in2's (the function's dims),
            8 the right-hand side's rank, 9 .. 16 its extents (rank_pack / extents_pack: SHARED NEED SN1);
            randomized_svd's 8 is power_iteration_normalizer's code (RSVD_NORMALIZER_*),
            17 .. 23 the function's own words (per operation: lu_solve 17 lu_and_piv's RESULT handle, 18 its
            absent-value flag, 19 pair (the pair's kind given with the arrays lu, piv and a); randomized_svd 17
            n_components, 18 n_oversamples, 19 n_iter, 20 n_iter='auto''s flag, 21 transpose, 22 flip_sign, 23
            random_state; sparse_encode 17 algorithm, 18 n_nonzero_coefs, 19 max_iter, 21 n_nonzero_coefs' absent-value
            flag, 22 alpha's; lstsq 17 cond's form word, 18 check_finite, 19 lapack_driver; lu_factor 17
            check_finite; lu 17 check_finite, 18 permute_l, 19 p_indices; lu_solve 20 check_finite; solve 17 lower,
            18 check_finite, 19 assume_a, 20 transposed),
            (solve, lstsq, inv, det, slogdet and cond: 50 a's dtype word, 49 b's, whose device bit says where it lies)
            24 .. 50 three shape blocks of nine words (rank, eight extents; lane w641, SciPy 1.18's stacks: lu_factor's,
            lu's, solve's and lstsq's a at 24, lu_solve's lu at 24, piv at 33, the pair's a at 42). An absent
            value is told by its FLAG (the schema's `none_flag_word`, SHARED NEED SN5; a union form's word), never by
            an in-band value (audit P3-F3b: -2**62 stood for None / 'auto', so a caller giving exactly that number got
            None's meaning)
  floats    0, 1 the function's own float words (lu_solve 0 trans; lstsq 0 rcond; sparse_encode 0 alpha, 1 positive
            as given; johnson_lindenstrauss_min_dim 0 eps, 1 n_samples)
THE RESULT WORD: a RESULT handle this entry mints (SHARED NEED SN2: shapes follow b's rank or a param) for lu_factor,
lu_solve, solve, lstsq and randomized_svd; sparse_encode, johnson_lindenstrauss_min_dim: 0.

LU_FACTOR'S PAIR (audit P3-F3b: the lane returned lu and piv as two arrays, so C's lu_solve skipped the refinement or
the resident solve Python's lu_factor -> lu_solve chain runs, and the bits differed). Python's lu_factor returns an
`_LUPair` (bindings/mojolearn/_decomp_linalg.py:84-102) that keeps, beside (lu, piv), the float32 A the factor came from
(`_qfix_a`, LU_QFIX) or the device A, LU and piv (`_dev`, LU_FAST_RESIDENT / IDN_LU_RESIDENT_PAIR). C's lu_factor
returns a RESULT holding the same: fields "lu" (float32 (n, n)), "piv" (int32 (n,)), "singular" (int64: 0, or the first
exactly zero diagonal's number, Python's RuntimeWarning), "pair" (int64 DECOMP_FN_PAIR_*: what lu_solve computes on
the pair: 0 the plain solve, 1 the solve with one refinement step on A) and, for a refining pair, "a" (the float32 A).
"pair" and "a" say what the solve computes, never where the factor lives: on a column whose route factors on the
device (IDN_LU_RESIDENT_PAIR, LU_FAST_RESIDENT) the RESULT also OWNS the factor's device A, LU and piv
(core/result_store.mojo `result_hold_device`, freed with it), a holding no digest reads, and lu_solve on the handle
solves on them in place (B up and X down only; lane care-spine, care-classical WIRING W1: was A, LU and piv uploaded
into each call's buffers). The host fields stay for a transposed solve and a reader of another column. (Was a third
public kind, 2 RESIDENT, with "a" published: the `identical` GPU columns answered pair 2 and an "a" field where the
CPU column answered pair 0 and no "a", so lu_factor's RESULT digest differed by column with the same lu and piv: AMD
MI325X core verify 2026-12-17, digest f30290b1 against the CPU reference 2b8f52a2. The resident solve in `identical`
does not refine, and it runs launch_lu_solve on the same words as the kit's plain solve, so its math is pair 0.) A
plain (lu, piv) tuple is also Python's (its lu_solve then refines nothing): C takes it as the two arrays lu and piv,
the unrefined solve, exactly as Python's plain tuple.

Refusals: the doors' words and order, with the class word their ladders raise (no class word is a ValueError). The
arrays' ranks and dtypes, the finiteness of the arrays the doors refuse as not finite (finite_text) and the kinds of
the scalar settings are refused before this entry by the function's schema
(core/schema/functions/decomposition.json).

Care: once per public call: one kit, the doors' own operations (each parallel inside the x_decomp table), the result's
words (the doors allocate the same Arrays). No state, no global: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.result_store import (
    ResultArray, result_mint, result_at, result_field, result_hold_device, result_device, result_release,
)
from core.result_store import result_notices_append  # lane owed-py: the singular matrix's RuntimeWarning
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_LINALG
from x_decomp.descriptor_schema import (
    RSVD_RANGE, XD_CAPABILITIES, XD_DEV_EYE, XD_DEV_FREE, XD_DEV_PART,
    XD_PART_DIAGONAL, XD_PART_LOWER, XD_PART_SYM_LOWER, XD_PART_SYM_UPPER, XD_PART_TRIDIAGONAL, XD_PART_UPPER,
)
from core.fn_entry_kit import fn_lent
from core.fn_words import fn_word_int
from core.matrix_shape_text import matrix_shape_text
from x_decomp.linalg_ops_kit_run import LinKit
from x_decomp.lstsq_pivoted_run import lstsq_pivoted, lstsq_pivoted_on
# lane w890: a call given an array where it lies on the device
from core.lent_call import LentCall, lent_fill, lent_inputs
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.host_finite_scan import host_all_finite_f32_strided
from x_decomp.decomp_native_impl import decomp_piv_valid
from x_decomp.decomp_kit_run import DKit, DK_HAS_S_FLAGS, DK_HAS_QFIX_FLAGS, DK_HAS_IDN_FLAGS, DK_ABS, DK_LOGS, DK_SQ
# lane w530-t13: linalg.inv / det / slogdet (the pinned float64 product, the host split of a data move)
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
# audit w530-t13a: linalg.cond on linalg.norm's matrix norms and the svdvals body
from x_decomp.matrix_norm_run import (
    NORM_ORD_NONE, NORM_ORD_NUMBER, norm_reduce_into, norm_svd_values, matrix_ord_ok, matrix_norms,
    matrix_norms_there,
)
from x_decomp.chol_told import chol_told_solve
from x_decomp.lu_told import lu_told_solve
from x_decomp.lu_stack import lus_solve, lus_takes, lus_takes_pos
from max.gpu.host import DeviceBuffer
from x_decomp.shared_sides import sides_joined, sides_joined_there, sides_parted, sides_parted_there, sides_room, systems_by_matrix
from x_decomp.part_cell import PART_WHOLE, part_source
from x_decomp.norm_cell import NORM_MAXABS
# lane w729: linalg.lu of a rectangular matrix, on this library's column
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from x_decomp.cells import F32Ptr as LurF32, I32Ptr as LurI32
from x_decomp.lu_rect import LUR_P_NONE, LUR_P_ONES, LUR_P_ROWS, lur_factor_host, lur_lu_device, lur_split_host
from x_decomp.linalg_decomp_run import (
    LstsqOut, ld_rsvd_run, ld_gesv_run, ld_dev_lu_answers_run, ld_dev_lu_factor_run, ld_device_buffers, ld_resident_solve_run,
    ld_lu_solve_run, ld_lstsq_run, ld_dev_lu_solve_pair_run, ld_dev_rsvd_on,
)
from core.result_array import RESULT_LAYOUT_DEVICE  # lane w910: lu_factor's pair on the device
from x_decomp.dict_learning_run import EncodeWords, Gram, dl_sparse_encode, dl_encode_budget
from x_decomp.jl_run import jl_bound

comptime DECOMP_FN_ABI = "mojolearn.decomposition.functions.v1"
comptime DECOMP_FN_OP_LU_FACTOR = 0
comptime DECOMP_FN_OP_LU_SOLVE = 1
comptime DECOMP_FN_OP_SOLVE = 2
comptime DECOMP_FN_OP_LSTSQ = 3
comptime DECOMP_FN_OP_RANDOMIZED_SVD = 4
comptime DECOMP_FN_OP_SPARSE_ENCODE = 5
comptime DECOMP_FN_OP_JL_MIN_DIM = 6
# lane w530-t13 (2026-12-20): linalg.inv, linalg.det, linalg.slogdet on lu_factor's and solve's route
comptime DECOMP_FN_OP_INV = 7
comptime DECOMP_FN_OP_DET = 8
comptime DECOMP_FN_OP_SLOGDET = 9
# audit w530-t13a: numpy's cond, moved here from the linalg table (its op 40) so its inverse is linalg.inv's route
comptime DECOMP_FN_OP_COND = 10
# lane w729: scipy.linalg.lu, the factors laid out (lu_factor's route; a rectangular matrix: x_decomp/lu_rect.mojo)
comptime DECOMP_FN_OP_LU = 11
# lane w818: scikit-learn's utils.extmath.fast_logdet (slogdet's route, one number) and randomized_range_finder (the
# lines randomized_svd runs, its basis returned)
comptime DECOMP_FN_OP_FAST_LOGDET = 12
comptime DECOMP_FN_OP_RANGE_FINDER = 13
comptime DECOMP_FN_OPERATIONS = "0 lu_factor; 1 lu_solve; 2 solve; 3 lstsq; 4 randomized_svd; 5 sparse_encode; 6 johnson_lindenstrauss_min_dim; 7 inv; 8 det; 9 slogdet; 10 cond; 11 lu; 12 fast_logdet; 13 randomized_range_finder"
comptime DECOMP_FN_OPERATION_COUNT = 14
comptime DECOMP_FN_ADDRESSES = 8
#: lane w641 (T3 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md): 24 -> 51, the three shape blocks of SciPy 1.18's
#: stacks (`_I_M0`, `_I_M1`, `_I_M2` below) after the 24 words every operation had
comptime DECOMP_FN_INTS = 51
comptime DECOMP_FN_FLOATS = 2

#: The kit bits of int 1 (the route row ORs them in): bit 0 the kit's `resident`, DK_HAS_* << DECOMP_FN_KIT_SHIFT.
comptime DECOMP_FN_KIT_RESIDENT = 1
comptime DECOMP_FN_KIT_SHIFT = 8
# TOMBSTONE-NOTE (audit P3-F3b, 2026-12-06): DECOMP_FN_NONE / DECOMP_FN_AUTO (-2**62 packed for None and for
# n_iter='auto') are gone: the absent-value flags of ints 18 / 20 / 21 / 22 tell them (module note).
#: randomized_svd transpose='auto' (the enum's code; else 0 / 1 by truthiness: a code, not a sentinel: no int is taken)
comptime DECOMP_FN_TRANSPOSE_AUTO = 2
#: lu_factor's pair (module note, LU_FACTOR'S PAIR): what lu_solve computes on the pair, the same on every column
comptime DECOMP_FN_PAIR_PLAIN = 0
comptime DECOMP_FN_PAIR_QFIX = 1
#: lstsq's default cutoff: float32 epsilon times max(M, N) (bindings/linalg_decomp_native_pack.mojo:343
#: LINALG_F32_EPS; the Python pass imports this one and deletes that copy)
comptime DECOMP_FN_F32_EPS = 1.1920928955078125e-07
#: johnson_lindenstrauss_min_dim's refusals (bindings/jl_scalar_pyapi_unpack.mojo:26-27): ValueErrors, so the text
#: carries its class word (lane gaps-core: without it every adapter raised its generic error, not ValueError)
comptime DECOMP_FN_JL_POSITIVE = "ValueError: The JL bound is defined for n_samples greater than zero"
comptime DECOMP_FN_JL_EPSILON = "ValueError: The JL bound is defined for eps in ]0, 1["

# the request's slots (module note)
comptime _A_IN0 = 0
comptime _A_IN1 = 1
comptime _A_IN2 = 2
comptime _A_OUT0 = 3
comptime _A_PAIR_A = 4  # lu_solve's a: the pair's float32 A given as an array (THE PAIR AS ARRAYS, `_lu_solve`)
comptime _A_TABLE = 5
comptime _A_LIN = 6  # the column's linalg table (audit w530-t13a: linalg.inv 'pos', linalg.cond)
comptime _A_COV = 7  # sparse_encode's cov (its gram is at 4)
comptime _I_WORD = 0
comptime _I_KIT = 1
comptime _I_R0 = 2
comptime _I_C0 = 3
comptime _I_R1 = 4
comptime _I_C1 = 5
comptime _I_R2 = 6
comptime _I_C2 = 7
comptime _I_B_RANK = 8
comptime _I_RSVD_NORMALIZER = 8  # (randomized_svd has no right-hand side)
comptime _I_P0 = 17
comptime _I_P1 = 18
comptime _I_P2 = 19
comptime _I_P3 = 20
comptime _I_P4 = 21
comptime _I_P5 = 22
comptime _I_P6 = 23
#: lane w641 (T3): the shape blocks of the stacked functions (linalg.lu_factor, lu_solve, solve and lstsq take SciPy
#: 1.18's stacks (..., M, N)): ints 24 the first matrix input's rank (a; lu_solve's lu), 25 .. 32 its extents; ints 33
#: the second's (lu_solve's piv), 34 .. 41 its extents (the schema's rank_pack / extents_pack; rank -1: not given)
comptime _I_M0 = 24
comptime _I_M1 = 33
#: ints 42 the third (lu_solve's a, the pair's float32 A given as an array), 43 .. 50 its extents
comptime _I_M2 = 42
#: lane w890: the dtype words of a and b (solve, lstsq, inv, det, slogdet, cond: the third block is lu_solve's alone), which
#: say whether the array lies on the device (`_lent`)
comptime _I_DTYPE_A = 50
comptime _I_DTYPE_B = 49
#: lane w910: lu, lu_factor, randomized_svd and sparse_encode (X at 50, the dictionary at 49) have them there too;
#: sparse_encode's init, gram and cov; lu_solve's lu, a and b (its blocks fill 24 .. 50)
comptime _I_DTYPE_INIT = 48
comptime _I_DTYPE_GRAM = 47
comptime _I_DTYPE_COV = 46
comptime _I_DTYPE_PAIR_LU = 21
comptime _I_DTYPE_PAIR_A = 22
comptime _I_DTYPE_PAIR_B = 23

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _kit(a: _IntP, q: _IntP) raises -> DKit:
    """`decomp_kit_unpack` of the route's words: the column's x_decomp table, keyed, its residency and DK_HAS_* bits."""
    if not a[unsafe_offset=_A_TABLE]:
        raise Error("RuntimeError: decomposition functions entry: no x_decomp table on this column")
    var table = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TABLE])[unsafe_offset=0]
    var bits = q[unsafe_offset=_I_KIT]
    return DKit(EntryRef(table, q[unsafe_offset=_I_WORD]), True, (bits & DECOMP_FN_KIT_RESIDENT) != 0, bits >> DECOMP_FN_KIT_SHIFT)


def _nonempty(name: String, rows: Int, cols: Int) raises:
    """`decomp_input`'s emptiness refusal (bindings/decomp_kit_native_door.mojo:260-264)."""
    if rows * cols == 0:
        var shape = matrix_shape_text(rows, cols)
        var what = String("feature(s)") if rows > 0 else String("sample(s)")
        raise Error("mojolearn: " + name + " is empty, shape " + shape + ": Found array with 0 " + what + " (shape="
                    + shape + ") while a minimum of 1 is required.")


def _square(n: Int, m: Int) raises:
    if n != m:
        raise Error("expected a square matrix, got " + String(n) + " x " + String(m))


struct _Rhs(ImplicitlyCopyable, Movable):
    """A right-hand side as the doors read it: `vec` (1-D b), its rows and columns."""
    var vec: Bool
    var rows: Int
    var cols: Int

    def __init__(out self, vec: Bool, rows: Int, cols: Int):
        self.vec = vec
        self.rows = rows
        self.cols = cols


def _rhs_shape(q: _IntP) -> _Rhs:
    """b's rank and extents (rank_pack, ints 8 ..): a vector is one column."""
    var vec = q[unsafe_offset=_I_B_RANK] == 1
    var rows = q[unsafe_offset=_I_B_RANK + 1]
    var cols = 1 if vec else q[unsafe_offset=_I_B_RANK + 2]
    return _Rhs(vec, rows, cols)


def _rhs(mut kit: DKit, address: Int, b: _Rhs) raises -> Int:
    """`_rhs` (bindings/linalg_decomp_native_unpack.mojo:51-64): a 1-D b is admitted as the row (1, n), emptiness
    refused in that shape's words, and transposed (a view: no operation runs); a 2-D b as it is."""
    if b.vec:
        _nonempty("b", 1, b.rows)
        var m = kit.borrow(address, 1, b.rows)
        return kit.transpose(m)
    _nonempty("b", b.rows, b.cols)
    return kit.borrow(address, b.rows, b.cols)


def _field(mut kit: DKit, m: Int, var name: String, vec: Bool) raises -> ResultArray:
    """`decomp_kit_out_shape` / `decomp_kit_publish`: kit matrix m's words in a new float32 field (one copy, a device
    matrix comes down once), shape (rows,) when `vec`, else (rows, cols)."""
    var count = kit.size(m)
    var data = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    if count:
        kit.copy_out(m, Int(data.unsafe_ptr()))
    if vec:
        return ResultArray(name^, MEMBER_F32, 1, count, 0, data^)
    return ResultArray(name^, MEMBER_F32, 2, kit.nrows(m), kit.ncols(m), data^)


def _int_field(var name: String, value: Int) -> ResultArray:
    """A Python int return (lstsq's rank, solve's singular number) as an int64 scalar field."""
    var data = List[UInt8](length=8, fill=UInt8(0))
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    return ResultArray(name^, MEMBER_I64, 0, 1, 0, data^)


def _resident_x(kit: DKit, b_address: Int, b: _Rhs, n: Int, da: Int, dlu: Int, dp: Int, refine: Bool) raises -> ResultArray:
    """`_resident_solve` (bindings/linalg_decomp_native_pack.mojo:147-195) on the device factor da / dlu / dp: b's
    rows rule (a matrix's emptiness first, as `decomp_input`), B up, the solve (LU_FAST_RESIDENT's refinement when
    `refine`), X down into a new float32 field "x" of b's shape. solve and lu_solve's held device factor: one body."""
    if b.vec:
        if b.rows != n:
            raise Error("b has " + String(b.rows) + " rows, the factorization has " + String(n))
    else:
        _nonempty("b", b.rows, b.cols)
        if b.rows != n:
            raise Error("b has " + String(b.rows) + " rows, the factorization has " + String(n))
    var x_words = List[UInt8](unsafe_uninit_length=max(n * b.cols * 4, 8))
    ld_resident_solve_run(kit, b_address, Int(x_words.unsafe_ptr()), da, dlu, dp, n, b.cols, refine)
    if b.vec:
        return ResultArray(String("x"), MEMBER_F32, 1, n, 0, x_words^)
    return ResultArray(String("x"), MEMBER_F32, 2, n, b.cols, x_words^)


def _singular_text(singular: Int) -> String:
    """SciPy's words of a factor whose diagonal number `singular`, from 1, is exactly zero."""
    return String("Diagonal number ") + String(singular) + " is exactly zero. Singular matrix."


def _singular_notice(mut fields: List[ResultArray], singular: Int):
    """lane owed-py: a factor with an exactly zero diagonal leaves the warning (SciPy's LinAlgWarning) the old package raised for
    lu_factor and solve (bindings/linalg_decomp_native_unpack.mojo `_singular_warning` at e8b04101e1^, scipy's words) on
    the RESULT, every adapter's warning (mojolearn_result_notice); was only the field "singular", which no adapter
    warned from. Nothing for a regular factor; once per call."""
    if singular == 0:
        return
    var texts: List[String] = [_singular_text(singular)]
    var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_LINALG]
    result_notices_append(fields, texts, categories)


# ---- SciPy's LinAlgWarning of an ill-conditioned system (linalg.solve, linalg.inv): said of a matrix whose reciprocal
# condition number in the 1-norm, 1 / (|A| |A^-1|), is under float32's epsilon, what the solve computes in. Both estimate
# |A^-1| with the factor they have, whatever assume_a is: the LU (x_decomp/lu_told.mojo), or the Cholesky factor for 'pos'
# (x_decomp/chol_told.mojo), as SciPy does by LAPACK's gecon and pocon. A is what assume_a reads of the array. Once per
# call, after its systems are solved.
comptime _ILL_CONDITIONED = Float64(1.1920928955078125e-07)  # 2^-23


def ill_conditioned_told(mut told: List[String], item: Int, rcond: Float64):
    """What is said of matrix `item` of the stack, added to `told`; nothing of a sound one."""
    if rcond < _ILL_CONDITIONED:
        told.append("slice " + String(item) + " has rcond = " + String(rcond))


def ill_conditioned_notice(mut fields: List[ResultArray], found: List[String]):
    """One warning a call, naming each ill-conditioned matrix of the stack."""
    if len(found) == 0:
        return
    var text = String("An ill-conditioned matrix detected: ")
    for k in range(len(found)):  # small-loop(the matrices warned of)
        if k > 0:
            text += ","
        text += found[k]
    text += "."
    var texts: List[String] = [text^]
    var categories: List[Int] = [MEMBER_NOTICE_CATEGORY_LINALG]
    result_notices_append(fields, texts, categories)


def _lu_words(
    mut kit: DKit, a_at: Int, n: Int, lu_at: Int, piv_at: Int, mut buffers: Tuple[Int, Int, Int]
) raises -> Tuple[Int, Bool, Int]:
    """lu_factor's factor (lane w530-t13: moved out of `_lu_factor`, the ONE route lu_factor, linalg.det and
    linalg.slogdet take): the resident route (LU_FAST_RESIDENT with LU_QFIX, or IDN_LU_RESIDENT_PAIR) factors on
    the device into `buffers` (on the kit's ledger: a caller that keeps them takes them off it) and brings LU and piv
    down; else the kit's factor. The n x n float32 LU into lu_at and the int32 pivots into piv_at. Returns (the first
    exactly zero diagonal's 1-based number or 0, routed, the S_FLAGS word). Once per factor."""
    var sf = kit.flags(DK_HAS_S_FLAGS)
    var routed = ((sf & 4) != 0 and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0) or (sf & 8) != 0
    if routed:
        var info = List[Float32](length=1, fill=Float32(0))
        buffers = ld_device_buffers(kit, n)
        var rc = ld_dev_lu_factor_run(kit, a_at, lu_at, piv_at, Int(info.unsafe_ptr()), buffers[0], buffers[1],
                                      buffers[2], n)
        if rc < 0:
            raise Error("a: input must be finite; NaN/inf are unsupported")
        return (Int(info[0]), True, sf)
    var am = kit.borrow(a_at, n, n)
    var factor = kit.lu(am)
    kit.copy_out(factor[0], lu_at)
    unsafe_memcpy(dest=_I32P(unsafe_from_address=piv_at), src=_I32P(unsafe_from_address=kit.iaddr(factor[1])),
                  count=n)
    return (factor[2], False, sf)


def _lu_factor(a: _IntP, q: _IntP) raises -> Int:
    """`linalg.lu_factor(a, overwrite_a=False, check_finite=True, *, numeric_mode, device)` (scipy.linalg._decomp_lu,
    SciPy 1.18, batched by `_apply_over_batch(('a', 2))`; lane w641, T3): int 17 check_finite, a's shape block at
    ints 24 ... SciPy's order: the finite scan (asarray_chkfinite), the stack's zero-size refusal, an empty matrix
    answered (lu of a's shape, piv of length 0), then the factor. One matrix: `_lu_factor_one` (the resident route and
    the pair, unchanged); a stack: `_lu_factor_stack`. A factor needs a square matrix here (SciPy's getrf also takes a
    rectangular one: refused in words)."""
    var shape = _block(q, _I_M0)
    var count = _count(shape)
    var call = _lent(a, q, False)
    if q[unsafe_offset=_I_P0] != 0 and not call.finite(0, a[unsafe_offset=_A_IN0], count):
        raise Error("ValueError: array must not contain infs or NaNs")
    var nd = len(shape)
    if nd < 2:
        raise Error("ValueError: mojolearn: lu_factor needs a matrix (M, M) or a stack of them (..., M, M), got a1.shape="
                    + _tuple_text(shape))
    var batch = _batch_shape(shape)
    var items = _stack_items(shape)
    if len(batch) > 0 and items == 0:
        raise Error("ValueError: `lu_factor` does not support zero-size batches.")
    var n = shape[nd - 2]
    var m = shape[nd - 1]
    if count == 0:
        # SciPy: lu = np.empty_like(a), piv = np.arange(0) (each matrix of a stack the same)
        var fields = List[ResultArray]()
        fields.append(_shaped(String("lu"), MEMBER_F32, shape, List[UInt8](length=8, fill=UInt8(0))))
        var piv_shape = batch.copy()
        piv_shape.append(0)
        fields.append(_shaped(String("piv"), MEMBER_I32, piv_shape, List[UInt8](length=8, fill=UInt8(0))))
        fields.append(_shaped(String("singular"), MEMBER_I64, batch, List[UInt8](length=max(items * 8, 8),
                                                                                  fill=UInt8(0))))
        fields.append(_int_field(String("pair"), DECOMP_FN_PAIR_PLAIN))
        return result_mint(-1, fields^)
    if n != m:
        raise Error("ValueError: mojolearn: lu_factor factors a square matrix here, got a1.shape=" + _tuple_text(shape)
                    + " (SciPy's getrf also factors a rectangular one)")
    if call.there != 0:
        return _lu_factor_lent(call, a, q, shape, n, items, batch)
    if len(batch) > 0:
        return _lu_factor_stack(a, q, shape, n, items)
    return _lu_factor_one(a, q, n)


def _lu_factor_one(a: _IntP, q: _IntP, n: Int) raises -> Int:
    """`lu_factor_call` (bindings/linalg_decomp_native_pack.mojo:399-497) of one regular-shaped n x n matrix: the
    resident route (LU_FAST_RESIDENT / IDN_LU_RESIDENT_PAIR) factors on the device, else the kit's factor; the RESULT
    keeps what Python's pair keeps (module note, LU_FACTOR'S PAIR): a refining pair (QFIX) when the factor is regular
    and the column's solve refines (LU_QFIX on the kit's route, LU_FAST_RESIDENT on the resident route), else a plain
    one; a regular device factor is held by the RESULT whatever the pair. One copy of A into the RESULT for a refining
    pair (Python's pair holds its float32 A), once per call. (lane w641: the shape checks moved to `_lu_factor`; the
    body is the old one.)"""
    var kit = _kit(a, q)
    try:
        var lu_words = List[UInt8](unsafe_uninit_length=max(n * n * 4, 8))
        var piv_words = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
        var lu_at = Int(lu_words.unsafe_ptr())
        var piv_at = Int(piv_words.unsafe_ptr())
        var pair = DECOMP_FN_PAIR_PLAIN
        var buffers: Tuple[Int, Int, Int] = (-1, -1, -1)
        var resident = False
        # the factor's route and words (`_lu_words`: lane w530-t13, the one route linalg.det and slogdet take too)
        var route = _lu_words(kit, a[unsafe_offset=_A_IN0], n, lu_at, piv_at, buffers)
        var singular = route[0]
        var sf = route[2]
        if route[1]:
            if singular == 0:
                # Python: `_lu_pair(..., dev)`; a singular factor is a plain tuple. The device factor is held (below);
                # the public pair is what the resident solve computes: it refines only under LU_FAST_RESIDENT (S_FLAGS
                # bit 4), as `_lu_solve` and `_solve` pass `(sf & 4) != 0` to `_resident_x`
                resident = True
                if (sf & 4) != 0:
                    pair = DECOMP_FN_PAIR_QFIX
        else:
            if singular == 0 and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0:
                pair = DECOMP_FN_PAIR_QFIX  # Python: `_lu_pair(lu, piv, <this call's float32 A>, None)`
        var fields = List[ResultArray]()
        fields.append(ResultArray(String("lu"), MEMBER_F32, 2, n, n, lu_words^))
        fields.append(ResultArray(String("piv"), MEMBER_I32, 1, n, 0, piv_words^))
        fields.append(_int_field(String("singular"), singular))
        fields.append(_int_field(String("pair"), pair))
        if pair == DECOMP_FN_PAIR_QFIX:
            # the float32 A the factor came from (the core's admitted words: Python's `_qfix_a`, or the words its
            # device A holds), which the refinement step reads
            var a_words = List[UInt8](unsafe_uninit_length=max(n * n * 4, 8))
            unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(a_words.unsafe_ptr())),
                          src=_F32P(unsafe_from_address=a[unsafe_offset=_A_IN0]), count=n * n)
            fields.append(ResultArray(String("a"), MEMBER_F32, 2, n, n, a_words^))
        _singular_notice(fields, singular)  # lane owed-py
        var handle = result_mint(-1, fields^)
        if resident:
            # lane care-spine (care-classical WIRING W1): the resident pair OWNS the factor's three device buffers (A,
            # LU, piv: Python's pair held `dev`), freed with the result (core/result_store.mojo `result_hold_device`);
            # they leave this kit's ledger so its close does not return them to the pool. lu_solve solves on them with
            # no upload (`_lu_solve`); the host fields stay for a reader of host words (a transposed or host solve)
            # each buffer has ONE owner at every moment: taken off the ledger, then held (a refused hold frees what the
            # result holds by its release and the rest here, never twice)
            _kit_forget(kit, buffers[0])
            _kit_forget(kit, buffers[1])
            _kit_forget(kit, buffers[2])
            var held = 0
            try:
                result_hold_device(handle, String("a"), kit.entry, XD_DEV_FREE, buffers[0])
                held = 1
                result_hold_device(handle, String("lu"), kit.entry, XD_DEV_FREE, buffers[1])
                held = 2
                result_hold_device(handle, String("piv"), kit.entry, XD_DEV_FREE, buffers[2])
                held = 3
            except error:
                result_release(handle)
                try:
                    if held < 1:
                        kit.dev_free(buffers[0])
                    if held < 2:
                        kit.dev_free(buffers[1])
                    if held < 3:
                        kit.dev_free(buffers[2])
                except:
                    pass
                raise error^
        return handle
    finally:
        kit.close()


def _lu_factor_stack(a: _IntP, q: _IntP, shape: List[Int], n: Int, items: Int) raises -> Int:
    """lu_factor of a stack (..., n, n) (lane w641, T3; SciPy's `_apply_over_batch` calls lu_factor on each matrix and
    stacks the answers): each matrix factored by `_lu_words` (the route of one matrix: the device factor of a resident
    route, else the kit's) into its slice of lu and piv, on a kit of its own closed after it (a resident factor's three
    device buffers go back to the pool with it: a stack's RESULT holds no device factor, so lu_solve solves a stack on
    the host words, as a pair read by a library of another column is solved). "singular" is one int64 per matrix and
    each singular matrix leaves SciPy's warning (one notice each); "pair" is the one kind of the whole stack: a refining
    pair (with "a", the stack's float32 words) only when every matrix is regular and the column's solve refines. Each
    factor is parallel inside its table; the loop is over the stack's matrices."""
    var cells = n * n
    var lu_words = List[UInt8](unsafe_uninit_length=max(items * cells * 4, 8))
    var piv_words = List[UInt8](unsafe_uninit_length=max(items * n * 4, 8))
    var singular_words = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var lu_at = Int(lu_words.unsafe_ptr())
    var piv_at = Int(piv_words.unsafe_ptr())
    var sing_at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(singular_words.unsafe_ptr()))
    var all_regular = True
    var refines = False
    var notices = List[String]()
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel inside its table)
        var kit = _kit(a, q)
        try:
            var buffers: Tuple[Int, Int, Int] = (-1, -1, -1)
            var route = _lu_words(kit, a[unsafe_offset=_A_IN0] + item * cells * 4, n, lu_at + item * cells * 4, piv_at + item * n * 4,
                                  buffers)
            sing_at[unsafe_offset=item] = Int64(route[0])
            if route[0] != 0:
                all_regular = False
                notices.append(_singular_text(route[0]))
            if item == 0:
                # the column's rule, the same for every matrix (route words read once per kit, the same on each)
                refines = ((route[2] & 4) != 0) if route[1] else ((kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0)
        finally:
            kit.close()
    var pair = DECOMP_FN_PAIR_QFIX if (all_regular and refines) else DECOMP_FN_PAIR_PLAIN
    var batch = _batch_shape(shape)
    var piv_shape = batch.copy()
    piv_shape.append(n)
    var fields = List[ResultArray]()
    fields.append(_shaped(String("lu"), MEMBER_F32, shape, lu_words^))
    fields.append(_shaped(String("piv"), MEMBER_I32, piv_shape, piv_words^))
    fields.append(_shaped(String("singular"), MEMBER_I64, batch, singular_words^))
    fields.append(_int_field(String("pair"), pair))
    if pair == DECOMP_FN_PAIR_QFIX:
        var a_words = List[UInt8](unsafe_uninit_length=max(items * cells * 4, 8))
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(a_words.unsafe_ptr())),
                      src=_F32P(unsafe_from_address=a[unsafe_offset=_A_IN0]), count=items * cells)
        fields.append(_shaped(String("a"), MEMBER_F32, shape, a_words^))
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_LINALG)
        result_notices_append(fields, notices, categories)
    return result_mint(-1, fields^)


def _kit_forget(mut kit: DKit, device: Int):
    """Device buffer `device` leaves the kit's allocation ledger (its close no longer frees it): a RESULT owns it now.
    Once per kept buffer (a scan of the kit's few allocations)."""
    for i in range(len(kit.allocations)):  # driver-loop: over this kit's device allocation handles
        if kit.allocations[i] == device:
            _ = kit.allocations.pop(i)
            return


def _pair_words(handle: Int) raises -> Tuple[Int, Int, Int, Int, Int, Int]:
    """lu_factor's RESULT read in place (core/result_store.mojo `result_at`: no copy, no lock): the addresses of
    "lu", "piv" and "a" (0 for a plain pair), lu's rows and cols, and the pair's kind. A result of another function
    (no "pair" field, or fields of other dtypes) is refused in words. Once per call."""
    var r = result_at(handle)
    var k = result_field(r, "pair")
    var fl = result_field(r, "lu")
    var fp = result_field(r, "piv")
    # lane w641: a stack's pair (lu of rank 3 or more) is read by `_pair_shapes` and solved by `_lu_solve_stack`;
    # this one-matrix reader keeps its rank-2 test (an empty pair's piv has 0 rows: lu_solve answers it by shapes)
    if (r[].arrays[k].dtype != MEMBER_I64 or r[].arrays[fl].dtype != MEMBER_F32 or r[].arrays[fl].rank != 2
            or r[].arrays[fp].dtype != MEMBER_I32
            or (r[].arrays[fp].rows != r[].arrays[fl].rows and r[].arrays[fl].count() > 0)):
        raise Error("TypeError: mojolearn core C API: lu_solve(): lu_and_piv is not a result of lu_factor")
    var pair = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(r[].arrays[k].data.unsafe_ptr()))[])
    var a_at = 0
    if pair != DECOMP_FN_PAIR_PLAIN:
        a_at = Int(r[].arrays[result_field(r, "a")].data.unsafe_ptr())
    return (Int(r[].arrays[fl].data.unsafe_ptr()), Int(r[].arrays[fp].data.unsafe_ptr()), a_at,
            r[].arrays[fl].rows, r[].arrays[fl].cols, pair)


def _lu_solve(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`lu_solve_call` (bindings/linalg_decomp_native_pack.mojo:500-561): trans; the pair (lu_factor's RESULT as
    `lu_and_piv`, or a plain (lu, piv) as the two arrays: module note); the device solve on the factor the RESULT
    holds when not transposed and the image routes it; else lu, the pivots, b, the kit's solve with the QFIX pair's
    refinement step (not transposed, LU_QFIX on); x in b's shape. The RESULT handle is borrowed for the call (the caller does not free
    it concurrently: the result store's contract)."""
    var trans = f[unsafe_offset=0]
    if not (trans == 0.0 or trans == 1.0 or trans == 2.0):
        raise Error("ValueError: trans must be 0, 1 or 2")
    var transposed = trans != 0.0
    var by_handle = q[unsafe_offset=_I_P1] != 0
    var by_arrays = a[unsafe_offset=_A_IN0] != 0 or a[unsafe_offset=_A_IN1] != 0 or a[unsafe_offset=_A_PAIR_A] != 0 or q[unsafe_offset=_I_P2] != DECOMP_FN_PAIR_PLAIN
    if by_handle and by_arrays:
        raise Error("TypeError: mojolearn core C API: lu_solve(): give lu_and_piv (lu_factor's result) or the arrays"
                    + " lu and piv (with a and pair), not both")
    if not by_handle and not (a[unsafe_offset=_A_IN0] != 0 and a[unsafe_offset=_A_IN1] != 0):
        raise Error("TypeError: lu_solve() missing 1 required positional argument: 'lu_and_piv'")
    var lu_at = a[unsafe_offset=_A_IN0]
    var piv_at = a[unsafe_offset=_A_IN1]
    var a_at = 0
    # lane w641 (T3): the arrays' shapes from their blocks (lu at ints 24 .., piv at 33 ..; were the dims at ints 2-4,
    # 2-D and 1-D only); a handle's from its RESULT below
    var lu_shape = _block(q, _I_M0)
    var piv_shape = _block(q, _I_M1)
    var pair = DECOMP_FN_PAIR_PLAIN
    if not by_handle:
        # THE PAIR AS ARRAYS: lu_factor's outputs lu, piv, a and pair, given back by a language that holds the outputs
        # and not the RESULT (every adapter but Python's frees the RESULT when the call returns), solve as the kept
        # pair does: the refinement on a (pair 1: the kit's QFIX step, or on a column whose resident solve refines,
        # that solve on a factor made on the device from a, the same device factor lu_factor made: the same bits).
        # Was: lu_and_piv, a handle no such language could hold, so only the plain unrefined solve was reachable.
        pair = q[unsafe_offset=_I_P2]
        if pair != DECOMP_FN_PAIR_PLAIN and pair != DECOMP_FN_PAIR_QFIX:
            raise Error("ValueError: lu_solve(): pair must be 0 or 1 (lu_factor's pair), got " + String(pair))
        if pair == DECOMP_FN_PAIR_QFIX:
            if a[unsafe_offset=_A_PAIR_A] == 0:
                raise Error("TypeError: lu_solve(): pair " + String(pair) + " needs the array a lu_factor answered")
            a_at = a[unsafe_offset=_A_PAIR_A]
            var pa_shape = _block(q, _I_M2)
            if len(pa_shape) != len(lu_shape) or _count(pa_shape) != _count(lu_shape):
                raise Error("ValueError: lu_solve(): a must have lu's shape " + _tuple_text(lu_shape) + ", got "
                            + _tuple_text(pa_shape))
    # lane w910: which of lu (bit 0), b (1) and the pair's a (2) lie on the device; a pair lu_factor answered there has both
    var there = lent_inputs(q[unsafe_offset=_I_DTYPE_PAIR_LU], q[unsafe_offset=_I_DTYPE_PAIR_B], a[unsafe_offset=_A_IN0], a[unsafe_offset=_A_IN2]) | (
        lent_inputs(q[unsafe_offset=_I_DTYPE_PAIR_A], 0, a[unsafe_offset=_A_PAIR_A], 0) << 2)
    if by_handle and _pair_shapes(q[unsafe_offset=_I_P0], lu_shape, piv_shape):
        there |= 5
    var call = _lent_call(a, q, there)
    # SciPy's `_lu_solve` (lane w641, T3: scipy.linalg._decomp_lu, SciPy 1.18): b's finite scan (check_finite, int
    # 20; lu is not scanned, as SciPy's is not), a stack (lu of rank 3 or more, piv of rank 2 or more, or b of rank 3
    # or more) item by item, b's rows against lu's in SciPy's words, an empty b answered empty
    var b_shape = _block(q, _I_B_RANK)
    if q[unsafe_offset=_I_P3] != 0 and not call.finite(1, a[unsafe_offset=_A_IN2], _count(b_shape)):
        raise Error("ValueError: array must not contain infs or NaNs")
    if len(lu_shape) < 2 or len(piv_shape) < 1 or len(b_shape) < 1:
        raise Error("ValueError: Shapes of lu " + _tuple_text(lu_shape) + " and b " + _tuple_text(b_shape)
                    + " are incompatible")
    if len(lu_shape) > 2 or len(piv_shape) > 1 or len(b_shape) > 2 or call.there != 0:
        # (a call given an array on the device solves one matrix as a stack of one)
        if by_handle:
            var words = _pair_words_any(q[unsafe_offset=_I_P0])
            lu_at = words[0]
            piv_at = words[1]
            a_at = words[2]
            pair = words[3]
        return _lu_solve_stack(call, a, q, lu_at, piv_at, a_at, pair, lu_shape, piv_shape, b_shape, transposed)
    var n = lu_shape[0]
    var lu_cols = lu_shape[1]
    var piv_count = piv_shape[0]
    if n != b_shape[0]:
        raise Error("ValueError: Shapes of lu " + _tuple_text(lu_shape) + " and b " + _tuple_text(b_shape)
                    + " are incompatible")
    if _count(b_shape) == 0:
        # SciPy: `np.empty_like(b1)` (lane w641: was refused as empty)
        var empty = List[ResultArray]()
        empty.append(_shaped(String("x"), MEMBER_F32, b_shape, List[UInt8](length=8, fill=UInt8(0))))
        return result_mint(-1, empty^)
    if by_handle:
        var words = _pair_words(q[unsafe_offset=_I_P0])
        lu_at = words[0]
        piv_at = words[1]
        a_at = words[2]
        n = words[3]
        lu_cols = words[4]
        piv_count = n
        pair = words[5]
    _nonempty("lu", n, lu_cols)
    var b = _rhs_shape(q)
    var kit = _kit(a, q)
    try:
        var sf = kit.flags(DK_HAS_S_FLAGS)
        var da = -1
        var dlu = -1
        var dp = -1
        if by_handle:
            # lane care-spine (care-classical WIRING W1): the pair's own device factor, owned by its RESULT
            # (`_lu_factor`); none on a factor made on the host, or on a result read by a library of another column
            # (its host words then serve). Three short scans, once per call.
            var r = result_at(q[unsafe_offset=_I_P0])
            da = result_device(r, String("a"))
            dlu = result_device(r, String("lu"))
            dp = result_device(r, String("piv"))
        elif pair == DECOMP_FN_PAIR_QFIX and not transposed and (sf & 4) != 0 and lu_cols == n:
            # a refining pair given as arrays (above) on a column whose resident solve refines (LU_FAST_RESIDENT): the
            # device factor lu_factor kept, made again from a into this call's buffers (on the kit's ledger: freed by
            # its close), so the arrays solve as the handle does. Paid only by a caller that gives pair 1 as arrays
            # there; a singular factor leaves the host words to serve, as lu_factor's plain pair. A plain pair given
            # as arrays takes the kit's solve below: launch_lu_solve on the same words as the resident solve that
            # does not refine (x_decomp/device.mojo DevExec.lu_solve, s_linalg_fast.mojo `_lu_solve_resident`)
            var buffers = ld_device_buffers(kit, n)
            var lu_scratch = List[UInt8](unsafe_uninit_length=max(n * n * 4, 8))
            var piv_scratch = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
            var info = List[Float32](length=1, fill=Float32(0))
            var rc = ld_dev_lu_factor_run(kit, a_at, Int(lu_scratch.unsafe_ptr()), Int(piv_scratch.unsafe_ptr()),
                                          Int(info.unsafe_ptr()), buffers[0], buffers[1], buffers[2], n)
            _ = len(lu_scratch)  # written through their addresses above (AGENTS.md part 6)
            _ = len(piv_scratch)
            if rc < 0:
                raise Error("a: input must be finite; NaN/inf are unsupported")
            if Int(info[0]) == 0:
                da = buffers[0]
                dlu = buffers[1]
                dp = buffers[2]
        if not transposed and (sf & 12) != 0 and da >= 0 and dlu >= 0 and dp >= 0:
            # Python's `lu is dev[3] and piv is dev[4]` branch: `_resident_solve` on the pair's device factor, B up and
            # X down only (was A, LU and piv uploaded into this call's buffers on every solve: 2 n^2 + n words)
            var resident = List[ResultArray]()
            resident.append(_resident_x(kit, a[unsafe_offset=_A_IN2], b, n, da, dlu, dp, (sf & 4) != 0))
            return result_mint(-1, resident^)
        var l = kit.borrow(lu_at, n, lu_cols)
        if piv_count != n or not decomp_piv_valid(_I32P(unsafe_from_address=piv_at), n):
            raise Error("piv must hold one row index in [0, n) per row")
        var bm = _rhs(kit, a[unsafe_offset=_A_IN2], b)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        var am = -1
        if (pair == DECOMP_FN_PAIR_QFIX and not transposed and lu_cols == n
                and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0):
            # LU_QFIX: one refinement step, x += LU^-1 (B - A x), on the pair's own float32 A (borrowed as it is)
            am = kit.borrow(a_at, n, n)
        var x = ld_lu_solve_run(kit, l, piv_at, bm, 1 if transposed else 0, am)
        var fields = List[ResultArray]()
        fields.append(_field(kit, x, String("x"), b.vec))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _solve_into(
    mut kit: DKit, a_at: Int, n: Int, m: Int, b_at: Int, b: _Rhs, mut fields: List[ResultArray]
) raises:
    """`solve_call`'s sequence (bindings/linalg_decomp_native_pack.mojo:197-340; lane w530-t13: moved out of `_solve`
    so linalg.cond solves the identity through the same body): gesv (IDN_FLAGS bit 2), else lu_factor's route
    (`_lu_words`) and, on a regular device factor where the image routes it, its device solve; else the kit's solve
    with LU_QFIX's refinement. Appends "x" (b's shape) and "singular" (and the singular matrix's notice)."""
    if (kit.flags(DK_HAS_IDN_FLAGS) & 2) != 0:
        var am = kit.borrow(a_at, n, m)
        _square(n, m)
        var bm = _rhs(kit, b_at, b)
        if kit.nrows(bm) != n:
            raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
        var solved = ld_gesv_run(kit, am, bm)
        fields.append(_field(kit, solved[0], String("x"), b.vec))
        fields.append(_int_field(String("singular"), solved[1]))
        _singular_notice(fields, solved[1])  # lane owed-py
        return
    _square(n, m)
    # the factor's words in this call's own host stores (the door publishes them into Arrays and borrows those)
    var lu_words = List[Float32](length=n * n, fill=Float32(0))
    var piv_words = List[Int32](length=n, fill=Int32(0))
    var lu_at = Int(lu_words.unsafe_ptr())
    var piv_at = Int(piv_words.unsafe_ptr())
    var buffers: Tuple[Int, Int, Int] = (-1, -1, -1)
    var route = _lu_words(kit, a_at, n, lu_at, piv_at, buffers)
    var singular = route[0]
    var sf = route[2]
    var qf = kit.flags(DK_HAS_QFIX_FLAGS)  # read once per kit (cached by the kit)
    if route[1] and singular == 0 and (sf & 12) != 0:
        # `_resident_solve`: B up, the solve on the device factor, X down (the one body lu_solve's held device factor
        # runs too)
        fields.append(_resident_x(kit, b_at, b, n, buffers[0], buffers[1], buffers[2], (sf & 4) != 0))
        fields.append(_int_field(String("singular"), singular))
        _ = len(lu_words)
        _ = len(piv_words)
        return  # (resident: a regular factor only, no notice)
    var qfix_a = -1
    if not route[1] and singular == 0 and (qf & 4) != 0:
        qfix_a = kit.borrow(a_at, n, n)  # the factored A's words, a view (the kit's factor read the same words)
    var l = kit.borrow(lu_at, n, n)
    if not decomp_piv_valid(_I32P(unsafe_from_address=piv_at), n):
        raise Error("piv must hold one row index in [0, n) per row")
    var bm = _rhs(kit, b_at, b)
    if kit.nrows(bm) != n:
        raise Error("b has " + String(kit.nrows(bm)) + " rows, the factorization has " + String(n))
    var refine = qfix_a >= 0 and kit.nrows(qfix_a) == n and kit.ncols(qfix_a) == n and (qf & 4) != 0
    var x = ld_lu_solve_run(kit, l, piv_at, bm, 0, qfix_a if refine else -1)
    fields.append(_field(kit, x, String("x"), b.vec))
    fields.append(_int_field(String("singular"), singular))
    _singular_notice(fields, singular)  # lane owed-py
    _ = len(lu_words)  # read by the kit through their addresses: named again past the last read
    _ = len(piv_words)


#: linalg.solve's assume_a beyond inv's (lane w641, T3): 'tridiagonal' reads the three central diagonals ('banded' is
#: the general code: SciPy finds the band from the matrix itself, so every entry is read)
comptime _ASSUME_TRIDIAGONAL = 8


def _solve(a: _IntP, q: _IntP) raises -> Int:
    """`linalg.solve(a, b, lower=False, overwrite_a=False, overwrite_b=False, check_finite=True, assume_a=None,
    transposed=False, *, numeric_mode, device)` (scipy.linalg._basic.solve, SciPy 1.18; lane w641, T3: was numpy's
    solve(a, b), whose singular matrix answered non-finite words with a warning). ints 17 lower, 18 check_finite, 19
    assume_a (_ASSUME_*), 20 transposed; a's shape block at ints 24 .., b's at 8 ... SciPy's order: the finite scans
    of a then b, atleast_2d(a) / atleast_1d(b), a square, b's rows, the broadcast of the two stacks, an empty answer,
    a 1 x 1 a dividing b, then one solve per matrix; every singular matrix raises LinAlgError naming its slice (SciPy's
    words). Each matrix: `_solve_item` (linalg.solve's sequence of one matrix, or the Cholesky factor and solve for
    'pos'); a stack of many: the same words from one run over all of them (x_decomp/lu_stack.mojo). With check_finite=False an infinity or NaN in a or b gives NaN everywhere (inv's rule: no factor runs).
    Field x: the broadcast stack's extents, then b's core shape."""
    var lower = q[unsafe_offset=_I_P0] != 0
    var check = q[unsafe_offset=_I_P1] != 0
    var assume = q[unsafe_offset=_I_P2]
    var transposed = q[unsafe_offset=_I_P3] != 0
    var ashape = _block(q, _I_M0)
    var bshape = _block(q, _I_B_RANK)
    var acount = _count(ashape)
    var bcount = _count(bshape)
    var call = _lent(a, q, True)
    var finite = call.finite(0, a[unsafe_offset=_A_IN0], acount) and call.finite(1, a[unsafe_offset=_A_IN1], bcount)
    if check and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    if len(ashape) == 0:
        ashape = [1, 1]
    elif len(ashape) == 1:
        ashape = [1, ashape[0]]
    if len(bshape) == 0:
        bshape = [1]
    var ra = len(ashape)
    if ashape[ra - 1] != ashape[ra - 2]:
        raise Error("ValueError: Expected square matrix, got a1.shape=" + _tuple_text(ashape))
    var n = ashape[ra - 1]
    var b_vec = len(bshape) == 1
    var b1 = bshape.copy()
    if b_vec:
        b1.append(1)
    var b_rows = b1[len(b1) - 2]
    var nrhs = b1[len(b1) - 1]
    var a_scalar = acount == 1
    if b_rows != n and not a_scalar:
        raise Error("ValueError: incompatible shapes: a1.shape=" + _tuple_text(ashape) + " and b1.shape="
                    + _tuple_text(b1))
    var a_batch = _lead(ashape, 2)
    var b_batch = _lead(b1, 2)
    var out_batch = _broadcast(a_batch, b_batch, 0, 1)
    var items = _count(out_batch)
    var core = List[Int]()
    core.append(b_rows)
    if not b_vec:
        core.append(nrhs)
    var out_shape = _joined(out_batch, core)
    var total = items * b_rows * nrhs
    if call.there != 0 and total > 0 and n > 0:
        return _solve_lent(call, a, q, finite, n, nrhs, a_scalar, total, items, out_batch, a_batch, b_batch, out_shape, assume,
                           lower, transposed)
    var x_words = List[UInt8](unsafe_uninit_length=max(total * 4, 8))
    var fields = List[ResultArray]()
    if total == 0 or n == 0:
        # SciPy: `np.empty_like(b1)` when a1 or b1 holds no element
        fields.append(_shaped(String("x"), MEMBER_F32, out_shape, x_words^))
        return result_mint(-1, fields^)
    var x_at = _F32P(unsafe_from_address=Int(x_words.unsafe_ptr()))
    if not finite:
        for i in range(total):  # small-loop(the answer's words: no factor ran)
            x_at[unsafe_offset=i] = bitcast[DType.float32](UInt32(0x7FC00000))
        fields.append(_shaped(String("x"), MEMBER_F32, out_shape, x_words^))
        return result_mint(-1, fields^)
    if a_scalar:
        # SciPy's `b1 / a1` for a one-element a (its assume_a and transposed are not read there): the system a x = b
        # with every word of b one right-hand side (the 1 x 1 solve divides each by a), through the same solve body as
        # every other matrix; a's batch is all ones, so the broadcast answer holds b's words in b's order
        if _F32P(unsafe_from_address=a[unsafe_offset=_A_IN0])[unsafe_offset=0] == Float32(0):
            raise Error("LinAlgError: A singular matrix detected.")
        var none = 1.0
        if _solve_item(a, q, a[unsafe_offset=_A_IN0], 1, a[unsafe_offset=_A_IN1], total, _ASSUME_NONE, False, x_at, False, none) != 0:
            raise Error("LinAlgError: A singular matrix detected.")
        fields.append(_shaped(String("x"), MEMBER_F32, out_shape, x_words^))
        return result_mint(-1, fields^)
    var cells = n * n
    var per = n * nrhs
    var part = _part_of(assume, lower)
    var infos = List[Int](length=items, fill=0)
    var rconds = List[Float64](length=items, fill=1.0)
    if _stack_takes(assume, items, n):
        lus_solve(a[unsafe_offset=_A_IN0], False, a[unsafe_offset=_A_IN1], False, Int(x_at), False, _item_indices(out_batch, a_batch),
                  _item_indices(out_batch, b_batch), n, nrhs, part, transposed, False, infos, rconds, assume == _ASSUME_POS)
    else:
        var scratch = List[Float32](length=cells if part != PART_WHOLE else 1, fill=Float32(0))
        var scratch_at = Int(scratch.unsafe_ptr())
        var a_of = _item_indices(out_batch, a_batch)
        var b_of = _item_indices(out_batch, b_batch)
        var shared = systems_by_matrix(a_of)
        for g in range(len(shared)):  # driver-loop: over the stack's different matrices (each solve is parallel in its table)
            var first = shared[g][0]
            var count = len(shared[g])
            var src = a[unsafe_offset=_A_IN0] + a_of[first] * cells * 4
            if part != PART_WHOLE:
                _part_words(src, _F32P(unsafe_from_address=scratch_at), n, part)
                src = scratch_at
            if count == 1:
                infos[first] = _solve_item(a, q, src, n, a[unsafe_offset=_A_IN1] + b_of[first] * per * 4, nrhs, assume, transposed,
                                           x_at.unsafe_offset(first * per), True, rconds[first])
                continue
            # one matrix of several systems: factored once, its right-hand sides side by side (x_decomp/shared_sides.mojo)
            var places = List[Int](capacity=count)
            for k in range(count):  # small-loop(the matrix's systems)
                places.append(b_of[shared[g][k]])
            var beside = List[Float32](unsafe_uninit_length=2 * count * per)
            var beside_at = Int(beside.unsafe_ptr())
            var answers_at = beside_at + 4 * count * per
            sides_joined(a[unsafe_offset=_A_IN1], places, n, nrhs, beside_at)
            var rcond = 1.0
            var info = _solve_item(a, q, src, n, beside_at, count * nrhs, assume, transposed, _F32P(unsafe_from_address=answers_at), True,
                                   rcond)
            if info == 0:
                sides_parted(answers_at, shared[g], n, nrhs, Int(x_at))
            _ = len(beside)  # written and read through its address above
            for k in range(count):  # small-loop(the matrix's systems)
                infos[shared[g][k]] = info
                rconds[shared[g][k]] = rcond
        _ = len(scratch)  # read through its address above
    var singular_slices = String("")
    var told = List[String]()  # (the ill-conditioned matrices: `ill_conditioned_told`)
    for m in range(items):  # small-loop(the stack's systems)
        if infos[m] != 0:
            _slice_listed(singular_slices, m)
        else:
            ill_conditioned_told(told, m, rconds[m])
    if singular_slices.byte_length() > 0:
        raise Error("LinAlgError: A singular matrix detected: slice(s) [" + singular_slices + "] are singular.")
    fields.append(_shaped(String("x"), MEMBER_F32, out_shape, x_words^))
    ill_conditioned_notice(fields, told)
    return result_mint(-1, fields^)


def _stack_takes(assume: Int, items: Int, n: Int) -> Bool:
    """Whether a stack's systems are solved at once (x_decomp/lu_stack.mojo, WHEN); the same words either way. Once per call."""
    return lus_takes_pos(items, n) if assume == _ASSUME_POS else lus_takes(items, n)


def _pos_refused(infos: List[Int]) raises:
    """linalg.inv's refusal of the first matrix of the stack that is not positive definite, in cho_factor's words
    (scipy.linalg.cholesky)."""
    for item in range(len(infos)):  # small-loop(the stack's matrices)
        if infos[item] != 0:
            raise Error("LinAlgError: " + String(infos[item]) + "-th leading minor of the array is not positive definite")


def _part_of(assume: Int, lower: Bool) -> Int:
    """What assume_a reads of a matrix: PART_WHOLE or an XD_PART_* word (x_decomp/part_cell.mojo)."""
    if assume == _ASSUME_NONE or assume == _ASSUME_GENERAL:
        return PART_WHOLE
    if assume == _ASSUME_DIAGONAL:
        return XD_PART_DIAGONAL
    if assume == _ASSUME_UPPER:
        return XD_PART_UPPER
    if assume == _ASSUME_LOWER:
        return XD_PART_LOWER
    if assume == _ASSUME_TRIDIAGONAL:
        return XD_PART_TRIDIAGONAL
    return XD_PART_SYM_LOWER if lower else XD_PART_SYM_UPPER


def _solve_item(
    a: _IntP, q: _IntP, src: Int, n: Int, rhs: Int, nrhs: Int, assume: Int, transposed: Bool, dst: _F32P, tell: Bool,
    mut rcond: Float64, inverts: Bool = False,
) raises -> Int:
    """ONE matrix of linalg.solve (lane w641, T3): the n x n matrix at src (assume_a's part already read into it by
    the caller) and the n x nrhs right-hand side at rhs into dst. 'pos': the Cholesky factor that is kept for its solves
    (x_decomp/chol_told.mojo `chol_told_solve`: linalg.cho_factor's and cho_solve's body; a factor that fails is the matrix's
    singularity, as SciPy's posv reports it); else the LU that is (x_decomp/lu_told.mojo `lu_told_solve`: the launches of
    lu_factor and lu_solve, with the build's refinement of a system that is not transposed), and, where `tell` asks, the matrix's
    reciprocal condition number in `rcond` (`inverts`: the right-hand side is the identity, so that number is read from the answer).
    Returns the first exactly zero diagonal's number (0: regular). Its own kit, closed on every path."""
    var kit = _kit(a, q)
    try:
        var am = kit.borrow(src, n, n)
        var bm = kit.borrow(rhs, n, nrhs)
        var info = 0
        var x: Int
        if assume == _ASSUME_POS:
            x = chol_told_solve(kit, _lin_table(a), am, bm, tell, info, rcond, inverts)
        else:
            x = lu_told_solve(kit, am, bm, transposed, tell, info, rcond, inverts)
        if info == 0:
            kit.copy_out(x, Int(dst))
        return info
    finally:
        kit.close()


def _lstsq(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`linalg.lstsq(a, b, cond=None, overwrite_a=False, overwrite_b=False, check_finite=True, lapack_driver=None, *,
    numeric_mode, device)` (scipy.linalg._basic.lstsq, SciPy 1.18; lane w641, T3: was numpy's lstsq(a, b, rcond)).
    int 17 cond's form word (a float64 word: 0.0 None, 1.0 a number; the value at float 0), 18 check_finite, 19
    lapack_driver (0: None, 'gelsd' and 'gelss', two LAPACK routines for the solution by the SVD of a; 1: 'gelsy',
    x_decomp/lstsq_pivoted_run.mojo, which answers no residues and no s, as SciPy's); a's shape block at ints
    24 .., b's at 8 ... SciPy's order: the driver's word, a of fewer
    than two dimensions, the finite scans, atleast_1d(b), an empty a answered (x zeros, residues |b|^2 by column when
    N is 0), b's rows, the broadcast of the stacks, then `ld_lstsq_run` per matrix with cond's cut (None: float32's
    epsilon, SciPy's `np.finfo(a1.dtype).eps` of the float32 words). residuals: the squared column norms of b - a x
    when M > N (NaN for a matrix of rank below N, as SciPy's), else an empty (..., 0) array; a 1-D b gives one value
    per matrix. rank: an int, or one per matrix of a stack; s: (..., min(M, N))."""
    var ashape = _block(q, _I_M0)
    var bshape = _block(q, _I_B_RANK)
    if len(ashape) < 2:
        raise Error("ValueError: Input array a should be at least 2D, got {a.shape = }")
    var check = q[unsafe_offset=_I_P1] != 0
    var call = _lent(a, q, True)
    if check and not (call.finite(0, a[unsafe_offset=_A_IN0], _count(ashape)) and call.finite(1, a[unsafe_offset=_A_IN1], _count(bshape))):
        raise Error("ValueError: array must not contain infs or NaNs")
    if len(bshape) == 0:
        bshape = [1]
    var ra = len(ashape)
    var m = ashape[ra - 2]
    var nn = ashape[ra - 1]
    var b_vec = len(bshape) == 1
    var fields = List[ResultArray]()
    if m == 0 or nn == 0:
        # SciPy: x = zeros((N,) + b1.shape[1:]), residues |b|^2 by column when N is 0 (else empty), rank 0, s empty
        var x_shape = List[Int]()
        x_shape.append(nn)
        for axis in range(1, len(bshape)):  # small-loop(b's trailing axes)
            x_shape.append(bshape[axis])
        var x_count = _count(x_shape)
        fields.append(_shaped(String("x"), MEMBER_F32, x_shape, List[UInt8](length=max(x_count * 4, 8), fill=UInt8(0))))
        if nn == 0:
            var r_shape = _tail(bshape, len(bshape) - 1)
            var r_count = _count(r_shape)
            var resid = List[UInt8](length=max(r_count * 4, 8), fill=UInt8(0))
            if m > 0 and r_count > 0:
                # the squared column norms of b (b - a x with x empty): the kit's square and column sum, the cells
                # the residuals of every other call take
                var kit = _kit(a, q)
                try:
                    var b_at = a[unsafe_offset=_A_IN1]
                    var bm = kit.lend(b_at, bshape[0], r_count) if call.lies(1) else kit.borrow(b_at, bshape[0], r_count)
                    var squares = kit.ew(DK_SQ, bm)
                    var sums = kit.colsum(squares)
                    kit.copy_out(sums, Int(resid.unsafe_ptr()))
                finally:
                    kit.close()
                _ = call.there  # the context it lent, past the kit's last operation
            fields.append(_shaped(String("residuals"), MEMBER_F32, r_shape, resid^))
        else:
            var no_residues: List[Int] = [0]
            fields.append(_shaped(String("residuals"), MEMBER_F32, no_residues, List[UInt8](length=8, fill=UInt8(0))))
        fields.append(_int_field(String("rank"), 0))
        var no_values: List[Int] = [0]
        if fn_word_int(q, _I_P2) != 1:
            fields.append(_shaped(String("s"), MEMBER_F32, no_values, List[UInt8](length=8, fill=UInt8(0))))
        return result_mint(-1, fields^)
    var b1 = bshape.copy()
    if b_vec:
        b1.append(1)
    var b_rows = b1[len(b1) - 2]
    var nrhs = b1[len(b1) - 1]
    if m != b_rows:
        raise Error("ValueError: Shape mismatch: a and b should have the same number of rows (" + String(m) + " != "
                    + String(b_rows) + ").")
    var a_batch = _lead(ashape, 2)
    var b_batch = _lead(b1, 2)
    var out_batch = _broadcast(a_batch, b_batch, 0, 1)
    var items = _count(out_batch)
    # cond: the union's form word (int 17, a float64 word: 0.0 None, 1.0 a number) and the value (float 0)
    var given = bitcast[DType.float64](Int64(q[unsafe_offset=_I_P0])) != 0.0
    var rcond = f[unsafe_offset=0] if given else DECOMP_FN_F32_EPS
    var k = min(m, nn)
    if call.there != 0:
        return _lstsq_lent(call, a, q, m, nn, nrhs, b_vec, items, out_batch, a_batch, b_batch, rcond,
                           fn_word_int(q, _I_P2) == 1)
    var x_words = List[UInt8](unsafe_uninit_length=max(items * nn * nrhs * 4, 8))
    var with_resid = m > nn
    var r_words = List[UInt8](unsafe_uninit_length=max(items * nrhs * 4 if with_resid else 0, 8))
    var rank_words = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var s_words = List[UInt8](length=max(items * k * 4, 8), fill=UInt8(0))
    var x_at = Int(x_words.unsafe_ptr())
    var r_at = _F32P(unsafe_from_address=Int(r_words.unsafe_ptr()))
    var rank_at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(rank_words.unsafe_ptr()))
    var s_at = Int(s_words.unsafe_ptr())
    var pivoted = fn_word_int(q, _I_P2) == 1  # 'gelsy'
    var xd = _lin_entry(a, q)
    var capabilities = _lin_capabilities(xd) if pivoted else 0  # (once a call, not once a matrix)
    for item in range(items if pivoted else 0):  # driver-loop: over the broadcast stack's matrices
        var kit = LinKit(xd, capabilities)
        try:
            var rank = 0
            var x = lstsq_pivoted(kit, a[unsafe_offset=_A_IN0] + _item_index(item, out_batch, a_batch) * m * nn * 4,
                                  a[unsafe_offset=_A_IN1] + _item_index(item, out_batch, b_batch) * m * nrhs * 4, m, nn, nrhs,
                                  Float32(rcond), rank)
            fn_lent[DType.float32](x_at + item * nn * nrhs * 4, nn * nrhs).copy_from(
                fn_lent[DType.float32](kit.addr(x), nn * nrhs))
            rank_at[unsafe_offset=item] = Int64(rank)
        finally:
            kit.close()
    for item in range(0 if pivoted else items):  # driver-loop: over the broadcast stack's matrices (each solve is parallel in its table)
        var kit = _kit(a, q)
        try:
            var am = kit.borrow(a[unsafe_offset=_A_IN0] + _item_index(item, out_batch, a_batch) * m * nn * 4, m, nn)
            var bm = kit.borrow(a[unsafe_offset=_A_IN1] + _item_index(item, out_batch, b_batch) * m * nrhs * 4, m, nrhs)
            var solved = ld_lstsq_run(kit, am, bm, rcond)
            kit.copy_out(solved.x, x_at + item * nn * nrhs * 4)
            kit.copy_out(solved.s, s_at + item * k * 4)
            rank_at[unsafe_offset=item] = Int64(solved.rank)
            if with_resid:
                if solved.resid >= 0:
                    kit.copy_out(solved.resid, Int(r_at.unsafe_offset(item * nrhs)))
                else:
                    # SciPy: "LAPACK makes no promises about residuals for non full-column rank, set to NaN"
                    for c in range(nrhs):  # small-loop(this matrix's right-hand sides: one word each)
                        r_at[unsafe_offset=item * nrhs + c] = bitcast[DType.float32](UInt32(0x7FC00000))
        finally:
            kit.close()
    var x_core = List[Int]()
    x_core.append(nn)
    if not b_vec:
        x_core.append(nrhs)
    fields.append(_shaped(String("x"), MEMBER_F32, _joined(out_batch, x_core), x_words^))
    if with_resid and not pivoted:  # (SciPy answers no residues for 'gelsy')
        var r_core = List[Int]()
        if not b_vec:
            r_core.append(nrhs)
        fields.append(_shaped(String("residuals"), MEMBER_F32, _joined(out_batch, r_core), r_words^))
    else:
        var empty_core: List[Int] = [0]
        fields.append(_shaped(String("residuals"), MEMBER_F32, _joined(out_batch, empty_core),
                              List[UInt8](length=8, fill=UInt8(0))))
    if len(out_batch) == 0:
        var rank0 = Int(rank_at[unsafe_offset=0])
        _ = len(rank_words)  # read through its address above (AGENTS.md part 6, the last-use rule)
        fields.append(_int_field(String("rank"), rank0))
    else:
        fields.append(_shaped(String("rank"), MEMBER_I64, out_batch, rank_words^))
    var s_core: List[Int] = [k]
    if not pivoted:
        fields.append(_shaped(String("s"), MEMBER_F32, _joined(out_batch, s_core), s_words^))
    return result_mint(-1, fields^)


def _randomized_svd(a: _IntP, q: _IntP) raises -> Int:
    """`randomized_svd_call` with `rsvd_params` (bindings/linalg_decomp_native_pack.mojo:75-123,
    bindings/linalg_decomp_dev_door.mojo:186-212): M (its finite test on the host unless the image tests its device
    copy, RSVD_FAST_DEVSCAN), the option words, n_components' range, the seed, ONE driver call (XD_RANDOMIZED_SVD);
    u, s, vt. The normalizer's word, the counts and the seed's kind are checked by the schema before."""
    var rows = q[unsafe_offset=_I_R0]
    var cols = q[unsafe_offset=_I_C0]
    _nonempty("M", rows, cols)
    var call = _lent(a, q, False)
    var kit = _kit(a, q)
    try:
        # (an array on the device is tested there: lane w910)
        var devscan = (kit.flags(DK_HAS_S_FLAGS) & 1) != 0 and call.there == 0
        if not devscan and not call.finite(0, a[unsafe_offset=_A_IN0], rows * cols):
            raise Error("M: input must be finite; NaN/inf are unsupported")
        var kc = q[unsafe_offset=_I_P0]
        var oversamples = q[unsafe_offset=_I_P1]
        # n_iter='auto': its spelling form's flag word (int 20), never a value of n_iter
        var auto_iterations = q[unsafe_offset=_I_P3] != 0
        var iterations = 0 if auto_iterations else q[unsafe_offset=_I_P2]
        var transpose = (rows < cols) if q[unsafe_offset=_I_P4] == DECOMP_FN_TRANSPOSE_AUTO else q[unsafe_offset=_I_P4] != 0
        if not (1 <= kc and kc <= min(rows, cols)):
            raise Error("n_components must be in [1, min(n_samples, n_features)]")
        var seed = q[unsafe_offset=_I_P6] & 0xFFFFFFFF
        var params: List[Int] = [rows, cols, kc, oversamples, iterations, Int(auto_iterations), Int(transpose),
                                 1 if q[unsafe_offset=_I_P5] != 0 else 0, seed, Int(devscan), -1, -1, -1, -1, q[unsafe_offset=_I_RSVD_NORMALIZER]]
        if call.there != 0:
            # lane w910: the one driver on a matrix copied from where it lies, its factors copied into the RESULT's words
            var there = List[ResultArray]()
            var x = kit.lend(a[unsafe_offset=_A_IN0], rows, cols)
            var made = ld_dev_rsvd_on(kit, x, params)
            kit.land(made[0], call.make(there, String("u"), [rows, kc]))
            kit.land(made[1], call.make(there, String("s"), [kc]))
            kit.land(made[2], call.make(there, String("vt"), [kc, cols]))
            call.give(there)
            return result_mint(-1, there^)
        var u = List[UInt8](unsafe_uninit_length=max(rows * kc * 4, 8))
        var s = List[UInt8](unsafe_uninit_length=max(kc * 4, 8))
        var vt = List[UInt8](unsafe_uninit_length=max(kc * cols * 4, 8))
        var addresses: List[Int] = [a[unsafe_offset=_A_IN0], Int(u.unsafe_ptr()), Int(s.unsafe_ptr()), Int(vt.unsafe_ptr())]
        ld_rsvd_run(kit, addresses, params)
        _ = len(addresses)
        var fields = List[ResultArray]()
        fields.append(ResultArray(String("u"), MEMBER_F32, 2, rows, kc, u^))
        fields.append(ResultArray(String("s"), MEMBER_F32, 1, kc, 0, s^))
        fields.append(ResultArray(String("vt"), MEMBER_F32, 2, kc, cols, vt^))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _range_finder(a: _IntP, q: _IntP) raises -> Int:
    """`randomized_range_finder(A, *, size, n_iter, power_iteration_normalizer='auto', random_state=None)` (scikit-learn's
    utils.extmath): randomized_svd's range finder (x_decomp/pca_randomized.mojo `randomized_range_body`) with its basis
    returned, (n_samples, min(size, n_samples)), its columns orthonormal whatever A's rank. ints 17 size, 18 n_iter, 19 the
    normalizer ('auto' 0, 'QR' 1, 'LU' 2, 'none' 3), 20 the seed."""
    var rows = q[unsafe_offset=_I_R0]
    var cols = q[unsafe_offset=_I_C0]
    _nonempty("A", rows, cols)
    var call = _lent(a, q, False)
    if not call.finite(0, a[unsafe_offset=_A_IN0], rows * cols):
        raise Error("A: input must be finite; NaN/inf are unsupported")
    var size = q[unsafe_offset=_I_P0]
    var wide = min(size, rows)
    var kit = _kit(a, q)
    try:
        if call.there != 0:
            # lane w910: the one driver on a matrix copied from where it lies, its basis copied into the RESULT's words
            var there = List[ResultArray]()
            var x = kit.lend(a[unsafe_offset=_A_IN0], rows, cols)
            var made = kit.device_output(rows, wide)
            ld_rsvd_run(kit, [0, 0, 0, 0], [rows, cols, size, 0, q[unsafe_offset=_I_P1], 0, 0, RSVD_RANGE, q[unsafe_offset=_I_P3] & 0xFFFFFFFF, 0,
                        kit.device(x), kit.matrices[made].device, -1, -1, q[unsafe_offset=_I_P2]])
            kit.land(made, call.make(there, String("Q"), [rows, wide]))
            call.give(there)
            return result_mint(-1, there^)
        var basis = List[UInt8](unsafe_uninit_length=max(rows * wide * 4, 8))  # the driver writes every word
        var to = Int(basis.unsafe_ptr())
        ld_rsvd_run(kit, [a[unsafe_offset=_A_IN0], to, to, to],
                    [rows, cols, size, 0, q[unsafe_offset=_I_P1], 0, 0, RSVD_RANGE, q[unsafe_offset=_I_P3] & 0xFFFFFFFF, 0, -1, -1, -1, -1, q[unsafe_offset=_I_P2]])
        var fields = List[ResultArray]()
        fields.append(ResultArray(String("Q"), MEMBER_F32, 2, rows, wide, basis^))
        return result_mint(-1, fields^)
    finally:
        kit.close()


def _sparse_encode(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`sparse_encode_call` with `_encode_words` (bindings/dict_learning_native_unpack.mojo:143-238): init (when
    given), X, dictionary, the options each read only where its algorithm reads them, `dl_sparse_encode`; the code
    into out0, or for an array on the device into a device field (lane w910)."""
    # which of X, dictionary, init, gram and cov lie on the device, bits 0 to 4
    var call = _lent_call(a, q, lent_inputs(q[unsafe_offset=_I_DTYPE_A], q[unsafe_offset=_I_DTYPE_B], a[unsafe_offset=_A_IN0], a[unsafe_offset=_A_IN1])
        | (lent_inputs(q[unsafe_offset=_I_DTYPE_INIT], q[unsafe_offset=_I_DTYPE_GRAM], a[unsafe_offset=_A_IN2], a[unsafe_offset=_A_PAIR_A]) << 2)
        | (lent_inputs(q[unsafe_offset=_I_DTYPE_COV], 0, a[unsafe_offset=_A_COV], 0) << 4))
    var kit = _kit(a, q)
    try:
        var init = -1
        if a[unsafe_offset=_A_IN2] != 0:
            _nonempty("init", q[unsafe_offset=_I_R2], q[unsafe_offset=_I_C2])
            init = _operand(kit, a[unsafe_offset=_A_IN2], q[unsafe_offset=_I_R2], q[unsafe_offset=_I_C2], call.lies(2))
        _nonempty("X", q[unsafe_offset=_I_R0], q[unsafe_offset=_I_C0])
        var x = _operand(kit, a[unsafe_offset=_A_IN0], q[unsafe_offset=_I_R0], q[unsafe_offset=_I_C0], call.lies(0))
        _nonempty("dictionary", q[unsafe_offset=_I_R1], q[unsafe_offset=_I_C1])
        var d = _operand(kit, a[unsafe_offset=_A_IN1], q[unsafe_offset=_I_R1], q[unsafe_offset=_I_C1], call.lies(1))
        var index = q[unsafe_offset=_I_P0]
        var count = 0
        var reg = Float64(1.0)
        if index == 2 or index == 3:
            var has = q[unsafe_offset=_I_P4] != 0  # n_nonzero_coefs' absent-value flag (int 21)
            count = dl_encode_budget(has, q[unsafe_offset=_I_P1] if has else 0, kit.ncols(x), kit.nrows(d))
        elif q[unsafe_offset=_I_P5] != 0:  # alpha's absent-value flag (int 22); None is 1.0
            reg = f[unsafe_offset=0]
        var iterations = 0
        var positive_word = 0
        var positive_flag = False
        # positive is float word 1 as given (audit P3-F3b: it was int() for every algorithm, so threshold's
        # positive=0.5 read False where the door's `Bool(py=positive)` reads True): bool() for 'threshold', int() (with
        # its NaN / infinity refusals) for the Lasso methods, as `_encode_words`
        var positive = f[unsafe_offset=1]
        if index >= 2:  # 'threshold' reads it; 'lars' and 'omp' refuse it (`dl_sparse_encode`, lane w849)
            positive_flag = positive != 0.0
        elif index == 0 or index == 1:
            iterations = q[unsafe_offset=_I_P2]
            if positive != positive:
                raise Error("ValueError: cannot convert float NaN to integer")
            if positive - positive != 0.0:
                raise Error("OverflowError: cannot convert float infinity to integer")
            positive_word = Int(positive)
        var words = EncodeWords(index, count, reg, iterations, positive_word, positive_flag, False)
        # gram (kc x kc) and cov (kc x n) as the caller already has them; the schema checked their shapes
        var gram = Gram(_operand(kit, a[unsafe_offset=_A_PAIR_A], q[unsafe_offset=_I_R1], q[unsafe_offset=_I_R1], call.lies(3)) if a[unsafe_offset=_A_PAIR_A] != 0 else -1)
        var cov = _operand(kit, a[unsafe_offset=_A_COV], q[unsafe_offset=_I_R1], q[unsafe_offset=_I_R0], call.lies(4)) if a[unsafe_offset=_A_COV] != 0 else -1
        var code = dl_sparse_encode(kit, x, d, words, init, gram, cov)
        if a[unsafe_offset=_A_OUT0] == 0:
            # lane w910: the call allocated no buffer for the code of an array on the device: a device field
            var fields = List[ResultArray]()
            kit.land(code, call.make(fields, String("code"), [kit.nrows(code), kit.ncols(code)]))
            call.give(fields)
            return result_mint(-1, fields^)
        if kit.size(code):
            kit.copy_out(code, a[unsafe_offset=_A_OUT0])
    finally:
        kit.close()
    return 0


def _operand(mut kit: DKit, at: Int, rows: Int, cols: Int, lies: Bool) raises -> Int:
    """An input matrix on the kit: copied from where it lies on the device, or a host array's words read in place."""
    return kit.lend(at, rows, cols) if lies else kit.borrow(at, rows, cols)


def _jl_min_dim(a: _IntP, f: _F64P) raises -> Int:
    """`jl_c` (bindings/jl_native_pack.mojo:58-97, bindings/jl_scalar_pyapi_unpack.mojo:99-140): eps, then n_samples,
    then the bound (`jl_bound`, the one copy) truncated as Python's int() of it, with int()'s refusals of NaN and
    infinity; written into out0 as an int64 word."""
    var eps = f[unsafe_offset=0]
    var n = f[unsafe_offset=1]
    if not (eps > 0.0 and eps < 1.0):
        raise Error(DECOMP_FN_JL_EPSILON)
    if n <= 0.0:
        raise Error(DECOMP_FN_JL_POSITIVE)
    var bound = jl_bound(eps, n)
    if bound != bound:
        raise Error("ValueError: cannot convert float NaN to integer")
    if bound - bound != 0.0:
        raise Error("OverflowError: cannot convert float infinity to integer")
    # Python's int() of the bound (lane leftovers-b, wiring-core G02 W10: the answer is an int64 word, Python's int):
    # a double of magnitude 2**52 or more is already whole; below, int() truncates toward zero. A bound past int64
    # (origin/main answered Python's big int) is refused in Python's words for that conversion.
    if not (bound < 9223372036854775808.0 and bound >= -9223372036854775808.0):
        raise Error("OverflowError: Python int too large to convert to C long")
    var whole = Int64(Int(bound))
    if a[unsafe_offset=_A_OUT0] == 0:
        raise Error("RuntimeError: decomposition functions entry: no frame word for the bound")
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_OUT0])[] = whole
    return 0


# ---- linalg.inv, linalg.det and linalg.slogdet (lane w530-t13, 2026-12-20; w522-expose-result.md task T13): SciPy's
# inv and det and numpy's slogdet on THE LU BODY: lu_factor's route (`_lu_words`) for the factor whose diagonal gives
# the determinant, and solve's body of one matrix (`_solve_item`) on the identity for the inverse, so every column and every
# build mode computes them exactly as linalg.lu_factor and linalg.solve do. Stacks (..., M, M) are taken matrix by
# matrix (a driver loop; each factor is parallel inside its table). audit w530-t13a: numpy's cond is here too (moved
# from the linalg table); its inverse is `_inverse_into`, its norms and singular values are
# x_decomp/matrix_norm_run.mojo's, linalg.norm's own, over this column's x_decomp table (address 5) and linalg table
# (address 6); inv's assume_a='pos' takes the Cholesky estimator's factor and solve (x_decomp/chol_told.mojo).
#
# THE REQUESTS: input a at address 0 (any rank: its rank at int 8, its extents at ints 9 ..); inv: ints 17
# check_finite, 18 assume_a (_ASSUME_*), 19 lower; det: int 17 check_finite; slogdet: none; cond: int 17 p's form
# (x_decomp/matrix_norm_run.mojo NORM_ORD_*: 0 None, 1 a number in float 0, 2 'fro', 3 'nuc', 4 'f'), float 0 p.

comptime _ASSUME_NONE = 0
comptime _ASSUME_GENERAL = 1
comptime _ASSUME_DIAGONAL = 2
comptime _ASSUME_UPPER = 3
comptime _ASSUME_LOWER = 4
comptime _ASSUME_POS = 5
comptime _ASSUME_SYM = 6
comptime _ASSUME_HER = 7
#: the floor of the log-determinant's logs: x_decomp/decomp_owner_kit.mojo `kit_logdet`'s (FLT_MIN); a factor whose
#: diagonal holds an exact zero never reaches it (slogdet answers sign 0 and -inf first)
comptime _LOGDET_FLOOR = 1.1754943508222875e-38


def _a_shape(q: _IntP) -> List[Int]:
    """Input a's shape (its rank_pack / extents_pack words, ints 8 ..)."""
    var rank = q[unsafe_offset=_I_B_RANK]
    var shape = List[Int]()
    for axis in range(rank):  # small-loop(a's axes: at most 8)
        shape.append(q[unsafe_offset=_I_B_RANK + 1 + axis])
    return shape^


def _tuple_text(shape: List[Int]) -> String:
    """A shape as Python prints the tuple: (2, 3), (4,), ()."""
    var text = String("(")
    for axis in range(len(shape)):  # small-loop(the axes)
        if axis > 0:
            text += ", "
        text += String(shape[axis])
    if len(shape) == 1:
        text += ","
    return text + ")"


def _shaped(var name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) -> ResultArray:
    """A field of any rank (rank 0: a scalar; rank > 2 keeps every extent)."""
    var rank = len(shape)
    var rows = shape[0] if rank >= 1 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for axis in range(1, rank):  # small-loop(the field's axes)
            cols *= shape[axis]
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        for axis in range(rank):  # small-loop(the field's axes)
            field.shape.append(shape[axis])
    return field^


def _stack_items(shape: List[Int]) -> Int:
    var items = 1
    for axis in range(len(shape) - 2):  # small-loop(the stack's axes)
        items *= shape[axis]
    return items


def _batch_shape(shape: List[Int]) -> List[Int]:
    var out = List[Int]()
    for axis in range(len(shape) - 2):  # small-loop(the stack's axes)
        out.append(shape[axis])
    return out^


# ---- SciPy 1.18's stacks (lane w641, T3 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md)
#
# linalg.lu_factor, lu_solve, solve and lstsq take a stack of matrices (..., M, N) as SciPy 1.18 does
# (`_apply_over_batch`, or `np.broadcast_shapes` of the batch extents in solve and lstsq): each matrix is solved or
# factored by the ONE body of one matrix (the same route, factor and solve), on a kit of its own, and the answers are
# laid out in the broadcast stack's order. The helpers below read the shape blocks and broadcast the stacks; all of
# them run once per call or once per stack item, never per element.


def _block(q: _IntP, at: Int) -> List[Int]:
    """The shape an array's rank_pack / extents_pack put at ints `at` .. (rank, then that many extents; rank -1, an
    array not given: no extent)."""
    var rank = q[unsafe_offset=at]
    var shape = List[Int]()
    for axis in range(max(rank, 0)):  # small-loop(the array's axes: at most 8)
        shape.append(q[unsafe_offset=at + 1 + axis])
    return shape^


def _count(shape: List[Int]) -> Int:
    var n = 1
    for axis in range(len(shape)):  # small-loop(the array's axes)
        n *= shape[axis]
    return n


def _lead(shape: List[Int], core: Int) -> List[Int]:
    """The leading extents of `shape` before its `core` trailing ones (none when the rank is at most `core`)."""
    var out = List[Int]()
    for axis in range(len(shape) - core):  # small-loop(the stack's axes)
        out.append(shape[axis])
    return out^


def _tail(shape: List[Int], core: Int) -> List[Int]:
    """The trailing `core` extents of `shape` (all of them when the rank is at most `core`)."""
    var out = List[Int]()
    for axis in range(max(len(shape) - core, 0), len(shape)):  # small-loop(the core axes)
        out.append(shape[axis])
    return out^


def _broadcast(first: List[Int], second: List[Int], arg0: Int, arg1: Int) raises -> List[Int]:
    """numpy's broadcast of two batch shapes (`np.broadcast_shapes`, in its refusal words, the arguments numbered
    `arg0` and `arg1`): right-aligned, an extent of 1 or a missing axis taking the other's."""
    var r_out = max(len(first), len(second))
    var out = List[Int](length=r_out, fill=1)
    for k in range(r_out):  # small-loop(the batch axes)
        var fe = first[len(first) - 1 - k] if k < len(first) else 1
        var se = second[len(second) - 1 - k] if k < len(second) else 1
        if fe != se and fe != 1 and se != 1:
            raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is "
                        + "between arg " + String(arg0) + " with shape " + _tuple_text(first) + " and arg "
                        + String(arg1) + " with shape " + _tuple_text(second) + ".")
        out[r_out - 1 - k] = se if fe == 1 else fe
    return out^


def _item_index(m: Int, out_batch: List[Int], src_batch: List[Int]) -> Int:
    """The flat index, in an operand's own batch, of the broadcast stack's item `m` (numpy broadcasting: an extent of
    1 or a missing axis repeated). Once per stack item."""
    var index = 0
    var stride = 1
    var rest = m
    var r_out = len(out_batch)
    var r_src = len(src_batch)
    for k in range(r_out):  # small-loop(the batch axes: at most 6)
        var axis = r_out - 1 - k
        var coord = rest % out_batch[axis]
        rest //= out_batch[axis]
        var s_axis = r_src - 1 - k
        if s_axis >= 0:
            var extent = src_batch[s_axis]
            index += (coord if extent != 1 else 0) * stride
            stride *= extent
    return index


def _item_indices(out_batch: List[Int], src_batch: List[Int]) -> List[Int]:
    """`_item_index` of every item of the broadcast stack."""
    var indices = _counted(_count(out_batch))
    for m in range(len(indices)):  # small-loop(the stack's items)
        indices[m] = _item_index(m, out_batch, src_batch)
    return indices^


def _counted(items: Int) -> List[Int]:
    """0 .. items - 1."""
    var numbers = List[Int](length=items, fill=0)
    for m in range(items):  # small-loop(the stack's items)
        numbers[m] = m
    return numbers^


def _joined(first: List[Int], second: List[Int]) -> List[Int]:
    var out = first.copy()
    for axis in range(len(second)):  # small-loop(the core axes)
        out.append(second[axis])
    return out^


def _pair_shapes(handle: Int, mut lu_shape: List[Int], mut piv_shape: List[Int]) raises -> Bool:
    """The shapes of lu_factor's RESULT fields "lu" and "piv" (one matrix or a stack), read in place; whether lu (and the
    pair's a) is on the device (lane w910: `_lu_factor_lent`). A result of another function is refused in words. Once per
    call."""
    var r = result_at(handle)
    var fl = result_field(r, "lu")
    var fp = result_field(r, "piv")
    var there = r[].arrays[fl].on_device()
    if ((r[].arrays[fl].dtype & ~RESULT_LAYOUT_DEVICE if there else r[].arrays[fl].dtype) != MEMBER_F32
            or r[].arrays[fl].rank < 2 or r[].arrays[fp].dtype != MEMBER_I32):
        raise Error("TypeError: mojolearn core C API: lu_solve(): lu_and_piv is not a result of lu_factor")
    lu_shape = List[Int]()
    for axis in range(r[].arrays[fl].rank):  # small-loop(lu's axes)
        lu_shape.append(r[].arrays[fl].extent(axis))
    piv_shape = List[Int]()
    for axis in range(r[].arrays[fp].rank):  # small-loop(piv's axes)
        piv_shape.append(r[].arrays[fp].extent(axis))
    return there


def _field_words(field: ResultArray) -> Int:
    """The address of a RESULT field's first element, on the host or on the device."""
    return field.device_word(0) if field.on_device() else Int(field.data.unsafe_ptr())


def _pair_words_any(handle: Int) raises -> Tuple[Int, Int, Int, Int]:
    """lu_factor's RESULT of any rank read in place: the addresses of "lu", "piv" and "a" (0 for a plain pair) and the
    pair's kind (`_pair_shapes` checked the fields). Once per call."""
    var r = result_at(handle)
    var k = result_field(r, "pair")
    if r[].arrays[k].dtype != MEMBER_I64:
        raise Error("TypeError: mojolearn core C API: lu_solve(): lu_and_piv is not a result of lu_factor")
    var pair = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(r[].arrays[k].data.unsafe_ptr()))[])
    var a_at = 0
    if pair != DECOMP_FN_PAIR_PLAIN:
        a_at = _field_words(r[].arrays[result_field(r, "a")])
    return (_field_words(r[].arrays[result_field(r, "lu")]),
            Int(r[].arrays[result_field(r, "piv")].data.unsafe_ptr()), a_at, pair)


def _lu_solve_stack(
    mut call: LentCall, a: _IntP, q: _IntP, lu_at: Int, piv_at: Int, a_at: Int, pair: Int, lu_shape: List[Int], piv_shape: List[Int],
    b_shape: List[Int], transposed: Bool,
) raises -> Int:
    """lu_solve of a stack (SciPy's `_apply_over_batch(('lu', 2), ('piv', 1), ('b', '1|2'))`): the three batches
    broadcast (a zero-size one refused in SciPy's words, which name `_lu_solve`), each item solved by the kit's solve
    of one matrix (`ld_lu_solve_run`: the QFIX pair's refinement on its A when not transposed and the column refines,
    as one matrix's host solve), x laid out as the broadcast batch, then b's core shape. Each solve is parallel inside
    its table; the loop is over the stack's items. A call given an array on the device (lane w910) takes the same solve on
    the device factor (`_lu_solve_there`) and leaves x there."""
    var lu_batch = _lead(lu_shape, 2)
    var piv_batch = _lead(piv_shape, 1)
    var b_core = 2 if len(b_shape) >= 2 else 1
    var b_batch = _lead(b_shape, b_core)
    var first = _broadcast(lu_batch, piv_batch, 0, 1)
    var out_batch = _broadcast(first, b_batch, 0, 2)
    var items = _count(out_batch)
    if items == 0:
        raise Error("ValueError: `_lu_solve` does not support zero-size batches.")
    var lu_core = _tail(lu_shape, 2)
    var b_tail = _tail(b_shape, b_core)
    var n = lu_core[0]
    if n != b_tail[0]:
        raise Error("ValueError: Shapes of lu " + _tuple_text(lu_core) + " and b " + _tuple_text(b_tail)
                    + " are incompatible")
    if lu_core[1] != n or piv_shape[len(piv_shape) - 1] != n:
        raise Error("piv must hold one row index in [0, n) per row")
    var nrhs = b_tail[1] if b_core == 2 else 1
    var out_shape = _joined(out_batch, b_tail)
    var per = n * nrhs
    var fields = List[ResultArray]()
    if call.there != 0:
        var x_there = call.make(fields, String("x"), out_shape)
        if per > 0:
            for m in range(items):  # driver-loop: over the broadcast stack's items (each solve is parallel in its table)
                var pi = piv_at + _item_index(m, out_batch, piv_batch) * n * 4
                if not decomp_piv_valid(_I32P(unsafe_from_address=pi), n):
                    raise Error("piv must hold one row index in [0, n) per row")
                var li = _item_index(m, out_batch, lu_batch) * n * n * 4
                _lu_solve_there(call, a, q, lu_at + li, pi, a_at + li if a_at != 0 else 0,
                                a[unsafe_offset=_A_IN2] + _item_index(m, out_batch, b_batch) * per * 4, x_there + m * per * 4, n, nrhs,
                                pair, transposed)
        call.give(fields)
        return result_mint(-1, fields^)
    var x_words = List[UInt8](unsafe_uninit_length=max(items * per * 4, 8))
    if per > 0:
        var x_at = Int(x_words.unsafe_ptr())
        var cells = n * n
        for m in range(items):  # driver-loop: over the broadcast stack's items (each solve is parallel in its table)
            var li = _item_index(m, out_batch, lu_batch)
            var pi = piv_at + _item_index(m, out_batch, piv_batch) * n * 4
            if not decomp_piv_valid(_I32P(unsafe_from_address=pi), n):
                raise Error("piv must hold one row index in [0, n) per row")
            var kit = _kit(a, q)
            try:
                var l = kit.borrow(lu_at + li * cells * 4, n, n)
                var bm = kit.borrow(a[unsafe_offset=_A_IN2] + _item_index(m, out_batch, b_batch) * per * 4, n, nrhs)
                var am = -1
                if pair == DECOMP_FN_PAIR_QFIX and not transposed and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0:
                    am = kit.borrow(a_at + li * cells * 4, n, n)
                var x = ld_lu_solve_run(kit, l, pi, bm, 1 if transposed else 0, am)
                kit.copy_out(x, x_at + m * per * 4)
            finally:
                kit.close()
    fields.append(_shaped(String("x"), MEMBER_F32, out_shape, x_words^))
    return result_mint(-1, fields^)


def _all_finite(address: Int, count: Int) -> Bool:
    """One parallel scan of the count float32 words at address (true for none)."""
    return count == 0 or host_all_finite_f32_strided(address, count * 4, 4, 1, count)


def _part_words(src: Int, dst: _F32P, n: Int, part: Int):
    """SciPy's assume_a read of one matrix (`_part_of`): 'diagonal' keeps the diagonal, 'tridiagonal' the three central
    diagonals, 'upper triangular' / 'lower triangular' that triangle, 'sym' / 'her' / 'pos' the symmetric matrix of the
    triangle `lower` names (the other entries are never read). Data movement only, rows split across the host's cores; once
    per matrix."""
    var s = _F32P(unsafe_from_address=src)
    var tasks = host_predict_task_count_work(n, n * n)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm s, imm dst, imm n, imm part, imm chunk}:
        for i in range(t * chunk, min(n, (t + 1) * chunk)):  # parallel: this task's output rows
            for j in range(n):
                var at = part_source(part, n, i, j)
                dst[unsafe_offset=i * n + j] = s[unsafe_offset=at] if at >= 0 else Float32(0)

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _inv(a: _IntP, q: _IntP) raises -> Int:
    """`linalg.inv(a, overwrite_a=False, check_finite=True, *, assume_a=None, lower=False)` (scipy.linalg._basic.inv):
    each matrix's inverse is linalg.solve of it and the identity (`_solve_item`, or a stack at once: the same factor, solve and warning);
    assume_a reads only the part SciPy reads ('diagonal', a triangle, the symmetric matrix of the `lower` triangle;
    None and 'general' the whole matrix). SciPy's order: finiteness, rank, square, empty, then the solves; a singular
    matrix is refused with every singular slice named. Field ainv (a's shape)."""
    var shape = _a_shape(q)
    var nd = len(shape)
    var count = 1
    for axis in range(nd):  # small-loop(a's axes)
        count *= shape[axis]
    var call = _lent(a, q, False)
    var finite = call.finite(0, a[unsafe_offset=_A_IN0], count)
    if q[unsafe_offset=_I_P0] != 0 and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    if nd < 2:
        raise Error("ValueError: Expected at least ndim=2, got a1.ndim=" + String(nd))
    if shape[nd - 1] != shape[nd - 2]:
        raise Error("ValueError: Expected square matrix, got a1.shape=" + _tuple_text(shape))
    var assume = q[unsafe_offset=_I_P1]
    var lower = q[unsafe_offset=_I_P2] != 0
    var n = shape[nd - 1]
    var cells = n * n
    var items = _stack_items(shape)
    if call.there != 0 and count > 0:
        return _inv_lent(call, a, q, finite, shape, n, count, items, assume, lower)
    var out = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    var out_at = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var told = List[String]()  # (the ill-conditioned matrices: `ill_conditioned_told`)
    if count > 0 and not finite:
        # check_finite=False with an infinity or NaN: the answer is NaN (the GPU route refuses what the host factor
        # would carry, so neither runs: every column answers the same)
        for i in range(count):  # small-loop(the answer's words: no factor ran)
            out_at[unsafe_offset=i] = bitcast[DType.float32](UInt32(0x7FC00000))
    elif count > 0:
        var part = _part_of(assume, lower)
        var infos = List[Int](length=items, fill=0)
        var rconds = List[Float64](length=items, fill=1.0)
        if _stack_takes(assume, items, n):
            var each = _counted(items)
            lus_solve(a[unsafe_offset=_A_IN0], False, 0, False, Int(out_at), False, each, each, n, n, part, False, True, infos, rconds,
                      assume == _ASSUME_POS)
            if assume == _ASSUME_POS:
                _pos_refused(infos)
        else:
            var identity = _identity_words(n)
            var copy = List[Float32](length=cells if part != PART_WHOLE else 1, fill=Float32(0))
            for item in range(items):  # driver-loop: over the stack's matrices (each solve is parallel in its table)
                var src = a[unsafe_offset=_A_IN0] + item * cells * 4
                if part != PART_WHOLE:
                    _part_words(src, _F32P(unsafe_from_address=Int(copy.unsafe_ptr())), n, part)
                    src = Int(copy.unsafe_ptr())
                # (the matrix that is inverted is the part that was read, not a: its factor tells its condition)
                infos[item] = _solve_item(a, q, src, n, Int(identity.unsafe_ptr()), n, assume, False, out_at.unsafe_offset(item * cells), True, rconds[item], True)
                if infos[item] != 0 and assume == _ASSUME_POS:
                    _pos_refused(infos)
            _ = len(identity)  # read through their addresses above
            _ = len(copy)
        var singular_slices = String("")
        for item in range(items):  # small-loop(the stack's matrices)
            if infos[item] != 0:
                _slice_listed(singular_slices, item)
            else:
                ill_conditioned_told(told, item, rconds[item])
        if singular_slices.byte_length() > 0:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [" + singular_slices + "] are singular.")
    var fields = List[ResultArray]()
    fields.append(_shaped(String("ainv"), MEMBER_F32, shape, out^))
    ill_conditioned_notice(fields, told)
    return result_mint(-1, fields^)


def _identity_words(n: Int) -> List[Float32]:
    """The n x n identity (at least one word), the right-hand side linalg.inv and linalg.cond solve. Once per call."""
    var identity = List[Float32](length=max(n * n, 1), fill=Float32(0))
    for i in range(n):  # small-loop(the identity's diagonal: n words, once per call)
        identity[i * n + i] = Float32(1)
    return identity^


def _inverse_into(a: _IntP, q: _IntP, src: Int, n: Int, identity_at: Int, dst: _F32P) raises -> Int:
    """THE INVERSE of the n x n matrix at src into dst: linalg.solve's sequence on the identity (`_solve_into`: the
    route, factor and solve, refinement and all, of this column and build), one kit closed on every path. Returns the
    singular diagonal's number (0: regular). linalg.cond's (audit w530-t13a: it carried its own XD_LU / XD_LU_SOLVE copy,
    which skipped the route's device factor and refinement); linalg.inv asks its factor too (`_solve_item`). Once per matrix."""
    var kit = _kit(a, q)
    try:
        var fields = List[ResultArray]()
        _solve_into(kit, src, n, n, identity_at, _Rhs(False, n, n), fields)
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(dst)),
                      src=_U8P(unsafe_from_address=Int(fields[0].data.unsafe_ptr())), count=n * n * 4)
        # lane w612: the word is read into a local and `fields` named after it. The old one-line return took the
        # field's address and then read through it, and Mojo freed `fields` at its last named use (the address), so
        # the read hit freed storage: a nonzero word for every regular matrix (linalg.inv refused each as singular,
        # linalg.cond answered inf; AGENTS.md part 6, "Mojo frees a local at its last named use")
        var singular = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(fields[1].data.unsafe_ptr()))[])
        _ = len(fields)
        return singular
    finally:
        kit.close()


def _lin_table(a: _IntP) raises -> EntryRef:
    """The column's linalg table, the route's companion at address 6."""
    if not a[unsafe_offset=_A_LIN]:
        raise Error("RuntimeError: decomposition functions entry: no linalg table on this column")
    return EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_LIN])[unsafe_offset=0], 0)


def _factor_of(a: _IntP, q: _IntP, src: Int, n: Int, mut lu: List[Float32], mut piv: List[Int32]) raises -> Int:
    """lu_factor's factor of the n x n matrix at src (`_lu_words`, the same route) into lu and piv; the first exactly
    zero diagonal's number or 0. Its own kit, closed on every path (a resident factor's device buffers go back)."""
    var kit = _kit(a, q)
    try:
        var buffers: Tuple[Int, Int, Int] = (-1, -1, -1)
        var route = _lu_words(kit, src, n, Int(lu.unsafe_ptr()), Int(piv.unsafe_ptr()), buffers)
        return route[0]
    finally:
        kit.close()


def _pivot_flips(piv: List[Int32], n: Int) -> Int:
    """The number of row interchanges in lu_factor's pivots (piv[i] != i: row i swapped with a later row), whose
    parity is the permutation's sign: the one count linalg.det and linalg.slogdet take."""
    var flips = 0
    for i in range(n):  # small-loop(the n pivots, once per matrix)
        if Int(piv[i]) != i:
            flips += 1
    return flips


def _lu(a: _IntP, q: _IntP) raises -> Int:
    """`linalg.lu(a, permute_l=False, overwrite_a=False, check_finite=True, p_indices=False, *, numeric_mode, device)`
    (scipy.linalg._decomp_lu.lu, SciPy 1.18; lane w729): int 17 check_finite, 18 permute_l, 19 p_indices, a's shape
    block at ints 24 ... SciPy's order: the finite scan, fewer than two dimensions refused, an a holding no element
    answered with empty arrays, then the factor of each matrix of the stack: a square one by lu_factor's factorization
    (the host's `_lu_words`; on a GPU XD_DEV_LU_ANSWERS, which splits its own device buffers), a rectangular stack at once
    by x_decomp/lu_rect.mojo on the same cells. Fields p (absent with
    permute_l; int32 row indices, or the float32 permutation matrix), l ((M, K), its rows permuted with permute_l) and u
    ((K, N)), K = min(M, N), laid out on the call's column."""
    var shape = _block(q, _I_M0)
    var count = _count(shape)
    var call = _lent(a, q, False)
    if q[unsafe_offset=_I_P0] != 0 and not call.finite(0, a[unsafe_offset=_A_IN0], count):
        raise Error("ValueError: array must not contain infs or NaNs")
    var nd = len(shape)
    if nd < 2:
        raise Error("ValueError: The input array must be at least two-dimensional.")
    var permute = q[unsafe_offset=_I_P1] != 0
    var indices = q[unsafe_offset=_I_P2] != 0
    var m = shape[nd - 2]
    var n = shape[nd - 1]
    var steps = min(m, n)
    var batch = _batch_shape(shape)
    var items = _stack_items(shape)
    var l_core: List[Int] = [m, steps]
    var u_core: List[Int] = [steps, n]
    var fields = List[ResultArray]()
    if count == 0:
        if not permute:
            var p_core = List[Int](length=1 if indices else 2, fill=0)
            fields.append(_shaped(String("p"), MEMBER_I32 if indices else MEMBER_F32, _joined(batch, p_core),
                                  List[UInt8](length=8, fill=UInt8(0))))
        # (M, K) or (K, N) can hold elements only with K > 0, and then a holds one unless the stack is empty
        fields.append(_shaped(String("l"), MEMBER_F32, _joined(batch, l_core), List[UInt8](length=8, fill=UInt8(0))))
        fields.append(_shaped(String("u"), MEMBER_F32, _joined(batch, u_core), List[UInt8](length=8, fill=UInt8(0))))
        return result_mint(-1, fields^)
    if call.there != 0:
        return _lu_lent(call, a, q, batch, items, m, n, permute, indices)
    var cells = m * n
    var src = LurF32(unsafe_from_address=a[unsafe_offset=_A_IN0])
    var want = LUR_P_NONE if permute else (LUR_P_ROWS if indices else LUR_P_ONES)
    # the answers, laid out where the factor is (x_decomp/lu_rect.mojo)
    var l_words = List[UInt8](unsafe_uninit_length=max(items * m * steps * 4, 8))
    var u_words = List[UInt8](unsafe_uninit_length=max(items * steps * n * 4, 8))
    var p_words = List[UInt8](unsafe_uninit_length=8 if permute else max(items * m * (1 if indices else m) * 4, 8))
    var lp: LurF32 = l_words.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutAnyOrigin]()
    var up: LurF32 = u_words.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutAnyOrigin]()
    var pp: LurF32 = p_words.unsafe_ptr().unsafe_bitcast[Float32]().unsafe_origin_cast[MutAnyOrigin]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var factor = List[Float32](unsafe_uninit_length=items * cells)
        var piv = List[Int32](length=items * steps, fill=Int32(0))
        var dst: LurF32 = factor.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var turns: LurI32 = piv.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if m == n:
            for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel inside its table)
                var kit = _kit(a, q)
                try:
                    var buffers: Tuple[Int, Int, Int] = (-1, -1, -1)
                    _ = _lu_words(kit, Int(src.unsafe_offset(item * cells)), n, Int(dst.unsafe_offset(item * cells)), Int(turns.unsafe_offset(item * n)), buffers)
                finally:
                    kit.close()
        else:
            lur_factor_host(src, dst, turns, items, m, n)
        lur_split_host(dst, turns, items, m, n, permute, want, lp, up, pp)
        _ = len(factor)  # written and read through their pointers above
        _ = len(piv)
    else:
        if m == n:
            # each matrix goes up once and its answers come down once, one kit and one pair of buffers for the stack
            var each_p = 0 if permute else (m if indices else m * m)
            var kit = _kit(a, q)
            try:
                var made_lu = kit.device_output(n, n)
                var made_piv = kit.device_output(n, 1)
                var dlu = kit.matrices[made_lu].device
                var dp = kit.matrices[made_piv].device
                for item in range(items):  # driver-loop: over the stack's matrices (each is parallel on the device)
                    var addresses: List[Int] = [Int(src.unsafe_offset(item * cells)), Int(lp.unsafe_offset(item * cells)), Int(up.unsafe_offset(item * cells)),
                                                Int(pp.unsafe_offset(item * each_p))]
                    if ld_dev_lu_answers_run(kit, addresses, dlu, dp, n, permute, want) < 0:
                        raise Error("a: input must be finite; NaN/inf are unsupported")
            finally:
                kit.close()
        else:
            lur_lu_device(src, items, m, n, permute, want, lp, up, pp)
    if not permute:
        fields.append(_shaped(String("p"), MEMBER_I32 if indices else MEMBER_F32,
                              _joined(batch, List[Int](length=1 if indices else 2, fill=m)), p_words^))
    fields.append(_shaped(String("l"), MEMBER_F32, _joined(batch, l_core), l_words^))
    fields.append(_shaped(String("u"), MEMBER_F32, _joined(batch, u_core), u_words^))
    return result_mint(-1, fields^)


def _det(a: _IntP, q: _IntP) raises -> Int:
    """`linalg.det(a, overwrite_a=False, check_finite=True)` (scipy.linalg._basic.det): the product of the diagonal of
    lu_factor's U (`_factor_of`), its sign flipped once per row interchange, taken in float64 with pinned products
    (SciPy promotes the float32 determinant to float64; here the product itself is float64, so it cannot overflow
    where SciPy's float32 one would). An empty matrix's determinant is 1, a 1 x 1 matrix's is its entry. Field det
    (float64: a scalar, or the stack's extents)."""
    var shape = _a_shape(q)
    var nd = len(shape)
    var count = 1
    for axis in range(nd):  # small-loop(a's axes)
        count *= shape[axis]
    var call = _lent(a, q, False)
    var finite = call.finite(0, a[unsafe_offset=_A_IN0], count)
    if q[unsafe_offset=_I_P0] != 0 and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    if nd < 2:
        raise Error("ValueError: The input array must be at least two-dimensional.")
    if shape[nd - 1] != shape[nd - 2]:
        raise Error("ValueError: Last 2 dimensions of the array must be square but received shape "
                    + _tuple_text(shape) + ".")
    var n = shape[nd - 1]
    var items = _stack_items(shape)
    if call.there != 0 and count > 0:
        return _det_lent(call, a, q, finite, n, items, _batch_shape(shape))
    var out = List[UInt8](unsafe_uninit_length=max(items * 8, 8))
    var out_at = _F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var cells = n * n
    var lu = List[Float32](length=max(cells, 1), fill=Float32(0))
    var piv = List[Int32](length=max(n, 1), fill=Int32(0))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var src = a[unsafe_offset=_A_IN0] + item * cells * 4
        if n == 0:
            out_at[unsafe_offset=item] = 1.0
        elif not finite:
            out_at[unsafe_offset=item] = bitcast[DType.float64](UInt64(0x7FF8000000000000))
        elif n == 1:
            out_at[unsafe_offset=item] = Float64(_F32P(unsafe_from_address=src)[unsafe_offset=0])
        else:
            _ = _factor_of(a, q, src, n, lu, piv)
            var product = Float64(1)
            for i in range(n):  # small-loop(U's diagonal, n words, once per matrix)
                product = identical_mul64(product, Float64(lu[i * n + i]))
            out_at[unsafe_offset=item] = -product if (_pivot_flips(piv, n) & 1) != 0 else product
    _ = len(lu)  # written by the factor through its address, read above
    _ = len(piv)
    var fields = List[ResultArray]()
    fields.append(_shaped(String("det"), MEMBER_F64, _batch_shape(shape), out^))
    return result_mint(-1, fields^)


def _slogdet(a: _IntP, q: _IntP, fast: Bool = False) raises -> Int:
    """`linalg.slogdet(a)` (numpy.linalg.slogdet; SciPy has none): (sign, logabsdet) of each matrix from lu_factor's
    factor (`_factor_of`): an exactly zero diagonal gives (0, -inf); else sign is the product of the diagonal's signs,
    flipped once per row interchange, and logabsdet the sum of log |u_ii| through the x_decomp elementwise cells and
    the kit's total (the strided diagonal, OP_ABS, OP_LOGS, rows then sums: x_decomp/decomp_owner_kit.mojo
    `kit_logdet`'s sequence, one body). float32 (numpy's float32 answer for float32 input). An empty matrix gives
    (1, 0); a matrix holding an infinity or NaN gives (NaN, NaN). Fields sign and logabsdet (a scalar each, or the
    stack's extents). `fast`: scikit-learn's utils.extmath.fast_logdet, the one field logdet, logabsdet where sign is 1
    and -inf where it is not (lane w818)."""
    var shape = _a_shape(q)
    var nd = len(shape)
    if nd < 2:
        raise Error("LinAlgError: " + String(nd) + "-dimensional array given. Array must be at least two-dimensional")
    if shape[nd - 1] != shape[nd - 2]:
        raise Error("LinAlgError: Last 2 dimensions of the array must be square")
    var count = 1
    for axis in range(nd):  # small-loop(a's axes)
        count *= shape[axis]
    var call = _lent(a, q, False)
    var finite = call.finite(0, a[unsafe_offset=_A_IN0], count)
    var n = shape[nd - 1]
    var items = _stack_items(shape)
    if call.there != 0 and count > 0:
        return _slogdet_lent(call, a, q, finite, n, items, _batch_shape(shape), fast)
    var signs = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var logs = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var sign_at = _F32P(unsafe_from_address=Int(signs.unsafe_ptr()))
    var log_at = _F32P(unsafe_from_address=Int(logs.unsafe_ptr()))
    var cells = n * n
    var lu = List[Float32](length=max(cells, 1), fill=Float32(0))
    var piv = List[Int32](length=max(n, 1), fill=Int32(0))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        if n == 0:
            sign_at[unsafe_offset=item] = Float32(1)
            log_at[unsafe_offset=item] = Float32(0)
            continue
        if not finite:
            sign_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0x7FC00000))
            log_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0x7FC00000))
            continue
        var singular = _factor_of(a, q, a[unsafe_offset=_A_IN0] + item * cells * 4, n, lu, piv)
        if singular != 0:
            sign_at[unsafe_offset=item] = Float32(0)
            log_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0xFF800000))  # -inf
            continue
        var negative = _pivot_flips(piv, n)
        for i in range(n):  # small-loop(U's diagonal signs, n words, once per matrix)
            if lu[i * n + i] < Float32(0):
                negative += 1
        sign_at[unsafe_offset=item] = Float32(-1) if (negative & 1) != 0 else Float32(1)
        var kit = _kit(a, q)
        try:
            var held = kit.borrow(Int(lu.unsafe_ptr()), n, n)
            var diagonal = kit.strided(held, n, n + 1, 0)
            var absolute = kit.ew(DK_ABS, diagonal)
            var logged = kit.ew(DK_LOGS, absolute, scalar=_LOGDET_FLOOR)
            var rows_summed = kit.rowsum(logged)
            var total = kit.colsum(rows_summed)
            log_at[unsafe_offset=item] = Float32(kit.word(total))
        finally:
            kit.close()
    _ = len(lu)  # read and written through their addresses above
    _ = len(piv)
    var fields = _logdet_fields(signs^, logs^, items, _batch_shape(shape), fast)
    return result_mint(-1, fields^)


def _logdet_fields(var signs: List[UInt8], var logs: List[UInt8], items: Int, batch: List[Int], fast: Bool) -> List[ResultArray]:
    """`_slogdet`'s RESULT: sign and logabsdet, or (`fast`) the one field logdet."""
    var fields = List[ResultArray]()
    if fast:
        var sign_at = _F32P(unsafe_from_address=Int(signs.unsafe_ptr()))
        var log_at = _F32P(unsafe_from_address=Int(logs.unsafe_ptr()))
        for item in range(items):  # driver-loop: over the stack's matrices
            if not (sign_at[unsafe_offset=item] > Float32(0)):
                log_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0xFF800000))  # -inf
        _ = signs^  # read above
        fields.append(_shaped(String("logdet"), MEMBER_F32, batch, logs^))
        return fields^
    fields.append(_shaped(String("sign"), MEMBER_F32, batch, signs^))
    fields.append(_shaped(String("logabsdet"), MEMBER_F32, batch, logs^))
    return fields^


def _cond(a: _IntP, q: _IntP, f: _F64P) raises -> Int:
    """`linalg.cond(x, p=None)` (numpy.linalg.cond; SciPy has none; audit w530-t13a: moved here from the linalg table,
    where the factor is). numpy's order: an empty matrix refused, then (p None, 2, -2) the ratio of the
    largest and smallest singular value (the svdvals body, numpy's svd(compute_uv=False)), or (any other p) a square
    stack, the order checked, then norm(x, p) * norm(inv(x), p) per matrix: the inverse `_inverse_into` (the LU
    route on the identity), both norms x_decomp/matrix_norm_run.mojo `matrix_norms` (linalg.norm's). A matrix whose
    inverse does not exist (singular, or holding an infinity or NaN, which no column factors) gives NaN, and a NaN
    result is inf unless the matrix holds a NaN (numpy's rule). The field `cond` (float32: a scalar, or the stack's
    extents). The quotient and the product are single float32 operations on the host, the same on every column."""
    var shape = _a_shape(q)
    var nd = len(shape)
    var count = 1
    for axis in range(nd):  # small-loop(x's axes)
        count *= shape[axis]
    var last2 = 1
    for axis in range(max(nd - 2, 0), nd):  # small-loop(the last two axes)
        last2 *= shape[axis]
    if count == 0 and last2 == 0:
        raise Error("LinAlgError: cond is not defined on empty arrays")
    if nd < 2:
        raise Error("LinAlgError: " + String(nd) + "-dimensional array given. Array must be at least two-dimensional")
    var m = shape[nd - 2]
    var n = shape[nd - 1]
    var p_form = q[unsafe_offset=_I_P0]
    var pv = f[unsafe_offset=0]
    var by_svd = p_form == NORM_ORD_NONE or (p_form == NORM_ORD_NUMBER and (pv == 2.0 or pv == -2.0))
    if not by_svd:
        if m != n:
            raise Error("LinAlgError: Last 2 dimensions of the array must be square")
        if not matrix_ord_ok(p_form, pv):
            raise Error("ValueError: Invalid norm order for matrices.")
    if not a[unsafe_offset=_A_TABLE]:
        raise Error("RuntimeError: decomposition functions entry: no x_decomp table on this column")
    var call = _lent(a, q, False)
    if call.there != 0 and count > 0:
        return _cond_lent(call, a, q, by_svd, p_form, pv, m, n, _stack_items(shape), _batch_shape(shape))
    var xd = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TABLE])[unsafe_offset=0],
                      q[unsafe_offset=_I_WORD])
    var lin = _lin_table(a)
    var items = _stack_items(shape)
    var cells = m * n
    var k = min(m, n)
    var smallest_first = p_form == NORM_ORD_NUMBER and pv == -2.0
    var out = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var out_at = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    # the inverse's identity and words, the two norms and the NaN test's maximum: once per call
    var identity = _identity_words(0 if by_svd else n)
    var inverse = List[Float32](length=1 if by_svd else max(cells, 1), fill=Float32(0))
    var inverse_at = _F32P(unsafe_from_address=Int(inverse.unsafe_ptr()))
    var norms = List[Float32](length=2, fill=Float32(0))
    var norms_at = _F32P(unsafe_from_address=Int(norms.unsafe_ptr()))
    var largest = List[Float32](length=1, fill=Float32(0))
    var largest_at = _F32P(unsafe_from_address=Int(largest.unsafe_ptr()))
    var nan32 = bitcast[DType.float32](UInt32(0x7FC00000))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var x = a[unsafe_offset=_A_IN0] + item * cells * 4
        var r = Float32(0)
        if by_svd:
            var values = norm_svd_values(lin, x, m, n, List[Float32](length=k, fill=Float32(0)))
            r = values[k - 1] / values[0] if smallest_first else values[0] / values[k - 1]
        elif not _all_finite(x, cells):
            r = nan32  # numpy's inverse of such a matrix is NaN; no column factors it
        elif _inverse_into(a, q, x, n, Int(identity.unsafe_ptr()), inverse_at) != 0:
            r = nan32  # numpy's inv of a singular matrix (errors ignored): NaN
        else:
            matrix_norms(xd, lin, x, 1, n, n, p_form, pv, norms_at)
            matrix_norms(xd, lin, Int(inverse.unsafe_ptr()), 1, n, n, p_form, pv, norms_at.unsafe_offset(1))
            r = norms[0] * norms[1]
        if not (r == r):
            # numpy: a NaN becomes inf unless the matrix holds a NaN (the NaN-sticky maximum of |x| finds one)
            norm_reduce_into(xd, x, largest_at, 1, cells, 1, NORM_MAXABS, Float32(0))
            if largest[0] == largest[0]:
                r = bitcast[DType.float32](UInt32(0x7F800000))
        out_at[unsafe_offset=item] = r
    _ = len(identity)  # read and written through their addresses above (AGENTS.md part 6)
    _ = len(inverse)
    _ = len(norms)
    _ = len(largest)
    var fields = List[ResultArray]()
    fields.append(_shaped(String("cond"), MEMBER_F32, _batch_shape(shape), out^))
    return result_mint(-1, fields^)


# ---- A CALL GIVEN AN ARRAY WHERE IT LIES (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): the
# functions' own admission above, then these bodies in the place of the ones that read host words: the same kit operations
# on a matrix copied from where it lies (`DKit.lend`), the array answers made in device memory (`DKit.land`). det, slogdet
# and cond answer a few numbers per matrix that the host makes from the factor's diagonal, as on every call: host fields.


def _lent(a: _IntP, q: _IntP, second: Bool) raises -> LentCall:
    """The call's lent arrays: a at address 0 (its dtype word at int 50), with `second` b at address 1 (int 49)."""
    return _lent_call(a, q, lent_inputs(q[unsafe_offset=_I_DTYPE_A], q[unsafe_offset=_I_DTYPE_B] if second else 0, a[unsafe_offset=_A_IN0], a[unsafe_offset=_A_IN1]))


def _lent_call(a: _IntP, q: _IntP, there: Int) raises -> LentCall:
    """The record of a call whose arrays `there` names lie on the device (a bit each; 0: none)."""
    if not a[unsafe_offset=_A_TABLE]:
        raise Error("RuntimeError: decomposition functions entry: no x_decomp table on this column")
    return LentCall(there)


def _lent_matrix(call: LentCall, mut kit: DKit, a: _IntP, which: Int, item: Int, rows: Int, cols: Int) raises -> Int:
    """Matrix `item` of input `which` on the kit: copied from where it lies, or a host array's words sent up."""
    return _matrix_there(kit, a[unsafe_offset=_A_IN0 + which] + item * rows * cols * 4, rows, cols, call.lies(which))


def _matrix_there(mut kit: DKit, at: Int, rows: Int, cols: Int, lies: Bool) raises -> Int:
    """The rows x cols words at `at` as a device matrix of the kit: copied where they lie, or sent up from the host."""
    if lies:
        return kit.lend(at, rows, cols)
    var m = kit.borrow(at, rows, cols)
    if rows * cols > 0:
        _ = kit.device(m)
        kit.wrote_device(m)  # its words are the device's: every route takes the pair of device matrices
    return m


def _lent_part(mut kit: DKit, am: Int, assume: Int, lower: Bool) raises -> Int:
    """The device matrix that assume_a reads of the kit's matrix am: am itself where it reads every entry."""
    var n = kit.nrows(am)
    var whole = am
    var part = _part_of(assume, lower)
    if part != PART_WHOLE:
        whole = kit.device_output(n, n)
        _ = kit.xd(XD_DEV_PART, List[Int](), [kit.device(am), kit.matrices[whole].device, n, part], List[Float64]())
    return whole


def _lent_solve(
    mut kit: DKit, a: _IntP, whole: Int, bm: Int, assume: Int, transposed: Bool, tell: Bool, mut info: Int, mut rcond: Float64,
    inverts: Bool = False,
) raises -> Int:
    """`_solve_item` of device matrices, `whole` as `_lent_part` made it: x, and in `info` the singular diagonal's number (the Cholesky
    factor's status for 'pos'), 0 for a regular matrix. x means nothing when `info` is not 0. `tell`, `rcond` and `inverts` as there."""
    if assume == _ASSUME_POS:
        return chol_told_solve(kit, _lin_table(a), whole, bm, tell, info, rcond, inverts)
    return lu_told_solve(kit, whole, bm, transposed, tell, info, rcond, inverts)


def _lu_solve_there(
    call: LentCall, a: _IntP, q: _IntP, lu_at: Int, piv_at: Int, a_at: Int, b_at: Int, x_at: Int, n: Int, nrhs: Int,
    pair: Int, transposed: Bool,
) raises:
    """One system of lu_solve (lane w910): the factor, b and a refining pair's a from where they lie, the host's n pivots
    sent up (lu_solve checks them there), the solve `_lu_solve` runs on a device factor, x into the answer at `x_at`."""
    var kit = _kit(a, q)
    try:
        var l = _matrix_there(kit, lu_at, n, n, call.lies(0))
        var bm = _matrix_there(kit, b_at, n, nrhs, call.lies(1))
        var turns = kit.device_output(n, 1)
        var dp = kit.matrices[turns].device
        kit.dev_upload(dp, piv_at, n)  # n int32 words, moved as they are
        var dlu = kit.device(l)
        var da = dlu  # (read only by a refining solve)
        var refine = pair == DECOMP_FN_PAIR_QFIX and not transposed and (kit.flags(DK_HAS_QFIX_FLAGS) & 4) != 0
        if refine:
            var am = _matrix_there(kit, a_at, n, n, call.lies(2))
            da = kit.device(am)
        var x = ld_dev_lu_solve_pair_run(kit, da, dlu, dp, bm, refine, transposed)
        kit.land(x, x_at)
    finally:
        kit.close()


def _lu_factor_lent(
    mut call: LentCall, a: _IntP, q: _IntP, shape: List[Int], n: Int, items: Int, batch: List[Int]
) raises -> Int:
    """`_lu_factor`'s matrices (lane w910): each factored from where it lies, lu (and a refining pair's a) left on the device.
    The pivots, n small integers a matrix, and the singular diagonals are host fields, as lu_solve and the warning read
    them. The words are lu_factor's own: `DKit.lu` and the resident route run one launch sequence (`launch_lu`)."""
    var cells = n * n
    var finite = q[unsafe_offset=_I_P0] != 0 or call.finite(0, a[unsafe_offset=_A_IN0], items * cells)  # (check_finite tested it in `_lu_factor`)
    var fields = List[ResultArray]()
    var lu_at = call.make(fields, String("lu"), shape)
    var piv_words = List[UInt8](unsafe_uninit_length=max(items * n * 4, 8))
    var singular_words = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var piv_at = Int(piv_words.unsafe_ptr())
    var sing_at = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(singular_words.unsafe_ptr()))
    var refines = False
    var notices = List[String]()
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel inside its table)
        var kit = _kit(a, q)
        try:
            if item == 0:
                # the column's rule (`_lu_words`, `_lu_factor_one`): the resident route refines under LU_FAST_RESIDENT
                var sf = kit.flags(DK_HAS_S_FLAGS)
                var qf = kit.flags(DK_HAS_QFIX_FLAGS)
                var routed = ((sf & 4) != 0 and (qf & 4) != 0) or (sf & 8) != 0
                if routed and not finite:
                    raise Error("a: input must be finite; NaN/inf are unsupported")
                refines = (sf & 4) != 0 if routed else (qf & 4) != 0
            var am = kit.lend(a[unsafe_offset=_A_IN0] + item * cells * 4, n, n)
            var factor = kit.lu(am)
            kit.land(factor[0], lu_at + item * cells * 4)
            unsafe_memcpy(dest=_I32P(unsafe_from_address=piv_at + item * n * 4),
                          src=_I32P(unsafe_from_address=kit.iaddr(factor[1])), count=n)
            sing_at[unsafe_offset=item] = Int64(factor[2])
            if factor[2] != 0:
                notices.append(_singular_text(Int(factor[2])))
        finally:
            kit.close()
    var piv_shape = batch.copy()
    piv_shape.append(n)
    fields.append(_shaped(String("piv"), MEMBER_I32, piv_shape, piv_words^))
    fields.append(_shaped(String("singular"), MEMBER_I64, batch, singular_words^))
    var pair = DECOMP_FN_PAIR_QFIX if refines and len(notices) == 0 else DECOMP_FN_PAIR_PLAIN
    fields.append(_int_field(String("pair"), pair))
    if pair == DECOMP_FN_PAIR_QFIX:
        var kit = _kit(a, q)
        try:
            var whole = kit.lend(a[unsafe_offset=_A_IN0], items * n, n)
            kit.land(whole, call.make(fields, String("a"), shape))
        finally:
            kit.close()
    call.give(fields)
    if len(notices) > 0:
        var categories = List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_LINALG)
        result_notices_append(fields, notices, categories)
    return result_mint(-1, fields^)


def _lu_lent(
    mut call: LentCall, a: _IntP, q: _IntP, batch: List[Int], items: Int, m: Int, n: Int, permute: Bool, indices: Bool
) raises -> Int:
    """`_lu`'s matrices (lane w910): factored from where they lie, and p, l and u laid out in the RESULT's own device words."""
    var steps = min(m, n)
    var fields = List[ResultArray]()
    var p_at = 0
    if not permute:
        var p_core = List[Int](length=1 if indices else 2, fill=m)
        p_at = call.made.make(String("p"), MEMBER_I32 if indices else MEMBER_F32, _joined(batch, p_core),
                              items * m * (1 if indices else m) * 4, 0)
    var l_core: List[Int] = [m, steps]
    var u_core: List[Int] = [steps, n]
    var l_at = call.make(fields, String("l"), _joined(batch, l_core))
    var u_at = call.make(fields, String("u"), _joined(batch, u_core))
    if permute:
        p_at = l_at  # (no p is asked for: never written)
    var want = LUR_P_NONE if permute else (LUR_P_ROWS if indices else LUR_P_ONES)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if m == n:
            var each_p = 0 if permute else (m if indices else m * m)
            var kit = _kit(a, q)
            try:
                var made_lu = kit.device_output(n, n)
                var made_piv = kit.device_output(n, 1)
                var dlu = kit.matrices[made_lu].device
                var dp = kit.matrices[made_piv].device
                for item in range(items):  # driver-loop: over the stack's matrices (each is parallel on the device)
                    var cells = item * n * n * 4
                    var addresses: List[Int] = [a[unsafe_offset=_A_IN0] + cells, l_at + cells, u_at + cells, p_at + item * each_p * 4]
                    if ld_dev_lu_answers_run(kit, addresses, dlu, dp, n, permute, want, True) < 0:
                        raise Error("a: input must be finite; NaN/inf are unsupported")
            finally:
                kit.close()
        else:
            lur_lu_device(LurF32(unsafe_from_address=a[unsafe_offset=_A_IN0]), items, m, n, permute, want,
                          LurF32(unsafe_from_address=l_at), LurF32(unsafe_from_address=u_at),
                          LurF32(unsafe_from_address=p_at), True)
    call.give(fields)
    return result_mint(-1, fields^)


def _lent_identity(mut kit: DKit, n: Int) raises -> Int:
    """The n x n identity, made on the device: its pool id, which `kit` holds until it closes (another kit of the call
    names it by `add`, and frees nothing of it)."""
    var made = kit.device_output(n, n)
    var id = kit.matrices[made].device
    _ = kit.xd(XD_DEV_EYE, List[Int](), [id, n, n], List[Float64]())
    return id


def _slice_listed(mut slices: String, item: Int):
    if slices.byte_length() > 0:
        slices += ", "
    slices += String(item)


def _solve_lent(
    mut call: LentCall, a: _IntP, q: _IntP, finite: Bool, n: Int, nrhs: Int, a_scalar: Bool, total: Int, items: Int,
    out_batch: List[Int], a_batch: List[Int], b_batch: List[Int], out_shape: List[Int], assume: Int, lower: Bool,
    transposed: Bool,
) raises -> Int:
    """`_solve`'s systems. A one-element a is the one system a x = b with every word of b a right-hand side."""
    var fields = List[ResultArray]()
    var x_at = call.make(fields, String("x"), out_shape)
    var told = List[String]()
    if not finite:
        lent_fill(x_at, total, bitcast[DType.float32](UInt32(0x7FC00000)))
    else:
        var cols = total if a_scalar else nrhs
        var singular = String("")
        var at_once = not a_scalar and _stack_takes(assume, items, n)
        if at_once:
            var infos = List[Int](length=items, fill=0)
            var rconds = List[Float64](length=items, fill=1.0)
            lus_solve(a[unsafe_offset=_A_IN0], call.lies(0), a[unsafe_offset=_A_IN1], call.lies(1), x_at, True,
                      _item_indices(out_batch, a_batch), _item_indices(out_batch, b_batch), n, nrhs, _part_of(assume, lower), transposed,
                      False, infos, rconds, assume == _ASSUME_POS)
            for m in range(items):  # small-loop(the stack's systems)
                if infos[m] != 0:
                    _slice_listed(singular, m)
                else:
                    ill_conditioned_told(told, m, rconds[m])
        var a_of = List[Int](length=1, fill=0) if a_scalar else _item_indices(out_batch, a_batch)
        var b_of = List[Int](length=1, fill=0) if a_scalar else _item_indices(out_batch, b_batch)
        var shared = List[List[Int]]() if at_once else systems_by_matrix(a_of)
        var each = List[Int](length=len(a_of), fill=0)  # by system: the singular diagonal's number, and the condition number
        var rcond_of = List[Float64](length=len(a_of), fill=1.0)
        for g in range(len(shared)):  # driver-loop: over the stack's different matrices (each solve is parallel)
            var count = len(shared[g])
            var first = shared[g][0]
            var per = n * cols
            # (one matrix of several systems: factored once, its right-hand sides side by side, x_decomp/shared_sides.mojo)
            var beside_host = List[Float32]()
            var beside = List[DeviceBuffer[DType.float32]]()
            if count > 1:
                var places = List[Int](capacity=count)
                for k in range(count):  # small-loop(the matrix's systems)
                    places.append(b_of[shared[g][k]])
                beside.append(sides_room(count * per))  # (the right-hand sides where they lie there, then the answers)
                if call.lies(1):
                    sides_joined_there(a[unsafe_offset=_A_IN1], places, n, cols, beside[0])
                else:
                    beside_host = List[Float32](unsafe_uninit_length=count * per)
                    sides_joined(a[unsafe_offset=_A_IN1], places, n, cols, Int(beside_host.unsafe_ptr()))
            var kit = _kit(a, q)
            try:
                var am = _lent_matrix(call, kit, a, 0, a_of[first], n, n)
                var bm: Int
                if count == 1:
                    bm = _lent_matrix(call, kit, a, 1, b_of[first], n, cols)
                elif call.lies(1):
                    bm = _matrix_there(kit, Int(beside[0].unsafe_ptr()), n, count * cols, True)
                else:
                    bm = _matrix_there(kit, Int(beside_host.unsafe_ptr()), n, count * cols, False)
                var info = 0
                var rcond = 1.0
                var reads = _ASSUME_NONE if a_scalar else assume
                var whole = _lent_part(kit, am, reads, lower)
                var x = _lent_solve(kit, a, whole, bm, reads, transposed and not a_scalar, not a_scalar, info, rcond)
                if info == 0 and count == 1:
                    kit.land(x, x_at + first * per * 4)
                elif info == 0:
                    kit.land(x, Int(beside[0].unsafe_ptr()))
                    sides_parted_there(beside[0], shared[g], n, cols, x_at)
                for k in range(count):  # small-loop(the matrix's systems)
                    each[shared[g][k]] = info
                    rcond_of[shared[g][k]] = rcond
            finally:
                kit.close()
            _ = len(beside_host)  # read by the kit's upload
            _ = len(beside)
        for m in range(0 if at_once else len(a_of)):  # small-loop(the stack's systems, named in their order)
            if each[m] != 0:
                _slice_listed(singular, m)
            else:
                ill_conditioned_told(told, m, rcond_of[m])
        if singular.byte_length() > 0:
            if a_scalar:
                raise Error("LinAlgError: A singular matrix detected.")
            raise Error("LinAlgError: A singular matrix detected: slice(s) [" + singular + "] are singular.")
    call.give(fields)
    ill_conditioned_notice(fields, told)
    return result_mint(-1, fields^)


def _inv_lent(
    mut call: LentCall, a: _IntP, q: _IntP, finite: Bool, shape: List[Int], n: Int, count: Int, items: Int, assume: Int,
    lower: Bool,
) raises -> Int:
    """`_inv`'s matrices: each one's solve of the identity."""
    var fields = List[ResultArray]()
    var out_at = call.make(fields, String("ainv"), shape)
    var told = List[String]()
    if not finite:
        lent_fill(out_at, count, bitcast[DType.float32](UInt32(0x7FC00000)))
    elif _stack_takes(assume, items, n):
        var infos = List[Int](length=items, fill=0)
        var rconds = List[Float64](length=items, fill=1.0)
        var each = _counted(items)
        lus_solve(a[unsafe_offset=_A_IN0], call.lies(0), 0, False, out_at, True, each, each, n, n, _part_of(assume, lower), False, True, infos,
                  rconds, assume == _ASSUME_POS)
        if assume == _ASSUME_POS:
            _pos_refused(infos)
        var singular = String("")
        for item in range(items):  # small-loop(the stack's matrices)
            if infos[item] != 0:
                _slice_listed(singular, item)
            else:
                ill_conditioned_told(told, item, rconds[item])
        if singular.byte_length() > 0:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [" + singular + "] are singular.")
    else:
        var singular = String("")
        var holder = _kit(a, q)
        try:
            var identity_id = _lent_identity(holder, n)  # one for the stack: a solve reads its right side, and leaves it
            for item in range(items):  # driver-loop: over the stack's matrices (each solve is parallel in its table)
                var kit = _kit(a, q)
                try:
                    var am = _lent_matrix(call, kit, a, 0, item, n, n)
                    var identity = kit.add(-1, n, n, identity_id)
                    var info = 0
                    var rcond = 1.0  # (of the matrix that assume_a reads of a, by its factor)
                    var whole = _lent_part(kit, am, assume, lower)
                    var x = _lent_solve(kit, a, whole, identity, assume, False, True, info, rcond, True)
                    if info != 0 and assume == _ASSUME_POS:
                        raise Error("LinAlgError: " + String(info)
                                    + "-th leading minor of the array is not positive definite")
                    if info != 0:
                        _slice_listed(singular, item)
                    else:
                        kit.land(x, out_at + item * n * n * 4)
                        ill_conditioned_told(told, item, rcond)
                finally:
                    kit.close()
        finally:
            holder.close()
        if singular.byte_length() > 0:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [" + singular + "] are singular.")
    call.give(fields)
    ill_conditioned_notice(fields, told)
    return result_mint(-1, fields^)


def _lstsq_lent(
    mut call: LentCall, a: _IntP, q: _IntP, m: Int, nn: Int, nrhs: Int, b_vec: Bool, items: Int, out_batch: List[Int],
    a_batch: List[Int], b_batch: List[Int], rcond: Float64, pivoted: Bool,
) raises -> Int:
    """`_lstsq`'s systems; the ranks, integers, are a host field."""
    var fields = List[ResultArray]()
    var k = min(m, nn)
    var with_resid = m > nn and not pivoted
    var x_core: List[Int] = [nn]
    var r_core = List[Int]()
    if not b_vec:
        x_core.append(nrhs)
        r_core.append(nrhs)
    var x_at = call.make(fields, String("x"), _joined(out_batch, x_core))
    if not with_resid:
        r_core = [0]
    var r_at = call.make(fields, String("residuals"), _joined(out_batch, r_core))
    fields.append(_shaped(String("rank"), MEMBER_I64, out_batch, List[UInt8](length=max(items * 8, 8), fill=UInt8(0))))
    var rank_at = MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=Int(fields[len(fields) - 1].data.unsafe_ptr()))
    var s_core: List[Int] = [k]
    var s_at = 0
    if not pivoted:
        s_at = call.make(fields, String("s"), _joined(out_batch, s_core))
    var xd = _lin_entry(a, q)
    var capabilities = _lin_capabilities(xd) if pivoted else 0  # (once a call, not once a matrix)
    for item in range(items):  # driver-loop: over the broadcast stack's matrices (each solve is parallel in its table)
        var ai = _item_index(item, out_batch, a_batch)
        var bi = _item_index(item, out_batch, b_batch)
        if pivoted:
            var kit = LinKit(xd, capabilities)
            try:
                var a_at = a[unsafe_offset=_A_IN0] + ai * m * nn * 4
                var b_at = a[unsafe_offset=_A_IN1] + bi * m * nrhs * 4
                var am = kit.lend(a_at, m, nn) if call.lies(0) else kit.borrow(a_at, m, nn)
                var bm = kit.lend(b_at, m, nrhs) if call.lies(1) else kit.borrow(b_at, m, nrhs)
                var order = kit.pivot_order(am)
                var rank = 0
                var x = lstsq_pivoted_on(kit, am, bm, order, m, nn, nrhs, Float32(rcond), rank)
                kit.land(x, x_at + item * nn * nrhs * 4)
                rank_at[unsafe_offset=item] = Int64(rank)
            finally:
                kit.close()
        else:
            var kit = _kit(a, q)
            try:
                var am = _lent_matrix(call, kit, a, 0, ai, m, nn)
                var bm = _lent_matrix(call, kit, a, 1, bi, m, nrhs)
                var solved = ld_lstsq_run(kit, am, bm, rcond)
                kit.land(solved.x, x_at + item * nn * nrhs * 4)
                kit.land(solved.s, s_at + item * k * 4)
                rank_at[unsafe_offset=item] = Int64(solved.rank)
                if with_resid and nrhs > 0:
                    if solved.resid >= 0:
                        kit.land(solved.resid, r_at + item * nrhs * 4)
                    else:
                        # SciPy: "LAPACK makes no promises about residuals for non full-column rank, set to NaN"
                        lent_fill(r_at + item * nrhs * 4, nrhs, bitcast[DType.float32](UInt32(0x7FC00000)))
            finally:
                kit.close()
    call.give(fields)
    return result_mint(-1, fields^)


def _lin_entry(a: _IntP, q: _IntP) -> EntryRef:
    """The entry a LinKit of this call runs on (`_lent_call` has seen the table)."""
    return EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=_A_TABLE])[unsafe_offset=0], q[unsafe_offset=_I_WORD])


def _lin_capabilities(xd: EntryRef) raises -> Int:
    """Its capability word, asked once a call: a stack makes a kit a matrix of it."""
    return entry_ref_call(xd, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())


def _det_lent(
    mut call: LentCall, a: _IntP, q: _IntP, finite: Bool, n: Int, items: Int, batch: List[Int]
) raises -> Int:
    """`_det`'s matrices: the factor stays on the device, its diagonal (n words) comes to the host for the float64 product."""
    var out = List[UInt8](unsafe_uninit_length=max(items * 8, 8))
    var out_at = _F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        if not finite:
            out_at[unsafe_offset=item] = bitcast[DType.float64](UInt64(0x7FF8000000000000))
            continue
        var kit = _kit(a, q)
        try:
            var am = _lent_matrix(call, kit, a, 0, item, n, n)
            var factor = kit.lu(am)
            var diagonal = kit.strided(factor[0], n, n + 1, 0)
            var words = kit.ptr(diagonal)
            var product = Float64(1)
            for i in range(n):  # small-loop(U's diagonal, n words, once per matrix)
                product = identical_mul64(product, Float64(words[unsafe_offset=i]))
            out_at[unsafe_offset=item] = -product if (_pivot_flips(kit.istores[factor[1]].words, n) & 1) != 0 else product
        finally:
            kit.close()
    var fields = List[ResultArray]()
    fields.append(_shaped(String("det"), MEMBER_F64, batch, out^))
    call.give(fields)
    return result_mint(-1, fields^)


def _slogdet_lent(
    mut call: LentCall, a: _IntP, q: _IntP, finite: Bool, n: Int, items: Int, batch: List[Int], fast: Bool
) raises -> Int:
    """`_slogdet`'s matrices: the factor and the logarithms' sum on the device, the diagonal's n words and one sum down."""
    var signs = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var logs = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var sign_at = _F32P(unsafe_from_address=Int(signs.unsafe_ptr()))
    var log_at = _F32P(unsafe_from_address=Int(logs.unsafe_ptr()))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        if not finite:
            sign_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0x7FC00000))
            log_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0x7FC00000))
            continue
        var kit = _kit(a, q)
        try:
            var am = _lent_matrix(call, kit, a, 0, item, n, n)
            var factor = kit.lu(am)
            if factor[2] != 0:
                sign_at[unsafe_offset=item] = Float32(0)
                log_at[unsafe_offset=item] = bitcast[DType.float32](UInt32(0xFF800000))  # -inf
            else:
                var diagonal = kit.strided(factor[0], n, n + 1, 0)
                var absolute = kit.ew(DK_ABS, diagonal)
                var logged = kit.ew(DK_LOGS, absolute, scalar=_LOGDET_FLOOR)
                var rows_summed = kit.rowsum(logged)
                var total = kit.colsum(rows_summed)
                log_at[unsafe_offset=item] = Float32(kit.word(total))
                var negative = _pivot_flips(kit.istores[factor[1]].words, n)
                var words = kit.ptr(diagonal)
                for i in range(n):  # small-loop(U's diagonal signs, n words, once per matrix)
                    if words[unsafe_offset=i] < Float32(0):
                        negative += 1
                sign_at[unsafe_offset=item] = Float32(-1) if (negative & 1) != 0 else Float32(1)
        finally:
            kit.close()
    var fields = _logdet_fields(signs^, logs^, items, batch, fast)
    call.give(fields)
    return result_mint(-1, fields^)


def _cond_lent(
    mut call: LentCall, a: _IntP, q: _IntP, by_svd: Bool, p_form: Int, pv: Float64, m: Int, n: Int, items: Int,
    batch: List[Int],
) raises -> Int:
    """`_cond`'s matrices: the singular values, or the inverse and both norms, on the device; the quotient or the product is
    the host's one float32 operation."""
    var smallest_first = p_form == NORM_ORD_NUMBER and pv == -2.0
    var out = List[UInt8](unsafe_uninit_length=max(items * 4, 8))
    var out_at = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
    var nan32 = bitcast[DType.float32](UInt32(0x7FC00000))
    var xd = _lin_entry(a, q)
    var capabilities = _lin_capabilities(xd)  # (once a call, not once a matrix)
    var holder = _kit(a, q)
    try:
        # one identity for the stack, as in `_inv_lent`; the singular values need none
        var identity_id = -1 if by_svd else _lent_identity(holder, n)
        for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
            var kit = LinKit(xd, capabilities)
            try:
                var x = kit.lend(a[unsafe_offset=_A_IN0] + item * m * n * 4, m, n)
                var r = nan32  # numpy's inverse of a singular matrix (errors ignored), or of one no column factors: NaN
                if by_svd:
                    var values = kit.svdvals(x)
                    var words = kit.ptr(values)
                    var last = min(m, n) - 1
                    r = words[unsafe_offset=last] / words[unsafe_offset=0] if smallest_first else words[unsafe_offset=0] / words[unsafe_offset=last]
                elif kit.finite(x):
                    var solver = _kit(a, q)
                    try:
                        var am = solver.borrow_device(kit.device(x), n, n)  # the kit's copy, read in place and never written
                        var identity = solver.add(-1, n, n, identity_id)
                        var info = 0
                        var none = 1.0
                        var solved = _lent_solve(solver, a, am, identity, _ASSUME_NONE, False, False, info, none)
                        if info == 0:
                            var inverse = kit.add(-1, n, n, solver.device(solved))
                            var first = matrix_norms_there(kit, x, 1, n, n, p_form, pv)
                            var second = matrix_norms_there(kit, inverse, 1, n, n, p_form, pv)
                            r = kit.word(first) * kit.word(second)
                    finally:
                        solver.close()
                if not (r == r):
                    # numpy: a NaN becomes inf unless the matrix holds a NaN (the NaN-sticky maximum of |x| finds one)
                    var top = kit.norm(x, 1, m * n, 1, NORM_MAXABS)
                    var largest = kit.word(top)
                    if largest == largest:
                        r = bitcast[DType.float32](UInt32(0x7F800000))
                out_at[unsafe_offset=item] = r
            finally:
                kit.close()
    finally:
        holder.close()
    var fields = List[ResultArray]()
    fields.append(_shaped(String("cond"), MEMBER_F32, batch, out^))
    call.give(fields)
    return result_mint(-1, fields^)


def decomp_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != DECOMP_FN_ADDRESSES or np != DECOMP_FN_INTS or nf != DECOMP_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: decomposition functions entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var word: Int
        if operation == DECOMP_FN_OP_LU_FACTOR:
            word = _lu_factor(a, q)
        elif operation == DECOMP_FN_OP_LU_SOLVE:
            word = _lu_solve(a, q, f)
        elif operation == DECOMP_FN_OP_SOLVE:
            word = _solve(a, q)
        elif operation == DECOMP_FN_OP_LSTSQ:
            word = _lstsq(a, q, f)
        elif operation == DECOMP_FN_OP_RANDOMIZED_SVD:
            word = _randomized_svd(a, q)
        elif operation == DECOMP_FN_OP_SPARSE_ENCODE:
            word = _sparse_encode(a, q, f)
        elif operation == DECOMP_FN_OP_JL_MIN_DIM:
            word = _jl_min_dim(a, f)
        elif operation == DECOMP_FN_OP_INV:
            word = _inv(a, q)
        elif operation == DECOMP_FN_OP_DET:
            word = _det(a, q)
        elif operation == DECOMP_FN_OP_SLOGDET:
            word = _slogdet(a, q)
        elif operation == DECOMP_FN_OP_COND:
            word = _cond(a, q, f)
        elif operation == DECOMP_FN_OP_LU:
            word = _lu(a, q)
        elif operation == DECOMP_FN_OP_FAST_LOGDET:
            word = _slogdet(a, q, True)
        elif operation == DECOMP_FN_OP_RANGE_FINDER:
            word = _range_finder(a, q)
        else:
            raise Error("RuntimeError: unknown decomposition function operation " + String(operation))
        _IntP(unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
