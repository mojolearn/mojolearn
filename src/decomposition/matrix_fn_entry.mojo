# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF linalg's MATRIX FUNCTIONS, MATRIX EQUATIONS AND COMPOSED FACTORIZATIONS (lane w746, 2026-12-23): the
table "mojolearn.linalg.matrix.v1", one Python-free `NativeDescriptorCall` per column (`linalg_matrix_fn_v1[DEVICE]`:
DEVICE False the host column, True this library's GPU). core/schema/functions/linalg_matrix.json describes the public
functions over the operations below; the work is decomposition/matfun_run.mojo's, mateq_run.mojo's, factor_fn_run.mojo's,
ldl_run.mojo's, toeplitz_fourier.mojo's and qz_run.mojo's.

THE REQUEST is the linalg table's own layout (gemm/linalg_fn_entry.mojo THE REQUEST: LINALG_FN_ADDRESSES, LINALG_FN_INTS,
LINALG_FN_FLOATS and the three companion entries of its route row), so its helpers (the kit, the shapes, the stacks'
broadcast, the fields) are called, not copied. Every array is float32, cast once by the call; ints 0 .. 7 and the floats
are the operation's, as its function below names them.
THE RESULT: a RESULT this entry mints, with the call's warnings.

SciPy 1.18.1's order of checks and its words are kept (scipy/linalg/_matfuncs.py, _matfuncs_inv_ssq.py, _expm_frechet.py,
_solvers.py, _decomp_qz.py, _decomp_schur.py, _decomp_qr.py, _decomp_ldl.py, _decomp_cossin.py, _decomp_svd.py,
_sketches.py, _basic.py, _decomp.py); a stack is SciPy's `_apply_over_batch`.

AN ARRAY LENT ON THE DEVICE (lanes w924, w924a, w990): every operation reads a float32 or complex64 one where it lies and
leaves its matrices there. Angles, ranks, condition numbers, error estimates, column orders and a banded problem's complex
eigenvalues are host fields, made of words the host has read.

CARE: once per call outside the loops over a stack. No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy
from checks.numerics import identical_cos, identical_sin
from core.device_lent import LentAnswers
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FN_C64, FN_F32, FN_I64, FnResult, fn_lent
from core.member_dtypes import MEMBER_I32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.result_array import ResultArray, ResultNesting, result_notices_append
from core.result_words import result_bytes
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.tensor_view import shape_text
from decomposition.eig_general_cells import GE_EPS
from decomposition.eig_general_run import GeRun
from decomposition.factor_fn_run import (
    CosSin, fx_cossin, fx_pinvh, fx_qr_multiply, fx_rq, fx_sizes, fx_subspace_angles,
)
from decomposition.ldl_run import LdI64Ptr, ld_run, sk_apply
from decomposition.mateq_run import (
    RiccatiInput, me_is_singular, me_is_symmetric, me_lyapunov_bilinear, me_lyapunov_direct, me_pair_is_hermitian,
    me_pair_is_singular, me_pair_lyapunov_bilinear, me_pair_lyapunov_direct, me_pair_riccati, me_riccati, me_sylvester,
)
from decomposition.cplx_eigh_run import CxVectors, cx_eigh
from decomposition.cplx_factor_run import (
    fc_columns, fc_cossin, fc_pinvh, fc_qr_multiply, fc_rq, fc_subspace_angles,
)
from decomposition.cplx_ldl_run import lc_run
from decomposition.cplx_run import CxForm, cx_form
from decomposition.matfun_run import (
    ExpWords, MF_EVEN, MF_ODD, MF_QUOTIENT, MfNotes, mf_cos_sin, mf_cosh_sinh, mf_estimate, mf_frechet, mf_frechet_sps,
    mf_kronecker_norm, mf_log, mf_pair_even_odd, mf_pair_most, mf_pair_quotient, mf_power, mf_sign, mf_sqrt,
)
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, MxOut, StackOut, mx_above, mx_address, mx_at, mx_beside, mx_end, mx_field as mx_stack_field,
    mx_from_real, mx_gathered, mx_joined, mx_keep, mx_lend, mx_load, mx_mul, mx_on, mx_operand, mx_pairs, mx_pairs_on,
    mx_real_put, mx_schur_of,
)
from decomposition.qz_form_run import GF_AA, GF_ALPHA, GF_BB, GF_BETA, GF_Q, GF_SDIM, GF_Z, gf_fields
from decomposition.qz_run import gq_run_device, gq_run_host
from decomposition.toeplitz_fourier import tf_circulant, tf_pair_product, tf_product
from decomposition.tri_wave_run import Planar
from decomposition.tridiag_fn_run import TD_CTX_SLOT, td_answer
from gemm.linalg_fn_entry import (
    LINALG_FN_CALL, _lent_call,
    LINALG_FN_ADDRESSES, LINALG_FN_COUNT, LINALG_FN_DTYPE0, LINALG_FN_FLOATS, LINALG_FN_IN0, LINALG_FN_INTS,
    LINALG_FN_OUT0, LINALG_FN_OWN_WORDS, LINALG_FN_RESULTS, LINALG_FN_SHAPE0, linalg_fn_count,
    linalg_fn_expm_into, linalg_fn_expm_there,
    linalg_fn_expm_pairs_into, linalg_fn_expm_pairs_there, _expm_pairs_there, linalg_fn_field, linalg_fn_given, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape,
    linalg_order_bytes,
    _batch_items, _batch_of, _bcast_index, _broadcast_batch, _eigh, _finite_or_refuse as _finite_f32_or_refuse,
    _finite_words, _items_of, _kit, _permute_axes, _results, _EIGH_A_INDEX,
    _EIGH_A_VALUE, _EIGH_Q_CHECK_FINITE, _EIGH_Q_INDEX, _EIGH_Q_INDEX_EXACT, _EIGH_Q_LOWER, _EIGH_Q_TYPE, _EIGH_Q_VALUE,
    _EIGH_Q_VALUES_ONLY, _EIGH_Q_VALUE_COUNT,
)
from x_decomp.cells import F32Ptr
from core.lent_call import LentCall, lent_fill
from x_decomp.linalg_ops_kit_run import OP_ADD, OP_MUL
from x_decomp.matrix_norm_run import norm_reduce_into
from x_decomp.norm_cell import NORM_SUMSQ

comptime MX_ABI = "mojolearn.linalg.matrix.v1"
comptime MX_OPERATION_COUNT = 32
comptime MX_OPERATIONS = "0 sqrtm -;1 logm -;2 signm -;3 fractional_matrix_power -;4 cosm -;5 sinm -;6 tanm -;7 coshm -;8 sinhm -;9 tanhm -;10 funm -;11 expm_frechet -;12 expm_cond -;13 solve_sylvester -;14 solve_continuous_lyapunov -;15 solve_discrete_lyapunov -;16 solve_continuous_are -;17 solve_discrete_are -;18 qz -;19 ordqz -;20 rsf2csf -;21 qr_multiply -;22 rq -;23 pinvh -;24 subspace_angles -;25 cossin -;26 ldl -;27 clarkson_woodruff_transform -;28 eig_banded -;29 eigvals_banded -;30 matmul_toeplitz -;31 solve_circulant -"

comptime MX_SQRTM = 0
comptime MX_LOGM = 1
comptime MX_SIGNM = 2
comptime MX_POWER = 3
comptime MX_COSM = 4
comptime MX_SINM = 5
comptime MX_TANM = 6
comptime MX_COSHM = 7
comptime MX_SINHM = 8
comptime MX_TANHM = 9
comptime MX_FUNM = 10
comptime MX_FRECHET = 11
comptime MX_EXPM_COND = 12
comptime MX_SYLVESTER = 13
comptime MX_LYAPUNOV = 14
comptime MX_DISCRETE_LYAPUNOV = 15
comptime MX_CARE = 16
comptime MX_DARE = 17
comptime MX_QZ = 18
comptime MX_ORDQZ = 19
comptime MX_RSF2CSF = 20
comptime MX_QR_MULTIPLY = 21
comptime MX_RQ = 22
comptime MX_PINVH = 23
comptime MX_ANGLES = 24
comptime MX_COSSIN = 25
comptime MX_LDL = 26
comptime MX_SKETCH = 27
comptime MX_EIG_BANDED = 28
comptime MX_EIGVALS_BANDED = 29
comptime MX_TOEPLITZ = 30
comptime MX_CIRCULANT = 31

#: funm's functions, the codes of its `func` words
comptime FM_EXP = 0
comptime FM_LOG = 1
comptime FM_SQRT = 2
comptime FM_SIN = 3
comptime FM_COS = 4
comptime FM_SINH = 5
comptime FM_COSH = 6
comptime FM_TANH = 7

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]


# ---------------------------------------------------------------- small helpers


def _name_of(operation: Int) -> String:
    """The public name of an operation of `_matrix_function` (its field's name too)."""
    var names: List[String] = [
        String("sqrtm"), String("logm"), String("signm"), String("fractional_matrix_power"), String("cosm"),
        String("sinm"), String("tanm"), String("coshm"), String("sinhm"), String("tanhm"), String("funm"),
    ]
    return names[operation].copy()


def _f32_field(a: MxIntPtr, var name: String, shape: List[Int], words: List[Float32]) raises:
    var count = linalg_fn_count(shape)
    var data = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    if count > 0:
        unsafe_memcpy(dest=MxF32Ptr(unsafe_from_address=Int(data.unsafe_ptr())), src=mx_at(words), count=count)
    linalg_fn_field(a, name^, FN_F32, shape, data^)


def _joined(batch: List[Int], core: List[Int]) -> List[Int]:
    var out = batch.copy()
    out.extend(core.copy())
    return out^


def _core2(shape: List[Int]) -> List[Int]:
    """np.atleast_2d."""
    if len(shape) >= 2:
        return shape.copy()
    var out: List[Int] = [1, shape[0] if len(shape) == 1 else 1]
    return out^


#: This entry's own word in the call's copy of the addresses (an output slot this table does not use): 1 when the arrays of
#: the call are complex64 (`_complex_operands`)
comptime MX_A_COMPLEX = LINALG_FN_OUT0


@always_inline
def _is_complex(a: MxIntPtr) -> Bool:
    return a[unsafe_offset=MX_A_COMPLEX] != 0


# PAIRS of the functions below: the call's arrays are complex64. It is chosen once per call, by the entry, so a real call's
# loops hold no test of it.


@always_inline
def _word[PAIRS: Bool]() -> Int:
    """The bytes of a word of the call's arrays: a float32 or a complex64 one."""
    return 8 if PAIRS else 4


def _item_at[PAIRS: Bool](a: MxIntPtr, which: Int, item: Int, out_batch: List[Int], batch: List[Int], cells: Int) -> Int:
    """The address of input `which`'s matrix for the output's stack item."""
    return a[unsafe_offset=LINALG_FN_IN0 + which] + _bcast_index(item, out_batch, batch) * cells * _word[PAIRS]()


def _finite_or_refuse(a: MxIntPtr, which: Int, count: Int) raises:
    """SciPy's check_finite of input `which`, `count` words."""
    _finite_f32_or_refuse(a, which, 2 * count if _is_complex(a) else count)


def mx_field(a: MxIntPtr, var name: String, batch: List[Int], rows: Int, cols: Int, parts: List[Planar]) raises:
    """The field of a stack's answers: complex64 when the call's arrays are, or when one of them is."""
    mx_stack_field(a, name^, batch, rows, cols, parts, _is_complex(a))


def _own_field(a: MxIntPtr, var name: String, shape: List[Int], words: List[Float32]) raises:
    """The field of words that are already the answer: float32, or (re, im) pairs for complex arrays."""
    if not _is_complex(a):
        _f32_field(a, name^, shape, words)
        return
    linalg_fn_field(a, name^, FN_C64, shape, result_bytes(words.unsafe_ptr(), 2 * linalg_fn_count(shape)))


@always_inline
def _is_pairs(q: MxIntPtr, which: Int) -> Bool:
    """Input `which` is complex64, wherever it lies."""
    return (q[unsafe_offset=LINALG_FN_DTYPE0 + which] & ~DEVICE_ARRAY_BIT) == FN_C64


def _find_complex(a: MxIntPtr, q: MxIntPtr) -> Bool:
    """Whether an array of the call is complex64; MX_A_COMPLEX says so to the functions below. Every other array is then
    widened to complex64 words of the call's own, as numpy's promotion does before SciPy factors anything."""
    var found = False
    for k in range(6):  # small-loop(the six inputs)
        if linalg_fn_given(a, k) and _is_pairs(q, k):
            found = True
    a[unsafe_offset=MX_A_COMPLEX] = 1 if found else 0
    return found


def _complex_operands(a: MxIntPtr, q: MxIntPtr, mut held: List[List[Float32]]) raises:
    """The real arrays of a complex call widened to words that `held` keeps."""
    for k in range(6):  # small-loop(the six inputs)
        if not linalg_fn_given(a, k) or _is_pairs(q, k):
            continue
        var count = linalg_fn_count(linalg_fn_shape(a, k))
        if count > 0:
            held.append(mx_joined(a, mx_load(a, a[unsafe_offset=LINALG_FN_IN0 + k], count, 1, False)))
            a[unsafe_offset=LINALG_FN_IN0 + k] = Int(held[len(held) - 1].unsafe_ptr())


def _complex_there(a: MxIntPtr, q: MxIntPtr, there: Int) raises -> Int:
    """`_complex_operands` of a call lent an array on the device: EVERY array of the call is then complex64 words there (its
    own, or words the call holds: a real one widened by the kit, a host one sent up), so the runs ask one question of all
    of them. The new mask of `_lent_mask`."""
    var mask = 0
    for k in range(6):  # small-loop(the six inputs)
        if not linalg_fn_given(a, k):
            continue
        var count = linalg_fn_count(linalg_fn_shape(a, k))
        if count == 0:
            continue
        mask |= 1 << k
        var lies = (there >> k) & 1 != 0
        if lies and _is_pairs(q, k):
            continue
        var at = a[unsafe_offset=LINALG_FN_IN0 + k]
        var to = _lent_call(a)[].made.room(2 * count)
        var kit = _kit(a)
        try:
            if _is_pairs(q, k):
                kit.land(kit.borrow(at, count, 2), to)
            else:
                var re = mx_on(kit, at, count, 1, lies)
                var im = kit.zeros(count, 1)
                kit.land(kit.hstack2(re, im), to)
        finally:
            kit.close()
        a[unsafe_offset=LINALG_FN_IN0 + k] = to
    return mask


# ---------------------------------------------------------------- an array lent on the device (lane w924)
#
# The mechanism is the linear algebra's (core/lent_call.mojo): the call's `LentCall`, whose address is this call's word
# LINALG_FN_CALL, tests an input where it lies (`_finite_or_refuse`) and makes the float32 and complex64 fields in device
# memory. Every operation of the table reads its arrays there (lanes w924a, w990), and between its steps a matrix stays on the
# device (decomposition/planar_kit.mojo). In a complex call all the arrays lie there or none does (`_complex_there`).


def _lent_mask(a: MxIntPtr, q: MxIntPtr) -> Int:
    """Which of the six inputs lie on the device, input k at bit k (core/lent_call.mojo `lent_inputs`, of six). A call given
    host arrays pays five ORs and one bit test; an array of no element has no address and is never read."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return 0
    if not on_device(q[unsafe_offset=LINALG_FN_DTYPE0] | q[unsafe_offset=LINALG_FN_DTYPE0 + 1] | q[unsafe_offset=LINALG_FN_DTYPE0 + 2] | q[unsafe_offset=LINALG_FN_DTYPE0 + 3]
                     | q[unsafe_offset=LINALG_FN_DTYPE0 + 4] | q[unsafe_offset=LINALG_FN_DTYPE0 + 5]):
        return 0
    var mask = 0
    for k in range(6):  # small-loop(the six inputs)
        if on_device(q[unsafe_offset=LINALG_FN_DTYPE0 + k]) and a[unsafe_offset=LINALG_FN_IN0 + k] != 0:
            mask |= 1 << k
    return mask


@always_inline
def _stays(a: MxIntPtr) -> Bool:
    """The call was lent an array on the device, so its arrays are answered there."""
    return a[unsafe_offset=LINALG_FN_CALL] != 0


@always_inline
def _there(a: MxIntPtr) -> Int:
    """Which inputs lie on the device, input k at bit k; 0 for a call given host arrays."""
    return _lent_call(a)[].there if a[unsafe_offset=LINALG_FN_CALL] != 0 else 0


@always_inline
def _lies(a: MxIntPtr, which: Int) -> Bool:
    """Input `which` lies on the device."""
    return a[unsafe_offset=LINALG_FN_CALL] != 0 and _lent_call(a)[].lies(which)


def _made_there(a: MxIntPtr, var name: String, shape: List[Int], written: Bool) raises -> Int:
    """The float32 field `name` in device memory: its address (0: it has no element). `written` False: zeros, for an answer
    that no launch writes."""
    var results = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=LINALG_FN_RESULTS])
    var at = _lent_call(a)[].make(results[], name^, shape)
    if at != 0 and not written:
        lent_fill(at, linalg_fn_count(shape), Float32(0.0))
    return at


@always_inline
def _word_at(at: Int, words: Int) -> Int:
    """Word `words` of the field at `at`; 0 without one."""
    return at + 4 * words if at != 0 else 0


def _pairs_made(a: MxIntPtr, var name: String, shape: List[Int]) raises -> Int:
    """The complex64 field `name`, of an element or more, in device memory: its address; the run writes every word."""
    return _lent_call(a)[].made.make(name^, FN_C64, shape, 8 * linalg_fn_count(shape), len(_results(a)[]))


# ---------------------------------------------------------------- the functions of one matrix


def _matrix_function[DEVICE: Bool, PAIRS: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut notes: MfNotes) raises:
    """sqrtm .. tanhm, funm (int 0 the function, 1 disp) and fractional_matrix_power (float 0 the power). One field, A's
    shape."""
    var shape = linalg_fn_shape(a, 0)
    var name = _name_of(operation)
    if operation == MX_SQRTM:
        if linalg_fn_count(shape) == 1 and len(shape) < 2:
            shape = [1, 1]
        if len(shape) < 2:
            raise Error("LinAlgError: The input array must be at least two-dimensional")
        if shape[len(shape) - 1] != shape[len(shape) - 2]:
            raise Error("LinAlgError: Last 2 dimensions of the array must be square")
    var batch = _batch_of(shape, 2)
    var items = _items_of(batch) if operation == MX_SQRTM else _batch_items(name, len(batch) > 0, batch)
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        if operation == MX_LOGM:
            raise Error("ValueError: expected a square matrix")
        raise Error("ValueError: expected square array_like input")
    _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if operation == MX_POWER and not (abs(f[unsafe_offset=0]) < Float64(2147483648.0)):
        raise Error("ValueError: mojolearn.linalg.fractional_matrix_power: t must be finite and below 2**31 in magnitude, "
            + "got " + String(f[unsafe_offset=0]))
    var n = shape[len(shape) - 1]
    var cells = n * n
    var parts = List[Planar]()
    if cells * items == 0:
        mx_field(a, name^, batch, n, n, parts)
        return
    var src = a[unsafe_offset=LINALG_FN_IN0]
    var there = _lies(a, 0)
    var kind = operation
    if operation == MX_FUNM:
        var kinds: List[Int] = [-1, MX_LOGM, MX_SQRTM, MX_SINM, MX_COSM, MX_SINHM, MX_COSHM, MX_TANHM]
        kind = kinds[q[unsafe_offset=0]]
    if kind < 0:
        comptime if PAIRS:
            comptime if DEVICE:
                if there:
                    linalg_fn_expm_pairs_there(a, src, _pairs_made(a, name^, shape), items, n)
                    return
            var pairs = List[Float32](length=2 * items * cells, fill=Float32(0.0))
            linalg_fn_expm_pairs_into(a, src, pairs, items, n)
            _own_field(a, name^, shape, pairs)
        else:
            comptime if DEVICE:
                if there:
                    linalg_fn_expm_there(a, src, _made_there(a, name^, shape, True), items, n)
                    return
            var dst = List[Float32](length=items * cells, fill=Float32(0.0))
            linalg_fn_expm_into(a, src, dst, items, n)
            _f32_field(a, name^, shape, dst)
        return
    if kind <= MX_POWER:
        for k in range(items):  # driver-loop: over the stack's matrices (each is spread over the column)
            var at = src + k * cells * _word[PAIRS]()
            if kind == MX_SQRTM:
                parts.append(mf_sqrt[DEVICE, PAIRS](a, at, there, n, notes))
            elif kind == MX_LOGM:
                parts.append(mf_log[DEVICE, PAIRS](a, at, there, n, notes))
            elif kind == MX_SIGNM:
                parts.append(mf_sign[DEVICE, PAIRS](a, at, there, n))
            else:
                parts.append(mf_power[DEVICE, PAIRS](a, at, there, n, f[unsafe_offset=0]))
        mx_field(a, name^, batch, n, n, parts)
        return
    var circular = kind == MX_COSM or kind == MX_SINM or kind == MX_TANM
    var want = MF_QUOTIENT
    if kind == MX_COSM or kind == MX_COSHM:
        want = MF_EVEN
    elif kind == MX_SINM or kind == MX_SINHM:
        want = MF_ODD
    comptime if PAIRS:
        var cosines = List[Planar]()
        var sines = List[Planar]()
        var most = mf_pair_most(n)
        if want == MF_QUOTIENT:
            for first in range(0, items, most):  # driver-loop: over the parts of a stack of more than 2^23 rows (one, else)
                mf_pair_even_odd(a, src + 8 * first * cells, there, min(most, items - first), n, circular, want, 0, False,
                                 cosines, sines)
            mf_pair_quotient(a, cosines, sines, parts)
            mx_field(a, name^, batch, n, n, parts)
            return
        # one field of pairs for the stack, written by the kit where it is
        var dst = StackOut(a, name^, shape, True)
        for first in range(0, items, most):  # driver-loop: over the parts of a stack of more than 2^23 rows (one, else)
            mf_pair_even_odd(a, src + 8 * first * cells, there, min(most, items - first), n, circular, want,
                             dst.at + 8 * first * cells, dst.there, cosines, sines)
        dst.end(a)
    else:
        # one field for the stack, written by the kit where it is
        var dst = StackOut(a, name^, shape)
        if circular:
            mf_cos_sin(a, src, there, items, n, want, dst)
        else:
            mf_cosh_sinh(a, src, there, items, n, want, dst)
        dst.end(a)


def _estimates[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr) raises:
    """funm's second answer with disp=False: one error estimate per matrix (the shape admitted by `_matrix_function`)."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var n = shape[len(shape) - 1]
    var items = _items_of(batch)
    var words = List[Float32](length=max(items, 1), fill=GE_EPS)
    for k in range(items if n > 0 else 0):  # driver-loop: over the stack's matrices
        words[k] = mf_estimate[DEVICE, PAIRS](a, a[unsafe_offset=LINALG_FN_IN0] + k * n * n * _word[PAIRS](), _lies(a, 0), n)
    _f32_field(a, String("errest"), batch, words)


def _frechet[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """expm_frechet (arrays A, E): ints 0 method (0 None or 'SPS', 1 'blockEnlarge'), 1 compute_expm, 2 check_finite."""
    var sa = linalg_fn_shape(a, 0)
    var se = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(sa, 2)
    var e_batch = _batch_of(se, 2)
    var batch = _broadcast_batch(a_batch, e_batch)
    var items = _batch_items(String("expm_frechet"), len(a_batch) > 0 or len(e_batch) > 0, batch)
    if q[unsafe_offset=2] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(sa))
        _finite_or_refuse(a, 1, linalg_fn_count(se))
    if len(sa) < 2 or sa[len(sa) - 1] != sa[len(sa) - 2]:
        raise Error("ValueError: expected A to be a square matrix")
    if len(se) < 2 or se[len(se) - 1] != se[len(se) - 2]:
        raise Error("ValueError: expected E to be a square matrix")
    var n = sa[len(sa) - 1]
    if se[len(se) - 1] != n:
        raise Error("ValueError: expected A and E to be the same shape")
    var srcs = List[Int]()
    var dirs = List[Int]()
    var cells = n * n
    for k in range(items):  # small-loop(the stack's pairs)
        srcs.append(_item_at[PAIRS](a, 0, k, batch, a_batch, cells))
        dirs.append(_item_at[PAIRS](a, 1, k, batch, e_batch, cells))
    var want = q[unsafe_offset=1] != 0
    var shape = _joined(batch, [n, n])
    comptime if PAIRS:
        # both methods on the real forms of A and E, whose derivative is the real form of L(A, E); then the answers' first
        # block columns. On a GPU the forms and the answers stay on the device
        var order = 2 * n
        var count = items if n > 0 else 0
        var made = List[Planar]()
        var exps = List[Planar]()
        if count > 0:
            var a_forms = StackOut(count * order * order)
            var e_forms = StackOut(count * order * order)
            for k in range(count):  # driver-loop: over the stack's pairs
                mx_real_put(a, srcs[k], _lies(a, 0), n, a_forms, k)
                mx_real_put(a, dirs[k], _lies(a, 1), n, e_forms, k)
                srcs[k] = a_forms.at + 4 * k * order * order
                dirs[k] = e_forms.at + 4 * k * order * order
            var l_forms = StackOut(count * order * order)
            var exp_forms = StackOut(count * order * order if want else 1)
            _frechet_runs(a, q, srcs, a_forms.there, dirs, e_forms.there, order, exp_forms, l_forms, want)
            a_forms.keep()  # read through their addresses above
            e_forms.keep()
            for k in range(count):  # driver-loop: over the stack's answers
                var at = k * order * order * 4
                made.append(mx_from_real(a, l_forms.at + at, l_forms.there, n, n))
                if want:
                    exps.append(mx_from_real(a, exp_forms.at + at, exp_forms.there, n, n))
            l_forms.keep()
            exp_forms.keep()
        if want:
            mx_field(a, String("expm_A"), batch, n, n, exps)
        mx_field(a, String("expm_frechet_AE"), batch, n, n, made)
    else:
        if not want:
            var l_out = StackOut(a, String("expm_frechet_AE"), shape)
            if n > 0:
                _frechet_runs(a, q, srcs, _lies(a, 0), dirs, _lies(a, 1), n, l_out, l_out, False)
            l_out.end(a)
            return
        var exp_out = StackOut(a, String("expm_A"), shape)
        var l_out = StackOut(a, String("expm_frechet_AE"), shape)
        if n > 0:
            _frechet_runs(a, q, srcs, _lies(a, 0), dirs, _lies(a, 1), n, exp_out, l_out, True)
        exp_out.end(a)
        l_out.end(a)


def _frechet_runs(a: MxIntPtr, q: MxIntPtr, srcs: List[Int], a_there: Bool, dirs: List[Int], e_there: Bool, order: Int,
                  exp_out: StackOut, l_out: StackOut, want: Bool) raises:
    """expm_frechet's method (int 0) over the stack's pairs of matrices of order `order`, by address, the A and the E on the
    device or not (exp_out is not written unless `want`)."""
    if q[unsafe_offset=0] == 1:
        mf_frechet(a, srcs, a_there, dirs, e_there, order, exp_out, l_out, want)
        return
    for k in range(len(srcs)):  # driver-loop: over the stack's pairs (each is spread over the column)
        mf_frechet_sps(a, srcs[k], a_there, dirs[k], e_there, order, want, exp_out, l_out, k)


def _expm_cond[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """expm_cond (array A): int 0 check_finite."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("expm_cond"), len(batch) > 0, batch)
    if q[unsafe_offset=0] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        raise Error("ValueError: expected a square matrix")
    var n = shape[len(shape) - 1]
    if n == 0:
        raise Error("ValueError: mojolearn.linalg.expm_cond: A holds no element")
    var cells = n * n
    comptime parts = 2 if PAIRS else 1
    var words = parts * cells  # float32 words of a matrix
    var there = _lies(a, 0)
    # the norms of every A and of every exp(A): one reduction each for the stack, one number a matrix home
    var a_norms = List[Float32](length=items, fill=Float32(0.0))
    var e_norms = List[Float32](length=items, fill=Float32(0.0))
    _exp_norms[DEVICE, PAIRS](a, there, items, n, words, a_norms, e_norms)
    var kappa = List[Float32](length=items, fill=Float32(0.0))
    for k in range(items):  # driver-loop: over the stack's matrices
        # (the derivative's matrix; of a complex A its real form, which has the same largest singular value)
        var largest = mf_kronecker_norm[PAIRS](a, a[unsafe_offset=LINALG_FN_IN0] + k * words * 4, there, n)
        kappa[k] = Float32(Float64(largest) * Float64(a_norms[k]) / Float64(e_norms[k]))
    _f32_field(a, String("kappa"), batch, kappa)


def _exp_norms[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, there: Bool, items: Int, n: Int, words: Int,
                                          mut a_norms: List[Float32], mut e_norms: List[Float32]) raises:
    """The Frobenius norm of each of the stack's matrices of `words` float32 words and that of its exponential."""
    comptime if DEVICE and not PAIRS:
        # the exponentials stay on the device, and A goes up once
        var made = ExpWords()
        var kit = _kit(a)
        try:
            var x = mx_on(kit, a[unsafe_offset=LINALG_FN_IN0], items * n, n, there)
            var e = made.exp(a, kit, x, items, n)
            var xs = kit.ptr(kit.norm(x, items, words, 1, NORM_SUMSQ))
            var es = kit.ptr(kit.norm(e, items, words, 1, NORM_SUMSQ))
            for k in range(items):  # small-loop(one number a matrix)
                a_norms[k] = xs[unsafe_offset=k]
                e_norms[k] = es[unsafe_offset=k]
            made.keep()  # lent to the kit above
        finally:
            kit.close()
    elif DEVICE:
        # the same of pairs
        var most = mf_pair_most(n)
        for first in range(0, items, most):  # driver-loop: over the parts of a stack of more than 2^23 rows (one, else)
            var count = min(most, items - first)
            var rooms = LentAnswers(True)
            var kit = _kit(a)
            try:
                var x = mx_on(kit, a[unsafe_offset=LINALG_FN_IN0] + 4 * first * words, count * n * n, 2, there)
                var e = _expm_pairs_there(a, rooms, kit, x, count, n, 0)
                var xs = kit.ptr(kit.norm(x, count, words, 1, NORM_SUMSQ))
                var es = kit.ptr(kit.norm(e, count, words, 1, NORM_SUMSQ))
                for k in range(count):  # small-loop(one number a matrix)
                    a_norms[first + k] = xs[unsafe_offset=k]
                    e_norms[first + k] = es[unsafe_offset=k]
            finally:
                kit.close()
            _ = rooms^  # the forms' words: the reads above have waited
    else:
        var exps = List[Float32](length=items * words, fill=Float32(0.0))
        comptime if PAIRS:
            linalg_fn_expm_pairs_into(a, a[unsafe_offset=LINALG_FN_IN0], exps, items, n)
        else:
            linalg_fn_expm_into(a, a[unsafe_offset=LINALG_FN_IN0], exps, items, n)
        var kit = _kit(a)
        try:
            norm_reduce_into(kit.entry, a[unsafe_offset=LINALG_FN_IN0], mx_at(a_norms), items, words, 1, NORM_SUMSQ, Float32(0))
            norm_reduce_into(kit.entry, Int(exps.unsafe_ptr()), mx_at(e_norms), items, words, 1, NORM_SUMSQ, Float32(0))
            _ = len(exps)  # read through its address above
        finally:
            kit.close()


# ---------------------------------------------------------------- the matrix equations


def _close_note(mut notes: MfNotes, text: String):
    if len(notes.texts) == 0:
        notes.add(2, text.copy())


def _sylvester[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, mut notes: MfNotes) raises:
    """solve_sylvester (arrays a, b, q)."""
    var sa = linalg_fn_shape(a, 0)
    var sb = linalg_fn_shape(a, 1)
    var sq = linalg_fn_shape(a, 2)
    var a_batch = _batch_of(sa, 2)
    var b_batch = _batch_of(sb, 2)
    var q_batch = _batch_of(sq, 2)
    var both = _broadcast_batch(a_batch, b_batch)
    var batch = _broadcast_batch(both, q_batch)
    var items = _batch_items(String("solve_sylvester"), len(batch) > 0, batch)
    if len(sq) < 2:
        raise Error("ValueError: mojolearn.linalg.solve_sylvester: q must be 2-D, got shape " + shape_text(sq))
    var core: List[Int] = [sq[len(sq) - 2], sq[len(sq) - 1]]
    if linalg_fn_count(sa) == 0 or linalg_fn_count(sb) == 0:
        # SciPy: an array of q's shape
        _own_field(a, String("x"), _joined(batch, core), List[Float32](length=2 * items * core[0] * core[1],
                                                                       fill=Float32(0.0)))
        return
    for which in range(3):  # small-loop(the three arrays)
        _finite_or_refuse(a, which, linalg_fn_count(linalg_fn_shape(a, which)))
    if len(sa) < 2 or sa[len(sa) - 1] != sa[len(sa) - 2] or len(sb) < 2 or sb[len(sb) - 1] != sb[len(sb) - 2]:
        raise Error("ValueError: expected square matrix")
    var m = sa[len(sa) - 1]
    var n = sb[len(sb) - 1]
    if core[0] != m or core[1] != n:
        raise Error("ValueError: mojolearn.linalg.solve_sylvester: q must be (" + String(m) + ", " + String(n)
            + ") for these a and b, got shape " + shape_text(sq))
    var parts = List[Planar]()
    for k in range(items):  # driver-loop: over the stack's equations
        var close = False
        parts.append(me_sylvester[DEVICE, PAIRS](a, _item_at[PAIRS](a, 0, k, batch, a_batch, m * m), m,
                                                 _item_at[PAIRS](a, 1, k, batch, b_batch, n * n), n,
                                                 _item_at[PAIRS](a, 2, k, batch, q_batch, m * n), _there(a), close))
        if close:
            _close_note(notes, String("Inputs \"a\" and \"-b\" have eigenvalues that are very close to or exactly equal. The "
                + "solution is obtained via perturbing the coefficients."))
    mx_field(a, String("x"), batch, m, n, parts)


def _lyapunov[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr, discrete: Bool, mut notes: MfNotes) raises:
    """solve_continuous_lyapunov and solve_discrete_lyapunov (int 0 the method: 0 None, 1 'direct', 2 'bilinear')."""
    var name = String("solve_discrete_lyapunov") if discrete else String("solve_continuous_lyapunov")
    var ra = linalg_fn_shape(a, 0)
    var rq = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(ra, 2)
    var q_batch = _batch_of(rq, 2)
    var batch = _broadcast_batch(a_batch, q_batch)
    var items = _batch_items(name, len(batch) > 0, batch)
    _finite_or_refuse(a, 0, linalg_fn_count(ra))
    _finite_or_refuse(a, 1, linalg_fn_count(rq))
    var sa = _core2(ra)
    var sq = _core2(rq)
    var n = sa[len(sa) - 1]
    if sa[len(sa) - 2] != n:
        raise Error("ValueError: Matrix a should be square.")
    if sq[len(sq) - 1] != sq[len(sq) - 2]:
        raise Error("ValueError: Matrix q should be square.")
    if sq[len(sq) - 1] != n:
        raise Error("ValueError: Matrix a and q should have the same shape.")
    var parts = List[Planar]()
    var there = _there(a)
    if n > 0:
        for k in range(items):  # driver-loop: over the stack's equations
            var close = False
            var at = _item_at[PAIRS](a, 0, k, batch, a_batch, n * n)
            var right = _item_at[PAIRS](a, 1, k, batch, q_batch, n * n)
            if not discrete:
                # (its bits: A's, B's, which is A's own form here, and Q's)
                parts.append(me_sylvester[DEVICE, PAIRS](a, at, n, 0, n, right, (there & 1) | (there & 2) << 1, close))
            elif q[unsafe_offset=0] == 1 or (q[unsafe_offset=0] == 0 and n < 10):
                comptime if PAIRS:
                    parts.append(me_pair_lyapunov_direct(a, _stays(a), at, right, n))
                else:
                    parts.append(me_lyapunov_direct(a, at, right, there, n))
            else:
                comptime if PAIRS:
                    parts.append(me_pair_lyapunov_bilinear[DEVICE](a, _stays(a), at, right, n, close))
                else:
                    parts.append(me_lyapunov_bilinear[DEVICE](a, at, right, there, n, close))
            if close:
                _close_note(notes, String("Input \"a\" has an eigenvalue pair whose sum is very close to or exactly zero. The "
                    + "solution is obtained via perturbing the coefficients."))
    mx_field(a, String("x"), batch, n, n, parts)


@always_inline
def _is_hermitian[PAIRS: Bool](a: MxIntPtr, which: Int, at: Int, n: Int) raises -> Bool:
    """Input `which`'s matrix at address `at`."""
    comptime if PAIRS:
        return me_pair_is_hermitian(a, at, _lies(a, which), n)
    else:
        return me_is_symmetric(a, at, _lies(a, which), n)


@always_inline
def _is_singular[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, which: Int, at: Int, n: Int) raises -> Bool:
    """Input `which`'s matrix at address `at`."""
    comptime if PAIRS:
        return me_pair_is_singular[DEVICE](a, at, _lies(a, which), n)
    else:
        return me_is_singular(a, at, _lies(a, which), n)


def _riccati[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr, discrete: Bool) raises:
    """solve_continuous_are and solve_discrete_are (arrays a, b, q, r, e, s; e and s optional): int 0 balanced."""
    var cores = List[List[Int]]()
    var batches = List[List[Int]]()
    var given = List[Bool]()
    var batch = List[Int]()
    for which in range(6):  # small-loop(the six arrays)
        var here = linalg_fn_given(a, which)
        var shape = linalg_fn_shape(a, which) if here else List[Int]()
        batches.append(_batch_of(shape, 2))
        cores.append(_core2(shape))
        given.append(here)
        batch = _broadcast_batch(batch, batches[which])
    var items = _batch_items(String("_solve_discrete_are") if discrete else String("_solve_continuous_are"),
                             len(batch) > 0, batch)
    var letters: List[String] = [String("a"), String("b"), String("q"), String("r"), String("e"), String("s")]
    for which in range(4):  # small-loop(the four matrices of the plain equation)
        _finite_or_refuse(a, which, linalg_fn_count(linalg_fn_shape(a, which)))
    for which in range(4):  # small-loop(the square ones)
        var rank = len(cores[which])
        if which != 1 and cores[which][rank - 1] != cores[which][rank - 2]:
            raise Error("ValueError: Matrix " + letters[which] + " should be square.")
    var m = cores[1][len(cores[1]) - 2]
    var n = cores[1][len(cores[1]) - 1]
    if m != cores[0][len(cores[0]) - 1]:
        raise Error("ValueError: Matrix a and b should have the same number of rows.")
    if m != cores[2][len(cores[2]) - 1]:
        raise Error("ValueError: Matrix a and q should have the same shape.")
    if n != cores[3][len(cores[3]) - 1]:
        raise Error("ValueError: Matrix b and r should have the same number of cols.")
    if m * n == 0:
        raise Error("ValueError: mojolearn.linalg: the Riccati equation's matrices hold no element")
    var sizes: List[Int] = [m * m, m * n, m * m, n * n, m * m, m * n]
    var parts = List[Planar]()
    for k in range(items):  # driver-loop: over the stack's equations
        var at = List[Int]()
        for which in range(6):  # small-loop(the six arrays)
            at.append(_item_at[PAIRS](a, which, k, batch, batches[which], sizes[which]) if given[which] else 0)
        for which in range(2, 4):  # small-loop(q and r)
            if not _is_hermitian[PAIRS](a, which, at[which], m if which == 2 else n):
                raise Error("ValueError: Matrix " + letters[which] + " should be symmetric/hermitian.")
        if not discrete and _is_singular[DEVICE, PAIRS](a, 3, at[3], n):
            raise Error("ValueError: Matrix r is numerically singular.")
        if given[4]:
            var rank = len(cores[4])
            _finite_or_refuse(a, 4, linalg_fn_count(linalg_fn_shape(a, 4)))
            if cores[4][rank - 1] != cores[4][rank - 2]:
                raise Error("ValueError: Matrix e should be square.")
            if cores[4][rank - 1] != m:
                raise Error("ValueError: Matrix a and e should have the same shape.")
            if _is_singular[DEVICE, PAIRS](a, 4, at[4], m):
                raise Error("ValueError: Matrix e is numerically singular.")
        if given[5]:
            var rank = len(cores[5])
            _finite_or_refuse(a, 5, linalg_fn_count(linalg_fn_shape(a, 5)))
            if cores[5][rank - 2] != m or cores[5][rank - 1] != n:
                raise Error("ValueError: Matrix b and s should have the same shape.")
        var equation = RiccatiInput(at[0], at[1], at[2], at[3], at[4], at[5], m, n, _there(a))
        comptime if PAIRS:
            parts.append(me_pair_riccati[DEVICE](a, equation, discrete, q[unsafe_offset=0] != 0))
        else:
            parts.append(me_riccati[DEVICE](a, equation, discrete, q[unsafe_offset=0] != 0))
    mx_field(a, String("x"), batch, m, m, parts)


# ---------------------------------------------------------------- the generalized Schur form


def _spread(address: Int, out_batch: List[Int], batch: List[Int], cells: Int, items: Int) -> List[Float32]:
    """A stack's matrices repeated as its broadcast asks."""
    var words = List[Float32](unsafe_uninit_length=max(items * cells, 1))
    var dst = mx_at(words)
    for k in range(items):  # driver-loop: over the stack's matrices, one copy each
        unsafe_memcpy(dest=dst.unsafe_offset(k * cells),
                      src=MxF32Ptr(unsafe_from_address=address).unsafe_offset(_bcast_index(k, out_batch, batch) * cells), count=cells)
    return words^


def _spread_there(a: MxIntPtr, which: Int, out_batch: List[Int], batch: List[Int], n: Int, items: Int) raises -> Int:
    """`_spread` of input `which`, n x n matrices on the device: the address of the repeated stack, words of the call's own
    there. One gather."""
    var addresses = List[Int](capacity=items)
    for k in range(items):  # small-loop(one address a matrix)
        addresses.append(_item_at[False](a, which, k, out_batch, batch, n * n))
    var kit = _kit(a)
    try:
        var whole = mx_gathered(kit, addresses, 0, items, n)
        return mx_address(kit, whole, _lent_call(a)[].made)
    finally:
        kit.close()


def _pencil_fields(a: MxIntPtr, mut run: GeRun, fields: FnResult) raises:
    """The answers of a pencil's run as fields in device memory, in the RESULT's order (decomposition/qz_form_run.mojo
    GF_*); the number of eigenvalues that met the condition stays a host word."""
    var before = len(_results(a)[])
    for which in range(GF_SDIM):  # small-loop(the run's answers)
        var line = which == GF_ALPHA or which == GF_BETA
        if line and not run.values:
            run.answers.append(0)
            continue
        var shape = run.batch.copy()
        if not line:
            shape.append(run.n)
        shape.append(run.n)
        var item = 8 if fields.dtypes[which] == FN_C64 else 4
        run.answers.append(_lent_call(a)[].made.make(fields.names[which].copy(), fields.dtypes[which], shape,
                                                     linalg_fn_count(shape) * item, before))


def _pair_pencil_there(a: MxIntPtr, answers: List[Int], item: Int, n: Int, form: CxForm, ordered: Bool) raises:
    """The QZ form of pencil `item` of a stack, left on the device by its run, as that item of the fields at `answers`
    (`_pencil_fields`). The eigenvalues are the two diagonals, taken there."""
    var which: List[Int] = [GF_AA, GF_Z, GF_BB, GF_Q]
    var ctx = process_ctx[TD_CTX_SLOT]()
    for k in range(4):  # small-loop(the form's four matrices, `CxForm.there`: one copy each, enqueued)
        td_answer(ctx, form.there[k], answers[which[k]] + 8 * item * n * n, 2 * n * n, True, FN_F32)
    if ordered:
        var kit = _kit(a)
        try:
            for side in range(2):  # small-loop(alpha on the diagonal of S, beta on that of P)
                var words = kit.lend(Int(form.there[2 * side].unsafe_ptr()), n * n, 2)
                var re = kit.strided(words, n, 2 * (n + 1))
                var im = kit.strided(words, n, 2 * (n + 1), 1)
                re = kit.reshape(re, n, 1)
                im = kit.reshape(im, n, 1)
                var line = kit.hstack2(re, im)
                kit.land(line, answers[GF_BETA if side == 1 else GF_ALPHA] + 8 * item * n)
        finally:
            kit.close()
    ctx.synchronize()  # the four copies read the form's words


def _copy_pairs(address: Int, start: Int, src: List[Float32], count: Int):
    unsafe_memcpy(dest=MxF32Ptr(unsafe_from_address=address).unsafe_offset(start), src=mx_at(src), count=count)


def _qz[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, ordered: Bool) raises:
    """qz and ordqz (arrays A, B): ints 0 check_finite, 1 output (0 real, 1 complex), 2 ordqz's sort (SO_*)."""
    var sa = linalg_fn_shape(a, 0)
    var sb = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(sa, 2)
    var b_batch = _batch_of(sb, 2)
    var batch = _broadcast_batch(a_batch, b_batch)
    var name = String("ordqz") if ordered else String("qz")
    var items = _batch_items(name, len(batch) > 0, batch)
    var count_a = linalg_fn_count(sa)
    var count_b = linalg_fn_count(sb)
    if q[unsafe_offset=0] != 0:
        _finite_or_refuse(a, 0, count_a)
        _finite_or_refuse(a, 1, count_b)
    var ra = len(sa)
    var rb = len(sb)
    if ra < 2 or rb < 2 or sa[ra - 1] != sa[ra - 2] or sb[rb - 1] != sb[rb - 2] or sa[ra - 1] != sb[rb - 1]:
        raise Error("ValueError: Array dimensions must be square and agree")
    var complex = _is_complex(a)
    var parts = 2 if complex else 1  # float32 words of an entry
    if q[unsafe_offset=0] == 0 and count_a > 0 and not (_finite_words(a, 0, parts * count_a) and _finite_words(a, 1, parts * count_b)):
        raise Error("ValueError: mojolearn.linalg." + name + ": A and B must be finite (check_finite=False skips SciPy's "
            + "check, whose LAPACK answer is then undefined; this library refuses instead)")
    var n = sa[ra - 1]
    # (the form of complex matrices is complex whatever output says, as LAPACK's)
    var fields = gf_fields(q[unsafe_offset=1] != 0 or complex)
    var placed = False
    comptime if DEVICE:
        if complex and _stays(a) and items > 0:
            # (a complex call with an array on the device has all of them there; n is at least 1)
            placed = True
            var run = GeRun()
            run.n = n
            run.batch = batch.copy()
            run.values = ordered
            _pencil_fields(a, run, fields)
            for item in range(items):  # driver-loop: over the stack's pencils (each is spread over the column)
                var form = cx_form[True, DEVICE](_item_at[True](a, 0, item, batch, a_batch, n * n),
                                                 _item_at[True](a, 1, item, batch, b_batch, n * n), n,
                                                 q[unsafe_offset=2] if ordered else 0, True, True)
                _pair_pencil_there(a, run.answers, item, n, form, ordered)
    if placed:
        pass  # (every field is in device memory already)
    elif n > 0 and complex:
        var square = _joined(batch, [n, n])
        var line = _joined(batch, [n])
        var cells = 2 * n * n
        var at = List[Int](length=GF_SDIM, fill=0)
        for k in range(GF_SDIM):  # small-loop(the answers' own words)
            if k != GF_ALPHA and k != GF_BETA:
                at[k] = fields.alloc(k, square)
            elif ordered:
                at[k] = fields.alloc(k, line)
        for item in range(items):  # driver-loop: over the stack's pencils (each is spread over the column)
            var form = cx_form[True, DEVICE](_item_at[True](a, 0, item, batch, a_batch, n * n),
                                             _item_at[True](a, 1, item, batch, b_batch, n * n), n, q[unsafe_offset=2] if ordered else 0)
            _copy_pairs(at[GF_AA], item * cells, form.s, cells)
            _copy_pairs(at[GF_BB], item * cells, form.p, cells)
            _copy_pairs(at[GF_Q], item * cells, form.q, cells)
            _copy_pairs(at[GF_Z], item * cells, form.z, cells)
            if ordered:
                var alpha = MxF32Ptr(unsafe_from_address=at[GF_ALPHA]).unsafe_offset(2 * item * n)
                var beta = MxF32Ptr(unsafe_from_address=at[GF_BETA]).unsafe_offset(2 * item * n)
                for i in range(n):  # small-loop(the eigenvalues: the two diagonals)
                    for part in range(2):  # small-loop(the pair)
                        alpha.unsafe_store(2 * i + part, form.s[2 * (i * n + i) + part])
                        beta.unsafe_store(2 * i + part, form.p[2 * (i * n + i) + part])
    elif n == 0:
        var square = _joined(batch, [0, 0])
        var line = _joined(batch, [0])
        for k in range(GF_SDIM):  # small-loop(the answers, every one empty)
            if k != GF_ALPHA and k != GF_BETA:
                _ = fields.alloc(k, square)
            elif ordered:
                _ = fields.alloc(k, line)
    else:
        var run = GeRun()
        run.nb = items
        run.n = n
        run.batch = batch.copy()
        run.a = a[unsafe_offset=LINALG_FN_IN0]
        run.b = a[unsafe_offset=LINALG_FN_IN0 + 1]
        var held_a = List[Float32]()
        var held_b = List[Float32]()
        run.there = _there(a)
        if _items_of(a_batch) != items:
            if _lies(a, 0):
                run.a = _spread_there(a, 0, batch, a_batch, n, items)
            else:
                held_a = _spread(run.a, batch, a_batch, n * n, items)
                run.a = Int(held_a.unsafe_ptr())
        if _items_of(b_batch) != items:
            if _lies(a, 1):
                run.b = _spread_there(a, 1, batch, b_batch, n, items)
            else:
                held_b = _spread(run.b, batch, b_batch, n * n, items)
                run.b = Int(held_b.unsafe_ptr())
        run.schur = True
        run.left = True
        run.right = True
        run.complex = q[unsafe_offset=1] != 0
        run.values = ordered
        if ordered:
            run.sort = q[unsafe_offset=2]
        if _stays(a) and items > 0:
            _pencil_fields(a, run, fields)
        comptime if DEVICE:
            gq_run_device[True](run, fields)
        else:
            gq_run_host[True](run, fields)
        _ = len(held_a)  # read through their addresses by the run
        _ = len(held_b)
    var made = List[ResultArray]()
    swap(made, fields.fields)
    var results = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=LINALG_FN_RESULTS])
    while len(made) > 0:  # small-loop(the run's fields, moved in their order)
        var field = made.pop(0)
        if field.name != fields.names[GF_SDIM]:
            results[].append(field^)


def _rsf2csf[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """rsf2csf (arrays T, Z): int 0 check_finite. T is quasi-triangular, so its own complex Schur form T = W S W^H is found
    block by block without a sweep, and Z W goes with it."""
    var st = linalg_fn_shape(a, 0)
    var sz = linalg_fn_shape(a, 1)
    var t_batch = _batch_of(st, 2)
    var z_batch = _batch_of(sz, 2)
    var batch = _broadcast_batch(t_batch, z_batch)
    var items = _batch_items(String("rsf2csf"), len(batch) > 0, batch)
    if q[unsafe_offset=0] != 0:
        _finite_or_refuse(a, 1, linalg_fn_count(sz))
        _finite_or_refuse(a, 0, linalg_fn_count(st))
    if len(sz) < 2 or sz[len(sz) - 1] != sz[len(sz) - 2]:
        raise Error("ValueError: Input 'Z' must be square.")
    if len(st) < 2 or st[len(st) - 1] != st[len(st) - 2]:
        raise Error("ValueError: Input 'T' must be square.")
    var n = st[len(st) - 1]
    if sz[len(sz) - 1] != n:
        raise Error("ValueError: Input array shapes must match: Z: " + shape_text(sz) + " vs. T: " + shape_text(st))
    if q[unsafe_offset=0] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(st))
    var ts = List[Planar]()
    var zs = List[Planar]()
    if n > 0:
        for k in range(items):  # driver-loop: over the stack's matrices
            var s = Planar(0, 0, True)
            var w = Planar(0, 0, True)
            mx_schur_of[DEVICE, PAIRS](a, _item_at[PAIRS](a, 0, k, batch, t_batch, n * n), _lies(a, 0), n, s, w)
            var z = Planar(0, 0, True)
            var z_at = _item_at[PAIRS](a, 1, k, batch, z_batch, n * n)
            var kit = _kit(a)
            try:
                var zk = mx_operand[PAIRS](kit, z_at, n, n, _lies(a, 1))
                var wk = mx_lend(kit, w)
                var product = mx_mul(kit, zk, wk)
                z = mx_keep(kit, product, whole=True)
                _ = len(w.re)  # lent to the kit above
            finally:
                kit.close()
            ts.append(s^)
            zs.append(z^)
        mx_field(a, String("T"), batch, n, n, ts)
        mx_field(a, String("Z"), batch, n, n, zs)
        return
    var shape = _joined(batch, [0, 0])
    linalg_fn_field(a, String("T"), FN_C64, shape, List[UInt8](length=8, fill=UInt8(0)))
    linalg_fn_field(a, String("Z"), FN_C64, shape, List[UInt8](length=8, fill=UInt8(0)))


# ---------------------------------------------------------------- the composed factorizations


def _qr_multiply[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """qr_multiply (arrays a, c): ints 0 mode (0 'right', 1 'left'), 1 overwrite_c (a tall a's Q c then takes a c of M
    rows, as LAPACK's in-place product does), 2 conjugate (read for complex arrays: a real Q is its own conjugate), 3
    pivoting (lane w844: the field P after R)."""
    var sa = linalg_fn_shape(a, 0)
    var sc = linalg_fn_shape(a, 1)
    var left = q[unsafe_offset=0] != 0
    var a_batch = _batch_of(sa, 2)
    var one = len(sc) < 2
    var c_batch = _batch_of(sc, 1 if one else 2)
    var batch = _broadcast_batch(a_batch, c_batch)
    var items = _batch_items(String("qr_multiply"), len(batch) > 0, batch)
    _finite_or_refuse(a, 1, linalg_fn_count(sc))
    var ca = _core2(sa)
    var m = ca[len(ca) - 2]
    var n = ca[len(ca) - 1]
    var c_rows = 1
    var c_cols = sc[0] if len(sc) == 1 else 1
    if one and left:
        c_rows = c_cols
        c_cols = 1
    elif not one:
        c_rows = sc[len(sc) - 2]
        c_cols = sc[len(sc) - 1]
    var k = min(m, n)
    if left:
        if c_rows != min(m, m if q[unsafe_offset=1] != 0 else n):
            raise Error("ValueError: Array shapes are not compatible for Q @ c operation: (" + String(m) + ", " + String(n)
                + ") vs (" + String(c_rows) + ", " + String(c_cols) + ")")
    elif c_cols != m:
        raise Error("ValueError: Array shapes are not compatible for c @ Q operation: (" + String(c_rows) + ", "
            + String(c_cols) + ") vs (" + String(m) + ", " + String(n) + ")")
    _finite_or_refuse(a, 0, linalg_fn_count(sa))
    var rows = m if left else c_rows
    var cols = c_cols if left else k
    var products = List[Planar]()
    var rs = List[Planar]()
    var pivoting = q[unsafe_offset=3] != 0
    var pivots = List[UInt8]()
    # a call lent an array answers the two products there, and the column order, whole numbers, in a host field. The real run
    # writes the fields' own words; a complex one leaves its matrices on the device, which are set there as pairs at the end
    var there = _stays(a)
    var stays = there and not PAIRS
    var product_at = 0
    var r_at = 0
    if stays:
        var core: List[Int] = [rows * cols]
        if not one:
            core = [rows, cols]
        product_at = _made_there(a, String("CQ"), _joined(batch, core), m * n > 0)
        r_at = _made_there(a, String("R"), _joined(batch, [k, n]), m * n > 0)
    var a_there = _lies(a, 0)
    var c_there = _lies(a, 1)
    for item in range(items):  # driver-loop: over the stack's pairs
        var product = MxOut(rows, cols, _word_at(product_at, item * rows * cols))
        var r = MxOut(k, n, _word_at(r_at, item * k * n))
        var order = List[Int32](capacity=n)
        if m * n > 0 and c_rows * c_cols > 0:
            comptime if PAIRS:
                fc_qr_multiply[DEVICE](a, there, _item_at[True](a, 0, item, batch, a_batch, m * n), m, n,
                                       _item_at[True](a, 1, item, batch, c_batch, c_rows * c_cols), c_rows, c_cols, left,
                                       q[unsafe_offset=2] != 0, pivoting, order, product.part, r.part)
            else:
                fx_qr_multiply(a, _item_at[False](a, 0, item, batch, a_batch, m * n), a_there, m, n,
                               _item_at[False](a, 1, item, batch, c_batch, c_rows * c_cols), c_there, c_rows, c_cols, left,
                               pivoting, order, product, r)
        elif m * n > 0:
            raise Error("ValueError: mojolearn.linalg.qr_multiply: c holds no element")
        if pivoting:
            for column in range(len(order), n):  # small-loop(an empty matrix's columns stand as they are)
                order.append(Int32(column))
            linalg_order_bytes(order, n, pivots)
        if not stays:
            products.append(Planar(0, 0, False))
            rs.append(Planar(0, 0, False))
            swap(products[item], product.part)  # (moved out of the answer, not copied)
            swap(rs[item], r.part)
    if stays:
        pass  # (both are fields in device memory already)
    elif one and there and items * rows * cols > 0:
        var at = _pairs_made(a, String("CQ"), _joined(batch, [rows * cols]))
        for item in range(items):  # driver-loop: over the stack's pairs, one copy each
            var kit = _kit(a)
            try:
                var both = mx_pairs_on(kit, products[item])
                kit.land(both, at + 8 * item * rows * cols)
                _ = len(products[item].re)  # lent to the kit above
            finally:
                kit.close()
    elif one and PAIRS:
        var flat = List[Float32](length=2 * items * rows * cols, fill=Float32(0.0))
        for item in range(items):  # driver-loop: over the stack's pairs, one copy each
            mx_pairs(a, products[item], mx_at(flat).unsafe_offset(2 * item * rows * cols))
        _own_field(a, String("CQ"), _joined(batch, [rows * cols]), flat)
    elif one:
        var flat = List[Float32](length=items * rows * cols, fill=Float32(0.0))
        for item in range(items):  # driver-loop: over the stack's pairs, one copy each
            unsafe_memcpy(dest=mx_at(flat).unsafe_offset(item * rows * cols), src=mx_at(products[item].re), count=rows * cols)
        _f32_field(a, String("CQ"), _joined(batch, [rows * cols]), flat)
    else:
        mx_field(a, String("CQ"), batch, rows, cols, products)
    if not stays:
        mx_field(a, String("R"), batch, k, n, rs)
    if pivoting:
        pivots.reserve(8)
        linalg_fn_field(a, String("P"), MEMBER_I32, _joined(batch, [n]), pivots^)


def _rq[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """rq (array a): ints 0 mode (0 'full', 1 'r', 2 'economic'), 1 check_finite."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("rq"), len(batch) > 0, batch)
    if q[unsafe_offset=1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2:
        raise Error("ValueError: expected matrix")
    var m = shape[len(shape) - 2]
    var n = shape[len(shape) - 1]
    var economic = q[unsafe_offset=0] == 2
    var want_q = q[unsafe_offset=0] != 1
    var k = min(m, n) if economic else n
    var rs = List[Planar]()
    var qs = List[Planar]()
    # (an array lent on the device has an element, so m n > 0 there; a complex run leaves its matrices there: `mx_field`)
    var stays = _stays(a) and not PAIRS
    var r_at = 0
    var q_at = 0
    if stays:
        r_at = _made_there(a, String("R"), _joined(batch, [m, k]), True)
        if want_q:
            q_at = _made_there(a, String("Q"), _joined(batch, [k, n]), True)
    for item in range(items):  # driver-loop: over the stack's matrices
        var r = MxOut(m, k, _word_at(r_at, item * m * k))
        var qq = MxOut(k, n, _word_at(q_at, item * k * n))
        if m * n > 0:
            comptime if PAIRS:
                fc_rq[DEVICE](a, _stays(a), a[unsafe_offset=LINALG_FN_IN0] + item * m * n * 8, m, n, economic, want_q, r.part, qq.part)
            else:
                fx_rq(a, a[unsafe_offset=LINALG_FN_IN0] + item * m * n * 4, stays, m, n, economic, want_q, r, qq)
        elif not economic:
            for i in range(n):  # small-loop(SciPy's Q of an empty matrix: the identity)
                qq.part.re[i * n + i] = Float32(1.0)
        if not stays:
            rs.append(Planar(0, 0, False))
            qs.append(Planar(0, 0, False))
            swap(rs[item], r.part)  # (moved out of the answer, not copied)
            swap(qs[item], qq.part)
    if stays:
        return
    mx_field(a, String("R"), batch, m, k, rs)
    if want_q:
        mx_field(a, String("Q"), batch, k, n, qs)


def _pinvh[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """pinvh (array a): ints 0 return_rank, 1 check_finite, 2 lower; floats 0 atol, 1 rtol, 2 atol given, 3 rtol given."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("pinvh"), len(batch) > 0, batch)
    if q[unsafe_offset=1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        raise Error("ValueError: expected square \"a\" matrix")
    if q[unsafe_offset=1] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var atol = f[unsafe_offset=0] if f[unsafe_offset=2] != 0.0 else 0.0
    var rtol = f[unsafe_offset=1] if f[unsafe_offset=3] != 0.0 else -1.0
    if atol < 0.0 or (f[unsafe_offset=3] != 0.0 and rtol < 0.0):
        raise Error("ValueError: atol and rtol values must be positive.")
    var n = shape[len(shape) - 1]
    var parts = List[Planar]()
    var ranks = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var rp = _I64P(unsafe_from_address=Int(ranks.unsafe_ptr()))
    var stays = _stays(a) and not PAIRS  # (a complex run leaves its matrix there: `mx_field`)
    var made_at = _made_there(a, String("B"), _joined(batch, [n, n]), True) if stays else 0
    for k in range(items if n > 0 else 0):  # driver-loop: over the stack's matrices
        var rank = 0
        comptime if PAIRS:
            parts.append(fc_pinvh[DEVICE](a, _stays(a), a[unsafe_offset=LINALG_FN_IN0] + k * n * n * 8, n, q[unsafe_offset=2] != 0, atol, rtol, rank))
        else:
            var made = MxOut(0, 0, _word_at(made_at, k * n * n))
            fx_pinvh(a, a[unsafe_offset=LINALG_FN_IN0] + k * n * n * 4, stays, n, q[unsafe_offset=2] != 0, atol, rtol, rank, made)
            if not stays:
                parts.append(Planar(0, 0, False))
                swap(parts[k], made.part)  # (moved out of the answer, not copied)
        rp[unsafe_offset=k] = Int64(rank)
    if not stays:
        mx_field(a, String("B"), batch, n, n, parts)
    if q[unsafe_offset=0] != 0:
        linalg_fn_field(a, String("rank"), FN_I64, batch, ranks^)


def _angles[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr) raises:
    """subspace_angles (arrays A, B)."""
    var sa = linalg_fn_shape(a, 0)
    var sb = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(sa, 2)
    var b_batch = _batch_of(sb, 2)
    var batch = _broadcast_batch(a_batch, b_batch)
    var items = _batch_items(String("subspace_angles"), len(batch) > 0, batch)
    _finite_or_refuse(a, 0, linalg_fn_count(sa))
    if len(sa) < 2:
        raise Error("ValueError: expected 2D array, got shape " + shape_text(sa))
    _finite_or_refuse(a, 1, linalg_fn_count(sb))
    if len(sb) < 2:
        raise Error("ValueError: expected 2D array, got shape " + shape_text(sb))
    var m = sa[len(sa) - 2]
    var n = sa[len(sa) - 1]
    var k = sb[len(sb) - 1]
    if sb[len(sb) - 2] != m:
        raise Error("ValueError: A and B must have the same number of rows, got " + String(m) + " and "
            + String(sb[len(sb) - 2]))
    var width = 0
    var words = List[Float32]()
    var a_there = _lies(a, 0)
    var b_there = _lies(a, 1)
    for item in range(items):  # driver-loop: over the stack's pairs
        var angles = List[Float32]()
        if m * n > 0 and k > 0:
            comptime if PAIRS:
                angles = fc_subspace_angles[DEVICE](a, _stays(a), _item_at[True](a, 0, item, batch, a_batch, m * n), n,
                                                    _item_at[True](a, 1, item, batch, b_batch, m * k), k, m)
            else:
                angles = fx_subspace_angles(a, _item_at[False](a, 0, item, batch, a_batch, m * n), a_there, n,
                                            _item_at[False](a, 1, item, batch, b_batch, m * k), b_there, k, m)
        if item == 0:
            width = len(angles)
        elif len(angles) != width:
            raise Error("ValueError: all input arrays must have the same shape")
        words.extend(angles^)
    _f32_field(a, String("theta"), _joined(batch, [width]), words)


def _four_blocks[PAIRS: Bool](a: MxIntPtr, mut shape: List[Int], mut p: Int, mut q: Int) raises -> List[Int]:
    """The addresses of X11, X12, X21 and X22 for each matrix of the stack (the four arrays broadcast), the shape of the
    whole, and X11's rows and columns, with SciPy's checks in its order (scipy/linalg/_decomp_cossin.py _cossin). The
    blocks are read where the caller has them: no whole matrix is made."""
    var names: List[String] = [String("x11"), String("x12"), String("x21"), String("x22")]
    var cores = List[List[Int]]()
    var batches = List[List[Int]]()
    var batch = List[Int]()
    for which in range(4):  # small-loop(the four blocks)
        var given = linalg_fn_shape(a, which)
        _finite_or_refuse(a, which, linalg_fn_count(given))
        batches.append(_batch_of(given, 2))
        batch = _broadcast_batch(batch, batches[which])
        var whole = _core2(given)
        cores.append([whole[len(whole) - 2], whole[len(whole) - 1]])
    var items = _batch_items(String("_cossin"), len(batch) > 0, batch)
    for which in range(4):  # small-loop(the four blocks)
        if cores[which][1] == 0:
            raise Error("ValueError: " + names[which] + " can't be empty")
    p = cores[0][0]
    q = cores[0][1]
    var low = cores[3][0]
    var right = cores[3][1]
    var above: List[Int] = [p, right]
    if cores[1][0] != p or cores[1][1] != right:
        raise Error("ValueError: Invalid x12 dimensions: desired " + shape_text(above) + ", got " + shape_text(cores[1]))
    var below: List[Int] = [low, q]
    if cores[2][0] != low or cores[2][1] != q:
        raise Error("ValueError: Invalid x21 dimensions: desired " + shape_text(below) + ", got " + shape_text(cores[2]))
    var m = p + low
    if m != q + right:
        raise Error("ValueError: The subblocks have compatible sizes but don't form a square array (instead they form a "
            + String(m) + "x" + String(q + right) + " array). This might be due to missing p, q arguments.")
    var found = List[Int](capacity=4 * items)
    for k in range(items):  # small-loop(the stack's matrices: four addresses each)
        for which in range(4):  # small-loop(the four blocks)
            found.append(_item_at[PAIRS](a, which, k, batch, batches[which], cores[which][0] * cores[which][1]))
    shape = _joined(batch, [m, m])
    return found^


def _cossin[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """cossin (arrays X, or its four blocks X11, X12, X21, X22): ints 0 p, 1 p given, 2 q, 3 q given, 4 separate, 5
    swap_sign, 6 compute_u, 7 compute_vh."""
    var p = q[unsafe_offset=0] if q[unsafe_offset=1] != 0 else 0
    var w = q[unsafe_offset=2] if q[unsafe_offset=3] != 0 else 0
    var given = 1
    for which in range(1, 4):  # small-loop(the other three blocks)
        if linalg_fn_given(a, which):
            given += 1
    var shape = linalg_fn_shape(a, 0)
    var blocks = List[Int]()
    if p == 0 and w == 0:
        if given != 4:
            raise Error("ValueError: When p and q are None, exactly four arrays should be in X, got " + String(given))
        blocks = _four_blocks[PAIRS](a, shape, p, w)
    elif given != 1:
        raise Error("ValueError: mojolearn.linalg.cossin: p and q divide one matrix X; with the four blocks as X give neither")
    else:
        # (SciPy's `if p or q`: a 0 is None, and one of the two alone leaves 1 for the other)
        if p == 0:
            p = 1
        if w == 0:
            w = 1
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        var tail = _batch_of(shape, 0)
        while len(tail) > 2:
            _ = tail.pop(0)
        raise Error("ValueError: Cosine Sine decomposition only supports square matrices, got " + shape_text(tail))
    var m = shape[len(shape) - 1]
    if p >= m or p <= 0:
        raise Error("ValueError: invalid p=" + String(p) + ", 0<p<" + String(m) + " must hold")
    if w >= m or w <= 0:
        raise Error("ValueError: invalid q=" + String(w) + ", 0<q<" + String(m) + " must hold")
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("_cossin"), len(batch) > 0, batch)
    var sizes = fx_sizes(m, p, w)
    var r = sizes[0]
    var answers = List[List[Planar]]()
    for _ in range(4):  # small-loop(U1, U2, V1h, V2h)
        answers.append(List[Planar]())
    var theta = List[Float32]()
    for k in range(items):  # driver-loop: over the stack's matrices
        var made = CosSin()
        var at: List[Int] = [a[unsafe_offset=LINALG_FN_IN0] + k * m * m * _word[PAIRS]()]
        if len(blocks) > 0:
            at = [blocks[4 * k], blocks[4 * k + 1], blocks[4 * k + 2], blocks[4 * k + 3]]
        # (each answer moved out of `made` into its stack's list, not copied)
        for which in range(4):  # small-loop(U1, U2, V1h, V2h)
            answers[which].append(Planar(0, 0, False))
        comptime if PAIRS:
            fc_cossin[DEVICE](a, _stays(a), at, m, p, w, q[unsafe_offset=5] != 0, made)
        else:
            fx_cossin(a, at, _there(a), m, p, w, q[unsafe_offset=5] != 0, made)
        swap(answers[0][k], made.u1)
        swap(answers[1][k], made.u2)
        swap(answers[2][k], made.v1h)
        swap(answers[3][k], made.v2h)
        theta.extend(made.theta.copy())
    var none = List[Planar]()
    if q[unsafe_offset=4] != 0:
        # separate: ((u1, u2), theta, (v1h, v2h)); a side that is not wanted is two empty matrices, as LAPACK's
        if q[unsafe_offset=6] != 0:
            mx_field(a, String("u.0"), batch, p, p, answers[0])
            mx_field(a, String("u.1"), batch, m - p, m - p, answers[1])
        else:
            mx_field(a, String("u.0"), batch, 0, 0, none)
            mx_field(a, String("u.1"), batch, 0, 0, none)
        _f32_field(a, String("cs"), _joined(batch, [r]), theta)
        if q[unsafe_offset=7] != 0:
            mx_field(a, String("vh.0"), batch, w, w, answers[2])
            mx_field(a, String("vh.1"), batch, m - w, m - w, answers[3])
        else:
            mx_field(a, String("vh.0"), batch, 0, 0, none)
            mx_field(a, String("vh.1"), batch, 0, 0, none)
        var nesting = ResultNesting()
        nesting.as_tuple(String("u"), 2)
        nesting.as_tuple(String("vh"), 2)
        var results = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=LINALG_FN_RESULTS])
        results[].extend(nesting.fields())
        return
    if q[unsafe_offset=6] != 0:
        mx_field(a, String("u"), batch, m, m, _two_blocks(a, answers[0], answers[1], p, m))
    else:
        mx_field(a, String("u"), batch, 0, 0, none)
    # (the cosines and sines are real for a unitary matrix too)
    mx_stack_field(a, String("cs"), batch, m, m, _middle(a, theta, sizes, m, p, w, items, q[unsafe_offset=5] != 0))
    if q[unsafe_offset=7] != 0:
        mx_field(a, String("vh"), batch, m, m, _two_blocks(a, answers[2], answers[3], w, m))
    else:
        mx_field(a, String("vh"), batch, 0, 0, none)


def _two_blocks(a: MxIntPtr, first: List[Planar], second: List[Planar], p: Int, m: Int) raises -> List[Planar]:
    """diag(first, second) of each pair, first p x p, laid out by the kit."""
    var out = List[Planar]()
    for k in range(len(first)):  # driver-loop: over the stack's matrices
        var kit = _kit(a)
        try:
            var one = mx_lend(kit, first[k])
            var two = mx_lend(kit, second[k])
            var right = KitPair(kit.zeros(p, m - p), -1)
            var left = KitPair(kit.zeros(m - p, p), -1)
            var top = mx_beside(kit, one, right)
            var low = mx_beside(kit, left, two)
            var whole = mx_above(kit, top, low)
            out.append(mx_end(a, kit, whole))
        finally:
            kit.close()
    return out^


def _middle(a: MxIntPtr, theta: List[Float32], sizes: List[Int], m: Int, p: Int, q: Int, items: Int,
            swap_sign: Bool) raises -> List[Planar]:
    """SciPy's CS from the angles: the cosines, the sines (the upper right ones negative; swap_sign: the lower left ones)
    and the four identity blocks. A row has at most two words that are not zero, so CS is two sums' worth of the identity's
    rows, each times its own word: the kit's moves and products, whose arguments are the m rows' columns and words."""
    var r = sizes[0]
    var n11 = sizes[1]
    var n12 = sizes[2]
    var n21 = sizes[3]
    var n22 = sizes[4]
    var right = Float32(1.0) if swap_sign else Float32(-1.0)
    var out = List[Planar]()
    for k in range(items):  # driver-loop: over the stack's matrices
        var kit = _kit(a)
        try:
            # row m: zeros
            var unit = kit.eye(m + 1, m)
            var first_at = kit.zeros(1, m)
            var first_by = kit.constant(Float32(1.0), m, 1)
            var second_at = kit.constant(Float32(m), 1, m)
            var second_by = kit.constant(Float32(1.0), m, 1)
            var at = kit.ptr(first_at)
            var by = kit.ptr(first_by)
            var then_at = kit.ptr(second_at)
            var then_by = kit.ptr(second_by)
            for i in range(n11):  # small-loop(the identity blocks' rows)
                at[unsafe_offset=i] = Float32(i)
            for i in range(n12):  # small-loop(the same)
                at[unsafe_offset=n11 + r + i] = Float32(q + n22 + r + i)
                by[unsafe_offset=n11 + r + i] = right
            for i in range(n21):  # small-loop(the same)
                at[unsafe_offset=p + n22 + r + i] = Float32(n11 + r + i)
                by[unsafe_offset=p + n22 + r + i] = -right
            for i in range(n22):  # small-loop(the same)
                at[unsafe_offset=p + i] = Float32(q + i)
            for i in range(r):  # small-loop(the angles: a cosine and a sine in two rows each)
                var c = identical_cos(theta[k * r + i])
                var s = identical_sin(theta[k * r + i])
                at[unsafe_offset=n11 + i] = Float32(n11 + i)
                by[unsafe_offset=n11 + i] = c
                then_at[unsafe_offset=n11 + i] = Float32(q + n22 + i)
                then_by[unsafe_offset=n11 + i] = right * s
                at[unsafe_offset=p + n22 + i] = Float32(q + n22 + i)
                by[unsafe_offset=p + n22 + i] = c
                then_at[unsafe_offset=p + n22 + i] = Float32(n11 + i)
                then_by[unsafe_offset=p + n22 + i] = -right * s
            var ones = kit.take_rows(unit, first_at)
            var twos = kit.take_rows(unit, second_at)
            var main = kit.ew(OP_MUL, ones, first_by)
            var side = kit.ew(OP_MUL, twos, second_by)
            var cs = kit.ew(OP_ADD, main, side)
            out.append(mx_end(a, kit, KitPair(cs, -1)))
        finally:
            kit.close()
    return out^


def _ldl[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, mut notes: MfNotes) raises:
    """ldl (array A): ints 0 lower, 1 check_finite, 2 hermitian (read for a complex A). Fields lu, d and perm (int64)."""
    var given = linalg_fn_shape(a, 0)
    var batch = _batch_of(given, 2)
    var items = _batch_items(String("ldl"), len(batch) > 0, batch)
    if q[unsafe_offset=1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(given))
    var shape = _core2(given)
    var n = shape[len(shape) - 1]
    if shape[len(shape) - 2] != n:
        raise Error("ValueError: The input array \"a\" should be square.")
    if q[unsafe_offset=1] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(given))
    if _is_complex(a):
        _pair_ldl[DEVICE](a, q, batch, items, n, notes)
        return
    var square = _joined(batch, [n, n])
    if _stays(a):
        # the factors stay on the device; the permutation, whole numbers, is a host field
        var lu_at = _made_there(a, String("lu"), square, True)
        var d_at = _made_there(a, String("d"), square, True)
        var order = List[UInt8](length=max(items * n * 8, 8), fill=UInt8(0))
        ld_run[DEVICE](a[unsafe_offset=LINALG_FN_IN0], items, n, q[unsafe_offset=0] != 0, F32Ptr(unsafe_from_address=lu_at),
                       F32Ptr(unsafe_from_address=d_at), LdI64Ptr(unsafe_from_address=Int(order.unsafe_ptr())), True)
        linalg_fn_field(a, String("perm"), FN_I64, _joined(batch, [n]), order^)
        return
    # the answers' own words, which the run writes (the whole stack in one)
    var lu = List[UInt8](length=max(items * n * n * 4, 8), fill=UInt8(0))
    var d = List[UInt8](length=max(items * n * n * 4, 8), fill=UInt8(0))
    var perm = List[UInt8](length=max(items * n * 8, 8), fill=UInt8(0))
    if items * n > 0:
        ld_run[DEVICE](a[unsafe_offset=LINALG_FN_IN0], items, n, q[unsafe_offset=0] != 0, F32Ptr(unsafe_from_address=Int(lu.unsafe_ptr())),
                       F32Ptr(unsafe_from_address=Int(d.unsafe_ptr())), LdI64Ptr(unsafe_from_address=Int(perm.unsafe_ptr())))
    linalg_fn_field(a, String("lu"), FN_F32, square, lu^)
    linalg_fn_field(a, String("d"), FN_F32, square, d^)
    linalg_fn_field(a, String("perm"), FN_I64, _joined(batch, [n]), perm^)


def _turning_diagonal(a: MxIntPtr, at: Int, n: Int) raises -> Bool:
    """Whether a diagonal entry of the complex64 n x n matrix at device address `at` has an imaginary part: n words home."""
    var kit = _kit(a)
    try:
        var parts = mx_operand[True](kit, at, n, n, True)
        var line = kit.ptr(kit.strided(parts.im, n, n + 1))
        for i in range(n):  # small-loop(the diagonal: one word a row)
            if line[unsafe_offset=i] != Float32(0.0):
                return True
        return False
    finally:
        kit.close()


def _pair_ldl[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, batch: List[Int], items: Int, n: Int, mut notes: MfNotes) raises:
    """`_ldl` of complex64 matrices, its arguments checked. Matrices on the device are factored there and the factors stay."""
    var stays = _stays(a) and items * n > 0
    var words_of = 0 if stays else max(2 * items * n * n, 2)
    var lu = List[Float32](length=words_of, fill=Float32(0.0))
    var d = List[Float32](length=words_of, fill=Float32(0.0))
    var perm = List[Int64](length=max(items * n, 1), fill=Int64(0))
    var square = _joined(batch, [n, n])
    var lu_at = _pairs_made(a, String("lu"), square) if stays else Int(lu.unsafe_ptr())
    var d_at = _pairs_made(a, String("d"), square) if stays else Int(d.unsafe_ptr())
    if items * n > 0:
        var src = a[unsafe_offset=LINALG_FN_IN0]
        var lup = F32Ptr(unsafe_from_address=lu_at)
        var dp = F32Ptr(unsafe_from_address=d_at)
        if q[unsafe_offset=2] != 0:
            var ignored = False
            if stays:
                for k in range(items):  # driver-loop: over the stack's matrices
                    ignored = ignored or _turning_diagonal(a, src + 8 * k * n * n, n)  # (no read once one is found)
            else:
                var words = fn_lent[DType.float32](src, 2 * items * n * n)
                for t in range(items * n):  # small-loop(the diagonals: one word each, once per call)
                    if words[2 * (t * n + t % n) + 1] != Float32(0.0):
                        ignored = True
            if ignored:
                notes.add(2, String("scipy.linalg.ldl():\nThe imaginary parts of the diagonal are ignored. Use "
                    + "\"hermitian=False\" for factorization of complex symmetric arrays."))
            lc_run[True, DEVICE](src, items, n, q[unsafe_offset=0] != 0, lup, dp, perm, stays)
        else:
            lc_run[False, DEVICE](src, items, n, q[unsafe_offset=0] != 0, lup, dp, perm, stays)
    if not stays:
        _own_field(a, String("lu"), square, lu)  # (written through their addresses above)
        _own_field(a, String("d"), square, d)
    linalg_fn_field(a, String("perm"), FN_I64, _joined(batch, [n]), result_bytes(perm.unsafe_ptr(), items * n))


def _sketch[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """clarkson_woodruff_transform (array input_matrix): ints 0 sketch_size, 1 the seed, 2 seed given."""
    var shape = linalg_fn_shape(a, 0)
    if len(shape) < 2:
        raise Error("ValueError: mojolearn.linalg.clarkson_woodruff_transform: input_matrix must be 2-D, got shape "
            + shape_text(shape))
    var size = q[unsafe_offset=0]
    if size < 1:
        raise Error("ValueError: mojolearn.linalg.clarkson_woodruff_transform: sketch_size must be at least 1, got "
            + String(size))
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("_batch_dot"), len(batch) > 0, batch)
    var count = shape[len(shape) - 2]
    var cols = shape[len(shape) - 1]
    var seed = UInt64(q[unsafe_offset=1])
    if q[unsafe_offset=2] == 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.linalg.clarkson_woodruff_transform"))
    # (a sketch adds rows with signs, so a row of pairs is a row of twice as many real words)
    var width = 2 * cols if _is_complex(a) else cols
    if _stays(a):
        var made = _joined(batch, [size, cols])
        var to = _pairs_made(a, String("sketch"), made) if _is_complex(a) else _made_there(a, String("sketch"), made, True)
        sk_apply[DEVICE](UInt32((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF)), a[unsafe_offset=LINALG_FN_IN0], items, count, width,
                         F32Ptr(unsafe_from_address=to), size, True)
        return
    var words = List[Float32](length=max(items * size * width, 1), fill=Float32(0.0))
    if count * cols > 0:
        sk_apply[DEVICE](UInt32((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF)), a[unsafe_offset=LINALG_FN_IN0], items, count, width,
                         F32Ptr(unsafe_from_address=Int(words.unsafe_ptr())), size)
    _own_field(a, String("sketch"), _joined(batch, [size, cols]), words)


# ---------------------------------------------------------------- banded eigenproblems


def _pair_banded[DEVICE: Bool](a: MxIntPtr, batch: List[Int], items: Int, rows: Int, n: Int, lower: Bool, select: Int,
                               lo: Float64, hi: Float64, only: Bool) raises:
    """`_eig_banded` of Hermitian bands (complex64), its arguments checked: the eigenvalues and vectors by
    decomposition/cplx_eigh_run.mojo `cx_eigh`, which reads the band, and the wanted ones of them (select 1: in (lo, hi]; 2:
    the indices lo .. hi)."""
    var values = List[Float32]()
    var vectors = List[Planar]()
    var width = 0
    for k in range(items):  # driver-loop: over the stack's matrices
        var w = List[Float32]()
        var v = CxVectors()
        cx_eigh[DEVICE](a[unsafe_offset=LINALG_FN_IN0] + k * rows * n * 8, _stays(a), n, rows, lower, not only, w, v)
        var first = 0
        var last = n
        if select == 2:
            first = Int(lo)
            last = Int(hi) + 1
        elif select == 1:
            while first < n and not (Float64(w[first]) > lo):  # small-loop(the eigenvalues, ascending)
                first += 1
            last = first
            while last < n and Float64(w[last]) <= hi:  # small-loop(the eigenvalues, ascending)
                last += 1
        if k > 0 and last - first != width:
            raise Error("ValueError: all input arrays must have the same shape")
        width = last - first
        for i in range(first, last):  # small-loop(the eigenvalues)
            values.append(w[i])
        if not only:
            vectors.append(fc_columns(a, v, n, first, last))
    _f32_field(a, String("w"), _joined(batch, [width]), values)
    if not only:
        mx_field(a, String("v"), batch, n, width, vectors)


def _eig_banded[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P, values_only: Bool) raises:
    """eig_banded and eigvals_banded (array a_band): ints 0 lower, 1 eigvals_only, 2 check_finite, 3 select (0 'a', 1 'v', 2
    'i'), 4 select_range given; select_range lent at address 14 (int 15 its count, int 5 its exact flag). The band is laid
    out as a triangle of its matrix by the kit and solved by linalg.eigh's body, which reduces it to a tridiagonal one."""
    var shape = linalg_fn_shape(a, 0)
    var name = String("eigvals_banded") if values_only else String("eig_banded")
    var batch = _batch_of(shape, 2)
    var items = _batch_items(name, len(batch) > 0, batch)
    if q[unsafe_offset=2] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2:
        raise Error("ValueError: expected a 2-D array")
    var rows = shape[len(shape) - 2]
    var n = shape[len(shape) - 1]
    var only = values_only or q[unsafe_offset=1] != 0
    if rows * n == 0:
        _f32_field(a, String("w"), _joined(batch, [0]), List[Float32]())
        if not only:
            _own_field(a, String("v"), _joined(batch, [0, 0]), List[Float32]())
        return
    if q[unsafe_offset=2] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var lo = Float64(0.0)
    var hi = Float64(0.0)
    if q[unsafe_offset=3] != 0:
        var count = q[unsafe_offset=LINALG_FN_COUNT] if q[unsafe_offset=4] != 0 else 0
        if count == 2 and a[unsafe_offset=_EIGH_A_INDEX] != 0:
            if q[unsafe_offset=5] != 0:
                lo = Float64(_I64P(unsafe_from_address=a[unsafe_offset=_EIGH_A_INDEX])[unsafe_offset=0])
                hi = Float64(_I64P(unsafe_from_address=a[unsafe_offset=_EIGH_A_INDEX])[unsafe_offset=1])
            else:
                lo = _F64P(unsafe_from_address=a[unsafe_offset=_EIGH_A_INDEX])[unsafe_offset=0]
                hi = _F64P(unsafe_from_address=a[unsafe_offset=_EIGH_A_INDEX])[unsafe_offset=1]
        if count != 2 or hi < lo:
            raise Error("ValueError: select_range must be a 2-element array-like in nondecreasing order")
        if q[unsafe_offset=3] == 2:
            if q[unsafe_offset=5] == 0:
                raise Error("ValueError: when using select=\"i\", select_range must contain integers, got dtype float64 (d)")
            if lo < 0.0 or hi >= Float64(n):
                raise Error("ValueError: select_range out of bounds")
    var cells = n * n
    if _is_complex(a):
        _pair_banded[DEVICE](a, batch, items, rows, n, q[unsafe_offset=0] != 0, q[unsafe_offset=3], lo, hi, only)
        return
    # (a band on the device: its matrices lie there too, and linalg.eigh's lent body reads them; the call owns their words.
    # A host band of a GPU's call goes up once and is laid out there too, in `rooms`: `_eigh`'s laid_there)
    var there = _lies(a, 0)
    var laid = there or DEVICE
    var rooms = LentAnswers(True)
    var full = List[Float32](unsafe_uninit_length=1 if laid else items * cells)
    var full_at = Int(full.unsafe_ptr())
    if there:
        full_at = _lent_call(a)[].made.room(items * cells)
    elif laid:
        full_at = rooms.room(items * cells)
    var lower = q[unsafe_offset=0] != 0
    var used = min(rows, n)
    for t in range(items):  # driver-loop: over the stack's matrices
        # A row j of the turned band, put n + 1 words after the one before, starts on the diagonal: read n words a row, the
        # lower form's rows (d = 0, 1, .. below the diagonal) are those of the upper triangle, and the upper form's
        # (d = used - 1, .., 0 above it), read from word used - 1 on, those of the lower one. The band's unused places fall
        # in the other triangle or outside; the solver reads one triangle.
        var kit = _kit(a)
        try:
            var skipped = 0 if lower else rows - used
            var band = mx_on(kit, a[unsafe_offset=LINALG_FN_IN0] + (t * rows + skipped) * n * 4, used, n, there)
            var turned = kit.transpose(band)
            var fill = kit.zeros(n, n + 1 - used)
            var wide = kit.hstack2(turned, fill)
            # (n (n + 1) words, and used <= n: the n^2 from word used - 1 on are inside; the words before it are unused places)
            var first = 0 if lower else used - 1
            if laid:
                kit.land(kit.strided(wide, cells, 1, first), full_at + t * cells * 4)
            else:
                unsafe_memcpy(dest=mx_at(full).unsafe_offset(t * cells), src=kit.ptr(wide).unsafe_offset(first), count=cells)
        finally:
            kit.close()
    # linalg.eigh's request on the laid out stack: this call's own words
    var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
    for k in range(LINALG_FN_ADDRESSES):  # small-loop(the request's address words, once per call)
        own[k] = a[unsafe_offset=k]
    var ints = List[Int](length=LINALG_FN_INTS, fill=0)
    var block = List[Int64](length=9, fill=Int64(0))
    block[0] = Int64(len(batch) + 2)
    for k in range(len(batch)):  # small-loop(the stack's axes)
        block[1 + k] = Int64(batch[k])
    block[1 + len(batch)] = Int64(n)
    block[2 + len(batch)] = Int64(n)
    own[LINALG_FN_CALL] = a[unsafe_offset=LINALG_FN_CALL]
    own[LINALG_FN_IN0] = full_at
    own[LINALG_FN_SHAPE0] = Int(block.unsafe_ptr())
    own[LINALG_FN_SHAPE0 + 1] = 0
    ints[_EIGH_Q_LOWER] = 0 if lower else 1  # the triangle that the band was laid out in, above
    ints[_EIGH_Q_VALUES_ONLY] = 1 if only else 0
    ints[_EIGH_Q_TYPE] = 1
    ints[_EIGH_Q_CHECK_FINITE] = 0
    var whole = List[Int64](length=2, fill=Int64(0))
    var bounds = List[Float64](length=2, fill=Float64(0.0))
    if q[unsafe_offset=3] == 2:
        whole[0] = Int64(Int(lo))
        whole[1] = Int64(Int(hi))
        own[_EIGH_A_INDEX] = Int(whole.unsafe_ptr())
        ints[_EIGH_Q_INDEX] = 1
        ints[_EIGH_Q_INDEX_EXACT] = 1
        ints[LINALG_FN_COUNT] = 2
    elif q[unsafe_offset=3] == 1:
        bounds[0] = lo
        bounds[1] = hi
        own[_EIGH_A_VALUE] = Int(bounds.unsafe_ptr())
        ints[_EIGH_Q_VALUE] = 1
        ints[_EIGH_Q_VALUE_COUNT] = 2
    var floats = List[Float64](length=LINALG_FN_FLOATS, fill=Float64(0.0))
    if q[unsafe_offset=3] == 1 and lo == hi:
        # (an empty interval: eigh refuses it; SciPy's sbevx answers no eigenvalue)
        _f32_field(a, String("w"), _joined(batch, [0]), List[Float32]())
        if not only:
            _f32_field(a, String("v"), _joined(batch, [n, 0]), List[Float32]())
        return
    _eigh(MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), MxIntPtr(unsafe_from_address=Int(ints.unsafe_ptr())),
          _F64P(unsafe_from_address=Int(floats.unsafe_ptr())), False, laid and not there)
    _ = rooms^  # the laid out stack: the solves have waited
    _ = len(own)  # read through their addresses by the call above
    _ = len(ints)
    _ = len(floats)
    _ = len(block)
    _ = len(full)
    _ = len(whole)
    _ = len(bounds)


# ---------------------------------------------------------------- Toeplitz and circulant


def _toeplitz[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """matmul_toeplitz (arrays c, r (None: c), x): int 0 check_finite."""
    var sc = linalg_fn_shape(a, 0)
    var has_r = linalg_fn_given(a, 1)
    var sr = linalg_fn_shape(a, 1) if has_r else sc.copy()
    var sx = linalg_fn_shape(a, 2)
    var first: List[Int] = [1]
    if len(sc) == 0:
        sc = first.copy()
    if len(sr) == 0:
        sr = first.copy()
    var c_batch = _batch_of(sc, 1)
    var r_batch = _batch_of(sr, 1)
    var one = len(sx) < 2
    var x_batch = _batch_of(sx, 1 if one else 2)
    var both = _broadcast_batch(c_batch, r_batch)
    var batch = _broadcast_batch(both, x_batch)
    var items = _batch_items(String("_matmul_toepltiz"), len(batch) > 0, batch)
    var which_r = 1 if has_r else 0
    if q[unsafe_offset=0] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(sc))
        _finite_or_refuse(a, which_r, linalg_fn_count(sr))
        _finite_or_refuse(a, 2, linalg_fn_count(sx))
    var rows = sc[len(sc) - 1]
    var inner = sr[len(sr) - 1]
    var x_rows = sx[0] if len(sx) == 1 else 1
    var cols = 1
    if not one:
        x_rows = sx[len(sx) - 2]
        cols = sx[len(sx) - 1]
    if x_rows != inner:
        raise Error("ValueError: Incompatible dimensions.")
    var core: List[Int] = [rows]
    if not one:
        core.append(cols)
    if not _is_complex(a) and rows * inner * cols > 0:
        # one field for the stack, written where it is
        var y = StackOut(a, String("y"), _joined(batch, core))
        for k in range(items):  # driver-loop: over the stack's products
            tf_product[DEVICE](a, _item_at[False](a, 0, k, batch, c_batch, rows), _lies(a, 0), rows,
                               _item_at[False](a, which_r, k, batch, r_batch, inner), _lies(a, which_r), inner,
                               _item_at[False](a, 2, k, batch, x_batch, inner * cols), _lies(a, 2), cols,
                               y.at + 4 * k * rows * cols, y.there)
        y.end(a)
        return
    var stays = _stays(a) and items * rows * inner * cols > 0
    var words = List[Float32](length=0 if stays else max(items * rows * cols * (2 if _is_complex(a) else 1), 1),
                              fill=Float32(0.0))
    var y_at = _pairs_made(a, String("y"), _joined(batch, core)) if stays else Int(words.unsafe_ptr())
    if rows * inner * cols > 0:
        for k in range(items):  # driver-loop: over the stack's products
            tf_pair_product[DEVICE](a, stays, _item_at[True](a, 0, k, batch, c_batch, rows), rows,
                                    _item_at[True](a, which_r, k, batch, r_batch, inner), inner, not has_r,
                                    _item_at[True](a, 2, k, batch, x_batch, inner * cols), cols,
                                    y_at + 8 * k * rows * cols)
    if not stays:
        _own_field(a, String("y"), _joined(batch, core), words)  # (written through its address above)


def _axis_last(shape: List[Int], axis: Int) -> List[Int]:
    """The order of the axes that puts `axis` last."""
    var order = List[Int]()
    for k in range(len(shape)):  # small-loop(the array's axes)
        if k != axis:
            order.append(k)
    order.append(axis)
    return order^


def _moved_there(a: MxIntPtr, src: Int, shape: List[Int], order: List[Int], dst: Int) raises:
    """`_moved` of an array of the call's words on the device to device address `dst`: the kit's one move, published."""
    var extents = List[Int]()
    var strides = List[Int]()
    var parts = 2 if _is_complex(a) else 1  # (a pair's two words are one more axis, the last)
    for t in range(len(order) + parts - 1):  # small-loop(the array's axes)
        var extent = 2
        var stride = 1
        if t < len(order):
            extent = shape[order[t]]
            stride = parts
            for axis in range(order[t] + 1, len(shape)):
                stride *= shape[axis]
        # neighbours that stay neighbours are one axis: the kit's move takes eight, and eight of pairs would be nine
        var last = len(extents) - 1
        if last >= 0 and strides[last] == stride * extent:
            extents[last] *= extent
            strides[last] = stride
        else:
            extents.append(extent)
            strides.append(stride)
    var kit = _kit(a)
    try:
        var turned = kit.permute(kit.lend(src, 1, parts * linalg_fn_count(shape)), extents, strides)
        kit.land(turned, dst)
    finally:
        kit.close()


def _axis_moved(a: MxIntPtr, which: Int, count: Int, shape: List[Int], axis: Int, mut held: List[Float32]) raises -> Int:
    """The address of input `which`, `count` words, with `axis` last: its own words where it is last already, else a copy
    where the input lies (`held`, or device words of the call)."""
    var at = a[unsafe_offset=LINALG_FN_IN0 + which]
    if axis == len(shape) - 1:
        return at
    if _lies(a, which):
        var there = _lent_call(a)[].made.room(2 * count if _is_complex(a) else count)
        _moved_there(a, at, shape, _axis_last(shape, axis), there)
        return there
    held = _moved(a, at, shape, _axis_last(shape, axis))
    return Int(held.unsafe_ptr())


def _moved(a: MxIntPtr, src: Int, shape: List[Int], order: List[Int]) -> List[Float32]:
    """The array of the call's words at `src` with its axes in `order` (a pair's two words are one more axis, the last)."""
    var extents = shape.copy()
    var axes = order.copy()
    if _is_complex(a):
        axes.append(len(extents))
        extents.append(2)
    var words = List[Float32](length=linalg_fn_count(extents), fill=Float32(0.0))
    _permute_axes(MxF32Ptr(unsafe_from_address=src), mx_at(words), extents, axes)
    return words^


def _circulant[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """solve_circulant (arrays c, b): ints 0 singular (0 'raise', 1 'lstsq'), 1 tol given, 2 caxis, 3 baxis, 4 outaxis;
    float 0 tol."""
    var sc = linalg_fn_shape(a, 0)
    var sb = linalg_fn_shape(a, 1)
    var first: List[Int] = [1]
    if len(sc) == 0:
        sc = first.copy()
    if len(sb) == 0:
        sb = first.copy()
    var caxis = q[unsafe_offset=2] + len(sc) if q[unsafe_offset=2] < 0 else q[unsafe_offset=2]
    if caxis < 0 or caxis >= len(sc):
        raise Error("ValueError: 'caxis' entry is out of bounds")
    var baxis = q[unsafe_offset=3] + len(sb) if q[unsafe_offset=3] < 0 else q[unsafe_offset=3]
    if baxis < 0 or baxis >= len(sb):
        raise Error("ValueError: 'baxis' entry is out of bounds")
    var n = sc[caxis]
    if sb[baxis] != n:
        raise Error("ValueError: Shapes of c " + shape_text(sc) + " and b " + shape_text(sb) + " are incompatible")
    var count_c = linalg_fn_count(sc)
    var count_b = linalg_fn_count(sb)
    if count_b == 0 or count_c == 0:
        _own_field(a, String("x"), sb, List[Float32](length=2 * max(count_b, 1), fill=Float32(0.0)))
        return
    _finite_or_refuse(a, 0, count_c)
    _finite_or_refuse(a, 1, count_b)
    var cw = List[Float32]()
    var bw = List[Float32]()
    var c_at = _axis_moved(a, 0, count_c, sc, caxis, cw)
    var b_at = _axis_moved(a, 1, count_b, sb, baxis, bw)
    var c_batch = List[Int]()
    for k in range(len(sc)):  # small-loop(c's axes)
        if k != caxis:
            c_batch.append(sc[k])
    var b_batch = List[Int]()
    for k in range(len(sb)):  # small-loop(b's axes)
        if k != baxis:
            b_batch.append(sb[k])
    var batch = _broadcast_batch(c_batch, b_batch)
    var systems = _items_of(batch)
    var c_of = List[Int](capacity=systems)
    var b_of = List[Int](capacity=systems)
    for k in range(systems):  # small-loop(one pair of indices per system)
        c_of.append(_bcast_index(k, batch, c_batch))
        b_of.append(_bcast_index(k, batch, b_batch))
    var x = tf_circulant[DEVICE](a, c_at, _lies(a, 0), count_c // n, b_at, _lies(a, 1), count_b // n, n, c_of, b_of,
                                 q[unsafe_offset=1] != 0, f[unsafe_offset=0], q[unsafe_offset=0] != 0, _is_complex(a))
    _ = len(cw)  # read through their addresses above
    _ = len(bw)
    var made = _joined(batch, [n])
    var last = len(made) - 1
    var outaxis = q[unsafe_offset=4] + len(made) if q[unsafe_offset=4] < 0 else q[unsafe_offset=4]
    if outaxis < 0 or outaxis > last:
        raise Error("ValueError: destination: axis " + String(q[unsafe_offset=4]) + " is out of bounds for array of dimension "
            + String(len(made)))
    if outaxis == last and not x.on_device():
        _own_field(a, String("x"), made, x.re)
        return
    # np.moveaxis(x, -1, outaxis)
    var order = List[Int]()
    for k in range(last):  # small-loop(the answer's axes)
        if k == outaxis:
            order.append(last)
        order.append(k)
    if outaxis == last:  # (an answer on the device: the axes as they are, by the same move)
        order.append(last)
    var shape = List[Int]()
    for k in range(len(order)):  # small-loop(the answer's axes)
        shape.append(made[order[k]])
    if x.on_device() and _is_complex(a):
        _moved_there(a, x.at(0), made, order, _pairs_made(a, String("x"), shape))
        return
    if x.on_device():
        var dst = StackOut(a, String("x"), shape)
        _moved_there(a, x.at(0), made, order, dst.at)
        dst.end(a)
        return
    var turned = _moved(a, x.at(0), made, order)
    _ = len(x.re)  # read through its address above
    _own_field(a, String("x"), shape, turned)


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool, PAIRS: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut notes: MfNotes) raises:
    if operation <= MX_FUNM:
        _matrix_function[DEVICE, PAIRS](operation, a, q, f, notes)
        if operation == MX_FUNM and q[unsafe_offset=1] == 0:
            _estimates[DEVICE, PAIRS](a)
    elif operation == MX_FRECHET:
        _frechet[DEVICE, PAIRS](a, q)
    elif operation == MX_EXPM_COND:
        _expm_cond[DEVICE, PAIRS](a, q)
    elif operation == MX_SYLVESTER:
        _sylvester[DEVICE, PAIRS](a, notes)
    elif operation == MX_LYAPUNOV or operation == MX_DISCRETE_LYAPUNOV:
        _lyapunov[DEVICE, PAIRS](a, q, operation == MX_DISCRETE_LYAPUNOV, notes)
    elif operation == MX_CARE or operation == MX_DARE:
        _riccati[DEVICE, PAIRS](a, q, operation == MX_DARE)
    elif operation == MX_QZ or operation == MX_ORDQZ:
        _qz[DEVICE](a, q, operation == MX_ORDQZ)
    elif operation == MX_RSF2CSF:
        _rsf2csf[DEVICE, PAIRS](a, q)
    elif operation == MX_QR_MULTIPLY:
        _qr_multiply[DEVICE, PAIRS](a, q)
    elif operation == MX_RQ:
        _rq[DEVICE, PAIRS](a, q)
    elif operation == MX_PINVH:
        _pinvh[DEVICE, PAIRS](a, q, f)
    elif operation == MX_ANGLES:
        _angles[DEVICE, PAIRS](a)
    elif operation == MX_COSSIN:
        _cossin[DEVICE, PAIRS](a, q)
    elif operation == MX_LDL:
        _ldl[DEVICE](a, q, notes)
    elif operation == MX_SKETCH:
        _sketch[DEVICE](a, q)
    elif operation == MX_EIG_BANDED or operation == MX_EIGVALS_BANDED:
        _eig_banded[DEVICE](a, q, f, operation == MX_EIGVALS_BANDED)
    elif operation == MX_TOEPLITZ:
        _toeplitz[DEVICE](a, q)
    else:
        _circulant[DEVICE](a, q, f)


def linalg_matrix_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                                      context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.matrix.v1" on the column DEVICE names (module note)."""
    try:
        if (na != LINALG_FN_ADDRESSES or np != LINALG_FN_INTS or nf != LINALG_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.linalg matrix entry: the request layout differs")
        if operation < 0 or operation >= MX_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg matrix entry: unknown operation " + String(operation))
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var notes = MfNotes()
        var a = MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = MxIntPtr(unsafe_from_address=pp)
        var widened = List[List[Float32]]()
        var there = _lent_mask(a, q)
        var complex = _find_complex(a, q)
        var f = _F64P(unsafe_from_address=ff)
        if there != 0:
            var call = LentCall(there)
            a[unsafe_offset=LINALG_FN_CALL] = Int(MutPointer(to=call))
            if complex:
                call.there = _complex_there(a, q, there)
                _run[DEVICE, True](operation, a, q, f, notes)
            else:
                _run[DEVICE, False](operation, a, q, f, notes)
            call.give(fields)
        elif complex:
            _complex_operands(a, q, widened)
            _run[DEVICE, True](operation, a, q, f, notes)
        else:
            _run[DEVICE, False](operation, a, q, f, notes)
        _ = len(widened)  # read through their addresses by the operation above
        result_notices_append(fields, notes.texts, notes.categories)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
