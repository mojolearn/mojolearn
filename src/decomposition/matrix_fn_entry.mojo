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

CARE: once per call outside the loops over a stack. No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy
from checks.numerics import identical_cos, identical_sin
from core.fn_entry_kit import FN_C64, FN_F32, FN_I64
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import ResultArray, ResultNesting, result_notices_append
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from core.tensor_view import shape_text
from decomposition.eig_general_cells import GE_EPS
from decomposition.eig_general_run import GeRun
from decomposition.factor_fn_run import (
    CosSin, fx_cossin, fx_pinvh, fx_qr_multiply, fx_rq, fx_sizes, fx_subspace_angles,
)
from decomposition.ldl_run import SketchTable, ld_factor, sk_apply
from decomposition.mateq_run import (
    RiccatiInput, me_is_singular, me_is_symmetric, me_lyapunov_bilinear, me_lyapunov_direct, me_riccati, me_sylvester,
)
from decomposition.matfun_run import (
    MfNotes, mf_cos_sin, mf_cosh_sinh, mf_estimate, mf_frechet, mf_frechet_sps, mf_kronecker, mf_log, mf_power,
    mf_quotient, mf_sign, mf_sqrt,
)
from decomposition.planar_kit import KitPair, MxF32Ptr, MxIntPtr, mx_at, mx_field, mx_lend, mx_mul, mx_schur, mx_take
from decomposition.qz_form_run import GF_ALPHA, GF_BETA, GF_SDIM, gf_fields
from decomposition.qz_run import gq_run_device, gq_run_host
from decomposition.toeplitz_fourier import tf_circulant, tf_product
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import (
    LINALG_FN_ADDRESSES, LINALG_FN_COUNT, LINALG_FN_FLOATS, LINALG_FN_IN0, LINALG_FN_INTS, LINALG_FN_LIN,
    LINALG_FN_RESULTS, LINALG_FN_SHAPE0, linalg_fn_count, linalg_fn_entry_ref, linalg_fn_expm_into, linalg_fn_field,
    linalg_fn_given, linalg_fn_mint, linalg_fn_own_words, linalg_fn_shape, _batch_items, _batch_of, _bcast_index,
    _broadcast_batch, _eigh, _finite_or_refuse, _items_of, _kit, _lin_call, _permute_axes, _EIGH_A_INDEX,
    _EIGH_A_VALUE, _EIGH_Q_CHECK_FINITE, _EIGH_Q_INDEX, _EIGH_Q_INDEX_EXACT, _EIGH_Q_LOWER, _EIGH_Q_TYPE, _EIGH_Q_VALUE,
    _EIGH_Q_VALUES_ONLY, _EIGH_Q_VALUE_COUNT,
)
from x_decomp.cells import F32Ptr
from x_decomp.linalg_ops_lowbit_run import LIN_OP_SVDVALS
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
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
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


def _item_at(a: MxIntPtr, which: Int, item: Int, out_batch: List[Int], batch: List[Int], cells: Int) -> Int:
    """The address of input `which`'s matrix for the output's stack item."""
    return a[LINALG_FN_IN0 + which] + _bcast_index(item, out_batch, batch) * cells * 4


# ---------------------------------------------------------------- the functions of one matrix


def _matrix_function[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut notes: MfNotes) raises:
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
    if operation == MX_POWER and not (abs(f[0]) < Float64(2147483648.0)):
        raise Error("ValueError: mojolearn.linalg.fractional_matrix_power: t must be finite and below 2**31 in magnitude, "
            + "got " + String(f[0]))
    var n = shape[len(shape) - 1]
    var cells = n * n
    var parts = List[Planar]()
    if cells * items == 0:
        mx_field(a, name^, batch, n, n, parts)
        return
    var src = a[LINALG_FN_IN0]
    var kind = operation
    if operation == MX_FUNM:
        var kinds: List[Int] = [-1, MX_LOGM, MX_SQRTM, MX_SINM, MX_COSM, MX_SINHM, MX_COSHM, MX_TANHM]
        kind = kinds[q[0]]
    if kind < 0:
        var dst = List[Float32](length=items * cells, fill=Float32(0.0))
        linalg_fn_expm_into(a, src, dst, items, n)
        _f32_field(a, name^, shape, dst)
        return
    if kind <= MX_POWER:
        for k in range(items):  # driver-loop: over the stack's matrices (each is spread over the column)
            var at = src + k * cells * 4
            if kind == MX_SQRTM:
                parts.append(mf_sqrt[DEVICE](a, at, n, notes))
            elif kind == MX_LOGM:
                parts.append(mf_log[DEVICE](a, at, n, notes))
            elif kind == MX_SIGNM:
                parts.append(mf_sign[DEVICE](a, at, n))
            else:
                parts.append(mf_power[DEVICE](a, at, n, f[0]))
        mx_field(a, name^, batch, n, n, parts)
        return
    var cosines = List[Planar]()
    var sines = List[Planar]()
    if kind == MX_COSM or kind == MX_SINM or kind == MX_TANM:
        mf_cos_sin(a, src, items, n, cosines, sines)
    else:
        mf_cosh_sinh(a, src, items, n, cosines, sines)
    if kind == MX_TANM or kind == MX_TANHM:
        mf_quotient(a, cosines, sines, parts)
        mx_field(a, name^, batch, n, n, parts)
    elif kind == MX_COSM or kind == MX_COSHM:
        mx_field(a, name^, batch, n, n, cosines)
    else:
        mx_field(a, name^, batch, n, n, sines)


def _estimates[DEVICE: Bool](a: MxIntPtr) raises:
    """funm's second answer with disp=False: one error estimate per matrix (the shape admitted by `_matrix_function`)."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var n = shape[len(shape) - 1]
    var items = _items_of(batch)
    var words = List[Float32](length=max(items, 1), fill=GE_EPS)
    for k in range(items if n > 0 else 0):  # driver-loop: over the stack's matrices
        words[k] = mf_estimate[DEVICE](a[LINALG_FN_IN0] + k * n * n * 4, n)
    _f32_field(a, String("errest"), batch, words)


def _frechet(a: MxIntPtr, q: MxIntPtr) raises:
    """expm_frechet (arrays A, E): ints 0 method (0 None or 'SPS', 1 'blockEnlarge'), 1 compute_expm, 2 check_finite."""
    var sa = linalg_fn_shape(a, 0)
    var se = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(sa, 2)
    var e_batch = _batch_of(se, 2)
    var batch = _broadcast_batch(a_batch, e_batch)
    var items = _batch_items(String("expm_frechet"), len(a_batch) > 0 or len(e_batch) > 0, batch)
    if q[2] != 0:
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
        srcs.append(_item_at(a, 0, k, batch, a_batch, cells))
        dirs.append(_item_at(a, 1, k, batch, e_batch, cells))
    var exps = List[Planar]()
    var made = List[Planar]()
    var want = q[1] != 0
    if n > 0 and q[0] == 1:
        mf_frechet(a, srcs, dirs, n, exps, made, want)
    elif n > 0:
        for k in range(items):  # driver-loop: over the stack's pairs (each is spread over the column)
            var e = Planar(0, 0, False)
            var l = Planar(0, 0, False)
            mf_frechet_sps(a, srcs[k], dirs[k], n, want, e, l)
            if want:
                exps.append(e^)
            made.append(l^)
    if want:
        mx_field(a, String("expm_A"), batch, n, n, exps)
    mx_field(a, String("expm_frechet_AE"), batch, n, n, made)


def _expm_cond(a: MxIntPtr, q: MxIntPtr) raises:
    """expm_cond (array A): int 0 check_finite."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("expm_cond"), len(batch) > 0, batch)
    if q[0] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        raise Error("ValueError: expected a square matrix")
    var n = shape[len(shape) - 1]
    if n == 0:
        raise Error("ValueError: mojolearn.linalg.expm_cond: A holds no element")
    var cells = n * n
    var exps = List[Float32](length=items * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, a[LINALG_FN_IN0], exps, items, n)
    var kappa = List[Float32](length=items, fill=Float32(0.0))
    for k in range(items):  # driver-loop: over the stack's matrices
        var at = a[LINALG_FN_IN0] + k * cells * 4
        var kron = mf_kronecker(a, at, n)
        var values = List[Float32](length=cells, fill=Float32(0.0))
        var addresses: List[Int] = [Int(kron.unsafe_ptr()), Int(values.unsafe_ptr())]
        var params: List[Int] = [cells, cells]
        _ = _lin_call(linalg_fn_entry_ref(a, LINALG_FN_LIN), LIN_OP_SVDVALS, addresses, params)
        _ = len(kron)  # read through its address above
        var norms = List[Float32](length=2, fill=Float32(0.0))
        var kit = _kit(a)
        try:
            norm_reduce_into(kit.entry, at, mx_at(norms), 1, cells, 1, NORM_SUMSQ, Float32(0))
            norm_reduce_into(kit.entry, Int(exps.unsafe_ptr()) + k * cells * 4, mx_at(norms) + 1, 1, cells, 1, NORM_SUMSQ,
                             Float32(0))
        finally:
            kit.close()
        kappa[k] = Float32(Float64(values[0]) * Float64(norms[0]) / Float64(norms[1]))
    _ = len(exps)  # read through its address above
    _f32_field(a, String("kappa"), batch, kappa)


# ---------------------------------------------------------------- the matrix equations


def _close_note(mut notes: MfNotes, text: String):
    if len(notes.texts) == 0:
        notes.add(2, text.copy())


def _sylvester[DEVICE: Bool](a: MxIntPtr, mut notes: MfNotes) raises:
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
        _f32_field(a, String("x"), _joined(batch, core), List[Float32](length=items * core[0] * core[1],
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
        parts.append(me_sylvester[DEVICE](a, _item_at(a, 0, k, batch, a_batch, m * m), m,
                                          _item_at(a, 1, k, batch, b_batch, n * n), n,
                                          _item_at(a, 2, k, batch, q_batch, m * n), close))
        if close:
            _close_note(notes, String("Inputs \"a\" and \"-b\" have eigenvalues that are very close to or exactly equal. The "
                + "solution is obtained via perturbing the coefficients."))
    mx_field(a, String("x"), batch, m, n, parts)


def _lyapunov[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, discrete: Bool, mut notes: MfNotes) raises:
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
    if n > 0:
        for k in range(items):  # driver-loop: over the stack's equations
            var close = False
            var at = _item_at(a, 0, k, batch, a_batch, n * n)
            var right = _item_at(a, 1, k, batch, q_batch, n * n)
            if not discrete:
                parts.append(me_sylvester[DEVICE](a, at, n, 0, n, right, close))
            elif q[0] == 1 or (q[0] == 0 and n < 10):
                parts.append(me_lyapunov_direct(a, at, right, n))
            else:
                parts.append(me_lyapunov_bilinear[DEVICE](a, at, right, n, close))
            if close:
                _close_note(notes, String("Input \"a\" has an eigenvalue pair whose sum is very close to or exactly zero. The "
                    + "solution is obtained via perturbing the coefficients."))
    mx_field(a, String("x"), batch, n, n, parts)


def _riccati[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr, discrete: Bool) raises:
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
            at.append(_item_at(a, which, k, batch, batches[which], sizes[which]) if given[which] else 0)
        for which in range(2, 4):  # small-loop(q and r)
            if not me_is_symmetric(a, at[which], m if which == 2 else n):
                raise Error("ValueError: Matrix " + letters[which] + " should be symmetric/hermitian.")
        if not discrete and me_is_singular(a, at[3], n):
            raise Error("ValueError: Matrix r is numerically singular.")
        if given[4]:
            var rank = len(cores[4])
            _finite_or_refuse(a, 4, linalg_fn_count(linalg_fn_shape(a, 4)))
            if cores[4][rank - 1] != cores[4][rank - 2]:
                raise Error("ValueError: Matrix e should be square.")
            if cores[4][rank - 1] != m:
                raise Error("ValueError: Matrix a and e should have the same shape.")
            if me_is_singular(a, at[4], m):
                raise Error("ValueError: Matrix e is numerically singular.")
        if given[5]:
            var rank = len(cores[5])
            _finite_or_refuse(a, 5, linalg_fn_count(linalg_fn_shape(a, 5)))
            if cores[5][rank - 2] != m or cores[5][rank - 1] != n:
                raise Error("ValueError: Matrix b and s should have the same shape.")
        var equation = RiccatiInput(at[0], at[1], at[2], at[3], at[4], at[5], m, n)
        parts.append(me_riccati[DEVICE](a, equation, discrete, q[0] != 0))
    mx_field(a, String("x"), batch, m, m, parts)


# ---------------------------------------------------------------- the generalized Schur form


def _spread(address: Int, out_batch: List[Int], batch: List[Int], cells: Int, items: Int) -> List[Float32]:
    """A stack's matrices repeated as its broadcast asks."""
    var words = List[Float32](unsafe_uninit_length=max(items * cells, 1))
    var dst = mx_at(words)
    for k in range(items):  # driver-loop: over the stack's matrices, one copy each
        unsafe_memcpy(dest=dst + k * cells,
                      src=MxF32Ptr(unsafe_from_address=address) + _bcast_index(k, out_batch, batch) * cells, count=cells)
    return words^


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
    if q[0] != 0:
        _finite_or_refuse(a, 0, count_a)
        _finite_or_refuse(a, 1, count_b)
    var ra = len(sa)
    var rb = len(sb)
    if ra < 2 or rb < 2 or sa[ra - 1] != sa[ra - 2] or sb[rb - 1] != sb[rb - 2] or sa[ra - 1] != sb[rb - 1]:
        raise Error("ValueError: Array dimensions must be square and agree")
    if q[0] == 0 and count_a > 0 and not (
            host_all_finite_f32(MxF32Ptr(unsafe_from_address=a[LINALG_FN_IN0]), count_a)
            and host_all_finite_f32(MxF32Ptr(unsafe_from_address=a[LINALG_FN_IN0 + 1]), count_b)):
        raise Error("ValueError: mojolearn.linalg." + name + ": A and B must be finite (check_finite=False skips SciPy's "
            + "check, whose LAPACK answer is then undefined; this library refuses instead)")
    var n = sa[ra - 1]
    var fields = gf_fields(q[1] != 0)
    if n == 0:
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
        run.a = a[LINALG_FN_IN0]
        run.b = a[LINALG_FN_IN0 + 1]
        var held_a = List[Float32]()
        var held_b = List[Float32]()
        if _items_of(a_batch) != items:
            held_a = _spread(run.a, batch, a_batch, n * n, items)
            run.a = Int(held_a.unsafe_ptr())
        if _items_of(b_batch) != items:
            held_b = _spread(run.b, batch, b_batch, n * n, items)
            run.b = Int(held_b.unsafe_ptr())
        run.schur = True
        run.left = True
        run.right = True
        run.complex = q[1] != 0
        run.values = ordered
        if ordered:
            run.sort = q[2]
        comptime if DEVICE:
            gq_run_device[True](run, fields)
        else:
            gq_run_host[True](run, fields)
        _ = len(held_a)  # read through their addresses by the run
        _ = len(held_b)
    var made = List[ResultArray]()
    swap(made, fields.fields)
    var results = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_RESULTS])
    while len(made) > 0:  # small-loop(the run's fields, moved in their order)
        var field = made.pop(0)
        if field.name != fields.names[GF_SDIM]:
            results[].append(field^)


def _rsf2csf[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """rsf2csf (arrays T, Z): int 0 check_finite. T is quasi-triangular, so its own complex Schur form T = W S W^H is found
    block by block without a sweep, and Z W goes with it."""
    var st = linalg_fn_shape(a, 0)
    var sz = linalg_fn_shape(a, 1)
    var t_batch = _batch_of(st, 2)
    var z_batch = _batch_of(sz, 2)
    var batch = _broadcast_batch(t_batch, z_batch)
    var items = _batch_items(String("rsf2csf"), len(batch) > 0, batch)
    if q[0] != 0:
        _finite_or_refuse(a, 1, linalg_fn_count(sz))
        _finite_or_refuse(a, 0, linalg_fn_count(st))
    if len(sz) < 2 or sz[len(sz) - 1] != sz[len(sz) - 2]:
        raise Error("ValueError: Input 'Z' must be square.")
    if len(st) < 2 or st[len(st) - 1] != st[len(st) - 2]:
        raise Error("ValueError: Input 'T' must be square.")
    var n = st[len(st) - 1]
    if sz[len(sz) - 1] != n:
        raise Error("ValueError: Input array shapes must match: Z: " + shape_text(sz) + " vs. T: " + shape_text(st))
    if q[0] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(st))
    var ts = List[Planar]()
    var zs = List[Planar]()
    if n > 0:
        for k in range(items):  # driver-loop: over the stack's matrices
            var s = Planar(0, 0, True)
            var w = Planar(0, 0, True)
            mx_schur[DEVICE](_item_at(a, 0, k, batch, t_batch, n * n), n, s, w)
            var z = Planar(0, 0, True)
            var kit = _kit(a)
            try:
                var zk = KitPair(kit.borrow(_item_at(a, 1, k, batch, z_batch, n * n), n, n), -1)
                var wk = mx_lend(kit, w)
                var product = mx_mul(kit, zk, wk)
                z = mx_take(kit, product)
                _ = len(w.re)  # lent to the kit above
            finally:
                kit.close()
            if not z.is_complex():
                z.im = List[Float32](length=n * n, fill=Float32(0.0))
            ts.append(s^)
            zs.append(z^)
        mx_field(a, String("T"), batch, n, n, ts)
        mx_field(a, String("Z"), batch, n, n, zs)
        return
    var shape = _joined(batch, [0, 0])
    linalg_fn_field(a, String("T"), FN_C64, shape, List[UInt8](length=8, fill=UInt8(0)))
    linalg_fn_field(a, String("Z"), FN_C64, shape, List[UInt8](length=8, fill=UInt8(0)))


# ---------------------------------------------------------------- the composed factorizations


def _qr_multiply(a: MxIntPtr, q: MxIntPtr) raises:
    """qr_multiply (arrays a, c): ints 0 mode (0 'right', 1 'left'), 1 overwrite_c (a tall a's Q c then takes a c of M
    rows, as LAPACK's in-place product does)."""
    var sa = linalg_fn_shape(a, 0)
    var sc = linalg_fn_shape(a, 1)
    var left = q[0] != 0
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
        if c_rows != min(m, m if q[1] != 0 else n):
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
    for item in range(items):  # driver-loop: over the stack's pairs
        var product = Planar(rows, cols, False)
        var r = Planar(k, n, False)
        if m * n > 0 and c_rows * c_cols > 0:
            fx_qr_multiply(a, _item_at(a, 0, item, batch, a_batch, m * n), m, n,
                           _item_at(a, 1, item, batch, c_batch, c_rows * c_cols), c_rows, c_cols, left, product, r)
        elif m * n > 0:
            raise Error("ValueError: mojolearn.linalg.qr_multiply: c holds no element")
        products.append(product^)
        rs.append(r^)
    if one:
        var flat = List[Float32](length=items * rows * cols, fill=Float32(0.0))
        for item in range(items):  # driver-loop: over the stack's pairs, one copy each
            unsafe_memcpy(dest=mx_at(flat) + item * rows * cols, src=mx_at(products[item].re), count=rows * cols)
        _f32_field(a, String("CQ"), _joined(batch, [rows * cols]), flat)
    else:
        mx_field(a, String("CQ"), batch, rows, cols, products)
    mx_field(a, String("R"), batch, k, n, rs)


def _rq(a: MxIntPtr, q: MxIntPtr) raises:
    """rq (array a): ints 0 mode (0 'full', 1 'r', 2 'economic'), 1 check_finite."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("rq"), len(batch) > 0, batch)
    if q[1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2:
        raise Error("ValueError: expected matrix")
    var m = shape[len(shape) - 2]
    var n = shape[len(shape) - 1]
    var economic = q[0] == 2
    var want_q = q[0] != 1
    var k = min(m, n) if economic else n
    var rs = List[Planar]()
    var qs = List[Planar]()
    for item in range(items):  # driver-loop: over the stack's matrices
        var r = Planar(m, k, False)
        var qq = Planar(k, n, False)
        if m * n > 0:
            fx_rq(a, a[LINALG_FN_IN0] + item * m * n * 4, m, n, economic, want_q, r, qq)
        elif not economic:
            for i in range(n):  # small-loop(SciPy's Q of an empty matrix: the identity)
                qq.re[i * n + i] = Float32(1.0)
        rs.append(r^)
        qs.append(qq^)
    mx_field(a, String("R"), batch, m, k, rs)
    if want_q:
        mx_field(a, String("Q"), batch, k, n, qs)


def _pinvh(a: MxIntPtr, q: MxIntPtr, f: _F64P) raises:
    """pinvh (array a): ints 0 return_rank, 1 check_finite, 2 lower; floats 0 atol, 1 rtol, 2 atol given, 3 rtol given."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("pinvh"), len(batch) > 0, batch)
    if q[1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2 or shape[len(shape) - 1] != shape[len(shape) - 2]:
        raise Error("ValueError: expected square \"a\" matrix")
    if q[1] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var atol = f[0] if f[2] != 0.0 else 0.0
    var rtol = f[1] if f[3] != 0.0 else -1.0
    if atol < 0.0 or (f[3] != 0.0 and rtol < 0.0):
        raise Error("ValueError: atol and rtol values must be positive.")
    var n = shape[len(shape) - 1]
    var parts = List[Planar]()
    var ranks = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var rp = _I64P(unsafe_from_address=Int(ranks.unsafe_ptr()))
    for k in range(items if n > 0 else 0):  # driver-loop: over the stack's matrices
        var rank = 0
        parts.append(fx_pinvh(a, a[LINALG_FN_IN0] + k * n * n * 4, n, q[2] != 0, atol, rtol, rank))
        rp[k] = Int64(rank)
    mx_field(a, String("B"), batch, n, n, parts)
    if q[0] != 0:
        linalg_fn_field(a, String("rank"), FN_I64, batch, ranks^)


def _angles(a: MxIntPtr) raises:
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
    for item in range(items):  # driver-loop: over the stack's pairs
        var angles = List[Float32]()
        if m * n > 0 and k > 0:
            angles = fx_subspace_angles(a, _item_at(a, 0, item, batch, a_batch, m * n), n,
                                        _item_at(a, 1, item, batch, b_batch, m * k), k, m)
        if item == 0:
            width = len(angles)
        elif len(angles) != width:
            raise Error("ValueError: all input arrays must have the same shape")
        words.extend(angles^)
    _f32_field(a, String("theta"), _joined(batch, [width]), words)


def _four_blocks(a: MxIntPtr, mut shape: List[Int], mut p: Int, mut q: Int) raises -> List[Float32]:
    """[[X11, X12], [X21, X22]] of the four arrays (stacks broadcast), its shape, and X11's rows and columns, with SciPy's
    checks in its order (scipy/linalg/_decomp_cossin.py _cossin). One copy of each block, a row at a time."""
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
    var words = List[Float32](length=max(items * m * m, 1), fill=Float32(0.0))
    var dst = mx_at(words)
    for k in range(items):  # driver-loop: over the stack's matrices
        for which in range(4):  # small-loop(the four blocks)
            var rows = cores[which][0]
            var cols = cores[which][1]
            var src = MxF32Ptr(unsafe_from_address=_item_at(a, which, k, batch, batches[which], rows * cols))
            var to = dst + (k * m * m + (p * m if which >= 2 else 0) + (q if which % 2 == 1 else 0))
            for i in range(rows):  # small-loop(one copy a row)
                unsafe_memcpy(dest=to + i * m, src=src + i * cols, count=cols)
    shape = _joined(batch, [m, m])
    return words^


def _cossin(a: MxIntPtr, q: MxIntPtr) raises:
    """cossin (arrays X, or its four blocks X11, X12, X21, X22): ints 0 p, 1 p given, 2 q, 3 q given, 4 separate, 5
    swap_sign, 6 compute_u, 7 compute_vh."""
    var p = q[0] if q[1] != 0 else 0
    var w = q[2] if q[3] != 0 else 0
    var given = 1
    for which in range(1, 4):  # small-loop(the other three blocks)
        if linalg_fn_given(a, which):
            given += 1
    var shape = linalg_fn_shape(a, 0)
    var src = a[LINALG_FN_IN0]
    var whole = List[Float32]()
    if p == 0 and w == 0:
        if given != 4:
            raise Error("ValueError: When p and q are None, exactly four arrays should be in X, got " + String(given))
        whole = _four_blocks(a, shape, p, w)
        src = Int(whole.unsafe_ptr())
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
        fx_cossin(a, src + k * m * m * 4, m, p, w, q[5] != 0, made)
        answers[0].append(made.u1.copy())
        answers[1].append(made.u2.copy())
        answers[2].append(made.v1h.copy())
        answers[3].append(made.v2h.copy())
        theta.extend(made.theta.copy())
    _ = len(whole)  # read through its address above
    var none = List[Planar]()
    if q[4] != 0:
        # separate: ((u1, u2), theta, (v1h, v2h)); a side that is not wanted is two empty matrices, as LAPACK's
        if q[6] != 0:
            mx_field(a, String("u.0"), batch, p, p, answers[0])
            mx_field(a, String("u.1"), batch, m - p, m - p, answers[1])
        else:
            mx_field(a, String("u.0"), batch, 0, 0, none)
            mx_field(a, String("u.1"), batch, 0, 0, none)
        _f32_field(a, String("cs"), _joined(batch, [r]), theta)
        if q[7] != 0:
            mx_field(a, String("vh.0"), batch, w, w, answers[2])
            mx_field(a, String("vh.1"), batch, m - w, m - w, answers[3])
        else:
            mx_field(a, String("vh.0"), batch, 0, 0, none)
            mx_field(a, String("vh.1"), batch, 0, 0, none)
        var nesting = ResultNesting()
        nesting.as_tuple(String("u"), 2)
        nesting.as_tuple(String("vh"), 2)
        var results = MutPointer[List[ResultArray], MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_RESULTS])
        results[].extend(nesting.fields())
        return
    if q[6] != 0:
        mx_field(a, String("u"), batch, m, m, _two_blocks(answers[0], answers[1], p, m))
    else:
        mx_field(a, String("u"), batch, 0, 0, none)
    mx_field(a, String("cs"), batch, m, m, _middle(theta, sizes, m, p, w, items, q[5] != 0))
    if q[7] != 0:
        mx_field(a, String("vh"), batch, m, m, _two_blocks(answers[2], answers[3], w, m))
    else:
        mx_field(a, String("vh"), batch, 0, 0, none)


def _two_blocks(first: List[Planar], second: List[Planar], p: Int, m: Int) -> List[Planar]:
    """diag(first, second) of each pair, first p x p."""
    var out = List[Planar]()
    for k in range(len(first)):  # driver-loop: over the stack's matrices
        var whole = Planar(m, m, False)
        var dst = mx_at(whole.re)
        for i in range(p):  # small-loop(one copy a row)
            unsafe_memcpy(dest=dst + i * m, src=mx_at(first[k].re) + i * p, count=p)
        var n = m - p
        for i in range(n):  # small-loop(one copy a row)
            unsafe_memcpy(dest=dst + (p + i) * m + p, src=mx_at(second[k].re) + i * n, count=n)
        out.append(whole^)
    return out^


def _middle(theta: List[Float32], sizes: List[Int], m: Int, p: Int, q: Int, items: Int, swap_sign: Bool) -> List[Planar]:
    """SciPy's CS from the angles: the cosines, the sines (the upper right ones negative; swap_sign: the lower left ones)
    and the four identity blocks."""
    var r = sizes[0]
    var n11 = sizes[1]
    var n12 = sizes[2]
    var n21 = sizes[3]
    var n22 = sizes[4]
    var right = Float32(1.0) if swap_sign else Float32(-1.0)
    var out = List[Planar]()
    for k in range(items):  # driver-loop: over the stack's matrices
        var cs = Planar(m, m, False)
        for i in range(n11):  # small-loop(the identity blocks' and the angles' words)
            cs.re[i * m + i] = Float32(1.0)
        for i in range(n12):
            cs.re[(n11 + r + i) * m + q + n22 + r + i] = right
        for i in range(n21):
            cs.re[(p + n22 + r + i) * m + n11 + r + i] = -right
        for i in range(n22):
            cs.re[(p + i) * m + q + i] = Float32(1.0)
        for i in range(r):
            var c = identical_cos(theta[k * r + i])
            var s = identical_sin(theta[k * r + i])
            cs.re[(n11 + i) * m + n11 + i] = c
            cs.re[(p + n22 + i) * m + q + n22 + i] = c
            cs.re[(n11 + i) * m + q + n22 + i] = right * s
            cs.re[(p + n22 + i) * m + n11 + i] = -right * s
        out.append(cs^)
    return out^


def _ldl[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """ldl (array A): ints 0 lower, 1 check_finite. Fields lu, d and perm (int64)."""
    var given = linalg_fn_shape(a, 0)
    var batch = _batch_of(given, 2)
    var items = _batch_items(String("ldl"), len(batch) > 0, batch)
    if q[1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(given))
    var shape = _core2(given)
    var n = shape[len(shape) - 1]
    if shape[len(shape) - 2] != n:
        raise Error("ValueError: The input array \"a\" should be square.")
    if q[1] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(given))
    var cells = n * n
    var lower = q[0] != 0
    var lus = List[Planar]()
    var ds = List[Planar]()
    var perms = List[UInt8](length=max(items * n * 8, 8), fill=UInt8(0))
    var pp = _I64P(unsafe_from_address=Int(perms.unsafe_ptr()))
    for item in range(items if n > 0 else 0):  # driver-loop: over the stack's matrices
        var w = List[Float32](length=cells, fill=Float32(0.0))
        var pi = List[Int32](length=n, fill=Int32(0))
        var size = List[Int32](length=n, fill=Int32(0))
        for i in range(n):  # small-loop(the identity order)
            pi[i] = Int32(i)
        var src = MxF32Ptr(unsafe_from_address=a[LINALG_FN_IN0] + item * cells * 4)
        var wp = mx_at(w)

        def triangle(i: Int) {imm src, imm wp, imm n, imm lower}:
            for j in range(i + 1):  # parallel: this task's row of the lower triangle, the upper one reversed
                var at = i * n + j if lower else (n - 1 - i) * n + n - 1 - j
                wp.unsafe_store(i * n + j, src.unsafe_load(at))

        host_parallelize(triangle, n, cells)
        ld_factor[DEVICE](n, w, pi, size)
        var lu = Planar(n, n, False)
        var d = Planar(n, n, False)
        var lp = mx_at(lu.re)
        var dp = mx_at(d.re)
        var wq = mx_at(w)
        var row_of = _I32P(unsafe_from_address=Int(pi.unsafe_ptr()))
        var size_of = _I32P(unsafe_from_address=Int(size.unsafe_ptr()))

        def unpack(i: Int) {imm wq, imm lp, imm dp, imm row_of, imm size_of, imm n, imm lower, imm pp, imm item}:
            # position i of the factorization is row pi[i] of A; the upper form is the lower one read backwards
            var own = Int(row_of.unsafe_load(i))
            var to = own if lower else n - 1 - own
            var place = i if lower else n - 1 - i
            pp[item * n + place] = Int64(to)
            var second = i > 0 and size_of.unsafe_load(i - 1) == Int32(2)
            for j in range(i + 1):  # parallel: this task's row
                var v = wq.unsafe_load(i * n + j)
                var in_block = second and j == i - 1
                var at = j if lower else n - 1 - j
                if j == i:
                    lp.unsafe_store(to * n + at, Float32(1.0))
                    dp.unsafe_store(place * n + place, v)
                elif in_block:
                    dp.unsafe_store(place * n + at, v)
                    dp.unsafe_store(at * n + place, v)
                else:
                    lp.unsafe_store(to * n + at, v)

        host_parallelize(unpack, n, cells)
        _ = len(w)  # read through their pointers by the tasks above
        _ = len(pi)
        _ = len(size)
        lus.append(lu^)
        ds.append(d^)
    mx_field(a, String("lu"), batch, n, n, lus)
    mx_field(a, String("d"), batch, n, n, ds)
    linalg_fn_field(a, String("perm"), FN_I64, _joined(batch, [n]), perms^)


def _sketch[DEVICE: Bool](a: MxIntPtr, q: MxIntPtr) raises:
    """clarkson_woodruff_transform (array input_matrix): ints 0 sketch_size, 1 the seed, 2 seed given."""
    var shape = linalg_fn_shape(a, 0)
    if len(shape) < 2:
        raise Error("ValueError: mojolearn.linalg.clarkson_woodruff_transform: input_matrix must be 2-D, got shape "
            + shape_text(shape))
    var size = q[0]
    if size < 1:
        raise Error("ValueError: mojolearn.linalg.clarkson_woodruff_transform: sketch_size must be at least 1, got "
            + String(size))
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("_batch_dot"), len(batch) > 0, batch)
    var count = shape[len(shape) - 2]
    var cols = shape[len(shape) - 1]
    var seed = UInt64(q[1])
    if q[2] == 0:
        seed = seed_of_none(SEED_NONE_SAMPLER, String("mojolearn.linalg.clarkson_woodruff_transform"))
    var words = List[Float32](length=max(items * size * cols, 1), fill=Float32(0.0))
    if count * cols > 0:
        var table = SketchTable(size, count, UInt32((seed ^ (seed >> 32)) & UInt64(0xFFFFFFFF)))
        for k in range(items):  # driver-loop: over the stack's matrices (one table for all, as SciPy)
            sk_apply[DEVICE](table, a[LINALG_FN_IN0] + k * count * cols * 4, count, cols,
                             F32Ptr(unsafe_from_address=Int(words.unsafe_ptr()) + k * size * cols * 4), size)
    _f32_field(a, String("sketch"), _joined(batch, [size, cols]), words)


# ---------------------------------------------------------------- banded eigenproblems


def _eig_banded(a: MxIntPtr, q: MxIntPtr, f: _F64P, values_only: Bool) raises:
    """eig_banded and eigvals_banded (array a_band): ints 0 lower, 1 eigvals_only, 2 check_finite, 3 select (0 'a', 1 'v', 2
    'i'), 4 select_range given; select_range lent at address 14 (int 15 its count, int 5 its exact flag). The band is laid
    out as the lower triangle of its matrix and solved by linalg.eigh's body, which reduces it to a tridiagonal one."""
    var shape = linalg_fn_shape(a, 0)
    var name = String("eigvals_banded") if values_only else String("eig_banded")
    var batch = _batch_of(shape, 2)
    var items = _batch_items(name, len(batch) > 0, batch)
    if q[2] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2:
        raise Error("ValueError: expected a 2-D array")
    var rows = shape[len(shape) - 2]
    var n = shape[len(shape) - 1]
    var only = values_only or q[1] != 0
    if rows * n == 0:
        _f32_field(a, String("w"), _joined(batch, [0]), List[Float32]())
        if not only:
            _f32_field(a, String("v"), _joined(batch, [0, 0]), List[Float32]())
        return
    if q[2] == 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var lo = Float64(0.0)
    var hi = Float64(0.0)
    if q[3] != 0:
        var count = q[LINALG_FN_COUNT] if q[4] != 0 else 0
        if count == 2 and a[_EIGH_A_INDEX] != 0:
            if q[5] != 0:
                lo = Float64(_I64P(unsafe_from_address=a[_EIGH_A_INDEX])[0])
                hi = Float64(_I64P(unsafe_from_address=a[_EIGH_A_INDEX])[1])
            else:
                lo = _F64P(unsafe_from_address=a[_EIGH_A_INDEX])[0]
                hi = _F64P(unsafe_from_address=a[_EIGH_A_INDEX])[1]
        if count != 2 or hi < lo:
            raise Error("ValueError: select_range must be a 2-element array-like in nondecreasing order")
        if q[3] == 2:
            if q[5] == 0:
                raise Error("ValueError: when using select=\"i\", select_range must contain integers, got dtype float64 (d)")
            if lo < 0.0 or hi >= Float64(n):
                raise Error("ValueError: select_range out of bounds")
    var cells = n * n
    var full = List[Float32](length=items * cells, fill=Float32(0.0))
    var fp = mx_at(full)
    var src = MxF32Ptr(unsafe_from_address=a[LINALG_FN_IN0])
    var lower = q[0] != 0

    def row(r: Int) {imm fp, imm src, imm rows, imm n, imm cells, imm lower}:
        var t = r // n
        var i = r - t * n
        var band = src + t * rows * n
        for j in range(max(0, i - rows + 1), i + 1):  # parallel: this task's row of the lower triangle
            var at = (i - j) * n + j if lower else (rows - 1 - (i - j)) * n + i
            fp.unsafe_store(t * cells + i * n + j, band.unsafe_load(at))

    host_parallelize(row, items * n, items * n * rows)
    # linalg.eigh's request on the laid out stack: this call's own words
    var own = List[Int](length=LINALG_FN_ADDRESSES, fill=0)
    for k in range(LINALG_FN_ADDRESSES):  # small-loop(the request's address words, once per call)
        own[k] = a[k]
    var ints = List[Int](length=LINALG_FN_INTS, fill=0)
    var block = List[Int64](length=9, fill=Int64(0))
    block[0] = Int64(len(batch) + 2)
    for k in range(len(batch)):  # small-loop(the stack's axes)
        block[1 + k] = Int64(batch[k])
    block[1 + len(batch)] = Int64(n)
    block[2 + len(batch)] = Int64(n)
    own[LINALG_FN_IN0] = Int(full.unsafe_ptr())
    own[LINALG_FN_SHAPE0] = Int(block.unsafe_ptr())
    own[LINALG_FN_SHAPE0 + 1] = 0
    ints[_EIGH_Q_LOWER] = 1
    ints[_EIGH_Q_VALUES_ONLY] = 1 if only else 0
    ints[_EIGH_Q_TYPE] = 1
    ints[_EIGH_Q_CHECK_FINITE] = 0
    var whole = List[Int64](length=2, fill=Int64(0))
    var bounds = List[Float64](length=2, fill=Float64(0.0))
    if q[3] == 2:
        whole[0] = Int64(Int(lo))
        whole[1] = Int64(Int(hi))
        own[_EIGH_A_INDEX] = Int(whole.unsafe_ptr())
        ints[_EIGH_Q_INDEX] = 1
        ints[_EIGH_Q_INDEX_EXACT] = 1
        ints[LINALG_FN_COUNT] = 2
    elif q[3] == 1:
        bounds[0] = lo
        bounds[1] = hi
        own[_EIGH_A_VALUE] = Int(bounds.unsafe_ptr())
        ints[_EIGH_Q_VALUE] = 1
        ints[_EIGH_Q_VALUE_COUNT] = 2
    var floats = List[Float64](length=LINALG_FN_FLOATS, fill=Float64(0.0))
    if q[3] == 1 and lo == hi:
        # (an empty interval: eigh refuses it; SciPy's sbevx answers no eigenvalue)
        _f32_field(a, String("w"), _joined(batch, [0]), List[Float32]())
        if not only:
            _f32_field(a, String("v"), _joined(batch, [n, 0]), List[Float32]())
        return
    _eigh(MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), MxIntPtr(unsafe_from_address=Int(ints.unsafe_ptr())),
          _F64P(unsafe_from_address=Int(floats.unsafe_ptr())), False)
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
    if q[0] != 0:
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
    var words = List[Float32](length=max(items * rows * cols, 1), fill=Float32(0.0))
    if rows * inner * cols > 0:
        for k in range(items):  # driver-loop: over the stack's products
            tf_product[DEVICE](a, MxF32Ptr(unsafe_from_address=_item_at(a, 0, k, batch, c_batch, rows)), rows,
                               MxF32Ptr(unsafe_from_address=_item_at(a, which_r, k, batch, r_batch, inner)), inner,
                               _item_at(a, 2, k, batch, x_batch, inner * cols), cols,
                               mx_at(words) + k * rows * cols)
    _f32_field(a, String("y"), _joined(batch, core), words)


def _axis_last(shape: List[Int], axis: Int) -> List[Int]:
    """The order of the axes that puts `axis` last."""
    var order = List[Int]()
    for k in range(len(shape)):  # small-loop(the array's axes)
        if k != axis:
            order.append(k)
    order.append(axis)
    return order^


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
    var caxis = q[2] + len(sc) if q[2] < 0 else q[2]
    if caxis < 0 or caxis >= len(sc):
        raise Error("ValueError: 'caxis' entry is out of bounds")
    var baxis = q[3] + len(sb) if q[3] < 0 else q[3]
    if baxis < 0 or baxis >= len(sb):
        raise Error("ValueError: 'baxis' entry is out of bounds")
    var n = sc[caxis]
    if sb[baxis] != n:
        raise Error("ValueError: Shapes of c " + shape_text(sc) + " and b " + shape_text(sb) + " are incompatible")
    var count_c = linalg_fn_count(sc)
    var count_b = linalg_fn_count(sb)
    if count_b == 0 or count_c == 0:
        _f32_field(a, String("x"), sb, List[Float32](length=max(count_b, 1), fill=Float32(0.0)))
        return
    _finite_or_refuse(a, 0, count_c)
    _finite_or_refuse(a, 1, count_b)
    var c_at = a[LINALG_FN_IN0]
    var b_at = a[LINALG_FN_IN0 + 1]
    var cw = List[Float32]()
    var bw = List[Float32]()
    if caxis != len(sc) - 1:
        cw = List[Float32](length=count_c, fill=Float32(0.0))
        _permute_axes(MxF32Ptr(unsafe_from_address=c_at), mx_at(cw), sc, _axis_last(sc, caxis))
        c_at = Int(cw.unsafe_ptr())
    if baxis != len(sb) - 1:
        bw = List[Float32](length=count_b, fill=Float32(0.0))
        _permute_axes(MxF32Ptr(unsafe_from_address=b_at), mx_at(bw), sb, _axis_last(sb, baxis))
        b_at = Int(bw.unsafe_ptr())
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
    var x = tf_circulant[DEVICE](a, c_at, count_c // n, b_at, count_b // n, n, c_of, b_of, q[1] != 0, f[0], q[0] != 0)
    _ = len(cw)  # read through their addresses above
    _ = len(bw)
    var made = _joined(batch, [n])
    var last = len(made) - 1
    var outaxis = q[4] + len(made) if q[4] < 0 else q[4]
    if outaxis < 0 or outaxis > last:
        raise Error("ValueError: destination: axis " + String(q[4]) + " is out of bounds for array of dimension "
            + String(len(made)))
    if outaxis == last:
        _f32_field(a, String("x"), made, x)
        return
    # np.moveaxis(x, -1, outaxis)
    var order = List[Int]()
    for k in range(last):  # small-loop(the answer's axes)
        if k == outaxis:
            order.append(last)
        order.append(k)
    var shape = List[Int]()
    for k in range(len(order)):  # small-loop(the answer's axes)
        shape.append(made[order[k]])
    var turned = List[Float32](length=len(x), fill=Float32(0.0))
    _permute_axes(mx_at(x), mx_at(turned), made, order)
    _ = len(x)  # read through its pointer above
    _f32_field(a, String("x"), shape, turned)


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](operation: Int, a: MxIntPtr, q: MxIntPtr, f: _F64P, mut notes: MfNotes) raises:
    if operation <= MX_FUNM:
        _matrix_function[DEVICE](operation, a, q, f, notes)
        if operation == MX_FUNM and q[1] == 0:
            _estimates[DEVICE](a)
    elif operation == MX_FRECHET:
        _frechet(a, q)
    elif operation == MX_EXPM_COND:
        _expm_cond(a, q)
    elif operation == MX_SYLVESTER:
        _sylvester[DEVICE](a, notes)
    elif operation == MX_LYAPUNOV or operation == MX_DISCRETE_LYAPUNOV:
        _lyapunov[DEVICE](a, q, operation == MX_DISCRETE_LYAPUNOV, notes)
    elif operation == MX_CARE or operation == MX_DARE:
        _riccati[DEVICE](a, q, operation == MX_DARE)
    elif operation == MX_QZ or operation == MX_ORDQZ:
        _qz[DEVICE](a, q, operation == MX_ORDQZ)
    elif operation == MX_RSF2CSF:
        _rsf2csf[DEVICE](a, q)
    elif operation == MX_QR_MULTIPLY:
        _qr_multiply(a, q)
    elif operation == MX_RQ:
        _rq(a, q)
    elif operation == MX_PINVH:
        _pinvh(a, q, f)
    elif operation == MX_ANGLES:
        _angles(a)
    elif operation == MX_COSSIN:
        _cossin(a, q)
    elif operation == MX_LDL:
        _ldl[DEVICE](a, q)
    elif operation == MX_SKETCH:
        _sketch[DEVICE](a, q)
    elif operation == MX_EIG_BANDED or operation == MX_EIGVALS_BANDED:
        _eig_banded(a, q, f, operation == MX_EIGVALS_BANDED)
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
        var own = List[Int](length=LINALG_FN_ADDRESSES, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var notes = MfNotes()
        _run[DEVICE](operation, MxIntPtr(unsafe_from_address=Int(own.unsafe_ptr())), MxIntPtr(unsafe_from_address=pp),
                     _F64P(unsafe_from_address=ff), notes)
        result_notices_append(fields, notes.texts, notes.categories)
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own` by the operation above
        _ = len(own)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
