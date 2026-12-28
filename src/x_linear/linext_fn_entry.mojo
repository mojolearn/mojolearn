# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ORTHOGONAL MATCHING PURSUIT FUNCTIONS' TYPED ENTRY (lane w550-a4, 2026-12-20; ~/mojolearn-evidence/
briefs-20261220b/w523-result.md task A4): scikit-learn 1.9.1's sklearn.linear_model.orthogonal_mp and
orthogonal_mp_gram. Table mojolearn.linear_model.omp.v1, routed by x_linear/function_rows_linext.mojo; the entry is
`linext_fn_entry_v1[DEVICE]`, the column's instance (the host column on the CPU library, the device column on a GPU
library), so the pursuit runs on the column the function runs on.

ONE BODY (AGENTS.md "One body per operation"; scikit-learn itself has the functions and OrthogonalMatchingPursuit):
both run x_linear/linext_run.mojo `omp_fit_on` / `omp_gram_on`, the drivers OrthogonalMatchingPursuit's fit runs, over
the one pursuit x_decomp/cells.mojo `omp_row_path` (sparse_encode's 'omp' too).

  op  public name                     the body
  0   linear_model.orthogonal_mp      the Gram X'X and X'y of the uncentred data, then the pursuit of each target
  1   linear_model.orthogonal_mp_gram the pursuit on the caller's Gram and X'y (and squared norms, with tol)

THE REQUEST (OMPF_ADDRESSES 4, OMPF_INTS 24, OMPF_FLOATS 2; every word borrowed until return):
  addresses 0 X (float32 n x d) or Gram (k x k), 1 y (float32, n or n x T) or Xy (k or k x T), 2 norms_squared
            (float32 T; 0 none), 3 reserved
  result    the RESULT handle this entry mints (core/result_store.mojo `result_mint`; "entry_result")
  ints      0 1 the first array's rows and columns, 2 the second array's rank, 3 .. 10 its extents, 11 norms_squared's
            length, 12 n_nonzero_coefs, 13 its given flag, 14 tol's given flag, 15 return_path, 16 return_n_iter,
            17 18 the dtype words of the arrays at addresses 0 and 1 (core/device_write.mojo DEVICE_ARRAY_BIT where lent on
            the device: read there), 19 .. 23 reserved
  floats    0 tol, 1 reserved

THE ANSWER (scikit-learn's): "coef", np.squeeze of (n_features,) / (n_features, n_targets), or with return_path of
(n_features, n_targets, steps) (steps the fewest atoms any target reached, as scikit-learn's slicing leaves it); with
return_n_iter also "n_iter" (an int for one target, else one per target). precompute and the copy flags are accepted
and ignored: the pursuit always runs on the Gram (scikit-learn's precompute=True; the same mathematics).

CARE: once per public call: one column, the driver's launches (parallel inside), the fitted words copied once into
the RESULT (the path's axes reordered there: output words, once). State: none kept between calls."""
from std.memory import unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_lent import LentSlots
from core.device_write import on_device
from core.member_dtypes import MEMBER_F32, MEMBER_I64
from core.fn_words import fn_given, fn_word_int
from checks.numerics import identical_mul64
from core.result_store import ResultArray, result_mint
from x_linear.linext_host import LxHost
from x_linear.linext_device import LxDevice
from x_linear.linext_run import LxFitted, omp_fit_on, omp_gram_on

comptime OMPF_ABI = "mojolearn.linear_model.omp.v1"
comptime OMPF_ORTHOGONAL_MP = 0
comptime OMPF_ORTHOGONAL_MP_GRAM = 1
comptime OMPF_OPERATION_COUNT = 2
comptime OMPF_ADDRESSES = 4
comptime OMPF_INTS = 24
comptime OMPF_FLOATS = 2
#: The operation list a later tool reads (code, public name, the body it runs).
comptime OMPF_OPERATIONS = "0 orthogonal_mp omp_fit_on;1 orthogonal_mp_gram omp_gram_on"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

comptime _ROWS = 0
comptime _COLS = 1
comptime _YRANK = 2
comptime _YEXT = 3
comptime _NORMS = 11
comptime _NNZ = 12
comptime _NNZ_GIVEN = 13
comptime _TOL_GIVEN = 14
comptime _PATH = 15
comptime _N_ITER = 16
comptime _X_DTYPE = 17
comptime _Y_DTYPE = 18


def _words(addr: Int, count: Int) -> List[Float32]:
    var out = List[Float32](length=max(count, 0), fill=Float32(0))
    if count > 0:
        unsafe_memcpy(dest=out.unsafe_ptr(), src=_F32P(unsafe_from_address=addr), count=count)
    return out^


def _field(var name: String, words: List[Float32], dims: List[Int]) -> ResultArray:
    """np.squeeze of an array of `dims` (row-major words): every extent of 1 dropped (rank 0: a scalar)."""
    var kept = List[Int]()
    for k in range(len(dims)):  # small-loop(an answer's few extents)
        if dims[k] != 1:
            kept.append(dims[k])
    var count = len(words)
    var bytes = List[UInt8](length=max(count * 4, 4), fill=UInt8(0))
    if count > 0:
        unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(bytes.unsafe_ptr())), src=words.unsafe_ptr(), count=count)
    var rank = len(kept)
    if rank == 0:
        return ResultArray(name^, MEMBER_F32, 0, 1, 0, bytes^)
    if rank == 1:
        return ResultArray(name^, MEMBER_F32, 1, kept[0], 0, bytes^)
    var rows = kept[0]
    var cols = 1
    for k in range(1, rank):  # small-loop(the trailing extents)
        cols *= kept[k]
    var field = ResultArray(name^, MEMBER_F32, rank, rows, cols, bytes^)
    if rank >= 3:
        field.shape = kept^
    return field^


def _n_iter_field(active: List[Float32], tn: Int, vector: Bool) -> ResultArray:
    """n_iter: an int for one target (a 1-D y), else one int per target."""
    var count = len(active)
    var bytes = List[UInt8](length=max(count * 8, 8), fill=UInt8(0))
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(bytes.unsafe_ptr()))
    for t in range(count):  # small-loop(the targets' counts)
        dst[unsafe_offset=t] = Int64(Int(active[t]))
    if vector or tn == 1:
        return ResultArray(String("n_iter"), MEMBER_I64, 0, 1, 0, bytes^)
    return ResultArray(String("n_iter"), MEMBER_I64, 1, count, 0, bytes^)


def _answer(fit: LxFitted, k: Int, tn: Int, steps: Int, vector: Bool, q: _IntP, mut fields: List[ResultArray]):
    """coef (k x T: the codes transposed) or the path (k x T x reached), squeezed; n_iter with return_n_iter."""
    if steps > 0:
        var reached = steps
        for t in range(tn):  # small-loop(the targets' path lengths)
            reached = min(reached, Int(fit.first[t]))
        var out = List[Float32](length=max(k * tn * reached, 1), fill=Float32(0))
        for j in range(k):  # output words, once: (target, step, feature) -> (feature, target, step)
            for t in range(tn):
                for s in range(reached):
                    out[(j * tn + t) * reached + s] = fit.second[(t * steps + s) * k + j]
        if k * tn * reached == 0:
            out = List[Float32]()
        fields.append(_field(String("coef"), out, [k, tn, reached]))
    else:
        var out = List[Float32](length=max(k * tn, 1), fill=Float32(0))
        for j in range(k):  # output words, once: (target, feature) -> (feature, target)
            for t in range(tn):
                out[j * tn + t] = fit.coef[t * k + j]
        fields.append(_field(String("coef"), out, [k, tn]))
    if fn_word_int(q, _N_ITER) != 0:
        fields.append(_n_iter_field(fit.first, tn, vector))


def _cap(q: _IntP, k: Int, tol_given: Bool, f: _F64P) raises -> Int:
    """scikit-learn's checks of _gram_omp's callers, in their order: tol >= 0; n_nonzero_coefs (None: max(int(0.1 k),
    1)) positive and at most k when tol is None."""
    if tol_given:
        if f[unsafe_offset=0] < 0.0:
            raise Error("ValueError: Epsilon cannot be negative")
        return k
    var nnz = fn_word_int(q, _NNZ) if fn_given(q, _NNZ_GIVEN) else max(Int(identical_mul64(0.1, Float64(k))), 1)
    if nnz <= 0:
        raise Error("ValueError: The number of atoms must be positive")
    if nnz > k:
        raise Error("ValueError: The number of atoms cannot be more than the number of features")
    return nnz


def _targets(q: _IntP) raises -> Tuple[Int, Bool]:
    """The second array's target count and whether it is a vector (rank 1)."""
    var rank = fn_word_int(q, _YRANK)
    if rank == 1:
        return (1, True)
    if rank == 2:
        return (fn_word_int(q, _YEXT + 1), False)
    raise Error("ValueError: Expected 1D or 2D array, got " + String(rank) + "D array instead")


def _run[DEVICE: Bool](operation: Int, a: _IntP, q: _IntP, f: _F64P, mut fields: List[ResultArray]) raises:
    var rows = fn_word_int(q, _ROWS)
    var cols = fn_word_int(q, _COLS)
    var shape = _targets(q)
    var tn = shape[0]
    var vector = shape[1]
    var tol_given = fn_given(q, _TOL_GIVEN)
    var path = fn_word_int(q, _PATH) != 0
    var tol = f[unsafe_offset=0] if tol_given else -1.0
    if operation == OMPF_ORTHOGONAL_MP:
        if fn_word_int(q, _YEXT) != rows:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows)
                + ", " + String(fn_word_int(q, _YEXT)) + "]")
        var nnz = _cap(q, cols, tol_given, f)
        var steps = nnz if path else 0
        var fit: LxFitted
        comptime if DEVICE:
            var lent = LentSlots()  # (lanes w923, w925) X or y lent on the device: the slot the column's upload copies
            var col = LxDevice(lent.word(a[unsafe_offset=0], rows * cols, on_device(q[unsafe_offset=_X_DTYPE])),
                               lent.word(a[unsafe_offset=1], rows * tn, on_device(q[unsafe_offset=_Y_DTYPE])), 0, rows, cols, tn)
            fit = omp_fit_on(col, rows, cols, tn, False, nnz, tol, steps)
            lent.keep()
        else:
            var col = LxHost(a[unsafe_offset=0], a[unsafe_offset=1], 0, rows, tn)
            fit = omp_fit_on(col, rows, cols, tn, False, nnz, tol, steps)
        _answer(fit, cols, tn, steps, vector, q, fields)
        return
    # orthogonal_mp_gram
    if rows != cols:
        raise Error("ValueError: Gram must be a square matrix, got shape (" + String(rows) + ", " + String(cols) + ")")
    if fn_word_int(q, _YEXT) != rows:
        raise Error("ValueError: Xy has " + String(fn_word_int(q, _YEXT)) + " rows, but Gram has " + String(rows))
    var norms = List[Float32]()
    if tol_given:
        if a[unsafe_offset=2] == 0:
            raise Error("ValueError: Gram OMP needs the precomputed norms in order to evaluate the error sum of "
                + "squares.")
        if fn_word_int(q, _NORMS) != tn:
            raise Error("ValueError: norms_squared has " + String(fn_word_int(q, _NORMS)) + " values, but Xy has "
                + String(tn) + " targets")
        norms = _words(a[unsafe_offset=2], tn)
    var nnz = _cap(q, rows, tol_given, f)
    var steps = nnz if path else 0
    var fit: LxFitted
    comptime if DEVICE:
        var lent = LentSlots()  # (lane w928) the Gram or X'y lent on the device: as orthogonal_mp's arrays
        var gram = lent.word(a[unsafe_offset=0], rows * rows, on_device(q[unsafe_offset=_X_DTYPE]))
        var xy = lent.word(a[unsafe_offset=1], rows * tn, on_device(q[unsafe_offset=_Y_DTYPE]))
        var col = LxDevice(0, 0, 0, 0, rows, tn)
        fit = omp_gram_on(col, gram, xy, norms, rows, tn, nnz, tol, steps)
        lent.keep()
    else:
        var col = LxHost(0, 0, 0, 0, tn)
        fit = omp_gram_on(col, a[unsafe_offset=0], a[unsafe_offset=1], norms, rows, tn, nnz, tol, steps)
    _answer(fit, rows, tn, steps, vector, q, fields)


def linext_fn_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != OMPF_ADDRESSES or np != OMPF_INTS or nf != OMPF_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: orthogonal matching pursuit function entry: the request layout differs")
        if operation < 0 or operation >= OMPF_OPERATION_COUNT:
            raise Error("RuntimeError: unknown orthogonal matching pursuit function " + String(operation))
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=0] or not a[unsafe_offset=1]:
            raise Error("RuntimeError: orthogonal matching pursuit function entry: the request layout differs (no data)")
        var fields = List[ResultArray]()
        _run[DEVICE](operation, a, q, f, fields)
        _IntP(unsafe_from_address=result)[] = result_mint(-1, fields^)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
