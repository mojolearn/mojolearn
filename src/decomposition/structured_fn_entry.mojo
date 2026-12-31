# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF linalg's STRUCTURED SOLVES, QR UPDATES, SPECIAL MATRICES AND STRUCTURE TESTS (lanes w746 and w746a,
2026-12-23): the table "mojolearn.linalg.structured.v1", one Python-free `NativeDescriptorCall` per column
(`linalg_structured_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU), whose work is
decomposition/structured_run.mojo's over the one body decomposition/structured_cells.mojo.
core/schema/functions/linalg_structured.json describes the public functions over the operations below.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SF_ADDRESSES): 0, 1, 2 the arrays in the row's order (0: not given), 3 the ARRAY LIST (block_diag)
  ints (SF_INTS): 9 k the rank of array k, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 2); 27 + k its dtype; 30 .. 39 the
    operation's parameters, as `_run`'s functions name them
  floats (SF_FLOATS): 0, 1 the operation's
COMPLEX ARRAYS (lane w797): numbers of two float64 words (`_pairs`), solved and updated by decomposition/structured_pairs.mojo;
the special matrices are structured_cells.mojo's entries for them. An answer is complex64 when every array is float32 or
complex64, else complex128.
THE RESULT: a RESULT this entry mints. The dtypes: a float answer is float32 when every array of the call is, else float64;
solve_toeplitz, the formulas and the DFT are float64 / complex128, as SciPy's; a matrix made of the caller's words keeps
their dtype. The arithmetic is float64 on every column (structured_cells.mojo says how a GPU without it does it), and a
float32 answer is that rounded once.

ON THE HOST, on every column: the admission (the shapes, the scan for an infinity or NaN, the one conversion of the inputs
to float64 words) and the tables a run reads: an index per matrix of a stack, the partner of each eigenvalue (cdf2rdf),
the n roots of unity a DFT matrix's n^2 entries are copied from. AN ARRAY LENT ON THE DEVICE (lane w910a; `_given`) is
scanned and converted there, and the answers stay there; cdf2rdf alone reads one of its arrays home, the eigenvalues, for
the walk that pairs them.

SciPy 1.18.1's order of checks and its words are kept where it has words (scipy/linalg/_basic.py, _decomp_cholesky.py,
_decomp.py, _special_matrices.py, _decomp_svd.py, _matfuncs.py); numpy 2's `tri`.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memcpy
from core.d64_words import D64_ONE, D64_SIGN, dsqrt64, dw
from core.device_lent import LENT_INFINITE, LENT_NAN, LentAnswers, lent_home, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_entry_kit import FnIntPtr, FnResult, fn_shape_text, FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_U8
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.matrix_balance import Balanced, balanced, balanced_there, transformation
from decomposition.structured_cells import (
    BD_AT, BD_COL, BD_COLS, BD_WORDS, SF_COMPANION_ENTRY, SF_COMPANION_PAIRS, SF_FIEDLER_COMPANION_ENTRY,
    SF_FIEDLER_COMPANION_PAIRS, SF_FIEDLER_ENTRY, SF_FIEDLER_PAIRS, SF_HELMERT_ENTRY, SF_HILBERT_ENTRY,
    SF_INVHILBERT_ENTRY, SF_INVHILBERT_WHOLE, SF_KHATRI_RAO_ENTRY, SF_KHATRI_RAO_PAIRS, SG_CIRCULANT, SG_CONVOLUTION,
    SG_DFT, SG_DIAGONAL, SG_HADAMARD, SG_HANKEL, SG_LESLIE, SG_PAIRS, SG_TOEPLITZ, SG_TRI,
)
from decomposition.structured_run import (
    QrWork, StNumbers, bd_run, cr_run, pa_run, sf_run, sg_run, ss_band_run, ss_symmetric_run, st_band_cholesky,
    st_band_solve, st_lines, st_narrowed, st_paired, st_toeplitz_solve, st_wait, st_widened, st_zero_lead,
)
from decomposition.structured_pairs import (
    PairQr, sp_answer, sp_definite, sp_factor, sp_general, sp_narrow, sp_right, sp_toeplitz,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from max.gpu.host import DeviceBuffer
from gemm.linalg_fn_entry import _batch_items, _batch_of, _bcast_index, _broadcast_batch
from x_fft.fft_plan import fft_cos_sin64

comptime SF_ABI = "mojolearn.linalg.structured.v1"
comptime SF_OPERATION_COUNT = 32
comptime SF_OPERATIONS = "0 solve_banded -;1 solveh_banded -;2 cholesky_banded -;3 cho_solve_banded -;4 solve_toeplitz -;5 qr_update -;6 qr_insert -;7 qr_delete -;8 cdf2rdf -;9 diagsvd -;10 block_diag -;11 circulant -;12 companion -;13 convolution_matrix -;14 dft -;15 fiedler -;16 fiedler_companion -;17 hadamard -;18 hankel -;19 helmert -;20 hilbert -;21 invhilbert -;22 leslie -;23 pascal -;24 invpascal -;25 toeplitz -;26 tri -;27 bandwidth -;28 issymmetric -;29 ishermitian -;30 khatri_rao -;31 matrix_balance -"
comptime SF_ADDRESSES = 4
comptime SF_INTS = 41
comptime SF_V_DTYPE = 40
comptime SF_FLOATS = 2
comptime SF_LIST = 3
comptime SF_P = 30

comptime SF_SOLVE_BANDED = 0
comptime SF_SOLVEH_BANDED = 1
comptime SF_CHOLESKY_BANDED = 2
comptime SF_CHO_SOLVE_BANDED = 3
comptime SF_SOLVE_TOEPLITZ = 4
comptime SF_QR_UPDATE = 5
comptime SF_QR_INSERT = 6
comptime SF_QR_DELETE = 7
comptime SF_CDF2RDF = 8
comptime SF_DIAGSVD = 9
comptime SF_BLOCK_DIAG = 10
comptime SF_CIRCULANT = 11
comptime SF_COMPANION = 12
comptime SF_CONVOLUTION = 13
comptime SF_DFT = 14
comptime SF_FIEDLER = 15
comptime SF_FIEDLER_COMPANION = 16
comptime SF_HADAMARD = 17
comptime SF_HANKEL = 18
comptime SF_HELMERT = 19
comptime SF_HILBERT = 20
comptime SF_INVHILBERT = 21
comptime SF_LESLIE = 22
comptime SF_PASCAL = 23
comptime SF_INVPASCAL = 24
comptime SF_TOEPLITZ = 25
comptime SF_TRI = 26
comptime SF_BANDWIDTH = 27
comptime SF_ISSYMMETRIC = 28
comptime SF_ISHERMITIAN = 29
comptime SF_KHATRI_RAO = 30

comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]

comptime _FINITE_TEXT = "ValueError: array must not contain infs or NaNs"


struct SfArray(Copyable, Movable):
    """One array of the call: its address (0 for an empty one too), dtype and extents."""
    var address: Int
    var dtype: Int
    var dims: List[Int]
    #: the words lie on the device (`_given`; lane w910a); False for every array of a CPU library
    var there: Bool

    def __init__(out self, address: Int, dtype: Int, var dims: List[Int], there: Bool = False):
        self.address = address
        self.dtype = dtype
        self.dims = dims^
        self.there = there

    def given(self) -> Bool:
        return self.address != 0 or len(self.dims) > 0

    def rank(self) -> Int:
        return len(self.dims)

    def count(self) -> Int:
        var n = 1
        for k in range(len(self.dims)):  # small-loop(the array's axes: at most 8)
            n *= self.dims[k]
        return n


def _array(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> SfArray:
    var rank = q[unsafe_offset=9 * k]
    if rank > 8:
        raise Error("RuntimeError: mojolearn.linalg structured entry: the request gives an array of rank " + String(rank))
    var dims = List[Int]()
    for d in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[unsafe_offset=9 * k + 1 + d])
    return SfArray(a[unsafe_offset=k], q[unsafe_offset=27 + k], dims^)


# AN ARRAY ON THE DEVICE (lane w910a; the schema's "device_read"; core/device_lent.mojo). `_given` reads the device bit of an
# array's dtype word, one test an array; `_numbers` and `_pair_numbers` make its float64 words where it lies, for the runs'
# `StNumbers`; an operation given one leaves its arrays there (`LentAnswers`), and answers a number, a width or a truth on
# the host. An ordinary call pays the test and one of each answer.


def _given[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, k: Int) raises -> SfArray:
    """`_array` of a call that may lend its arrays on the device."""
    var x = _array(a, q, k)
    comptime if DEVICE:
        if on_device(x.dtype):
            x.dtype &= ~DEVICE_ARRAY_BIT
            x.there = True
    return x^


def _numbers[DEVICE: Bool](x: SfArray) raises -> StNumbers[DEVICE]:
    """x's float64 words where it lies (`_wide`, or its twin on the device)."""
    comptime if DEVICE:
        if x.there and x.count() > 0:
            return st_widened[DEVICE](x.address, x.dtype, x.count())
    return StNumbers[DEVICE](_wide(x))


def _pair_numbers[DEVICE: Bool](x: SfArray, conjugate: Bool = False) raises -> StNumbers[DEVICE]:
    """`_pairs` where x lies."""
    comptime if DEVICE:
        if x.there and x.count() > 0:
            return st_paired[DEVICE](x.address, x.dtype, x.count(), _is_complex(x), conjugate)
    return StNumbers[DEVICE](_pairs(x, conjugate))


@always_inline
def _widen[T: DType](src: MutPointer[Scalar[T], MutUntrackedOrigin], dst: _F64P, lo: Int, hi: Int):
    for i in range(lo, hi):  # (one task's words)
        dst.unsafe_store(i, Float64(src.unsafe_load(i)))


def _wide(x: SfArray) raises -> List[Float64]:
    """x's words as float64 (float32, float64, int32, int64 words), over the host's cores."""
    var n = x.count()
    var out = List[Float64](length=max(n, 1), fill=Float64(0.0))
    if n == 0:
        return out^
    var dst = _F64P(unsafe_from_address=Int(out.unsafe_ptr()))
    var src = x.address
    var dtype = x.dtype
    if dtype != FN_F32 and dtype != FN_F64 and dtype != FN_I32 and dtype != FN_I64:
        raise Error("TypeError: mojolearn.linalg: an array of dtype code " + String(dtype) + " is not a real array")
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {imm dst, imm src, imm dtype, imm n, imm chunk}:
        # (the dtype is read once a task, not once a word)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        if dtype == FN_F32:
            _widen(_F32P(unsafe_from_address=src), dst, lo, hi)
        elif dtype == FN_F64:
            if hi > lo:
                unsafe_memcpy(dest=dst.unsafe_offset(lo), src=_F64P(unsafe_from_address=src).unsafe_offset(lo), count=hi - lo)
        elif dtype == FN_I32:
            _widen(_I32P(unsafe_from_address=src), dst, lo, hi)
        else:
            _widen(_I64P(unsafe_from_address=src), dst, lo, hi)

    host_parallelize(part, tasks, 2 * n)
    return out^


def _is_complex(x: SfArray) -> Bool:
    return x.dtype == FN_C64 or x.dtype == FN_C128


def _is_single(x: SfArray) -> Bool:
    """Whether a floating answer of x is float32 / complex64."""
    return x.dtype == FN_F32 or x.dtype == FN_C64


def _pairs(x: SfArray, conjugate: Bool = False) raises -> List[Float64]:
    """x's numbers (or their conjugates) as (re, im) pairs of float64 words, over the host's cores; a real array's imaginary
    parts are zeros."""
    var n = x.count()
    var complex = _is_complex(x)
    var given = List[Float64]()
    if complex:
        var twice: List[Int] = [n, 2]
        given = _wide(SfArray(x.address, FN_F32 if x.dtype == FN_C64 else FN_F64, twice^))
        if not conjugate or n == 0:
            return given^
    else:
        given = _wide(x)
    var out = List[Float64](length=max(2 * n, 1), fill=Float64(0.0))
    if n == 0:
        return out^
    var dst = out.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var src = given.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {imm dst, imm src, imm n, imm chunk, imm complex}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's numbers
            dst.unsafe_store(2 * i, src.unsafe_load(2 * i if complex else i))
            if complex:
                # (a complex array comes this far to be conjugated)
                dst.unsafe_store(2 * i + 1, -src.unsafe_load(2 * i + 1))

    host_parallelize(part, tasks, 2 * n)
    _ = len(given)  # read through its pointer by the tasks above
    return out^


def _finite_there(x: SfArray, n: Int) raises -> Bool:
    """`_finite`'s question of n >= 1 numbers on the device: one launch, one word."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var parts = 2 if _is_complex(x) else 1
        if x.dtype != FN_F32 and x.dtype != FN_C64 and x.dtype != FN_F64 and x.dtype != FN_C128:
            return True  # (whole numbers)
        var ctx = process_ctx[TD_CTX_SLOT]()
        var found = (lent_marks(ctx, x.address, parts * n) if x.dtype == FN_F32 or x.dtype == FN_C64
                     else lent_marks[DType.uint64](ctx, x.address, parts * n))
        return (found & (LENT_NAN | LENT_INFINITE)) == 0


def _finite(x: SfArray) raises:
    """SciPy's asarray_chkfinite of a float32 or float64 array (integers are finite)."""
    var n = x.count()
    if n == 0:
        return
    var fine = True
    if x.there:
        fine = _finite_there(x, n)
    elif x.dtype == FN_F32:
        fine = host_all_finite_f32(_F32P(unsafe_from_address=x.address), n)
    elif x.dtype == FN_C64:
        fine = host_all_finite_f32(_F32P(unsafe_from_address=x.address), 2 * n)
    elif x.dtype == FN_F64:
        fine = host_all_finite_f64(_F64P(unsafe_from_address=x.address), n)
    elif x.dtype == FN_C128:
        fine = host_all_finite_f64(_F64P(unsafe_from_address=x.address), 2 * n)
    if not fine:
        raise Error(_FINITE_TEXT)


def _shape(batch: List[Int], core: List[Int]) -> List[Int]:
    var out = batch.copy()
    out.extend(core.copy())
    return out^


def _one_field(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


def _product(extents: List[Int]) -> Int:
    var n = 1
    for k in range(len(extents)):  # small-loop(the stack's axes)
        n *= extents[k]
    return n


def _index(out_batch: List[Int], src: List[Int], items: Int) -> List[Int32]:
    """The matrix of an operand's own stack that each matrix of the answer reads."""
    var found = List[Int32](capacity=max(items, 1))
    for k in range(items):  # small-loop(the stack's items: one index each)
        found.append(Int32(_bcast_index(k, out_batch, src)))
    return found^


def _first() -> List[Int32]:
    """The index of a call of one matrix."""
    return List[Int32](length=1, fill=Int32(0))


# ---------------------------------------------------------------- the solves


def _right_side(b: SfArray, mut n: Int, mut nrhs: Int) -> List[Int]:
    """b's core extents, (M,) or (M, K)."""
    var core = List[Int]()
    var width = 2 if b.rank() >= 2 else 1
    for k in range(b.rank() - width, b.rank()):  # small-loop(b's core axes)
        if k >= 0:
            core.append(b.dims[k])
    n = core[0] if len(core) > 0 else 1
    nrhs = core[1] if len(core) == 2 else 1
    return core^


def _banded[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """solve_banded (30 l, 31 u, 32 check_finite), solveh_banded and cho_solve_banded (30 lower, 32 check_finite)."""
    var ab = _given[DEVICE](a, q, 0)
    var b = _given[DEVICE](a, q, 1)
    var stays = ab.there or b.there
    var name = String("_solve_banded")
    if operation == SF_SOLVEH_BANDED:
        name = String("solveh_banded")
    elif operation == SF_CHO_SOLVE_BANDED:
        name = String("_cho_solve_banded")
    var a_batch = _batch_of(ab.dims, 2)
    var n = 0
    var nrhs = 0
    var core = _right_side(b, n, nrhs)
    var b_batch = _batch_of(b.dims, len(core))
    var batched = len(a_batch) > 0 or len(b_batch) > 0
    var out_batch = _broadcast_batch(a_batch, b_batch)
    var items = _batch_items(name, batched, out_batch)
    if q[unsafe_offset=SF_P + 2] != 0:
        _finite(ab)
        _finite(b)
    if ab.rank() < 2 or len(core) == 0 or ab.dims[ab.rank() - 1] != n:
        raise Error("ValueError: shapes of " + (String("cb") if operation == SF_CHO_SOLVE_BANDED else String("ab"))
            + " and b are not compatible.")
    var rows = ab.dims[ab.rank() - 2]
    var l = 0
    var u = rows - 1
    var lower = q[unsafe_offset=SF_P] != 0
    if operation == SF_SOLVE_BANDED:
        l = q[unsafe_offset=SF_P]
        u = q[unsafe_offset=SF_P + 1]
        lower = False
        if l + u + 1 != rows or l < 0 or u < 0:
            raise Error("ValueError: invalid values for the number of lower and upper diagonals: l+u+1 (" + String(l + u + 1)
                + ") does not equal ab.shape[0] (" + String(rows) + ")")
    var single = _is_single(ab) and _is_single(b)
    var complex = _is_complex(ab) or _is_complex(b)
    var fields = _one_field(String("x"), (FN_C64 if single else FN_C128) if complex else (FN_F32 if single else FN_F64))
    var answers = LentAnswers(stays)
    var dst = answers.alloc(fields, 0, _shape(out_batch, core))
    if n * nrhs == 0:
        return fields^
    if rows == 0:
        raise Error("ValueError: mojolearn.linalg: the banded matrix has no diagonal")
    var systems = ab.count() // (rows * n)
    var a_of = _index(out_batch, a_batch, items)
    var b_of = _index(out_batch, b_batch, items)
    if complex:
        # the real systems of order 2 n (structured_pairs.mojo THE BANDED SOLVES)
        # (a GPU keeps the systems, their sides and their solutions: only the array's own words and the answer cross)
        var x = StNumbers[DEVICE].room(2 * items * n * nrhs)
        var right = sp_right[DEVICE](_pair_numbers[DEVICE](b), n, nrhs)
        var step = 0
        if operation == SF_SOLVE_BANDED:
            step = st_band_solve[True, DEVICE](sp_general[DEVICE](_pair_numbers[DEVICE](ab), systems, l, u, n), systems,
                                               2 * l + 2 * u + 3, 2 * l + 1, 2 * u + 1, False, False, right, 2 * n, nrhs, a_of,
                                               b_of, False, x.address(), DEVICE)
            if step != 0:
                raise Error("LinAlgError: singular matrix")
        else:
            step = st_band_solve[False, DEVICE](sp_definite[DEVICE](_pair_numbers[DEVICE](ab), systems, rows, n, lower),
                                                systems, 2 * rows, 0, 2 * rows - 1, lower, operation == SF_CHO_SOLVE_BANDED,
                                                right, 2 * n, nrhs, a_of, b_of, False, x.address(), DEVICE)
            if step != 0:
                raise Error("LinAlgError: " + String((step + 1) // 2) + "th leading minor not positive definite")
        sp_answer[DEVICE](x, n, nrhs, single, dst, stays)
        answers.give(fields)
        return fields^
    if operation == SF_SOLVE_BANDED:
        if st_band_solve[True, DEVICE](_numbers[DEVICE](ab), systems, rows, l, u, False, False, _numbers[DEVICE](b), n, nrhs,
                                       a_of, b_of, single, dst, stays) != 0:
            raise Error("LinAlgError: singular matrix")
        answers.give(fields)
        return fields^
    var failed = st_band_solve[False, DEVICE](_numbers[DEVICE](ab), systems, rows, 0, u, lower,
                                              operation == SF_CHO_SOLVE_BANDED, _numbers[DEVICE](b), n, nrhs, a_of, b_of,
                                              single, dst, stays)
    if failed != 0:
        raise Error("LinAlgError: " + String(failed) + "th leading minor not positive definite")
    answers.give(fields)
    return fields^


def _cholesky_banded[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """cholesky_banded: 30 lower, 32 check_finite."""
    var ab = _given[DEVICE](a, q, 0)
    var batch = _batch_of(ab.dims, 2)
    _ = _batch_items(String("cholesky_banded"), len(batch) > 0, batch)
    if q[unsafe_offset=SF_P + 2] != 0:
        _finite(ab)
    if ab.rank() < 2:
        raise Error("ValueError: mojolearn.linalg.cholesky_banded: ab must be 2-D (u + 1, M), or a stack of such arrays")
    var fields = _one_field(String("c"), ab.dtype)
    var answers = LentAnswers(ab.there)
    var dst = answers.alloc(fields, 0, ab.dims)
    if ab.count() > 0:
        var rows = ab.dims[ab.rank() - 2]
        var n = ab.dims[ab.rank() - 1]
        if _is_complex(ab):
            var systems = ab.count() // (rows * n)
            var given = _pair_numbers[DEVICE](ab)
            var real = StNumbers[DEVICE].room(systems * 4 * rows * n)
            var lower = q[unsafe_offset=SF_P] != 0
            var step = st_band_cholesky[DEVICE](sp_definite[DEVICE](given, systems, rows, n, lower), systems, 2 * rows, 2 * n,
                                                lower, False, real.address(), DEVICE)
            if step != 0:
                raise Error("LinAlgError: " + String((step + 1) // 2) + "-th leading minor not positive definite")
            sp_factor[DEVICE](real, given, systems, rows, n, lower, ab.dtype == FN_C64, dst, ab.there)
            answers.give(fields)
            return fields^
        var failed = st_band_cholesky[DEVICE](_numbers[DEVICE](ab), ab.count() // (rows * n), rows, n, q[unsafe_offset=SF_P] != 0,
                                              ab.dtype == FN_F32, dst, ab.there)
        if failed != 0:
            raise Error("LinAlgError: " + String(failed) + "-th leading minor not positive definite")
    answers.give(fields)
    return fields^


def _vector(x: SfArray) -> SfArray:
    """np.atleast_1d."""
    if x.rank() > 0:
        return x.copy()
    var one: List[Int] = [1]
    return SfArray(x.address, x.dtype, one^, x.there)


def _toeplitz_solve[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """solve_toeplitz: arrays c, r (None: c), b; 30 check_finite."""
    var c = _vector(_given[DEVICE](a, q, 0))
    var r = _given[DEVICE](a, q, 1)
    var b = _given[DEVICE](a, q, 2)
    var own_row = r.given()
    r = _vector(r) if own_row else c.copy()
    var n = 0
    var nrhs = 0
    var core = _right_side(b, n, nrhs)
    var c_batch = _batch_of(c.dims, 1)
    var r_batch = _batch_of(r.dims, 1)
    var b_batch = _batch_of(b.dims, len(core))
    var batched = len(c_batch) > 0 or len(r_batch) > 0 or len(b_batch) > 0
    var both = _broadcast_batch(c_batch, r_batch)
    var out_batch = _broadcast_batch(both, b_batch)
    var items = _batch_items(String("_solve_toeplitz"), batched, out_batch)
    if q[unsafe_offset=SF_P] != 0:
        _finite(c)
        _finite(r)
        _finite(b)
    var order = c.dims[c.rank() - 1]
    if r.dims[r.rank() - 1] != order or len(core) == 0 or n != order:
        raise Error("ValueError: Incompatible dimensions.")
    var complex = _is_complex(c) or _is_complex(r) or _is_complex(b)
    var fields = _one_field(String("x"), FN_C128 if complex else FN_F64)
    var answers = LentAnswers(c.there or r.there or b.there)
    var dst = answers.alloc(fields, 0, _shape(out_batch, core))
    if n * nrhs > 0 and complex:
        # (a T given by its column alone is Hermitian: the row is the column's conjugate)
        if not sp_toeplitz[DEVICE](_pair_numbers[DEVICE](c), _pair_numbers[DEVICE](r, not own_row), _pair_numbers[DEVICE](b),
                                   n, nrhs, _index(out_batch, c_batch, items), _index(out_batch, r_batch, items),
                                   _index(out_batch, b_batch, items), False, dst, answers.there):
            raise Error("LinAlgError: Singular principal minor")
    elif n * nrhs > 0:
        if not st_toeplitz_solve[DEVICE](_numbers[DEVICE](c), _numbers[DEVICE](r), _numbers[DEVICE](b), n, nrhs,
                                         _index(out_batch, c_batch, items), _index(out_batch, r_batch, items),
                                         _index(out_batch, b_batch, items), dst, answers.there):
            raise Error("LinAlgError: Singular principal minor")
    answers.give(fields)
    return fields^


# ---------------------------------------------------------------- the QR updates


def _lines[DEVICE: Bool](x: SfArray, length: Int, columns: Bool, complex: Bool, name: String, what: String,
                         mut count: Int) raises -> StNumbers[DEVICE]:
    """The vectors of u (or v), `count` of them one after another, in (re, im) pairs when `complex`: a 1-D array is one; of a
    2-D one the columns (or the rows) are."""
    var bad = x.rank() != 1 and x.rank() != 2
    if not bad:
        bad = x.dims[0 if columns or x.rank() == 1 else 1] != length
    if bad:
        raise Error("ValueError: mojolearn.linalg." + name + ": " + what + " has shape " + fn_shape_text(x.dims)
            + " and does not match the factors")
    count = 1 if x.rank() == 1 else x.dims[1 if columns else 0]
    # number i of vector k is number k first + i step of the array; one vector is the array's words as they are
    var first = 1 if columns else length
    var step = count if columns else 1
    comptime if DEVICE:
        if x.there and x.count() > 0:
            if count == 1:
                return _call_numbers[DEVICE](x, complex)
            return st_lines[DEVICE](_call_numbers[DEVICE](x, complex), 2 if complex else 1, count, length, first, step)
    var words = _pairs(x) if complex else _wide(x)
    if count == 1:
        return StNumbers[DEVICE](words^)
    var found = List[Float64](capacity=max(count * length * (2 if complex else 1), 1))
    if complex:
        for k in range(count):  # small-loop(the update's vectors)
            for i in range(length):  # small-loop(one vector's numbers)
                found.append(words[2 * (k * first + i * step)])
                found.append(words[2 * (k * first + i * step) + 1])
    else:
        for k in range(count):  # small-loop(the update's vectors)
            for i in range(length):  # small-loop(one vector's words)
                found.append(words[k * first + i * step])
    return StNumbers[DEVICE](found^)


def _call_numbers[DEVICE: Bool](x: SfArray, complex: Bool) raises -> StNumbers[DEVICE]:
    """x's numbers in the call's form: real words, or pairs."""
    if complex:
        return _pair_numbers[DEVICE](x)
    return _numbers[DEVICE](x)


def _qr_change[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """qr_update (arrays Q, R, u, and v at the list's address with its shape at ints 31 .. 39; 30 check_finite), qr_insert
    (Q, R, u; 30 check_finite, 31 k, 32 which: 0 'row', 1 'col', 33 rcond given; float 0 rcond) and qr_delete (Q, R; 30
    check_finite, 31 k, 32 which, 33 p)."""
    var name = String("qr_update")
    if operation == SF_QR_INSERT:
        name = String("qr_insert")
    elif operation == SF_QR_DELETE:
        name = String("qr_delete")
    var single = True
    var complex = False
    var stays = False
    for k in range(3 if operation != SF_QR_DELETE else 2):  # small-loop(the call's arrays)
        var x = _given[DEVICE](a, q, k)
        if q[unsafe_offset=SF_P] != 0:
            _finite(x)
        single = single and _is_single(x)
        complex = complex or _is_complex(x)
        stays = stays or x.there
    # Q and R: (M, M) and (M, N), or the economic (M, N) and (N, N)
    var x = _given[DEVICE](a, q, 0)
    var y = _given[DEVICE](a, q, 1)
    if x.rank() != 2 or y.rank() != 2 or x.dims[1] != y.dims[0] or not (
            x.dims[0] == x.dims[1] or (x.dims[0] > x.dims[1] and y.dims[0] == y.dims[1])):
        raise Error("ValueError: mojolearn.linalg." + name + ": Q and R must have the shapes (M, M) and (M, N), or (M, N) "
            + "and (N, N) with M > N; got " + fn_shape_text(x.dims) + " and " + fn_shape_text(y.dims))
    if x.count() == 0 or y.count() == 0:
        raise Error("ValueError: mojolearn.linalg." + name + ": Q and R hold no element")
    var m = x.dims[0]
    var n = y.dims[1]
    var thin = m > x.dims[1]
    var rows = q[unsafe_offset=SF_P + 2] == 0
    var k = q[unsafe_offset=SF_P + 1]
    var p = q[unsafe_offset=SF_P + 3]
    var length = m if rows else n
    var us = StNumbers[DEVICE](List[Float64]())
    var vs = StNumbers[DEVICE](List[Float64]())
    var count = 0  # the vectors of u, and of v
    var second = 0
    if operation == SF_QR_UPDATE:
        var dims = List[Int]()
        for d in range(q[unsafe_offset=SF_P + 1]):  # small-loop(v's axes)
            dims.append(q[unsafe_offset=SF_P + 2 + d])
        # (the fourth array of the call; a real one does not widen the answer)
        var v = SfArray(a[unsafe_offset=SF_LIST], q[unsafe_offset=SF_V_DTYPE], dims^)
        comptime if DEVICE:
            if on_device(v.dtype):
                v.dtype &= ~DEVICE_ARRAY_BIT
                v.there = True
                stays = True
        if q[unsafe_offset=SF_P] != 0:
            _finite(v)
        if _is_complex(v):
            complex = True
            single = single and v.dtype == FN_C64
        us = _lines[DEVICE](_given[DEVICE](a, q, 2), m, True, complex, name, String("u"), count)
        vs = _lines[DEVICE](v, n, True, complex, name, String("v"), second)
        if count != second:
            raise Error("ValueError: mojolearn.linalg.qr_update: u and v must have the same number of columns, got "
                + String(count) + " and " + String(second))
    elif operation == SF_QR_INSERT:
        if k < 0:
            k += length
        if k < 0 or k > length:
            raise Error("ValueError: mojolearn.linalg.qr_insert: k = " + String(q[unsafe_offset=SF_P + 1]) + " is not a place among "
                + String(length) + (String(" rows") if rows else String(" columns")))
        us = _lines[DEVICE](_given[DEVICE](a, q, 2), n if rows else m, not rows, complex, name, String("u"), count)
        if thin and not rows and n + count > m:
            raise Error("ValueError: mojolearn.linalg.qr_insert: an economic factorization cannot take more columns "
                + "than it has rows; pass the full factors (M, M) and (M, N)")
    else:
        if k < 0:
            k += length
        if p < 0 or k < 0 or k + p > length:
            raise Error("ValueError: mojolearn.linalg.qr_delete: k = " + String(q[unsafe_offset=SF_P + 1]) + " and p = " + String(p)
                + " do not name " + (String("rows") if rows else String("columns")) + " among " + String(length))
        if p == length or (thin and rows and m - p < x.dims[1]):
            raise Error("ValueError: mojolearn.linalg.qr_delete: too few "
                + (String("rows") if rows else String("columns")) + " would be left for the factorization")
    var rcond = Float64(2.220446049250313e-16)
    if operation == SF_QR_INSERT and p != 0:
        rcond = f[unsafe_offset=0]
    var kept = LentAnswers(stays)
    if complex:
        var qp = _pair_numbers[DEVICE](x)
        var rp = _pair_numbers[DEVICE](y)
        var change = PairQr[DEVICE](qp, rp, m, x.dims[1], n, count if operation == SF_QR_INSERT else 0, rcond)
        for i in range(count):  # driver-loop: over the update's rank, or the new rows or columns
            if operation == SF_QR_UPDATE:
                change.rank_one(us, vs, i)
            elif rows:
                change.add_row(k + i, us, i)
            elif not change.add_column(k + i, us, i):
                raise Error("LinAlgError: One of the columns of u lies in the span of Q. Found while orthogonalizing.")
        if operation == SF_QR_DELETE and rows:
            for _ in range(p):  # driver-loop: over the rows (each removal reads the factors of the last)
                change.remove_row(k)
        elif operation == SF_QR_DELETE and p > 0:
            change.remove_columns(k, p)
        var form = FN_C64 if single else FN_C128
        var pair_names: List[String] = [String("Q1"), String("R1")]
        var pair_dtypes: List[Int] = [form, form]
        var answers = FnResult(pair_names^, pair_dtypes^)
        var q1_shape: List[Int] = [change.qm, change.qn]
        var r1_shape: List[Int] = [change.qn, change.rn]
        var q1_at = kept.alloc(answers, 0, q1_shape)
        var r1_at = kept.alloc(answers, 1, r1_shape)
        change.finish(single, q1_at, r1_at, stays)
        qp.keep()  # read until the run's wait
        rp.keep()
        us.keep()
        vs.keep()
        kept.give(answers)
        return answers^
    var qw = _numbers[DEVICE](x)
    var rw = _numbers[DEVICE](y)
    var work = QrWork[DEVICE](qw, rw, m, x.dims[1], n, count if operation == SF_QR_INSERT else 0, dw(rcond))
    if operation == SF_QR_UPDATE:
        for i in range(count):  # driver-loop: over the update's rank (each reads the factors of the last)
            work.rank_one(us, vs, i)
    elif operation == SF_QR_INSERT:
        for i in range(count):  # driver-loop: over the new rows or columns (each reads the factors of the last)
            if rows:
                work.add_row(k + i, us, i)
            elif not work.add_column(k + i, us, i):
                raise Error("LinAlgError: One of the columns of u lies in the span of Q. Found while orthogonalizing.")
    elif rows:
        for _ in range(p):  # driver-loop: over the rows (each removal reads the factors of the last)
            work.remove_row(k)
    elif p > 0:
        work.remove_columns(k, p)
    var dtype = FN_F32 if single else FN_F64
    var names: List[String] = [String("Q1"), String("R1")]
    var dtypes: List[Int] = [dtype, dtype]
    var fields = FnResult(names^, dtypes^)
    var q_shape: List[Int] = [work.qm, work.qn]
    var r_shape: List[Int] = [work.rm, work.rn]
    var q_at = kept.alloc(fields, 0, q_shape)
    var r_at = kept.alloc(fields, 1, r_shape)
    work.finish(single, q_at, r_at, stays)
    qw.keep()  # read until the run's wait
    rw.keep()
    us.keep()
    vs.keep()
    kept.give(fields)
    return fields^


def _cdf2rdf[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """cdf2rdf: arrays w ((..., M), float32 or complex64) and v ((..., M, M))."""
    var w = _given[DEVICE](a, q, 0)
    var v = _given[DEVICE](a, q, 1)
    _finite(w)
    _finite(v)
    if w.rank() < 1:
        raise Error("ValueError: expected w to be at least 1D")
    if v.rank() < 2:
        raise Error("ValueError: expected v to be at least 2D")
    if v.rank() != w.rank() + 1:
        raise Error("ValueError: expected eigenvectors array to have exactly one dimension more than eigenvalues array")
    var n = w.dims[w.rank() - 1]
    if v.dims[v.rank() - 2] != v.dims[v.rank() - 1]:
        raise Error("ValueError: expected v to be a square matrix or stacked square matrices: v.shape[-2] = v.shape[-1]")
    if v.dims[v.rank() - 1] != n:
        raise Error("ValueError: expected the same number of eigenvalues as eigenvectors")
    var batch = _batch_of(w.dims, 1)
    for k in range(len(batch)):  # small-loop(the stack's axes)
        if batch[k] != v.dims[k]:
            raise Error("ValueError: mojolearn.linalg.cdf2rdf: w and v must have the same stack, got shapes "
                + fn_shape_text(w.dims) + " and " + fn_shape_text(v.dims))
    var items = w.count() // n if n > 0 else 0
    var square: List[Int] = [n, n]
    var shape = _shape(batch, square)
    var names: List[String] = [String("wr"), String("vr")]
    var dtypes: List[Int] = [FN_F32, FN_F32]
    var fields = FnResult(names^, dtypes^)
    var answers = LentAnswers(w.there or v.there)
    var wr = answers.alloc(fields, 0, shape)
    var vr = answers.alloc(fields, 1, shape)
    if items * n == 0:
        return fields^
    # the partner of each eigenvalue that is not real: the consecutive ones are the pairs (itself for a real one)
    var partner = List[Int32](length=items * n, fill=Int32(0))
    var paired = w.dtype == FN_C64
    # (a walk whose next step is what the last one found: the eigenvalues, one number a row of v, are read on the host, v not)
    var home = List[Float32]()
    comptime if DEVICE:
        if w.there and paired:
            home = lent_home(w.address, 2 * items * n)
    var wp = _F32P(unsafe_from_address=Int(home.unsafe_ptr()) if len(home) > 0 else w.address)
    for t in range(items):  # driver-loop: over the stack's matrices
        var held = -1
        for i in range(n):  # small-loop(one word per eigenvalue, once per call)
            partner[t * n + i] = Int32(i)
            if paired and wp[unsafe_offset=2 * (t * n + i) + 1] != Float32(0.0):
                if held < 0:
                    held = i
                else:
                    partner[t * n + held] = Int32(i)
                    partner[t * n + i] = Int32(held)
                    held = -1
        if held >= 0:
            raise Error("ValueError: expected complex-conjugate pairs of eigenvalues")
    _ = len(home)  # read through its address above
    cr_run[DEVICE](w.address, 2 if paired else 1, v.address, 2 if v.dtype == FN_C64 else 1, partner, n, wr, vr,
                   (1 if w.there else 0) | (2 if v.there else 0))
    answers.give(fields)
    return fields^


# ---------------------------------------------------------------- the special matrices


def _up[DEVICE: Bool](var x: StNumbers[DEVICE]) raises -> StNumbers[DEVICE]:
    """x's words on the device: its own when they lie there, else their one upload (waited for: x's list goes)."""
    if x.there():
        return x^
    var made = x.words()
    st_wait[DEVICE]()
    return StNumbers[DEVICE](made.held[0], x.count)


def _gathered_pairs[OP: Int, DEVICE: Bool](c: SfArray, r: SfArray, rows: Int, cols: Int, shift: Int, has_r: Bool,
                                           batch: List[Int], items: Int, var name: String,
                                           conjugate: Bool) raises -> FnResult:
    """`_gathered` of complex numbers: a complex64 one is copied as one 8 byte word, a complex128 one as two."""
    var single = _is_single(c) and (not has_r or _is_single(r))
    var na = c.dims[c.rank() - 1]
    var nb = r.dims[r.rank() - 1] if has_r else 0
    var c_batch = _batch_of(c.dims, 1)
    var r_batch = _batch_of(r.dims, 1) if has_r else List[Int]()
    var fields = _one_field(name, FN_C64 if single else FN_C128)
    var core: List[Int] = [rows, cols]
    var answers = LentAnswers(c.there or (has_r and r.there))
    var dst = answers.alloc(fields, 0, _shape(batch, core))
    var c_of = _index(batch, c_batch, items)
    var r_of = _index(batch, r_batch, items) if has_r else _first()
    var c_lines = _product(c_batch)
    var r_lines = _product(r_batch)
    comptime if DEVICE:
        if answers.there:
            # (a host array beside a lent one goes up in the same form)
            var cn = _up[True](_pair_numbers[True](c))
            var row = StNumbers[True](List[Float64]())
            if has_r:
                row = _pair_numbers[True](r, conjugate)
            var rn = _up[True](row^)
            if single:
                var cs = st_narrowed(cn)
                var rs = st_narrowed(rn)
                sg_run[OP, DType.uint64, True](Int(cs.unsafe_ptr()), c_lines, na, Int(rs.unsafe_ptr()), r_lines, nb, c_of,
                                               r_of, rows, cols, shift, dst, 7, FN_C64)
                _ = cs^  # read through their addresses until the run's wait
                _ = rs^
            else:
                sg_run[OP + SG_PAIRS, DType.uint64, True](cn.address(), c_lines, 2 * na, rn.address(), r_lines, 2 * nb, c_of,
                                                          r_of, rows, 2 * cols, shift, dst, 7, FN_F64)
            cn.keep()
            rn.keep()
            answers.give(fields)
            return fields^
    var cw = _pairs(c)
    var rw = _pairs(r, conjugate) if has_r else List[Float64]()
    if single:
        var cs = sp_narrow(cw)
        var rs = sp_narrow(rw)
        sg_run[OP, DType.uint64, DEVICE](Int(cs.unsafe_ptr()), c_lines, na, Int(rs.unsafe_ptr()) if has_r else 0, r_lines,
                                         nb, c_of, r_of, rows, cols, shift, dst)
        _ = len(cs)  # read through their addresses above
        _ = len(rs)
        return fields^
    sg_run[OP + SG_PAIRS, DType.uint64, DEVICE](Int(cw.unsafe_ptr()), c_lines, 2 * na, Int(rw.unsafe_ptr()) if has_r else 0,
                                                r_lines, 2 * nb, c_of, r_of, rows, 2 * cols, shift, dst)
    _ = len(cw)  # read through their addresses above
    _ = len(rw)
    return fields^


def _gathered[OP: Int, DEVICE: Bool](c: SfArray, r: SfArray, rows: Int, cols: Int, shift: Int, has_r: Bool,
                                     batch: List[Int], items: Int, floating: Bool, var name: String,
                                     conjugate: Bool = False) raises -> FnResult:
    """The matrices made of the words of c's lines (and r's), the caller's dtype kept; two dtypes, or (floating) an
    integer one: float64. A complex array makes the answer complex64 when both are 32-bit, else complex128; conjugate: r's
    numbers are taken conjugated (a complex r only)."""
    if _is_complex(c) or (has_r and _is_complex(r)):
        return _gathered_pairs[OP, DEVICE](c, r, rows, cols, shift, has_r, batch, items, name^, conjugate)
    var one = (not has_r or c.dtype == r.dtype) and (not floating or c.dtype == FN_F32 or c.dtype == FN_F64)
    var dtype = c.dtype if one else FN_F64
    var na = c.dims[c.rank() - 1]
    var nb = r.dims[r.rank() - 1] if has_r else 0
    var c_batch = _batch_of(c.dims, 1)
    var r_batch = _batch_of(r.dims, 1) if has_r else List[Int]()
    var cw = StNumbers[DEVICE](List[Float64]())
    var rw = StNumbers[DEVICE](List[Float64]())
    var c_at = c.address
    var r_at = r.address if has_r else 0
    # which of c, r and the answer lie on the device (`sg_run`); an array converted here is where it was
    var there = (1 if c.there else 0) | (2 if has_r and r.there else 0)
    if there != 0:
        there |= 4
    if not one:
        cw = _numbers[DEVICE](c)
        c_at = cw.address()
        if has_r:
            rw = _numbers[DEVICE](r)
            r_at = rw.address()
    var fields = _one_field(name, dtype)
    var core: List[Int] = [rows, cols]
    var answers = LentAnswers(there != 0)
    var dst = answers.alloc(fields, 0, _shape(batch, core))
    var c_of = _index(batch, c_batch, items)
    var r_of = _index(batch, r_batch, items) if has_r else _first()
    var c_lines = _product(c_batch)
    var r_lines = _product(r_batch)
    if dtype == FN_F32 or dtype == FN_I32:
        sg_run[OP, DType.uint32, DEVICE](c_at, c_lines, na, r_at, r_lines, nb, c_of, r_of, rows, cols, shift, dst, there,
                                         dtype)
    else:
        sg_run[OP, DType.uint64, DEVICE](c_at, c_lines, na, r_at, r_lines, nb, c_of, r_of, rows, cols, shift, dst, there,
                                         dtype)
    cw.keep()  # read through their addresses above
    rw.keep()
    answers.give(fields)
    return fields^


def _word_matrices[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """toeplitz, circulant, hankel, convolution_matrix (30 n, 31 mode: 0 'full', 1 'valid', 2 'same'), leslie and diagsvd
    (30 M, 31 N)."""
    var c = _vector(_given[DEVICE](a, q, 0))
    var r = _given[DEVICE](a, q, 1)
    var na = c.dims[c.rank() - 1]
    var batch = _batch_of(c.dims, 1)
    var none = List[Int]()
    if operation == SF_TOEPLITZ:
        var own_row = r.given()
        r = _vector(r) if own_row else c.copy()
        var whole = _broadcast_batch(batch, _batch_of(r.dims, 1))
        var items = _batch_items(String("_toeplitz"), len(whole) > 0, whole)
        return _gathered[SG_TOEPLITZ, DEVICE](c, r, na, r.dims[r.rank() - 1], 0, True, whole, items, False, String("A"),
                                              not own_row)
    if operation == SF_LESLIE:
        var s = _vector(r)
        var whole = _broadcast_batch(batch, _batch_of(s.dims, 1))
        var items = _batch_items(String("leslie"), len(whole) > 0, whole)
        if na != s.dims[s.rank() - 1] + 1:
            raise Error("ValueError: Incorrect lengths for f and s. The length of s along the last axis must be one less "
                + "than the length of f.")
        if na < 2:
            raise Error("ValueError: The length of s must be at least 1.")
        return _gathered[SG_LESLIE, DEVICE](c, s, na, na, 0, True, whole, items, True, String("L"))
    if operation == SF_CIRCULANT:
        return _gathered[SG_CIRCULANT, DEVICE](c, r, na, na, 0, False, batch, _product(batch), False, String("A"))
    if operation == SF_HANKEL:
        var has_r = r.given()
        if has_r:
            r = _vector(r)
        if c.rank() > 1 or (has_r and r.rank() > 1):
            raise Error("ValueError: mojolearn.linalg.hankel: c and r must be 1-D (SciPy 1.18 flattens them and will read "
                + "them as a stack from 1.19); flatten them, or make one matrix at a time")
        var nb = r.dims[0] if has_r else na
        return _gathered[SG_HANKEL, DEVICE](c, r, na, nb, 0, has_r, none, 1, False, String("A"))
    if operation == SF_CONVOLUTION:
        var n = q[unsafe_offset=SF_P]
        if n <= 0:
            raise Error("ValueError: n must be a positive integer.")
        if c.count() == 0:
            raise Error("ValueError: len(a) must be at least 1.")
        var rows = na + n - 1
        var shift = 0
        if q[unsafe_offset=SF_P + 1] == 1:
            shift = min(n, na) - 1
            rows -= 2 * shift
        elif q[unsafe_offset=SF_P + 1] == 2:
            shift = (min(n, na) - 1) // 2
            rows = max(n, na)
        return _gathered[SG_CONVOLUTION, DEVICE](c, r, rows, n, shift, False, batch, _product(batch), False, String("A"))
    var rows = q[unsafe_offset=SF_P]
    var cols = q[unsafe_offset=SF_P + 1]
    var items = _batch_items(String("diagsvd"), len(batch) > 0, batch)
    if na != rows and na != cols:
        raise Error("ValueError: Length of s must be M or N.")
    if rows < na or cols < na:
        raise Error("ValueError: negative dimensions are not allowed")
    return _gathered[SG_DIAGONAL, DEVICE](c, r, rows, cols, 0, False, batch, items, False, String("S"))


def _block_diag[DEVICE: Bool](a: FnIntPtr) raises -> FnResult:
    """block_diag of the list at address 3 (four words an item: address, columns, dtype, shape block)."""
    var blocks = List[SfArray]()
    var stays = False  # a block lies on the device
    var lent = a[unsafe_offset=SF_LIST]
    if lent != 0:
        var words = _I64P(unsafe_from_address=lent)
        for k in range(Int(words[unsafe_offset=0])):  # small-loop(the call's blocks)
            var item = words.unsafe_offset(1).unsafe_offset(4 * k)
            var shape = _I64P(unsafe_from_address=Int(item[unsafe_offset=3]))
            var dims = List[Int]()
            for d in range(Int(shape[unsafe_offset=0])):  # small-loop(the block's axes: at most 8)
                dims.append(Int(shape[unsafe_offset=1 + d]))
            while len(dims) < 2:
                dims.insert(0, 1)
            blocks.append(SfArray(Int(item[unsafe_offset=0]), Int(item[unsafe_offset=2]), dims^))
            comptime if DEVICE:
                if on_device(blocks[k].dtype):  # (lane w910a: the array's one test)
                    blocks[k].dtype &= ~DEVICE_ARRAY_BIT
                    blocks[k].there = True
                    stays = True
    var count = len(blocks)
    var batch = List[Int]()
    var table = List[Int64](capacity=max(count * BD_WORDS, 1))
    var rows = 0
    var cols = 0
    var held = 0
    var dtype = FN_F64
    var complex = False
    var single = True
    for k in range(count):  # small-loop(the call's blocks)
        ref b = blocks[k]
        var m = b.dims[b.rank() - 2]
        var n = b.dims[b.rank() - 1]
        batch = _broadcast_batch(batch, _batch_of(b.dims, 2))
        table.append(Int64(rows))
        table.append(Int64(cols))
        table.append(Int64(m))
        table.append(Int64(n))
        table.append(Int64(held))
        rows += m
        cols += n
        held += b.count()
        if k == 0:
            dtype = b.dtype
        elif dtype != b.dtype:
            dtype = FN_F64
    if dtype == FN_F64 or dtype == FN_C64 or dtype == FN_C128:
        # (one complex block makes the answer complex: every block of one complex dtype, or several dtypes)
        for k in range(count):  # small-loop(the call's blocks)
            complex = complex or _is_complex(blocks[k])
            single = single and _is_single(blocks[k])
        if complex and dtype == FN_F64:
            dtype = FN_C64 if single else FN_C128
    if count == 0:
        rows = 1  # SciPy's block_diag() is [[]]
    var fields = _one_field(String("D"), dtype)
    var core: List[Int] = [rows, cols]
    var answers = LentAnswers(stays)
    var dst = answers.alloc(fields, 0, _shape(batch, core))
    var stack = _product(batch)
    if stack * rows * cols == 0:
        return fields^
    # where the blocks' words are, in the answer's dtype: the caller's own, or (of another dtype) converted
    var converted = List[List[Float64]]()
    var srcs = List[Int](length=count, fill=0)
    var sizes = List[Int](length=count, fill=0)
    var of = List[Int32](length=stack * count, fill=Int32(0))
    var narrowed = List[List[Float32]]()
    if complex:
        for k in range(count):  # driver-loop: over the call's blocks
            var pairs = _pairs(blocks[k]) if blocks[k].dtype != dtype and not blocks[k].there else List[Float64]()
            narrowed.append(sp_narrow(pairs) if dtype == FN_C64 else List[Float32]())
            converted.append(pairs^)
    else:
        for k in range(count):  # driver-loop: over the call's blocks
            converted.append(_wide(blocks[k]) if blocks[k].dtype != dtype and not blocks[k].there else List[Float64]())
    for k in range(count):  # small-loop(the call's blocks: an address, a size and the stack's indices)
        ref b = blocks[k]
        srcs[k] = Int(converted[k].unsafe_ptr()) if b.dtype != dtype else b.address
        sizes[k] = b.count()
        var own = _batch_of(b.dims, 2)
        for t in range(stack):  # small-loop(the stack's items: one index each)
            of[t * count + k] = Int32(_bcast_index(t, batch, own))
    if dtype == FN_C64:
        for k in range(count):  # small-loop(the call's blocks: the converted ones' complex64 words)
            if blocks[k].dtype != dtype:
                srcs[k] = Int(narrowed[k].unsafe_ptr())
    var lies = List[Bool]()  # (which blocks lie on the device; empty in an ordinary call)
    var numbers = List[StNumbers[DEVICE]]()
    var singles = List[DeviceBuffer[DType.uint64]]()
    comptime if DEVICE:
        if stays:
            for k in range(count):  # driver-loop: over the call's blocks, those of another dtype converted where they lie
                lies.append(blocks[k].there)
                if not blocks[k].there or blocks[k].dtype == dtype or blocks[k].count() == 0:
                    continue
                numbers.append(_call_numbers[DEVICE](blocks[k], complex))
                srcs[k] = numbers[len(numbers) - 1].address()
                if dtype == FN_C64:
                    singles.append(st_narrowed(numbers[len(numbers) - 1]))
                    srcs[k] = Int(singles[len(singles) - 1].unsafe_ptr())
    if dtype == FN_C128:
        # a number is two 8 byte words: twice the columns, everywhere the table counts them
        for k in range(count):  # small-loop(the call's blocks: four words each)
            sizes[k] *= 2
            table[k * BD_WORDS + BD_COL] *= 2
            table[k * BD_WORDS + BD_COLS] *= 2
            table[k * BD_WORDS + BD_AT] *= 2
        bd_run[DType.uint64, DEVICE](srcs, sizes, 2 * held, table, of, stack, rows, 2 * cols, dst, lies, FN_F64)
    elif dtype == FN_F32 or dtype == FN_I32:
        bd_run[DType.uint32, DEVICE](srcs, sizes, held, table, of, stack, rows, cols, dst, lies, dtype)
    else:
        bd_run[DType.uint64, DEVICE](srcs, sizes, held, table, of, stack, rows, cols, dst, lies, dtype)
    _ = len(converted)  # read through their addresses above
    _ = len(narrowed)
    _ = numbers^
    _ = singles^
    answers.give(fields)
    return fields^


def _formulas[OP: Int, DEVICE: Bool](var name: String, single: Bool, x: StNumbers[DEVICE], y: StNumbers[DEVICE],
                                     x_of: List[Int32], y_of: List[Int32], batch: List[Int], rows: Int, cols: Int,
                                     p0: Int, p1: Int, work: Int, pairs: Bool = False, stays: Bool = False) raises \
        -> FnResult:
    """The field `name` of a stack of matrices of one formula (structured_cells.mojo `sf_word`); pairs: of complex numbers,
    a formula whose columns are the parts beside each other; stays: an array of the call lies on the device, and so does the
    field."""
    var fields = _one_field(name, (FN_C64 if single else FN_C128) if pairs else (FN_F32 if single else FN_F64))
    var core: List[Int] = [rows, cols]
    var answers = LentAnswers(stays)
    var dst = answers.alloc(fields, 0, _shape(batch, core))
    var wide = 2 * cols if pairs else cols
    if single:
        sf_run[OP, DType.uint32, DEVICE](x, y, x_of, y_of, rows, wide, p0, p1, work, dst, stays)
    else:
        sf_run[OP, DType.uint64, DEVICE](x, y, x_of, y_of, rows, wide, p0, p1, work, dst, stays)
    answers.give(fields)
    return fields^


def _no_numbers[DEVICE: Bool]() -> StNumbers[DEVICE]:
    return StNumbers[DEVICE](List[Float64]())


def _coefficient_matrices[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """companion, fiedler and fiedler_companion: matrices of quotients or differences of the caller's numbers."""
    var x = _vector(_given[DEVICE](a, q, 0))
    var n = x.dims[x.rank() - 1]
    var batch = _batch_of(x.dims, 1)
    var single = _is_single(x)
    var complex = _is_complex(x)
    var items = _product(batch)
    var none = _no_numbers[DEVICE]()
    if operation == SF_FIEDLER:
        if x.count() == 0:
            var fields = _one_field(String("F"), FN_F32 if single else FN_F64)
            var nothing: List[Int] = [0, 0]
            _ = fields.alloc(0, nothing)
            return fields^
        if complex:
            # (the moduli of the differences: a real matrix)
            return _formulas[SF_FIEDLER_PAIRS, DEVICE](String("F"), single, _pair_numbers[DEVICE](x), none,
                                                       _index(batch, batch, items), _first(), batch, n, n, 2 * n, 0, 4, False,
                                                       x.there)
        return _formulas[SF_FIEDLER_ENTRY, DEVICE](String("F"), single, _numbers[DEVICE](x), none,
                                                   _index(batch, batch, items), _first(), batch, n, n, n, 0, 1, False, x.there)
    var companion = operation == SF_COMPANION
    if companion and n < 2:
        raise Error("ValueError: The length of `a` along the last axis must be at least 2.")
    var words = _call_numbers[DEVICE](x, complex)
    var width = 2 * n if complex else n  # float64 words of a polynomial
    var order = max(n - 1, 0)
    var zero = False  # a polynomial's leading coefficient
    if words.there():
        comptime if DEVICE:
            zero = n >= 2 and st_zero_lead[DEVICE](words, items, width, 2 if complex else 1)
    else:
        for t in range(items if n >= 2 else 0):  # small-loop(one leading coefficient per polynomial)
            if words.host[t * width] == Float64(0.0) and (not complex or words.host[t * width + 1] == Float64(0.0)):
                zero = True
    if zero:
        if companion:
            raise Error("ValueError: The first coefficient(s) of `a` (i.e. elements of `a[..., 0]`) must not be zero.")
        raise Error("ValueError: Leading coefficient is zero.")
    var of = _index(batch, batch, items)
    if complex and companion:
        return _formulas[SF_COMPANION_PAIRS, DEVICE](String("c"), single, words, none, of, _first(), batch, order, order,
                                                     width, 0, 4, True, x.there)
    if complex:
        return _formulas[SF_FIEDLER_COMPANION_PAIRS, DEVICE](String("c"), single, words, none, of, _first(), batch, order,
                                                             order, width, 0, 4, True, x.there)
    if companion:
        return _formulas[SF_COMPANION_ENTRY, DEVICE](String("c"), single, words, none, of, _first(), batch, order, order, n,
                                                     0, 1, False, x.there)
    return _formulas[SF_FIEDLER_COMPANION_ENTRY, DEVICE](String("c"), single, words, none, of, _first(), batch, order,
                                                         order, n, 0, 1, False, x.there)


def _order_matrices[DEVICE: Bool](operation: Int, q: FnIntPtr) raises -> FnResult:
    """The matrices of an order n (int 30): dft (31 scale: 0 None, 1 'sqrtn', 2 'n'), hadamard (31 the dtype), helmert (31
    full), hilbert, invhilbert (31 exact), pascal and invpascal (31 kind, 32 exact), tri (31 M given, 32 M, 33 k, 34 the
    dtype). They are lent nothing: int 39 says that the caller, a session of the device, keeps the answer there (schema
    "device_answers")."""
    var n = max(q[unsafe_offset=SF_P], 0)
    var square: List[Int] = [n, n]
    var one = List[Int]()
    var none = _no_numbers[DEVICE]()
    var stays = False
    comptime if DEVICE:
        stays = q[unsafe_offset=SF_P + 9] != 0
    var answers = LentAnswers(stays)
    var place = 4 if stays else 0  # (`sg_run`'s bit of an answer on the device)
    if operation == SF_DFT:
        var fields = _one_field(String("m"), FN_C128)
        var dst = answers.alloc(fields, 0, square)
        if n > 0:
            _dft[DEVICE](n, q[unsafe_offset=SF_P + 1], dst, place)
        answers.give(fields)
        return fields^
    if operation == SF_HADAMARD:
        if q[unsafe_offset=SF_P] < 1 or (n & (n - 1)) != 0:
            raise Error("ValueError: n must be a positive integer, and n must be a power of 2")
        var dtype = q[unsafe_offset=SF_P + 1]
        var fields = _one_field(String("H"), dtype)
        var dst = answers.alloc(fields, 0, square)
        if dtype == FN_F32 or dtype == FN_I32:
            var signs: List[UInt32] = [UInt32(0x3F800000), UInt32(0xBF800000)]
            if dtype == FN_I32:
                signs = [UInt32(1), UInt32(0xFFFFFFFF)]
            sg_run[SG_HADAMARD, DType.uint32, DEVICE](Int(signs.unsafe_ptr()), 1, 2, 0, 0, 0, _first(), _first(), n, n, 0,
                                                      dst, place, dtype)
            _ = len(signs)  # read through its address above
        else:
            var signs: List[UInt64] = [D64_ONE, D64_ONE ^ D64_SIGN]
            if dtype == FN_I64:
                signs = [UInt64(1), UInt64(0xFFFFFFFFFFFFFFFF)]
            sg_run[SG_HADAMARD, DType.uint64, DEVICE](Int(signs.unsafe_ptr()), 1, 2, 0, 0, 0, _first(), _first(), n, n, 0,
                                                      dst, place, dtype)
            _ = len(signs)  # read through its address above
        answers.give(fields)
        return fields^
    if operation == SF_HELMERT:
        if n < 1:
            raise Error("ValueError: mojolearn.linalg.helmert: n must be at least 1, got " + String(q[unsafe_offset=SF_P]))
        var first = 0 if q[unsafe_offset=SF_P + 1] != 0 else 1
        return _formulas[SF_HELMERT_ENTRY, DEVICE](String("M"), False, none, none, _first(), _first(), one, n - first, n, n,
                                                   first, 4, False, stays)
    if operation == SF_HILBERT:
        return _formulas[SF_HILBERT_ENTRY, DEVICE](String("h"), False, none, none, _first(), _first(), one, n, n, n, 0, 1,
                                                   False, stays)
    if operation == SF_INVHILBERT:
        if q[unsafe_offset=SF_P + 1] == 0:
            return _formulas[SF_INVHILBERT_ENTRY, DEVICE](String("invh"), False, none, none, _first(), _first(), one, n, n,
                                                          n, 0, 3 * n, False, stays)
        if n > 14:
            raise Error("ValueError: mojolearn.linalg.invhilbert: exact=True holds up to n = 14 (int64; SciPy answers "
                + "Python integers beyond it); pass exact=False")
        var fields = _one_field(String("invh"), FN_I64)
        var dst = answers.alloc(fields, 0, square)
        sf_run[SF_INVHILBERT_WHOLE, DType.uint64, DEVICE](none, none, _first(), _first(), n, n, n, 0, 3 * n, dst, stays, True)
        answers.give(fields)
        return fields^
    if operation == SF_PASCAL or operation == SF_INVPASCAL:
        var inverse = operation == SF_INVPASCAL
        var kind = q[unsafe_offset=SF_P + 1]
        var exact = q[unsafe_offset=SF_P + 2] != 0
        if exact and n > 34:
            raise Error("ValueError: mojolearn.linalg." + (String("invpascal") if inverse else String("pascal"))
                + ": exact=True holds up to n = 34 (int64; SciPy answers Python integers beyond it); pass exact=False")
        var fields = _one_field(String("p"), FN_I64 if exact else FN_F64)
        var dst = answers.alloc(fields, 0, square)
        if n > 0 and exact:
            pa_run[True, DEVICE](n, kind, inverse, dst, stays)
        elif n > 0:
            pa_run[False, DEVICE](n, kind, inverse, dst, stays)
        answers.give(fields)
        return fields^
    var cols = q[unsafe_offset=SF_P + 2] if q[unsafe_offset=SF_P + 1] != 0 else n
    if q[unsafe_offset=SF_P] < 0 or cols < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    var single = q[unsafe_offset=SF_P + 4] == FN_F32
    var fields = _one_field(String("tri"), FN_F32 if single else FN_F64)
    var shape: List[Int] = [n, cols]
    var dst = answers.alloc(fields, 0, shape)
    if single:
        var ones = List[UInt32](length=1, fill=UInt32(0x3F800000))
        sg_run[SG_TRI, DType.uint32, DEVICE](Int(ones.unsafe_ptr()), 1, 1, 0, 0, 0, _first(), _first(), n, cols,
                                             q[unsafe_offset=SF_P + 3], dst, place, FN_F32)
        _ = len(ones)  # read through its address above
    else:
        var ones = List[UInt64](length=1, fill=D64_ONE)
        sg_run[SG_TRI, DType.uint64, DEVICE](Int(ones.unsafe_ptr()), 1, 1, 0, 0, 0, _first(), _first(), n, cols,
                                             q[unsafe_offset=SF_P + 3], dst, place, FN_F64)
        _ = len(ones)  # read through its address above
    answers.give(fields)
    return fields^


def _dft[DEVICE: Bool](n: Int, scale: Int, dst: Int, place: Int) raises:
    """exp(-2 pi i j k / n) over sqrt(n) (scale 1) or n (scale 2) as (re, im) pairs: the n roots once, by the FFT's own
    twiddle rule (x_fft/fft_plan.mojo), then n^2 copies."""
    var by = Float64(1.0)
    if scale == 1:
        by = dsqrt64(Float64(n))
    elif scale == 2:
        by = Float64(n)
    var roots = List[Float64](length=2 * n, fill=Float64(0.0))
    var rp = _F64P(unsafe_from_address=Int(roots.unsafe_ptr()))

    def root(t: Int) {imm rp, imm n, imm by}:
        var cs = fft_cos_sin64(t, n)
        rp.unsafe_store(2 * t, cs[0] / by)
        rp.unsafe_store(2 * t + 1, (Float64(0.0) - cs[1]) / by)

    host_parallelize(root, n, 64 * n)
    sg_run[SG_DFT, DType.uint64, DEVICE](Int(rp), 1, 2 * n, 0, 0, 0, _first(), _first(), n, 2 * n, 0, dst, place, FN_F64)
    _ = len(roots)  # read through its address above


def _khatri_rao[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """khatri_rao: column k of the answer is the Kronecker product of the columns k of a and b."""
    var x = _given[DEVICE](a, q, 0)
    var y = _given[DEVICE](a, q, 1)
    var stays = x.there or y.there
    var x_batch = _batch_of(x.dims, 2)
    var y_batch = _batch_of(y.dims, 2)
    var batch = _broadcast_batch(x_batch, y_batch)
    var items = _batch_items(String("khatri_rao"), len(batch) > 0, batch)
    if x.rank() < 2 or y.rank() < 2:
        raise Error("ValueError: The both arrays should be 2-dimensional.")
    var k = x.dims[x.rank() - 1]
    if y.dims[y.rank() - 1] != k:
        raise Error("ValueError: The number of columns for both arrays should be equal.")
    var n = x.dims[x.rank() - 2]
    var m = y.dims[y.rank() - 2]
    var x_of = _index(batch, x_batch, items)
    var y_of = _index(batch, y_batch, items)
    for t in range(items):  # small-loop(the stack's items: the first row of each)
        x_of[t] *= Int32(n)
        y_of[t] *= Int32(m)
    if _is_complex(x) or _is_complex(y):
        return _formulas[SF_KHATRI_RAO_PAIRS, DEVICE](String("c"), _is_single(x) and _is_single(y), _pair_numbers[DEVICE](x),
                                                      _pair_numbers[DEVICE](y), x_of, y_of, batch, n * m, k, m, 2 * k, 4, True,
                                                      stays)
    return _formulas[SF_KHATRI_RAO_ENTRY, DEVICE](String("c"), x.dtype == FN_F32 and y.dtype == FN_F32, _numbers[DEVICE](x),
                                                  _numbers[DEVICE](y), x_of, y_of, batch, n * m, k, m, k, 1, False, stays)


# ---------------------------------------------------------------- the structure tests


def _symmetric[DT: Int, T: DType, DEVICE: Bool](x: SfArray, conjugate: Bool, close: Bool, atol: Float64,
                                                rtol: Float64) raises -> Bool:
    return ss_symmetric_run[DT, T, DEVICE](x.address, x.dims[0], conjugate, close, dw(atol), dw(rtol), x.there)


def _structure[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """bandwidth, issymmetric and ishermitian (30 atol given, 31 rtol given; floats 0 atol, 1 rtol)."""
    var x = _given[DEVICE](a, q, 0)
    var name = String("bandwidth")
    if operation == SF_ISSYMMETRIC:
        name = String("issymmetric")
    elif operation == SF_ISHERMITIAN:
        name = String("ishermitian")
    if x.rank() != 2:
        raise Error("ValueError: mojolearn.linalg." + name + ": the input must be a 2-D array, got shape "
            + fn_shape_text(x.dims))
    var rows = x.dims[0]
    var cols = x.dims[1]
    if operation == SF_BANDWIDTH:
        var lower = 0
        var upper = 0
        if rows * cols > 0:
            if x.dtype == FN_F32:
                ss_band_run[FN_F32, DType.uint32, DEVICE](x.address, rows, cols, lower, upper, x.there)
            elif x.dtype == FN_F64:
                ss_band_run[FN_F64, DType.uint64, DEVICE](x.address, rows, cols, lower, upper, x.there)
            elif x.dtype == FN_I32:
                ss_band_run[FN_I32, DType.uint32, DEVICE](x.address, rows, cols, lower, upper, x.there)
            elif x.dtype == FN_I64:
                ss_band_run[FN_I64, DType.uint64, DEVICE](x.address, rows, cols, lower, upper, x.there)
            elif x.dtype == FN_C128:
                ss_band_run[FN_C128, DType.uint64, DEVICE](x.address, rows, cols, lower, upper, x.there)
            else:
                ss_band_run[FN_C64, DType.uint32, DEVICE](x.address, rows, cols, lower, upper, x.there)
        var names: List[String] = [String("lower"), String("upper")]
        var dtypes: List[Int] = [FN_I64, FN_I64]
        var fields = FnResult(names^, dtypes^)
        var scalar = List[Int]()
        _I64P(unsafe_from_address=fields.alloc(0, scalar))[unsafe_offset=0] = Int64(lower)
        _I64P(unsafe_from_address=fields.alloc(1, scalar))[unsafe_offset=0] = Int64(upper)
        return fields^
    if rows != cols:
        raise Error("ValueError: mojolearn.linalg." + name + ": the input array must be square, got shape "
            + fn_shape_text(x.dims))
    var conjugate = operation == SF_ISHERMITIAN
    var close = q[unsafe_offset=SF_P] != 0 or q[unsafe_offset=SF_P + 1] != 0
    var atol = f[unsafe_offset=0] if q[unsafe_offset=SF_P] != 0 else Float64(0.0)
    var rtol = f[unsafe_offset=1] if q[unsafe_offset=SF_P + 1] != 0 else Float64(0.0)
    var answer = True
    if rows > 0:
        if x.dtype == FN_F32:
            answer = _symmetric[FN_F32, DType.uint32, DEVICE](x, conjugate, close, atol, rtol)
        elif x.dtype == FN_F64:
            answer = _symmetric[FN_F64, DType.uint64, DEVICE](x, conjugate, close, atol, rtol)
        elif x.dtype == FN_I32:
            answer = _symmetric[FN_I32, DType.uint32, DEVICE](x, conjugate, close, atol, rtol)
        elif x.dtype == FN_I64:
            answer = _symmetric[FN_I64, DType.uint64, DEVICE](x, conjugate, close, atol, rtol)
        elif x.dtype == FN_C128:
            answer = _symmetric[FN_C128, DType.uint64, DEVICE](x, conjugate, close, atol, rtol)
        else:
            answer = _symmetric[FN_C64, DType.uint32, DEVICE](x, conjugate, close, atol, rtol)
    var fields = _one_field(String("hermitian") if conjugate else String("symmetric"), FN_U8)
    var scalar = List[Int]()
    _U8P(unsafe_from_address=fields.alloc(0, scalar))[unsafe_offset=0] = UInt8(1 if answer else 0)
    return fields^


# ---------------------------------------------------------------- matrix_balance (lane w804)

comptime SF_MATRIX_BALANCE = 31


def _put64(mut made: FnResult, which: Int, values: List[Float64], n: Int, single: Bool) raises:
    """An n x n float64 field, or a float32 one of the values rounded once."""
    var at = made.alloc(which, [n, n])
    for k in range(n * n):  # small-loop(one word per entry, once per call)
        if single:
            _F32P(unsafe_from_address=at)[unsafe_offset=k] = Float32(values[k])
        else:
            _F64P(unsafe_from_address=at)[unsafe_offset=k] = values[k]


def _balance[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """matrix_balance: array 0 A; ints SF_P permute, SF_P + 1 scale, SF_P + 2 separate. In float64
    (decomposition/matrix_balance.mojo)."""
    var x = _given[DEVICE](a, q, 0)
    var n = x.dims[0] if x.rank() == 2 else 1
    if x.rank() > 2 or (x.dims[1] if x.rank() == 2 else x.count()) != n:
        raise Error("ValueError: The data matrix for balancing should be square.")
    _finite(x)
    var single = x.dtype == FN_F32
    var kind = FN_F32 if single else FN_F64
    var names: List[String] = [String("B"), String("T"), String("scale"), String("perm")]
    var kinds: List[Int] = [kind, kind, FN_F64, FN_I64]
    var made = FnResult(names^, kinds^)
    comptime if DEVICE:
        if x.there and n > 0:
            var answers = LentAnswers(True)
            var separate = q[unsafe_offset=SF_P + 2] != 0
            var b_at = answers.alloc(made, 0, [n, n])
            var t_at = 0 if separate else answers.alloc(made, 1, [n, n])
            var scale_at = answers.alloc(made, 2, [n]) if separate else 0
            var perm_at = answers.alloc(made, 3, [n]) if separate else 0
            var numbers = _numbers[True](x)
            if single:
                balanced_there[DType.uint32](numbers, n, q[unsafe_offset=SF_P] != 0, q[unsafe_offset=SF_P + 1] != 0, b_at, t_at, scale_at, perm_at)
            else:
                balanced_there[DType.uint64](numbers, n, q[unsafe_offset=SF_P] != 0, q[unsafe_offset=SF_P + 1] != 0, b_at, t_at, scale_at, perm_at)
            numbers.keep()
            answers.give(made)
            return made^
    var m = Balanced(0)
    if n > 0:
        m = balanced[DEVICE](_wide(x), n, q[unsafe_offset=SF_P] != 0, q[unsafe_offset=SF_P + 1] != 0)
    _put64(made, 0, m.b, n, single)
    if q[unsafe_offset=SF_P + 2] == 0:
        _put64(made, 1, transformation(m, n), n, single)
    else:
        var scale = _F64P(unsafe_from_address=made.alloc(2, [n]))
        var perm = _I64P(unsafe_from_address=made.alloc(3, [n]))
        for k in range(n):  # small-loop(two words per row)
            scale[unsafe_offset=k] = m.scale[k]
            perm[unsafe_offset=k] = Int64(m.perm[k])
    return made^


# ---------------------------------------------------------------- the entry


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == SF_SOLVE_BANDED or operation == SF_SOLVEH_BANDED or operation == SF_CHO_SOLVE_BANDED:
        return _banded[DEVICE](operation, a, q)
    if operation == SF_CHOLESKY_BANDED:
        return _cholesky_banded[DEVICE](a, q)
    if operation == SF_SOLVE_TOEPLITZ:
        return _toeplitz_solve[DEVICE](a, q)
    if operation == SF_QR_UPDATE or operation == SF_QR_INSERT or operation == SF_QR_DELETE:
        return _qr_change[DEVICE](operation, a, q, f)
    if operation == SF_CDF2RDF:
        return _cdf2rdf[DEVICE](a, q)
    if (operation == SF_TOEPLITZ or operation == SF_CIRCULANT or operation == SF_HANKEL or operation == SF_CONVOLUTION
            or operation == SF_DIAGSVD or operation == SF_LESLIE):
        return _word_matrices[DEVICE](operation, a, q)
    if operation == SF_BLOCK_DIAG:
        return _block_diag[DEVICE](a)
    if operation == SF_COMPANION or operation == SF_FIEDLER or operation == SF_FIEDLER_COMPANION:
        return _coefficient_matrices[DEVICE](operation, a, q)
    if operation == SF_KHATRI_RAO:
        return _khatri_rao[DEVICE](a, q)
    if operation == SF_BANDWIDTH or operation == SF_ISSYMMETRIC or operation == SF_ISHERMITIAN:
        return _structure[DEVICE](operation, a, q, f)
    if operation == SF_MATRIX_BALANCE:
        return _balance[DEVICE](a, q)
    return _order_matrices[DEVICE](operation, q)


def linalg_structured_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.structured.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SF_ADDRESSES or np != SF_INTS or nf != SF_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.linalg structured entry: the request layout differs")
        if operation < 0 or operation >= SF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg structured entry: unknown operation " + String(operation))
        var fields = _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                                  _F64P(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
