# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF linalg's STRUCTURED SOLVES, QR UPDATES, SPECIAL MATRICES AND STRUCTURE TESTS (lane w746,
2026-12-23): the table "mojolearn.linalg.structured.v1", one Python-free `NativeDescriptorCall`, the same on every column:
its bodies are host only by nature (decomposition/host/structured_solve_host.mojo and special_matrices_host.mojo say why).
core/schema/functions/linalg_structured.json describes the public functions over the operations below.

THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SF_ADDRESSES): 0, 1, 2 the arrays in the row's order (0: not given), 3 the ARRAY LIST (block_diag)
  ints (SF_INTS): 9 k the rank of array k, 9 k + 1 .. 9 k + 8 its extents (k = 0 .. 2); 27 + k its dtype; 30 .. 39 the
    operation's parameters, as `_run`'s functions name them
  floats (SF_FLOATS): 0, 1 the operation's
THE RESULT: a RESULT this entry mints. The dtypes: a float answer is float32 when every array of the call is, else float64;
solve_toeplitz, the formulas and the DFT are float64 / complex128, as SciPy's; a matrix made of the caller's words keeps
their dtype.

SciPy 1.18.1's order of checks and its words are kept where it has words (scipy/linalg/_basic.py, _decomp_cholesky.py,
_decomp.py, _special_matrices.py, _decomp_svd.py, _matfuncs.py); numpy 2's `tri`.

CARE: once per call. No state: a second binary compiling this file holds nothing."""
from std.memory import unsafe_memset_zero
from core.fn_entry_kit import FnIntPtr, FnResult, fn_shape_text, FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64, FN_U8
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from decomposition.host.special_matrices_host import (
    SM_CIRCULANT, SM_CONVOLUTION, SM_DIAGONAL, SM_HANKEL, SM_TOEPLITZ, SMF64Ptr, SMI64Ptr, SV_FIEDLER,
    SV_HELMERT, SV_HILBERT, SV_INVHILBERT, SV_TRI, sm_dft, sm_gather, sm_hadamard, sm_invhilbert_exact, sm_pascal, sm_place,
    st_bandwidth, st_symmetric, sv_fill,
)
from decomposition.host.structured_solve_host import (
    Dense, SHIntPtr, SHPtr, band_cholesky, band_cholesky_solve, band_factor, band_solve, levinson_solve, pair_starts,
    qr_add_column, qr_add_row, qr_finish, qr_rank_one, qr_remove_columns, qr_remove_row, sh_at,
)
from gemm.linalg_fn_entry import _batch_items, _batch_of, _bcast_index, _broadcast_batch

comptime SF_ABI = "mojolearn.linalg.structured.v1"
comptime SF_OPERATION_COUNT = 31
comptime SF_OPERATIONS = "0 solve_banded -;1 solveh_banded -;2 cholesky_banded -;3 cho_solve_banded -;4 solve_toeplitz -;5 qr_update -;6 qr_insert -;7 qr_delete -;8 cdf2rdf -;9 diagsvd -;10 block_diag -;11 circulant -;12 companion -;13 convolution_matrix -;14 dft -;15 fiedler -;16 fiedler_companion -;17 hadamard -;18 hankel -;19 helmert -;20 hilbert -;21 invhilbert -;22 leslie -;23 pascal -;24 invpascal -;25 toeplitz -;26 tri -;27 bandwidth -;28 issymmetric -;29 ishermitian -;30 khatri_rao -"
comptime SF_ADDRESSES = 4
comptime SF_INTS = 40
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

    def __init__(out self, address: Int, dtype: Int, var dims: List[Int]):
        self.address = address
        self.dtype = dtype
        self.dims = dims^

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
    var rank = q[9 * k]
    if rank > 8:
        raise Error("RuntimeError: mojolearn.linalg structured entry: the request gives an array of rank " + String(rank))
    var dims = List[Int]()
    for d in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[9 * k + 1 + d])
    return SfArray(a[k], q[27 + k], dims^)


def _is_float(x: SfArray) -> Bool:
    return x.dtype == FN_F32 or x.dtype == FN_F64


def _wide(x: SfArray) raises -> List[Float64]:
    """x's words as float64 (float32, float64, int32, int64 words), over the host's cores."""
    var n = x.count()
    var out = List[Float64](length=max(n, 1), fill=Float64(0.0))
    if n == 0:
        return out^
    var dst = sh_at(out)
    var src = x.address
    var dtype = x.dtype
    if dtype != FN_F32 and dtype != FN_F64 and dtype != FN_I32 and dtype != FN_I64:
        raise Error("TypeError: mojolearn.linalg: an array of dtype code " + String(dtype) + " is not a real array")
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {imm dst, imm src, imm dtype, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's words
            if dtype == FN_F32:
                dst.unsafe_store(i, Float64(_F32P(unsafe_from_address=src).unsafe_load(i)))
            elif dtype == FN_F64:
                dst.unsafe_store(i, _F64P(unsafe_from_address=src).unsafe_load(i))
            elif dtype == FN_I32:
                dst.unsafe_store(i, Float64(_I32P(unsafe_from_address=src).unsafe_load(i)))
            else:
                dst.unsafe_store(i, Float64(_I64P(unsafe_from_address=src).unsafe_load(i)))

    host_parallelize(part, tasks)
    return out^


def _finite(x: SfArray) raises:
    """SciPy's asarray_chkfinite of a float32 or float64 array (integers are finite)."""
    var n = x.count()
    if n == 0:
        return
    var fine = True
    if x.dtype == FN_F32:
        fine = host_all_finite_f32(_F32P(unsafe_from_address=x.address), n)
    elif x.dtype == FN_C64:
        fine = host_all_finite_f32(_F32P(unsafe_from_address=x.address), 2 * n)
    elif x.dtype == FN_F64:
        fine = host_all_finite_f64(_F64P(unsafe_from_address=x.address), n)
    if not fine:
        raise Error(_FINITE_TEXT)


def _put(mut fields: FnResult, which: Int, shape: List[Int], words: List[Float64], dtype: Int) raises:
    """Field `which` of `shape` from float64 words, float32 (each rounded once) or float64."""
    fields.dtypes[which] = dtype
    var at = fields.alloc(which, shape)
    var n = 1
    for k in range(len(shape)):  # small-loop(the field's axes)
        n *= shape[k]
    if n == 0:
        return
    var src = sh_at(words)
    var tasks = max(1, min(n // 65536, 64))
    var chunk = (n + tasks - 1) // tasks

    def part(t: Int) {imm src, imm at, imm dtype, imm n, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, n)):  # parallel: this task's words
            if dtype == FN_F32:
                _F32P(unsafe_from_address=at).unsafe_store(i, Float32(src.unsafe_load(i)))
            else:
                _F64P(unsafe_from_address=at).unsafe_store(i, src.unsafe_load(i))

    host_parallelize(part, tasks)


def _shape(batch: List[Int], core: List[Int]) -> List[Int]:
    var out = batch.copy()
    out.extend(core.copy())
    return out^


def _one_field(name: String, dtype: Int) -> FnResult:
    var names: List[String] = [name.copy()]
    var dtypes: List[Int] = [dtype]
    return FnResult(names^, dtypes^)


# ---------------------------------------------------------------- the solves

comptime _KIND_BAND = 0
comptime _KIND_CHOL = 1
comptime _KIND_TOEPLITZ = 2


def _solve_lines[KIND: Int](first: List[Float64], first_of: List[Int], second: List[Float64], second_of: List[Int],
                            piv: List[Int32], b: List[Float64], b_of: List[Int], n: Int, nrhs: Int, rows: Int, l: Int,
                            u: Int, lower: Bool, mut x: List[Float64]) raises:
    """Every right-hand side of a stack solved on its own, over the host's cores: item k solves the system first_of[k]
    (KIND's factor in `first`, `rows` x n words a system, its pivots in `piv`; TOEPLITZ: the first columns in `first`, the
    first rows, second_of[k], in `second`) for the n x nrhs words b_of[k] of b, into item k of x."""
    var items = len(b_of)
    var lines = items * nrhs
    var held = List[Float64](length=2 * lines * n, fill=Float64(0.0))
    var bad = List[Int32](length=lines, fill=Int32(0))
    var hp = sh_at(held)
    var fp = sh_at(first)
    var sp = sh_at(second)
    var pp = SHIntPtr(unsafe_from_address=Int(piv.unsafe_ptr()))
    var bp = sh_at(b)
    var xp = sh_at(x)
    var wrong = SHIntPtr(unsafe_from_address=Int(bad.unsafe_ptr()))
    var fo = FnIntPtr(unsafe_from_address=Int(first_of.unsafe_ptr()))
    var so = FnIntPtr(unsafe_from_address=Int(second_of.unsafe_ptr()))
    var bo = FnIntPtr(unsafe_from_address=Int(b_of.unsafe_ptr()))

    def line(t: Int) {imm hp, imm fp, imm sp, imm pp, imm bp, imm xp, imm wrong, imm fo, imm so, imm bo, imm n, imm nrhs,
                      imm rows, imm l, imm u, imm lower}:
        var item = t // nrhs
        var k = t - item * nrhs
        var y = hp + 2 * t * n
        var src = bp + bo[item] * n * nrhs
        for i in range(n):  # (one right-hand side: a chain)
            y.unsafe_store(i, src.unsafe_load(i * nrhs + k))
        var system = fo[item]
        comptime if KIND == _KIND_BAND:
            band_solve(fp + system * rows * n, n, l, u, pp + system * n, y)
        elif KIND == _KIND_CHOL:
            band_cholesky_solve(fp + system * rows * n, n, u, lower, y)
        else:
            if not levinson_solve(fp + system * n, sp + so[item] * n, n, y, y + n):
                wrong.unsafe_store(t, Int32(1))
            y = y + n
        for i in range(n):
            xp.unsafe_store(item * n * nrhs + i * nrhs + k, y.unsafe_load(i))

    host_parallelize(line, lines, 4 * lines * n * (rows + 1 if rows > 0 else n))
    for t in range(lines):  # small-loop(one flag per right-hand side)
        if bad[t] != Int32(0):
            raise Error("LinAlgError: Singular principal minor")
    _ = len(held)  # read through their pointers by the tasks above
    _ = len(first)
    _ = len(second)
    _ = len(piv)
    _ = len(b)
    _ = len(first_of)
    _ = len(second_of)
    _ = len(b_of)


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


def _index(out_batch: List[Int], src: List[Int], items: Int) -> List[Int]:
    var found = List[Int](capacity=items)
    for k in range(items):  # small-loop(the stack's items: one index each)
        found.append(_bcast_index(k, out_batch, src))
    return found^


def _banded(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """solve_banded (30 l, 31 u, 32 check_finite), solveh_banded and cho_solve_banded (30 lower, 32 check_finite)."""
    var ab = _array(a, q, 0)
    var b = _array(a, q, 1)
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
    if q[SF_P + 2] != 0:
        _finite(ab)
        _finite(b)
    if ab.rank() < 2 or len(core) == 0 or ab.dims[ab.rank() - 1] != n:
        raise Error("ValueError: shapes of " + (String("cb") if operation == SF_CHO_SOLVE_BANDED else String("ab"))
            + " and b are not compatible.")
    var rows = ab.dims[ab.rank() - 2]
    var l = 0
    var u = rows - 1
    var lower = q[SF_P] != 0
    if operation == SF_SOLVE_BANDED:
        l = q[SF_P]
        u = q[SF_P + 1]
        lower = False
        if l + u + 1 != rows or l < 0 or u < 0:
            raise Error("ValueError: invalid values for the number of lower and upper diagonals: l+u+1 (" + String(l + u + 1)
                + ") does not equal ab.shape[0] (" + String(rows) + ")")
    var dtype = FN_F32 if ab.dtype == FN_F32 and b.dtype == FN_F32 else FN_F64
    var fields = _one_field(String("x"), dtype)
    var per = n * nrhs
    var x = List[Float64](length=max(items * per, 1), fill=Float64(0.0))
    if per > 0:
        if rows == 0:
            raise Error("ValueError: mojolearn.linalg: the banded matrix has no diagonal")
        var systems = ab.count() // (rows * n)
        var words = _wide(ab)
        var piv = List[Int32](length=max(systems * n, 1), fill=Int32(0))
        var info = List[Int32](length=systems, fill=Int32(0))
        var stored = rows
        var factor = List[Float64]()
        var pp = SHIntPtr(unsafe_from_address=Int(piv.unsafe_ptr()))
        var ip = SHIntPtr(unsafe_from_address=Int(info.unsafe_ptr()))
        if operation == SF_SOLVE_BANDED:
            stored = 2 * l + u + 1
            factor = List[Float64](length=systems * stored * n, fill=Float64(0.0))
        else:
            factor = words.copy()
        var fp = sh_at(factor)
        var wp = sh_at(words)
        var general = operation == SF_SOLVE_BANDED
        var made = operation == SF_CHO_SOLVE_BANDED

        def system(s: Int) {imm fp, imm wp, imm pp, imm ip, imm n, imm rows, imm stored, imm l, imm u, imm lower,
                            imm general, imm made}:
            var w = fp + s * stored * n
            if general:
                for i in range(rows * n):  # (the l rows of fill stay zero above)
                    w.unsafe_store(l * n + i, wp.unsafe_load(s * rows * n + i))
                if not band_factor(w, n, l, u, pp + s * n):
                    ip.unsafe_store(s, Int32(1))
            elif not made:
                ip.unsafe_store(s, Int32(band_cholesky(w, n, u, lower)))

        host_parallelize(system, systems, 4 * systems * stored * stored * n)
        for s in range(systems):  # small-loop(one flag per system)
            if info[s] != Int32(0):
                if general:
                    raise Error("LinAlgError: singular matrix")
                raise Error("LinAlgError: " + String(info[s]) + "th leading minor not positive definite")
        _ = len(words)  # read through its pointer by the tasks above
        var right = _wide(b)
        var none = List[Float64]()
        var a_of = _index(out_batch, a_batch, items)
        var b_of = _index(out_batch, b_batch, items)
        if general:
            _solve_lines[_KIND_BAND](factor, a_of, none, a_of, piv, right, b_of, n, nrhs, stored, l, u, lower, x)
        else:
            _solve_lines[_KIND_CHOL](factor, a_of, none, a_of, piv, right, b_of, n, nrhs, stored, l, u, lower, x)
    _put(fields, 0, _shape(out_batch, core), x, dtype)
    return fields^


def _cholesky_banded(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """cholesky_banded: 30 lower, 32 check_finite."""
    var ab = _array(a, q, 0)
    var batch = _batch_of(ab.dims, 2)
    _ = _batch_items(String("cholesky_banded"), len(batch) > 0, batch)
    if q[SF_P + 2] != 0:
        _finite(ab)
    if ab.rank() < 2:
        raise Error("ValueError: mojolearn.linalg.cholesky_banded: ab must be 2-D (u + 1, M), or a stack of such arrays")
    var dtype = ab.dtype
    var fields = _one_field(String("c"), dtype)
    var words = _wide(ab)
    if ab.count() > 0:
        var rows = ab.dims[ab.rank() - 2]
        var n = ab.dims[ab.rank() - 1]
        var systems = ab.count() // (rows * n)
        var info = List[Int32](length=systems, fill=Int32(0))
        var wp = sh_at(words)
        var ip = SHIntPtr(unsafe_from_address=Int(info.unsafe_ptr()))
        var lower = q[SF_P] != 0

        def system(s: Int) {imm wp, imm ip, imm n, imm rows, imm lower}:
            ip.unsafe_store(s, Int32(band_cholesky(wp + s * rows * n, n, rows - 1, lower)))

        host_parallelize(system, systems, 2 * systems * rows * rows * n)
        for s in range(systems):  # small-loop(one flag per system)
            if info[s] != Int32(0):
                raise Error("LinAlgError: " + String(info[s]) + "-th leading minor not positive definite")
    _put(fields, 0, ab.dims, words, dtype)
    return fields^


def _vector(x: SfArray) -> SfArray:
    """np.atleast_1d."""
    if x.rank() > 0:
        return x.copy()
    var one: List[Int] = [1]
    return SfArray(x.address, x.dtype, one^)


def _toeplitz_solve(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """solve_toeplitz: arrays c, r (None: c), b; 30 check_finite."""
    var c = _vector(_array(a, q, 0))
    var r = _array(a, q, 1)
    var b = _array(a, q, 2)
    r = _vector(r) if r.given() else c.copy()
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
    if q[SF_P] != 0:
        _finite(c)
        _finite(r)
        _finite(b)
    var order = c.dims[c.rank() - 1]
    if r.dims[r.rank() - 1] != order or len(core) == 0 or n != order:
        raise Error("ValueError: Incompatible dimensions.")
    var fields = _one_field(String("x"), FN_F64)
    var x = List[Float64](length=max(items * n * nrhs, 1), fill=Float64(0.0))
    if n * nrhs > 0:
        var none = List[Int32]()
        _solve_lines[_KIND_TOEPLITZ](_wide(c), _index(out_batch, c_batch, items), _wide(r),
                                     _index(out_batch, r_batch, items), none, _wide(b), _index(out_batch, b_batch, items),
                                     n, nrhs, 0, 0, 0, False, x)
    _put(fields, 0, _shape(out_batch, core), x, FN_F64)
    return fields^


# ---------------------------------------------------------------- the QR updates


def _dense(x: SfArray, rows: Int, cols: Int) raises -> Dense:
    var out = Dense(0, 0)
    out.rows = rows
    out.cols = cols
    out.w = _wide(x)
    return out^


def _factors(a: FnIntPtr, q: FnIntPtr, name: String, mut qm: Dense, mut rm: Dense) raises:
    """Q and R (arrays 0 and 1): (M, M) and (M, N), or the economic (M, N) and (N, N)."""
    var x = _array(a, q, 0)
    var y = _array(a, q, 1)
    if x.rank() != 2 or y.rank() != 2 or x.dims[1] != y.dims[0] or not (
            x.dims[0] == x.dims[1] or (x.dims[0] > x.dims[1] and y.dims[0] == y.dims[1])):
        raise Error("ValueError: mojolearn.linalg." + name + ": Q and R must have the shapes (M, M) and (M, N), or (M, N) "
            + "and (N, N) with M > N; got " + fn_shape_text(x.dims) + " and " + fn_shape_text(y.dims))
    if x.count() == 0 or y.count() == 0:
        raise Error("ValueError: mojolearn.linalg." + name + ": Q and R hold no element")
    qm = _dense(x, x.dims[0], x.dims[1])
    rm = _dense(y, y.dims[0], y.dims[1])


def _lines(x: SfArray, length: Int, columns: Bool, name: String, what: String) raises -> List[List[Float64]]:
    """The vectors of u (or v): a 1-D array is one; of a 2-D one the columns (or the rows) are."""
    var bad = x.rank() != 1 and x.rank() != 2
    if not bad:
        bad = x.dims[0 if columns or x.rank() == 1 else 1] != length
    if bad:
        raise Error("ValueError: mojolearn.linalg." + name + ": " + what + " has shape " + fn_shape_text(x.dims)
            + " and does not match the factors")
    var words = _wide(x)
    var count = 1 if x.rank() == 1 else x.dims[1 if columns else 0]
    var found = List[List[Float64]]()
    for k in range(count):  # small-loop(the update's vectors)
        var line = List[Float64](capacity=length)
        for i in range(length):  # small-loop(one vector's words)
            var at = i
            if x.rank() == 2:
                at = i * count + k if columns else k * length + i
            line.append(words[at])
        found.append(line^)
    return found^


def _qr_change(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """qr_update (arrays Q, R, u, and v at the list's address with its shape at ints 31 .. 39; 30 check_finite), qr_insert
    (Q, R, u; 30 check_finite, 31 k, 32 which: 0 'row', 1 'col', 33 rcond given; float 0 rcond) and qr_delete (Q, R; 30
    check_finite, 31 k, 32 which, 33 p)."""
    var name = String("qr_update")
    if operation == SF_QR_INSERT:
        name = String("qr_insert")
    elif operation == SF_QR_DELETE:
        name = String("qr_delete")
    var single = True
    for k in range(3 if operation != SF_QR_DELETE else 2):  # small-loop(the call's arrays)
        var x = _array(a, q, k)
        if q[SF_P] != 0:
            _finite(x)
        single = single and x.dtype == FN_F32
    var qm = Dense(0, 0)
    var rm = Dense(0, 0)
    _factors(a, q, name, qm, rm)
    var thin = qm.rows > qm.cols
    if operation == SF_QR_UPDATE:
        var dims = List[Int]()
        for d in range(q[SF_P + 1]):  # small-loop(v's axes)
            dims.append(q[SF_P + 2 + d])
        # (v is lent as float64 words: the fourth array of the call)
        var v = SfArray(a[SF_LIST], FN_F64, dims^)
        if q[SF_P] != 0:
            _finite(v)
        var us = _lines(_array(a, q, 2), qm.rows, True, name, String("u"))
        var vs = _lines(v, rm.cols, True, name, String("v"))
        if len(us) != len(vs):
            raise Error("ValueError: mojolearn.linalg.qr_update: u and v must have the same number of columns, got "
                + String(len(us)) + " and " + String(len(vs)))
        for k in range(len(us)):  # driver-loop: over the update's rank (each reads the factors of the last)
            qr_rank_one(qm, rm, us[k], vs[k])
    else:
        var rows = q[SF_P + 2] == 0
        var k = q[SF_P + 1]
        var length = qm.rows if rows else rm.cols
        if operation == SF_QR_INSERT:
            if k < 0:
                k += length
            if k < 0 or k > length:
                raise Error("ValueError: mojolearn.linalg.qr_insert: k = " + String(q[SF_P + 1]) + " is not a place among "
                    + String(length) + (String(" rows") if rows else String(" columns")))
            var us = _lines(_array(a, q, 2), rm.cols if rows else qm.rows, not rows, name, String("u"))
            if thin and not rows and rm.cols + len(us) > qm.rows:
                raise Error("ValueError: mojolearn.linalg.qr_insert: an economic factorization cannot take more columns "
                    + "than it has rows; pass the full factors (M, M) and (M, N)")
            var rcond = f[0] if q[SF_P + 3] != 0 else Float64(2.220446049250313e-16)
            for i in range(len(us)):  # driver-loop: over the new rows or columns (each reads the factors of the last)
                if rows:
                    qr_add_row(qm, rm, k + i, us[i])
                elif not qr_add_column(qm, rm, k + i, us[i], rcond):
                    raise Error("LinAlgError: One of the columns of u lies in the span of Q. Found while "
                        + "orthogonalizing.")
        else:
            var p = q[SF_P + 3]
            if k < 0:
                k += length
            if p < 0 or k < 0 or k + p > length:
                raise Error("ValueError: mojolearn.linalg.qr_delete: k = " + String(q[SF_P + 1]) + " and p = " + String(p)
                    + " do not name " + (String("rows") if rows else String("columns")) + " among " + String(length))
            if p == length or (thin and rows and qm.rows - p < qm.cols):
                raise Error("ValueError: mojolearn.linalg.qr_delete: too few "
                    + (String("rows") if rows else String("columns")) + " would be left for the factorization")
            if rows:
                for _ in range(p):  # driver-loop: over the rows (each removal reads the factors of the last)
                    qr_remove_row(qm, rm, k)
            else:
                qr_remove_columns(qm, rm, k, p)
    qr_finish(qm, rm)
    var dtype = FN_F32 if single else FN_F64
    var names: List[String] = [String("Q1"), String("R1")]
    var dtypes: List[Int] = [dtype, dtype]
    var fields = FnResult(names^, dtypes^)
    var q_shape: List[Int] = [qm.rows, qm.cols]
    var r_shape: List[Int] = [rm.rows, rm.cols]
    _put(fields, 0, q_shape, qm.w, dtype)
    _put(fields, 1, r_shape, rm.w, dtype)
    return fields^


def _cdf2rdf(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """cdf2rdf: arrays w ((..., M), float32 or complex64) and v ((..., M, M))."""
    var w = _array(a, q, 0)
    var v = _array(a, q, 1)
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
    var wr = _F32P(unsafe_from_address=fields.alloc(0, shape))
    var vr = _F32P(unsafe_from_address=fields.alloc(1, shape))
    if items * n == 0:
        return fields^
    unsafe_memset_zero(wr, items * n * n)
    var w_step = 2 if w.dtype == FN_C64 else 1
    var v_step = 2 if v.dtype == FN_C64 else 1
    var wp = _F32P(unsafe_from_address=w.address)
    var vp = _F32P(unsafe_from_address=v.address)
    var im = List[Float32](length=items * n, fill=Float32(0.0))
    for k in range(items * n):  # small-loop(the eigenvalues, once per call)
        wr.unsafe_store(k * n + k % n, wp.unsafe_load(w_step * k))
        if w_step == 2:
            im[k] = wp.unsafe_load(2 * k + 1)
    # the partner of each eigenvalue that is not real (itself for a real one)
    var partner = List[Int](length=items * n, fill=0)
    for t in range(items):  # driver-loop: over the stack's matrices
        for i in range(n):  # small-loop(one word per eigenvalue)
            partner[t * n + i] = i
        var found = pair_starts(im, t * n, n)
        if len(found) % 2 != 0:
            raise Error("ValueError: expected complex-conjugate pairs of eigenvalues")
        for c in range(0, len(found), 2):  # small-loop(the pairs)
            var j = found[c]
            var k = found[c + 1]
            partner[t * n + j] = k
            partner[t * n + k] = j
            wr.unsafe_store((t * n + j) * n + k, im[t * n + j])
            wr.unsafe_store((t * n + k) * n + j, im[t * n + k])
    var pp = FnIntPtr(unsafe_from_address=Int(partner.unsafe_ptr()))

    def row(r: Int) {imm vp, imm vr, imm pp, imm n, imm v_step}:
        var t = r // n
        for c in range(n):  # parallel: this task's row
            var other = pp[t * n + c]
            var at = v_step * (r * n + c)
            if other == c:
                vr.unsafe_store(r * n + c, vp.unsafe_load(at))
                continue
            var to = v_step * (r * n + other)
            # (v u) with u's block [[i, 1], [-i, 1]] / 2: the pair's first column (Im v_k - Im v_j) / 2, its second
            # (Re v_j + Re v_k) / 2
            if c > other:
                vr.unsafe_store(r * n + c, Float32(0.5) * (vp.unsafe_load(at) + vp.unsafe_load(to)))
            elif v_step == 2:
                vr.unsafe_store(r * n + c, Float32(0.5) * (vp.unsafe_load(to + 1) - vp.unsafe_load(at + 1)))
            else:
                vr.unsafe_store(r * n + c, Float32(0.0))

    host_parallelize(row, items * n, 4 * items * n * n)
    _ = len(partner)  # read through its pointer by the tasks above
    return fields^


# ---------------------------------------------------------------- the special matrices


def _gathered[KIND: Int](c: SfArray, r: SfArray, na: Int, nb: Int, rows: Int, cols: Int, shift: Int, has_r: Bool,
                         c_batch: List[Int], r_batch: List[Int], batch: List[Int], var name: String) raises -> FnResult:
    """The matrices made of c's (and r's) words, the caller's dtype kept (two dtypes: float64)."""
    var one = not has_r or c.dtype == r.dtype
    var dtype = c.dtype if one else FN_F64
    var item = 4 if dtype == FN_F32 or dtype == FN_I32 else 8
    var cw = List[Float64]()
    var rw = List[Float64]()
    var c_at = c.address
    var r_at = r.address if has_r else 0
    if not one:
        cw = _wide(c)
        rw = _wide(r)
        c_at = Int(cw.unsafe_ptr())
        r_at = Int(rw.unsafe_ptr())
    var fields = _one_field(name, dtype)
    var core: List[Int] = [rows, cols]
    var dst = fields.alloc(0, _shape(batch, core))
    var items = 1
    for k in range(len(batch)):  # small-loop(the stack's axes)
        items *= batch[k]
    if rows * cols > 0:
        for t in range(items):  # driver-loop: over the stack's matrices (each fill is split over its rows)
            var from_c = c_at + _bcast_index(t, batch, c_batch) * na * item
            var from_r = 0
            if has_r:
                from_r = r_at + _bcast_index(t, batch, r_batch) * nb * item
            var to = dst + t * rows * cols * item
            if item == 4:
                sm_gather[KIND, DType.uint32](from_c, na, from_r, rows, cols, shift, to)
            else:
                sm_gather[KIND, DType.uint64](from_c, na, from_r, rows, cols, shift, to)
    _ = len(cw)  # read through their addresses above
    _ = len(rw)
    return fields^


def _word_matrices(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """toeplitz, circulant, hankel, convolution_matrix (30 n, 31 mode: 0 'full', 1 'valid', 2 'same') and diagsvd (30 M, 31
    N)."""
    var c = _vector(_array(a, q, 0))
    var r = _array(a, q, 1)
    var na = c.dims[c.rank() - 1]
    var batch = _batch_of(c.dims, 1)
    var none = List[Int]()
    if operation == SF_TOEPLITZ:
        var has_r = r.given()
        r = _vector(r) if has_r else c.copy()
        var nb = r.dims[r.rank() - 1]
        var r_batch = _batch_of(r.dims, 1)
        var whole = _broadcast_batch(batch, r_batch)
        _ = _batch_items(String("_toeplitz"), len(whole) > 0, whole)
        return _gathered[SM_TOEPLITZ](c, r, na, nb, na, nb, 0, True, batch, r_batch, whole, String("A"))
    if operation == SF_CIRCULANT:
        return _gathered[SM_CIRCULANT](c, r, na, 0, na, na, 0, False, batch, none, batch, String("A"))
    if operation == SF_HANKEL:
        var has_r = r.given()
        if has_r:
            r = _vector(r)
        if c.rank() > 1 or (has_r and r.rank() > 1):
            raise Error("ValueError: mojolearn.linalg.hankel: c and r must be 1-D (SciPy 1.18 flattens them and will read "
                + "them as a stack from 1.19); flatten them, or make one matrix at a time")
        var nb = r.dims[0] if has_r else na
        return _gathered[SM_HANKEL](c, r, na, nb, na, nb, 0, has_r, none, none, none, String("A"))
    if operation == SF_CONVOLUTION:
        var n = q[SF_P]
        if n <= 0:
            raise Error("ValueError: n must be a positive integer.")
        if c.count() == 0:
            raise Error("ValueError: len(a) must be at least 1.")
        var rows = na + n - 1
        var shift = 0
        if q[SF_P + 1] == 1:
            shift = min(n, na) - 1
            rows -= 2 * shift
        elif q[SF_P + 1] == 2:
            shift = (min(n, na) - 1) // 2
            rows = max(n, na)
        return _gathered[SM_CONVOLUTION](c, r, na, 0, rows, n, shift, False, batch, none, batch, String("A"))
    var rows = q[SF_P]
    var cols = q[SF_P + 1]
    _ = _batch_items(String("diagsvd"), len(batch) > 0, batch)
    if na != rows and na != cols:
        raise Error("ValueError: Length of s must be M or N.")
    if rows < na or cols < na:
        raise Error("ValueError: negative dimensions are not allowed")
    return _gathered[SM_DIAGONAL](c, r, na, 0, rows, cols, 0, False, batch, none, batch, String("S"))


def _block_diag(a: FnIntPtr) raises -> FnResult:
    """block_diag of the list at address 3 (four words an item: address, columns, dtype, shape block)."""
    var blocks = List[SfArray]()
    var table = a[SF_LIST]
    if table != 0:
        var words = _I64P(unsafe_from_address=table)
        for k in range(Int(words[0])):  # small-loop(the call's blocks)
            var item = words + 1 + 4 * k
            var shape = _I64P(unsafe_from_address=Int(item[3]))
            var dims = List[Int]()
            for d in range(Int(shape[0])):  # small-loop(the block's axes: at most 8)
                dims.append(Int(shape[1 + d]))
            while len(dims) < 2:
                dims.insert(0, 1)
            blocks.append(SfArray(Int(item[0]), Int(item[2]), dims^))
    var batch = List[Int]()
    var rows = 0
    var cols = 0
    var dtype = FN_F64
    for k in range(len(blocks)):  # small-loop(the call's blocks)
        ref b = blocks[k]
        batch = _broadcast_batch(batch, _batch_of(b.dims, 2))
        rows += b.dims[b.rank() - 2]
        cols += b.dims[b.rank() - 1]
        if k == 0:
            dtype = b.dtype
        elif dtype != b.dtype:
            dtype = FN_F64
    if len(blocks) == 0:
        rows = 1  # SciPy's block_diag() is [[]]
    var fields = _one_field(String("D"), dtype)
    var core: List[Int] = [rows, cols]
    var dst = fields.alloc(0, _shape(batch, core))
    var item = 4 if dtype == FN_F32 or dtype == FN_I32 else 8
    var items = 1
    for k in range(len(batch)):  # small-loop(the stack's axes)
        items *= batch[k]
    unsafe_memset_zero(MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst), items * rows * cols * item)
    var r0 = 0
    var c0 = 0
    for k in range(len(blocks)):  # driver-loop: over the call's blocks
        ref b = blocks[k]
        var m = b.dims[b.rank() - 2]
        var n = b.dims[b.rank() - 1]
        if m * n > 0:
            var wide = List[Float64]()
            var at = b.address
            if b.dtype != dtype:
                wide = _wide(b)
                at = Int(wide.unsafe_ptr())
            var b_batch = _batch_of(b.dims, 2)
            for t in range(items):  # driver-loop: over the stack's matrices (each copy is split over the block's rows)
                var from_b = at + _bcast_index(t, batch, b_batch) * m * n * item
                var to = dst + t * rows * cols * item
                if item == 4:
                    sm_place[DType.uint32](from_b, m, n, to, r0, c0, cols)
                else:
                    sm_place[DType.uint64](from_b, m, n, to, r0, c0, cols)
            _ = len(wide)  # read through its address above
        r0 += m
        c0 += n
    return fields^


def _coefficient_matrices(operation: Int, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """companion, fiedler, fiedler_companion and leslie: matrices of quotients or differences of the caller's numbers."""
    var x = _vector(_array(a, q, 0))
    var n = x.dims[x.rank() - 1]
    var batch = _batch_of(x.dims, 1)
    var dtype = FN_F32 if x.dtype == FN_F32 else FN_F64
    if operation == SF_LESLIE:
        var s = _vector(_array(a, q, 1))
        var s_batch = _batch_of(s.dims, 1)
        var whole = _broadcast_batch(batch, s_batch)
        var items = _batch_items(String("leslie"), len(whole) > 0, whole)
        if n != s.dims[s.rank() - 1] + 1:
            raise Error("ValueError: Incorrect lengths for f and s. The length of s along the last axis must be one less "
                + "than the length of f.")
        if n < 2:
            raise Error("ValueError: The length of s must be at least 1.")
        if s.dtype != FN_F32:
            dtype = FN_F64
        var f = _wide(x)
        var g = _wide(s)
        var out = List[Float64](length=items * n * n, fill=Float64(0.0))
        for t in range(items):  # driver-loop: over the stack's matrices (2 n - 1 words each)
            var f0 = _bcast_index(t, whole, batch) * n
            var g0 = _bcast_index(t, whole, s_batch) * (n - 1)
            for j in range(n):  # small-loop(the first row and the subdiagonal)
                out[t * n * n + j] = f[f0 + j]
                if j > 0:
                    out[(t * n + j) * n + j - 1] = g[g0 + j - 1]
        var fields = _one_field(String("L"), dtype)
        var core: List[Int] = [n, n]
        _put(fields, 0, _shape(whole, core), out, dtype)
        return fields^
    var words = _wide(x)
    var items = 1
    for k in range(len(batch)):  # small-loop(the stack's axes)
        items *= batch[k]
    if operation == SF_FIEDLER:
        var fields = _one_field(String("F"), dtype)
        if x.count() == 0:
            var nothing: List[Int] = [0, 0]
            _ = fields.alloc(0, nothing)
            return fields^
        var out = List[Float64](length=items * n * n, fill=Float64(0.0))
        for t in range(items):  # driver-loop: over the stack's matrices (each fill is split over its rows)
            sv_fill[SV_FIEDLER](sh_at(out) + t * n * n, 0, n, n, n, sh_at(words) + t * n)
        var core: List[Int] = [n, n]
        _put(fields, 0, _shape(batch, core), out, dtype)
        _ = len(words)  # read through its pointer above
        return fields^
    var companion = operation == SF_COMPANION
    if companion and n < 2:
        raise Error("ValueError: The length of `a` along the last axis must be at least 2.")
    var order = max(n - 1, 0)
    for t in range(items if n >= 2 else 0):  # small-loop(one leading coefficient per polynomial)
        if words[t * n] == Float64(0.0):
            if companion:
                raise Error("ValueError: The first coefficient(s) of `a` (i.e. elements of `a[..., 0]`) must not be zero.")
            raise Error("ValueError: Leading coefficient is zero.")
    var out = List[Float64](length=max(items * order * order, 1), fill=Float64(0.0))
    for t in range(items if n >= 2 else 0):  # driver-loop: over the stack's polynomials (2 n - 3 words each)
        var lead = words[t * n]
        var base = t * order * order
        for k in range(1, n):  # small-loop(one coefficient each)
            var v = -words[t * n + k] / lead
            if companion:
                out[base + k - 1] = v
                if k < order:
                    out[base + k * order + k - 1] = Float64(1.0)
            elif k == 1:
                out[base] = v
                if order > 1:
                    out[base + order] = Float64(1.0)
            elif k % 2 == 0:
                # a_2, a_4, ..: right of the even rows' diagonal, a 1 two columns right of the ones before the last
                out[base + (k - 2) * order + k - 1] = v
                if k < order:
                    out[base + (k - 2) * order + k] = Float64(1.0)
            else:
                # a_3, a_5, ..: left of the even rows' diagonal, a 1 two columns left of the odd rows'
                out[base + (k - 1) * order + k - 2] = v
                if k < order:
                    out[base + k * order + k - 2] = Float64(1.0)
    var fields = _one_field(String("c"), dtype)
    var core: List[Int] = [order, order]
    _put(fields, 0, _shape(batch, core), out, dtype)
    return fields^


def _order_matrices(operation: Int, q: FnIntPtr) raises -> FnResult:
    """The matrices of an order n (int 30): dft (31 scale: 0 None, 1 'sqrtn', 2 'n'), hadamard (31 the dtype), helmert (31
    full), hilbert, invhilbert (31 exact), pascal and invpascal (31 kind, 32 exact), tri (31 M given, 32 M, 33 k, 34 the
    dtype)."""
    var n = max(q[SF_P], 0)
    var square: List[Int] = [n, n]
    if operation == SF_DFT:
        var fields = _one_field(String("m"), FN_C128)
        var at = fields.alloc(0, square)
        if n > 0:
            sm_dft(SMF64Ptr(unsafe_from_address=at), n, q[SF_P + 1])
        return fields^
    if operation == SF_HADAMARD:
        if q[SF_P] < 1 or (n & (n - 1)) != 0:
            raise Error("ValueError: n must be a positive integer, and n must be a power of 2")
        var dtype = q[SF_P + 1]
        var fields = _one_field(String("H"), dtype)
        var at = fields.alloc(0, square)
        if dtype == FN_F32:
            sm_hadamard[DType.float32](at, n)
        elif dtype == FN_F64:
            sm_hadamard[DType.float64](at, n)
        elif dtype == FN_I32:
            sm_hadamard[DType.int32](at, n)
        else:
            sm_hadamard[DType.int64](at, n)
        return fields^
    if operation == SF_HELMERT:
        if n < 1:
            raise Error("ValueError: mojolearn.linalg.helmert: n must be at least 1, got " + String(q[SF_P]))
        var first = 0 if q[SF_P + 1] != 0 else 1
        var fields = _one_field(String("M"), FN_F64)
        var shape: List[Int] = [n - first, n]
        # (these formulas read no words of the caller's: the pointer for them is the answer's)
        var at = SMF64Ptr(unsafe_from_address=fields.alloc(0, shape))
        sv_fill[SV_HELMERT](at, first, n - first, n, n, at)
        return fields^
    if operation == SF_HILBERT:
        var fields = _one_field(String("h"), FN_F64)
        var at = SMF64Ptr(unsafe_from_address=fields.alloc(0, square))
        sv_fill[SV_HILBERT](at, 0, n, n, n, at)
        return fields^
    if operation == SF_INVHILBERT:
        var exact = q[SF_P + 1] != 0
        if exact and n > 14:
            raise Error("ValueError: mojolearn.linalg.invhilbert: exact=True holds up to n = 14 (int64; SciPy answers "
                + "Python integers beyond it); pass exact=False")
        var fields = _one_field(String("invh"), FN_I64 if exact else FN_F64)
        var at = fields.alloc(0, square)
        if exact:
            sm_invhilbert_exact(SMI64Ptr(unsafe_from_address=at), n)
        else:
            var words = SMF64Ptr(unsafe_from_address=at)
            sv_fill[SV_INVHILBERT](words, 0, n, n, n, words)
        return fields^
    if operation == SF_PASCAL or operation == SF_INVPASCAL:
        var inverse = operation == SF_INVPASCAL
        var kind = q[SF_P + 1]
        var exact = q[SF_P + 2] != 0
        if exact and n > 34:
            raise Error("ValueError: mojolearn.linalg." + (String("invpascal") if inverse else String("pascal"))
                + ": exact=True holds up to n = 34 (int64; SciPy answers Python integers beyond it); pass exact=False")
        var fields = _one_field(String("p"), FN_I64 if exact else FN_F64)
        var at = fields.alloc(0, square)
        if n > 0 and exact:
            sm_pascal[DType.int64](at, n, kind, inverse)
        elif n > 0:
            sm_pascal[DType.float64](at, n, kind, inverse)
        return fields^
    var cols = q[SF_P + 2] if q[SF_P + 1] != 0 else n
    if q[SF_P] < 0 or cols < 0:
        raise Error("ValueError: negative dimensions are not allowed")
    var words = List[Float64](length=max(n * cols, 1), fill=Float64(0.0))
    sv_fill[SV_TRI](sh_at(words), 0, n, cols, q[SF_P + 3], sh_at(words))
    var fields = _one_field(String("tri"), FN_F64)
    var shape: List[Int] = [n, cols]
    _put(fields, 0, shape, words, FN_F32 if q[SF_P + 4] == FN_F32 else FN_F64)
    return fields^


def _khatri_rao(a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """khatri_rao: column k of the answer is the Kronecker product of the columns k of a and b."""
    var x = _array(a, q, 0)
    var y = _array(a, q, 1)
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
    var dtype = FN_F32 if x.dtype == FN_F32 and y.dtype == FN_F32 else FN_F64
    var xw = _wide(x)
    var yw = _wide(y)
    var out = List[Float64](length=max(items * n * m * k, 1), fill=Float64(0.0))
    var xp = sh_at(xw)
    var yp = sh_at(yw)
    var op = sh_at(out)
    for t in range(items if n * m * k > 0 else 0):  # driver-loop: over the stack's pairs
        var from_x = xp + _bcast_index(t, batch, x_batch) * n * k
        var from_y = yp + _bcast_index(t, batch, y_batch) * m * k
        var to = op + t * n * m * k

        def row(r: Int) {imm from_x, imm from_y, imm to, imm m, imm k}:
            for c in range(k):  # parallel: this task's row, one product a word
                to.unsafe_store(r * k + c, from_x.unsafe_load((r // m) * k + c) * from_y.unsafe_load((r % m) * k + c))

        host_parallelize(row, n * m, n * m * k)
    _ = len(xw)  # read through their pointers above
    _ = len(yw)
    var fields = _one_field(String("c"), dtype)
    var core: List[Int] = [n * m, k]
    _put(fields, 0, _shape(batch, core), out, dtype)
    return fields^


# ---------------------------------------------------------------- the structure tests


def _structure(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    """bandwidth, issymmetric and ishermitian (30 atol given, 31 rtol given; floats 0 atol, 1 rtol)."""
    var x = _array(a, q, 0)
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
                st_bandwidth[DType.float32, 1](x.address, rows, cols, lower, upper)
            elif x.dtype == FN_F64:
                st_bandwidth[DType.float64, 1](x.address, rows, cols, lower, upper)
            elif x.dtype == FN_I32:
                st_bandwidth[DType.int32, 1](x.address, rows, cols, lower, upper)
            elif x.dtype == FN_I64:
                st_bandwidth[DType.int64, 1](x.address, rows, cols, lower, upper)
            else:
                st_bandwidth[DType.float32, 2](x.address, rows, cols, lower, upper)
        var names: List[String] = [String("lower"), String("upper")]
        var dtypes: List[Int] = [FN_I64, FN_I64]
        var fields = FnResult(names^, dtypes^)
        var scalar = List[Int]()
        _I64P(unsafe_from_address=fields.alloc(0, scalar))[0] = Int64(lower)
        _I64P(unsafe_from_address=fields.alloc(1, scalar))[0] = Int64(upper)
        return fields^
    if rows != cols:
        raise Error("ValueError: mojolearn.linalg." + name + ": the input array must be square, got shape "
            + fn_shape_text(x.dims))
    var conjugate = operation == SF_ISHERMITIAN
    var close = q[SF_P] != 0 or q[SF_P + 1] != 0
    var atol = f[0] if q[SF_P] != 0 else Float64(0.0)
    var rtol = f[1] if q[SF_P + 1] != 0 else Float64(0.0)
    var answer = True
    if rows > 0:
        if x.dtype == FN_F32:
            answer = st_symmetric[DType.float32, 1](x.address, rows, conjugate, close, atol, rtol)
        elif x.dtype == FN_F64:
            answer = st_symmetric[DType.float64, 1](x.address, rows, conjugate, close, atol, rtol)
        elif x.dtype == FN_I32:
            answer = st_symmetric[DType.int32, 1](x.address, rows, conjugate, close, atol, rtol)
        elif x.dtype == FN_I64:
            answer = st_symmetric[DType.int64, 1](x.address, rows, conjugate, close, atol, rtol)
        else:
            answer = st_symmetric[DType.float32, 2](x.address, rows, conjugate, close, atol, rtol)
    var fields = _one_field(String("hermitian") if conjugate else String("symmetric"), FN_U8)
    var scalar = List[Int]()
    MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=fields.alloc(0, scalar))[0] = UInt8(1 if answer else 0)
    return fields^


# ---------------------------------------------------------------- the entry


def _run(operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P) raises -> FnResult:
    if operation == SF_SOLVE_BANDED or operation == SF_SOLVEH_BANDED or operation == SF_CHO_SOLVE_BANDED:
        return _banded(operation, a, q)
    if operation == SF_CHOLESKY_BANDED:
        return _cholesky_banded(a, q)
    if operation == SF_SOLVE_TOEPLITZ:
        return _toeplitz_solve(a, q)
    if operation == SF_QR_UPDATE or operation == SF_QR_INSERT or operation == SF_QR_DELETE:
        return _qr_change(operation, a, q, f)
    if operation == SF_CDF2RDF:
        return _cdf2rdf(a, q)
    if (operation == SF_TOEPLITZ or operation == SF_CIRCULANT or operation == SF_HANKEL or operation == SF_CONVOLUTION
            or operation == SF_DIAGSVD):
        return _word_matrices(operation, a, q)
    if operation == SF_BLOCK_DIAG:
        return _block_diag(a)
    if (operation == SF_COMPANION or operation == SF_FIEDLER or operation == SF_FIEDLER_COMPANION
            or operation == SF_LESLIE):
        return _coefficient_matrices(operation, a, q)
    if operation == SF_KHATRI_RAO:
        return _khatri_rao(a, q)
    if operation == SF_BANDWIDTH or operation == SF_ISSYMMETRIC or operation == SF_ISHERMITIAN:
        return _structure(operation, a, q, f)
    return _order_matrices(operation, q)


def linalg_structured_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.structured.v1" (module note)."""
    try:
        if (na != SF_ADDRESSES or np != SF_INTS or nf != SF_FLOATS or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: mojolearn.linalg structured entry: the request layout differs")
        if operation < 0 or operation >= SF_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg structured entry: unknown operation " + String(operation))
        var fields = _run(operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                          _F64P(unsafe_from_address=ff))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
