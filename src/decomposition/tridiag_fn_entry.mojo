# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE TYPED ENTRY OF `linalg.eigh_tridiagonal` AND `linalg.eigvalsh_tridiagonal` (lane w530-t8, 2026-12-20; task T8
of the expose list): the table "mojolearn.linalg.tridiag.v1", one Python-free `NativeDescriptorCall` per column
(`linalg_tridiag_fn_v1[DEVICE]`: DEVICE False the host column, True this library's GPU; decomposition/
function_rows_tridiag.mojo names the instance of the column). core/schema/functions/linalg.json describes the two
public functions over the operations below.

WHY A PUBLIC FUNCTION (AGENTS.md "What we compute and is useful, we expose"; "No duplicates"). The library solves the
symmetric tridiagonal eigenproblem for its own algorithms: the dense eigh's tridiagonal route and the Lanczos T solve
of KernelPCA and the manifolds (x_decomp/eigh_tridiag_cells.mojo, float32) and the Slepian tapers of the multitaper
estimators (core/tridiag64.mojo, float64). These functions call those bodies (decomposition/tridiag_fn_run.mojo), so
SciPy's `eigh_tridiagonal` / `eigvalsh_tridiagonal` give the same words on the CPU and on every GPU vendor. Searched
before adding: linalg.eigh takes a dense matrix (another input form, O(n^2) words and a different algorithm); no
public name took a tridiagonal (d, e). SciPy has both names (eigvalsh_tridiagonal is eigh_tridiagonal with
eigvals_only=True); both are kept, as in the reference, on one body.

THE OPERATIONS: 0 eigh_tridiagonal, 1 eigvalsh_tridiagonal (always eigenvalues only).
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (TD_FN_ADDRESSES): 0 d, 1 e (float32 or float64 words, C order: the call casts an integer array to float64
    once, as SciPy computes integer input in float64), 2 select_range's elements (float64 words, or int64 words when the
    caller gave integers: the exact flag at int 24; 0 when None)
  ints (TD_FN_INTS): 0 d's rank, 1 .. 8 its extents, 9 e's rank, 10 .. 17 its extents, 18 d's dtype, 19 e's dtype
    (MEMBER codes), 20 eigvals_only, 21 select's code (0 'a', 1 'v', 2 'i'), 22 select_range's form (0 None, 1 a
    sequence), 23 its element count, 24 its exact flag (1: int64 elements), 25 check_finite, 26 lapack_driver's code
    (0 'auto', 1 'stemr', 2 'sterf', 3 'stebz', 4 'stev', 5 'stevd')
  floats (TD_FN_FLOATS): 0 tol
THE RESULT: a RESULT this entry mints: "w" (the eigenvalues, ascending: the batch's extents, then M) and, unless
eigvals_only, "v" (the batch's extents, then (n, M): v[..., :, i] the unit eigenvector of w[..., i]); float32 when d
and e are float32, float64 otherwise.
A d OR e ON THE DEVICE (lane w910a; the schema's "device_read"): the problems are gathered and tested there and w and v stay
there; what comes to the host is what the run always reads (the counts of 'v', the refusal words).

SciPy's semantics, kept (scipy/linalg/_decomp.py eigh_tridiagonal, _check_select; scipy/_lib/_util.py
_apply_over_batch): d (..., n) and e (..., n - 1), the leading extents broadcast (numpy's rule, numpy's words when they
do not); a zero-size batch refused in SciPy's words; check_finite's refusal; a d or e of rank 0 refused ('expected a
1-D array'); d one element longer than e; select 'a' every eigenvalue, 'v' those in the half-open interval (vl, vu],
'i' the indices lo .. hi inclusive (integers, in bounds), select_range ignored for 'a'; lapack_driver's checks. Every
problem of a batch must select as many eigenvalues (SciPy stacks the results; numpy's refusal otherwise).
THE DIFFERENCES, in the docstrings: the eigenvectors' sign is fixed (the entry of largest magnitude positive) so every
column agrees; tol never coarsens the answer (every eigenvalue is bisected to the default width, which is within any
tol SciPy accepts); every lapack_driver word, once SciPy's own checks of it pass, is answered by the library's one solver
(Sturm bisection, then twisted factorization in float32 or inverse iteration in float64): the words name LAPACK routines
for one decomposition, not other results (lane w768a; they were refused before); an
infinity or NaN is refused even with check_finite=False (the bisection has no answer for it, where LAPACK's would be
undefined).

CARE: everything here runs once per call (the shapes, the selection, the batch's offsets) and the gather of the
problems (one task per problem across the host's cores, the finiteness test inside it); the work is
decomposition/tridiag_fn_run.mojo's parallel stages. No state: a second binary compiling this file holds nothing.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_lent import on_device_array
from core.host_parallel import host_parallelize
from core.fn_entry_kit import (
    FnResult, FnArray, fn_array, fn_numbers, fn_shape_text, FN_F32, FN_F64, FnIntPtr,
)
from core.fn_words import fn_word_int
from decomposition.tridiag_fn_run import (
    TdRun, td_problems_there, tdf_run_host, tdd_run_host, tdf_run_device, tdd_run_device, TD_SELECT_ALL, TD_SELECT_VALUE,
    TD_SELECT_INDEX,
)

comptime TD_FN_ABI = "mojolearn.linalg.tridiag.v1"
comptime TD_FN_OPERATION_COUNT = 2
comptime TD_FN_OPERATIONS = "0 eigh_tridiagonal -;1 eigvalsh_tridiagonal -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime TD_FN_ADDRESSES = 3
comptime TD_FN_INTS = 27
comptime TD_FN_FLOATS = 1

comptime TD_OP_EIGH = 0
comptime TD_OP_EIGVALSH = 1

comptime _A_D = 0
comptime _A_E = 1
comptime _A_RANGE = 2
comptime _Q_D_RANK = 0
comptime _Q_E_RANK = 9
comptime _Q_D_DTYPE = 18
comptime _Q_E_DTYPE = 19
comptime _Q_EIGVALS_ONLY = 20
comptime _Q_SELECT = 21
comptime _Q_RANGE_FORM = 22
comptime _Q_RANGE_COUNT = 23
comptime _Q_RANGE_EXACT = 24
comptime _Q_CHECK_FINITE = 25
comptime _Q_DRIVER = 26
comptime _F_TOL = 0

#: lapack_driver's codes (the schema's spellings)
comptime _DRIVER_AUTO = 0
comptime _DRIVER_STEMR = 1
comptime _DRIVER_STERF = 2
comptime _DRIVER_STEBZ = 3
comptime _DRIVER_STEV = 4
comptime _DRIVER_STEVD = 5

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]

comptime _RANGE_TEXT = "ValueError: select_range must be a 2-element array-like in nondecreasing order"
comptime _FINITE_TEXT = "ValueError: array must not contain infs or NaNs"


def _c_strides(dims: List[Int]) -> List[Int]:
    var s = List[Int](length=len(dims), fill=1)
    var acc = 1
    for kk in range(len(dims)):  # small-loop(the batch's axes: at most 7)
        var k = len(dims) - 1 - kk
        s[k] = acc
        acc *= dims[k]
    return s^


def _broadcast(a: List[Int], b: List[Int]) raises -> List[Int]:
    """numpy's broadcast_shapes of the two batch shapes (right-aligned; an extent of 1 stretches), refused in numpy's
    words (SciPy's _apply_over_batch calls np.broadcast_shapes)."""
    var r = max(len(a), len(b))
    var out = List[Int](length=r, fill=1)
    for k in range(r):  # small-loop(the batch's axes: at most 7)
        var ea = a[len(a) - r + k] if k >= r - len(a) else 1
        var eb = b[len(b) - r + k] if k >= r - len(b) else 1
        if ea == eb or eb == 1:
            out[k] = ea
        elif ea == 1:
            out[k] = eb
        else:
            raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is "
                + "between arg 0 with shape " + fn_shape_text(a) + " and arg 1 with shape " + fn_shape_text(b) + ".")
    return out^


def _offsets(src: List[Int], full: List[Int], core: Int) -> List[Int]:
    """The element offset of each problem of the broadcast batch `full` in an array whose batch extents are `src`
    (right-aligned; a stretched axis advances nothing) and whose core holds `core` words."""
    var count = 1
    for k in range(len(full)):  # small-loop(the batch's axes: at most 7)
        count *= full[k]
    var cs = _c_strides(src)
    var r = len(full)
    var stride = List[Int](length=r, fill=0)
    for k in range(r):  # small-loop(the batch's axes: at most 7)
        var j = k - (r - len(src))
        if j >= 0 and src[j] == full[k]:
            stride[k] = cs[j] * core
    var out = List[Int](length=count, fill=0)
    var index = List[Int](length=r, fill=0)
    for b in range(count):  # small-loop(the batch's problems: an offset each, once per call)
        var o = 0
        for k in range(r):  # small-loop(the batch's axes)
            o += index[k] * stride[k]
        out[b] = o
        var k = r - 1
        while k >= 0:  # the next index (C order)
            index[k] += 1
            if index[k] < full[k]:
                break
            index[k] = 0
            k -= 1
    return out^


@always_inline
def _finite32(x: Float32) -> Bool:
    return x == x and abs(x) <= Float32(3.4028234663852886e38)


@always_inline
def _finite64(x: Float64) -> Bool:
    return x == x and abs(x) <= Float64(1.7976931348623157e308)


def _lent_array(a: FnIntPtr, q: FnIntPtr, address_slot: Int, rank_slot: Int, dtype_slot: Int) raises -> FnArray:
    """`fn_array`, and (audit w530-t8a) a required array lent EMPTY with a NULL address (core/function_call.mojo
    `FunctionView.given`: an empty array is given and its data may be NULL) keeps the rank and extents the request's
    words hold, so d = [4.0] with e = [] is SciPy's 1 x 1 problem and not a rank-0 e. Once per array per call."""
    var arr = fn_array(a, q, address_slot, rank_slot, dtype_slot)
    if arr.address == 0:
        var rank = q[unsafe_offset=rank_slot]
        if rank >= 1 and rank <= 8:
            var dims = List[Int]()
            for k in range(rank):  # small-loop(the array's axes: at most 8)
                dims.append(q[unsafe_offset=rank_slot + 1 + k])
            return FnArray(0, q[unsafe_offset=dtype_slot], dims^)
    return arr^


def _run[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: _F64P, result: Int) raises:
    var da = _lent_array(a, q, _A_D, _Q_D_RANK, _Q_D_DTYPE)
    var ea = _lent_array(a, q, _A_E, _Q_E_RANK, _Q_E_DTYPE)
    var d_there = on_device_array(da)  # lane w910a: an array on the device is gathered there (`td_problems_there`)
    var e_there = on_device_array(ea)
    var f64 = da.dtype == FN_F64 or ea.dtype == FN_F64
    # _apply_over_batch: the core is each array's last axis; the leading extents are its batch
    var dbatch = List[Int]()
    var ebatch = List[Int]()
    for k in range(da.rank() - 1):  # small-loop(d's axes: at most 8)
        dbatch.append(da.dims[k])
    for k in range(ea.rank() - 1):  # small-loop(e's axes: at most 8)
        ebatch.append(ea.dims[k])
    var batch = List[Int]()
    var batched = len(dbatch) > 0 or len(ebatch) > 0
    if batched:
        batch = _broadcast(dbatch, ebatch)
        var count = 1
        for k in range(len(batch)):  # small-loop(the batch's axes)
            count *= batch[k]
        if count == 0:
            raise Error("ValueError: `eigh_tridiagonal` does not support zero-size batches.")
    var nb = 1
    for k in range(len(batch)):  # small-loop(the batch's axes)
        nb *= batch[k]
    var check_finite = q[unsafe_offset=_Q_CHECK_FINITE] != 0
    # SciPy's checks of one problem, in its order (the batch's problems all share the core shapes)
    var n = da.dims[da.rank() - 1] if da.rank() > 0 else 1
    var ne = ea.dims[ea.rank() - 1] if ea.rank() > 0 else 1
    var doff = _offsets(dbatch, batch, n) if batched else List[Int](length=1, fill=0)
    var eoff = _offsets(ebatch, batch, ne) if batched else List[Int](length=1, fill=0)
    # the gather (one task per problem): the problems contiguous, the last off-diagonal word 0, the finiteness of
    # each problem's d and e
    var run = TdRun()
    var bad = List[Int32](length=nb, fill=Int32(0))
    var badp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))
    var dsrc = da.address
    var esrc = ea.address
    var d_is64 = da.dtype == FN_F64
    var e_is64 = ea.dtype == FN_F64
    var dpo = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(doff.unsafe_ptr()))
    var epo = MutPointer[Int, MutAnyOrigin](unsafe_from_address=Int(eoff.unsafe_ptr()))
    var nn = max(n, 1)
    var finite = True
    if d_there or e_there:
        comptime if DEVICE:
            finite = td_problems_there(run, da, d_there, ea, e_there, doff, eoff, nb, nn, n, ne, f64)
        else:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    elif f64:
        run.d64 = List[UInt64](length=nb * nn, fill=UInt64(0))
        run.e64 = List[UInt64](length=nb * nn, fill=UInt64(0))
        var dw = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(run.d64.unsafe_ptr()))
        var ew = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=Int(run.e64.unsafe_ptr()))

        def gather64(b: Int) {imm dsrc, imm esrc, imm d_is64, imm e_is64, imm dpo, imm epo, imm n, imm ne, imm nn,
                              imm dw, imm ew, imm badp}:
            var ok = True
            for i in range(n):  # the problem's diagonal
                var x = _F64P(unsafe_from_address=dsrc)[unsafe_offset=dpo[unsafe_offset=b] + i] if d_is64 else Float64(
                    _F32P(unsafe_from_address=dsrc)[unsafe_offset=dpo[unsafe_offset=b] + i])
                ok = ok and _finite64(x)
                dw[unsafe_offset=b * nn + i] = bitcast[DType.uint64](x)
            for i in range(ne):  # the problem's off-diagonal (n - 1 words when the shapes agree)
                var x = _F64P(unsafe_from_address=esrc)[unsafe_offset=epo[unsafe_offset=b] + i] if e_is64 else Float64(
                    _F32P(unsafe_from_address=esrc)[unsafe_offset=epo[unsafe_offset=b] + i])
                ok = ok and _finite64(x)
                if i < nn:
                    ew[unsafe_offset=b * nn + i] = bitcast[DType.uint64](x)
            badp[unsafe_offset=b] = Int32(0) if ok else Int32(1)

        # (audit w530-t8a: every shape, as SciPy's _asarray_validated runs before its shape checks; the `i < nn`
        # guard keeps a longer e inside the problem's words)
        host_parallelize(gather64, nb, nb * (n + ne))
    else:
        run.d32 = List[Float32](length=nb * nn, fill=Float32(0.0))
        run.e32 = List[Float32](length=nb * nn, fill=Float32(0.0))
        var dw = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(run.d32.unsafe_ptr()))
        var ew = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(run.e32.unsafe_ptr()))

        def gather32(b: Int) {imm dsrc, imm esrc, imm dpo, imm epo, imm n, imm ne, imm nn, imm dw, imm ew, imm badp}:
            var ok = True
            for i in range(n):  # the problem's diagonal
                var x = _F32P(unsafe_from_address=dsrc)[unsafe_offset=dpo[unsafe_offset=b] + i]
                ok = ok and _finite32(x)
                dw[unsafe_offset=b * nn + i] = x
            for i in range(ne):  # the problem's off-diagonal
                var x = _F32P(unsafe_from_address=esrc)[unsafe_offset=epo[unsafe_offset=b] + i]
                ok = ok and _finite32(x)
                if i < nn:
                    ew[unsafe_offset=b * nn + i] = x
            badp[unsafe_offset=b] = Int32(0) if ok else Int32(1)

        host_parallelize(gather32, nb, nb * (n + ne))
    for b in range(nb):  # small-loop(the batch's problems: one word each, once per call)
        if bad[b] != 0:
            finite = False
    if not finite and check_finite:
        raise Error(_FINITE_TEXT)
    if da.rank() == 0 or ea.rank() == 0:
        raise Error("ValueError: expected a 1-D array")
    if n != ne + 1:
        raise Error("ValueError: d (" + String(n) + ") must have one more element than e (" + String(ne) + ")")
    # _check_select
    var select = fn_word_int(q, _Q_SELECT)
    if select < TD_SELECT_ALL or select > TD_SELECT_INDEX:
        raise Error("ValueError: invalid argument for select")
    run.sel = select
    run.il = 0
    run.count = n
    if select != TD_SELECT_ALL:
        if fn_word_int(q, _Q_RANGE_FORM) == 0 or a[unsafe_offset=_A_RANGE] == 0 or q[unsafe_offset=_Q_RANGE_COUNT] != 2:
            raise Error(_RANGE_TEXT)
        var exact = q[unsafe_offset=_Q_RANGE_EXACT] != 0
        if exact:
            var iv = _I64P(unsafe_from_address=a[unsafe_offset=_A_RANGE])
            var lo = Int(iv[unsafe_offset=0])
            var hi = Int(iv[unsafe_offset=1])
            if hi < lo:
                raise Error(_RANGE_TEXT)
            if select == TD_SELECT_INDEX:
                if lo < 0 or hi > n - 1:
                    raise Error("ValueError: select_range out of bounds")
                run.il = lo
                run.count = hi - lo + 1
            else:
                run.vl64 = bitcast[DType.uint64](Float64(lo))
                run.vu64 = bitcast[DType.uint64](Float64(hi))
                run.vlh = Float32(Float64(lo))
                run.vll = Float32(Float64(lo) - Float64(run.vlh))
                run.vuh = Float32(Float64(hi))
                run.vul = Float32(Float64(hi) - Float64(run.vuh))
        else:
            var values = fn_numbers(a[unsafe_offset=_A_RANGE], 2)
            var vl = values[0]
            var vu = values[1]
            if vu < vl:
                raise Error(_RANGE_TEXT)
            if select == TD_SELECT_INDEX:
                raise Error("ValueError: when using select=\"i\", select_range must contain integers, got dtype "
                    + "float64 (d)")
            if vl != vl or vu != vu:
                # SciPy's comparison lets a NaN bound through to LAPACK, whose answer is then undefined
                raise Error(_RANGE_TEXT)
            run.vl64 = bitcast[DType.uint64](vl)
            run.vu64 = bitcast[DType.uint64](vu)
            run.vlh = Float32(vl)
            run.vuh = Float32(vu)
            # the low words of the float32 pairs (a bound beyond the float32 range is an infinity, read alone)
            run.vll = Float32(vl - Float64(run.vlh)) if _finite32(run.vlh) else Float32(0.0)
            run.vul = Float32(vu - Float64(run.vuh)) if _finite32(run.vuh) else Float32(0.0)
    var eigvals_only = operation == TD_OP_EIGVALSH or q[unsafe_offset=_Q_EIGVALS_ONLY] != 0
    # lapack_driver (its type and spelling are the schema's refusals)
    var driver = q[unsafe_offset=_Q_DRIVER]
    if driver == _DRIVER_AUTO:
        driver = _DRIVER_STEVD if select == TD_SELECT_ALL else _DRIVER_STEBZ
    if n > 1:
        if driver == _DRIVER_STERF:
            if select != TD_SELECT_ALL:
                raise Error("ValueError: sterf can only be used when select == \"a\"")
            if not eigvals_only:
                raise Error("ValueError: sterf can only be used when eigvals_only is True")
        elif driver == _DRIVER_STEV and select != TD_SELECT_ALL:
            raise Error("ValueError: stev can only be used when select == \"a\"")
        elif driver == _DRIVER_STEVD and select != TD_SELECT_ALL and q[unsafe_offset=_Q_DRIVER] != _DRIVER_AUTO:
            raise Error("ValueError: stevd can only be used when select == \"a\"")
    var who = String("mojolearn.linalg.eigvalsh_tridiagonal") if operation == TD_OP_EIGVALSH else String(
        "mojolearn.linalg.eigh_tridiagonal")
    # (lane w768a: past SciPy's own checks every driver word is answered by the one solver: a LAPACK routine's name names
    # no other mathematical result; the parameter's doc says so)
    _ = f[unsafe_offset=_F_TOL]  # tol: the bisection's default width is within any tol (module note); read for its place only
    if not finite:
        # check_finite=False: SciPy's LAPACK call is undefined on an infinity or NaN; the bisection has no answer
        raise Error("ValueError: " + who + ": d and e must be finite (check_finite=False skips "
            + "SciPy's check, whose LAPACK answer is then undefined; this library refuses instead)")
    run.nb = nb
    run.n = n
    run.vectors = not eigvals_only
    run.batch = batch.copy()
    var names: List[String] = [String("w"), String("v")]
    var dt = FN_F64 if f64 else FN_F32
    var dtypes: List[Int] = [dt, dt]
    var fields = FnResult(names^, dtypes^)
    comptime if DEVICE:
        if f64:
            tdd_run_device(run, fields)
        else:
            tdf_run_device(run, fields)
    else:
        if f64:
            tdd_run_host(run, fields)
        else:
            tdf_run_host(run, fields)
    _ = len(doff)  # read through their pointers by the gather tasks
    _ = len(eoff)
    _ = len(bad)
    MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()


def linalg_tridiag_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.linalg.tridiag.v1" on the column DEVICE names (module note)."""
    try:
        if (na != TD_FN_ADDRESSES or np != TD_FN_INTS or nf != TD_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.linalg tridiagonal entry: the request layout differs")
        if operation < 0 or operation >= TD_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.linalg tridiagonal entry: unknown operation " + String(operation)
                + " (of eigh_tridiagonal eigvalsh_tridiagonal)")
        _run[DEVICE](operation, FnIntPtr(unsafe_from_address=aa), FnIntPtr(unsafe_from_address=pp),
                     _F64P(unsafe_from_address=ff), result)
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
