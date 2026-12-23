# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TYPED ENTRY OF sparse.linalg's SOLVERS (lane w740, 2026-12-23; section E of docs/plans/OPEN_WORK_0.9.2.md): the
table "mojolearn.sparse.linalg.v1", one `NativeDescriptorCall` per column (`sparse_linalg_fn_v1[DEVICE]`: DEVICE False
the host column, True this library's GPU; spectral/function_rows_sparse_linalg.mojo names the instance of the column).
core/schema/functions/sparse_linalg_solvers.json describes the nine public functions over the operations below.

Searched before adding: no public name solved a sparse system or answered a few eigenvalues of a sparse matrix; the
Lanczos and the LOBPCG served the spectral estimators alone (they are the bodies of eigsh and svds here), Ridge's
solver='sparse_cg' and 'lsqr' name its closed form. The matrix-vector product is the Lanczos' (spectral/spmv_order.mojo).

THE OPERATIONS: 0 cg, 1 bicgstab, 2 gmres, 3 minres, 4 lsqr, 5 lsmr, 6 eigsh, 7 eigs, 8 svds.
THE REQUEST (descriptor; every word borrowed for the call):
  addresses (SL_FN_ADDRESSES): 0 A (a descriptor when its dtype word says so, else rows x cols float32 words), 1 b, 2 x0
    or v0 (0: not given), 3 the column's x_decomp table (the route row's companion: the dense steps of eigsh and svds)
  ints (SL_FN_INTS): 0 A's dtype word, 1 rows, 2 columns, 3 b's rank, 4 .. 11 its extents, 12 x0's or v0's rank, 13 .. 20
    its extents, 21 maxiter / iter_lim (0: None), 22 restart (0: None), 23 M's code (0 None, 1 'jacobi'), 24 check, 25
    calc_var, 26 k, 27 which's code, 28 ncv (0: None), 29 return the vectors, 30 solver's code, 31 rng's seed
  floats (SL_FN_FLOATS): 0 rtol, 1 atol, 2 btol, 3 conlim, 4 damp, 5 shift, 6 tol
THE RESULT: a RESULT this entry mints, its fields in the order SciPy returns them.

THE DIFFERENCES FROM SCIPY are in the docstrings: float32 results; M a named preconditioner; the fixed start vector; the
refused keywords. SciPy's order of checks is kept: A square, b's shape, x0's shape, the tolerances.

CARE: everything here runs once per call. No state: a second binary compiling this file holds nothing.
"""
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import FnResult, fn_shape_text, FN_C64, FN_F32, FN_I64, FnF64Ptr, FnIntPtr
from core.host_finite_scan import host_all_finite_f32
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.host.krylov_host import KrylovHostOps
from spectral.impl.sparse.solver.lanczos_types import LANCZOS_BE, LANCZOS_LA, LANCZOS_LM, LANCZOS_SA, LANCZOS_SM
from spectral.krylov import (
    KB_X, KrylovAsk, KrylovOps, LS_EXTRA, bicgstab_sizes, bicgstab_solve, cg_sizes, cg_solve, gmres_sizes,
    gmres_solve, least_squares_sizes, lsmr_solve, lsqr_solve, minres_sizes, minres_solve,
)
from spectral.krylov_cells import (
    BD_STATE, KW_WORDS, LM_CONDA, LM_NORMA, LM_NORMAR, LM_NORMR, LM_NORMX, LQ_ACOND, LQ_ANORM, LQ_ARNORM, LQ_R1NORM,
    LQ_R2NORM, LQ_XNORM,
)
from spectral.krylov_device import KrylovDeviceOps
from spectral.lobpcg import LOBPCG_MAX_ITERATIONS
from spectral.sparse_eigs_run import EigsAsk, SVDS_LOBPCG, SVDS_PROPACK, eigs_run, eigsh_run, svds_run
from spectral.sparse_operand import SparseOperand, sparse_operand, sparse_row_norm, sparse_transposed
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.linalg_ops_kit_run import LinKit

comptime SL_FN_ABI = "mojolearn.sparse.linalg.v1"
comptime SL_FN_OPERATION_COUNT = 9
comptime SL_FN_OPERATIONS = "0 cg -;1 bicgstab -;2 gmres -;3 minres -;4 lsqr -;5 lsmr -;6 eigsh -;7 eigs -;8 svds -"  # (the operations as text: tools/ops/check_hand_numbers.py)
comptime SL_FN_ADDRESSES = 4
comptime SL_FN_INTS = 32
comptime SL_FN_FLOATS = 7

comptime SL_OP_CG = 0
comptime SL_OP_BICGSTAB = 1
comptime SL_OP_GMRES = 2
comptime SL_OP_MINRES = 3
comptime SL_OP_LSQR = 4
comptime SL_OP_LSMR = 5
comptime SL_OP_EIGSH = 6
comptime SL_OP_EIGS = 7
comptime SL_OP_SVDS = 8

comptime _A_A = 0
comptime _A_B = 1
comptime _A_X0 = 2
#: the slot the route row's companion fills
comptime SL_FN_XD = 3
comptime _Q_DTYPE = 0
comptime _Q_ROWS = 1
comptime _Q_COLS = 2
comptime _Q_B_RANK = 3
comptime _Q_X0_RANK = 12
comptime _Q_MAXITER = 21
comptime _Q_RESTART = 22
comptime _Q_JACOBI = 23
comptime _Q_CHECK = 24
comptime _Q_VARIANCE = 25
comptime _Q_K = 26
comptime _Q_WHICH = 27
comptime _Q_NCV = 28
comptime _Q_VECTORS = 29
comptime _Q_SOLVER = 30
comptime _Q_SEED = 31
comptime _F_RTOL = 0
comptime _F_ATOL = 1
comptime _F_BTOL = 2
comptime _F_CONLIM = 3
comptime _F_DAMP = 4
comptime _F_SHIFT = 5
comptime _F_TOL = 6

comptime _I32_MAX = 2147483647
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def _name(operation: Int) -> String:
    if operation == SL_OP_CG:
        return String("cg")
    if operation == SL_OP_BICGSTAB:
        return String("bicgstab")
    if operation == SL_OP_GMRES:
        return String("gmres")
    if operation == SL_OP_MINRES:
        return String("minres")
    if operation == SL_OP_LSQR:
        return String("lsqr")
    if operation == SL_OP_LSMR:
        return String("lsmr")
    if operation == SL_OP_EIGSH:
        return String("eigsh")
    if operation == SL_OP_EIGS:
        return String("eigs")
    return String("svds")


def _dims(q: FnIntPtr, at: Int) raises -> List[Int]:
    """The shape at ints `at` .. (rank, then the extents)."""
    var rank = q[at]
    if rank < 0 or rank > 8:
        raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request gives an array of rank " + String(rank))
    var dims = List[Int]()
    for k in range(rank):  # small-loop(the array's axes: at most 8)
        dims.append(q[at + 1 + k])
    return dims^


def _is_vector(dims: List[Int], n: Int) -> Bool:
    """(n,) or (n, 1), SciPy's forms of a right side and a start."""
    return (len(dims) == 1 and dims[0] == n) or (len(dims) == 2 and dims[0] == n and dims[1] == 1)


def _vector(who: String, what: String, address: Int, dims: List[Int], n: Int, rows: Int, cols: Int) raises:
    if not _is_vector(dims, n):
        var shape: List[Int] = [rows, cols]
        raise Error("ValueError: shapes of A " + fn_shape_text(shape) + " and " + what + " " + fn_shape_text(dims)
            + " are incompatible")
    if not host_all_finite_f32(_F32P(unsafe_from_address=address), n):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + what + " must not contain infs or NaNs")


def _not_negative(who: String, name: String, value: Float64) raises -> Float32:
    if not (value >= 0.0):
        raise Error("ValueError: 'mojolearn.sparse.linalg." + who + "' called with invalid `" + name + "`; if set, `"
            + name + "` must be a real, non-negative number.")
    return Float32(value)


def _finite_number(who: String, name: String, value: Float64) raises -> Float32:
    var x = Float32(value)
    if not (abs(x) <= Float32.MAX):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": " + name + " must be a finite number")
    return x


def _word(mut fields: FnResult, which: Int, value: Int) raises:
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=fields.alloc(which, List[Int]()))[] = Int64(value)


def _number(mut fields: FnResult, which: Int, value: Float32) raises:
    _F32P(unsafe_from_address=fields.alloc(which, List[Int]()))[] = value


# ---------------------------------------------------------------- the linear systems


def _solve[O: KrylovOps](operation: Int, mut ops: O, m: Int, n: Int, ask: KrylovAsk, mut fields: FnResult) raises:
    """The solver of `operation` and its answer's fields."""
    if operation == SL_OP_LSQR or operation == SL_OP_LSMR:
        var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
        var itn = 0
        if operation == SL_OP_LSQR:
            itn = lsqr_solve(ops, m, n, ask, words)
        else:
            itn = lsmr_solve(ops, m, n, ask, words)
        ops.fetch(KB_X, n, fields.alloc(0, [n]))
        _word(fields, 1, Int(words[BD_STATE]))
        _word(fields, 2, itn)
        if operation == SL_OP_LSQR:
            _number(fields, 3, words[LQ_R1NORM])
            _number(fields, 4, words[LQ_R2NORM])
            _number(fields, 5, words[LQ_ANORM])
            _number(fields, 6, words[LQ_ACOND])
            _number(fields, 7, words[LQ_ARNORM])
            _number(fields, 8, words[LQ_XNORM])
            # without calc_var SciPy's var is the zeros the buffer started with
            ops.fetch(LS_EXTRA, n, fields.alloc(9, [n]))
        else:
            _number(fields, 3, words[LM_NORMR])
            _number(fields, 4, words[LM_NORMAR])
            _number(fields, 5, words[LM_NORMA])
            _number(fields, 6, words[LM_CONDA])
            _number(fields, 7, words[LM_NORMX])
        return
    var info = 0
    if operation == SL_OP_CG:
        info = cg_solve(ops, n, ask)
    elif operation == SL_OP_BICGSTAB:
        info = bicgstab_solve(ops, n, ask)
    elif operation == SL_OP_GMRES:
        info = gmres_solve(ops, n, ask)
    else:
        info = minres_solve(ops, n, ask)
    ops.fetch(KB_X, n, fields.alloc(0, [n]))
    _word(fields, 1, info)


def _linear[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    var who = _name(operation)
    var m = q[_Q_ROWS]
    var n = q[_Q_COLS]
    var least_squares = operation == SL_OP_LSQR or operation == SL_OP_LSMR
    if not least_squares and m != n:
        var shape: List[Int] = [m, n]
        raise Error("ValueError: expected square matrix, but got shape=(" + fn_shape_text(shape) + ",)")
    if m == 0 or n == 0:
        raise Error("ValueError: `A` must not be empty.")
    _vector(who, String("b"), a[_A_B], _dims(q, _Q_B_RANK), m, m, n)
    if a[_A_X0] != 0:
        _vector(who, String("x0"), a[_A_X0], _dims(q, _Q_X0_RANK), n, m, n)
    var atol = _not_negative(who, String("atol"), f[_F_ATOL])
    var btol = _not_negative(who, String("btol"), f[_F_BTOL])
    var rtol = _finite_number(who, String("rtol"), f[_F_RTOL])
    var conlim = _not_negative(who, String("conlim"), f[_F_CONLIM])
    var damp = _finite_number(who, String("damp"), f[_F_DAMP])
    var shift = _finite_number(who, String("shift"), f[_F_SHIFT])
    var maxiter = q[_Q_MAXITER]
    if maxiter == 0:
        # SciPy's defaults
        maxiter = 10 * n
        if operation == SL_OP_MINRES:
            maxiter = 5 * n
        elif operation == SL_OP_LSQR:
            maxiter = 2 * n
        elif operation == SL_OP_LSMR:
            maxiter = min(m, n)
    var restart = min(q[_Q_RESTART] if q[_Q_RESTART] > 0 else 20, n)
    if operation == SL_OP_GMRES and restart + 1 > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg.gmres: a basis of restart + 1 = " + String(restart + 1)
            + " vectors of " + String(n) + " elements passes 2^31 - 1 elements; pass a smaller restart")
    var jacobi = q[_Q_JACOBI] != 0
    var ask = KrylovAsk(b=a[_A_B], x0=a[_A_X0], rtol=rtol, atol=atol, btol=btol, conlim=conlim, damp=abs(damp),
                        shift=shift, maxiter=maxiter, restart=restart, jacobi=jacobi, check=q[_Q_CHECK] != 0,
                        variance=q[_Q_VARIANCE] != 0)
    var op = sparse_operand(a[_A_A], q[_Q_DTYPE], m, n, who)
    _ = sparse_row_norm(op.csr, who)  # A finite
    var turned = SparseOperand()
    if least_squares:
        turned = sparse_transposed(op.csr, who)
    var sizes: List[Int]
    if operation == SL_OP_CG:
        sizes = cg_sizes(n, jacobi)
    elif operation == SL_OP_BICGSTAB:
        sizes = bicgstab_sizes(n, jacobi)
    elif operation == SL_OP_GMRES:
        sizes = gmres_sizes(n, restart, jacobi)
    elif operation == SL_OP_MINRES:
        sizes = minres_sizes(n, jacobi)
    else:
        sizes = least_squares_sizes(m, n)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, op.csr, turned.csr, sizes, restart if operation == SL_OP_GMRES else 0)
        _solve(operation, ops, m, n, ask, fields)
        _ = ops^
    else:
        var ops = KrylovHostOps(op.csr, turned.csr, sizes)
        _solve(operation, ops, m, n, ask, fields)
        _ = ops^
    _ = op^  # read through their addresses above
    _ = turned^


# ---------------------------------------------------------------- the eigenvalues


def _start_vector(who: String, a: FnIntPtr, q: FnIntPtr, n: Int, at: Int, total: Int) raises -> List[Float32]:
    """v0 (n elements) at place `at` of a vector of `total`, the rest 0; empty without a v0."""
    if a[_A_X0] == 0:
        return List[Float32]()
    var dims = _dims(q, _Q_X0_RANK)
    if not _is_vector(dims, n):
        raise Error("ValueError: `v0` must have shape (" + String(n) + ",).")
    var src = _F32P(unsafe_from_address=a[_A_X0])
    if not host_all_finite_f32(src, n):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": v0 must not contain infs or NaNs")
    var v0 = List[Float32](length=total, fill=Float32(0.0))
    var nonzero = False
    for i in range(n):  # native input marshaling: the caller's start vector, once a call
        v0[at + i] = src[i]
        if src[i] != Float32(0.0):
            nonzero = True
    if not nonzero:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": Starting vector is zero.")
    return v0^


def _eigen_ask(who: String, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> EigsAsk:
    var ask = EigsAsk()
    ask.address = a[_A_A]
    ask.dtype = q[_Q_DTYPE]
    ask.k = q[_Q_K]
    ask.which = q[_Q_WHICH]
    ask.tol = _not_negative(who, String("tol"), f[_F_TOL])
    ask.seed = UInt64(q[_Q_SEED])
    ask.vectors = q[_Q_VECTORS] != 0
    return ask^


def _kit(a: FnIntPtr) raises -> LinKit:
    """The typed kit over the column's x_decomp table."""
    if a[SL_FN_XD] == 0:
        raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request names no x_decomp table")
    var xd = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[SL_FN_XD])[0], 0)
    var caps = entry_ref_call(xd, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return LinKit(xd, caps)


def _eigenvalues[DEVICE: Bool](operation: Int, a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """eigsh and eigs, in SciPy's order of checks."""
    var who = _name(operation)
    var symmetric = operation == SL_OP_EIGSH
    var rows = q[_Q_ROWS]
    var n = q[_Q_COLS]
    if rows != n:
        var shape: List[Int] = [rows, n]
        raise Error("ValueError: expected square matrix (shape=" + fn_shape_text(shape) + ")")
    var ask = _eigen_ask(who, a, q, f)
    var k = ask.k
    if k <= 0:
        if symmetric:
            raise Error("ValueError: k must be greater than 0.")
        raise Error("ValueError: k=" + String(k) + " must be greater than 0.")
    if k >= (n if symmetric else n - 1):
        # (SciPy raises for a sparse A and calls the dense solver, with a warning, for a dense one)
        if symmetric:
            raise Error("TypeError: mojolearn.sparse.linalg.eigsh: k must be less than N = " + String(n)
                + ". Use mojolearn.linalg.eigh on the dense matrix for all the eigenvalues, or reduce k.")
        raise Error("TypeError: mojolearn.sparse.linalg.eigs: k must be less than N - 1 = " + String(n - 1)
            + ". Use mojolearn.linalg.eig on the dense matrix for all the eigenvalues, or reduce k.")
    var ncv = q[_Q_NCV]
    if ncv == 0:
        ncv = min(n, max(2 * k + 1, 20))
    elif symmetric and (ncv > n or ncv <= k):
        raise Error("ValueError: ncv must be k<ncv<=n, ncv=" + String(ncv))
    elif not symmetric and (ncv > n or ncv <= k + 1):
        raise Error("ValueError: ncv must be k+1<ncv<=n, ncv=" + String(ncv))
    # the restart needs a vector beside the k kept ones and the residual's
    ask.ncv = max(ncv, k + 2)
    if ask.ncv + 1 > _I32_MAX // n:
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": a basis of ncv = " + String(ask.ncv)
            + " vectors of " + String(n) + " elements passes 2^31 - 1 elements; pass a smaller ncv")
    ask.maxiter = q[_Q_MAXITER] if q[_Q_MAXITER] > 0 else 10 * n
    ask.v0 = _start_vector(who, a, q, n, 0, n)
    var op = sparse_operand(ask.address, ask.dtype, n, n, who)
    if symmetric:
        var codes: List[Int] = [LANCZOS_LM, LANCZOS_SM, LANCZOS_LA, LANCZOS_SA, LANCZOS_BE]
        ask.which = codes[ask.which]
        var kit = _kit(a)
        try:
            eigsh_run[DEVICE](kit, op.csr, ask, fields)
        finally:
            kit.close()
    else:
        eigs_run[DEVICE](op.csr, ask, fields)
    _ = op^  # read through its addresses above


def _singular[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, mut fields: FnResult) raises:
    """svds, in SciPy's order of checks (scipy/sparse/linalg/_eigen/_svds.py `_iv`)."""
    var who = _name(SL_OP_SVDS)
    var m = q[_Q_ROWS]
    var n = q[_Q_COLS]
    var solver = q[_Q_SOLVER]
    if m == 0 or n == 0:
        raise Error("ValueError: `A` must not be empty.")
    var p = min(m, n)
    var ask = _eigen_ask(who, a, q, f)
    var k = ask.k
    if k <= 0 or k > (p if solver == SVDS_PROPACK else p - 1):
        raise Error("ValueError: `k` must be an integer satisfying `0 < k < min(A.shape)`.")
    var ncv = q[_Q_NCV]
    if ncv != 0:
        if solver != 0:
            raise Error("ValueError: mojolearn.sparse.linalg.svds: ncv is solver='arpack''s number of vectors; leave it "
                + "None with solver='lobpcg' or 'propack'")
        if ncv <= k or ncv >= p:
            raise Error("ValueError: `ncv` must be an integer satisfying `k < ncv < min(A.shape)`.")
    ask.ncv = ncv if ncv != 0 else min(p, max(2 * k + 1, 20))
    if a[_A_X0] != 0:
        if solver == SVDS_LOBPCG:
            raise Error("ValueError: mojolearn.sparse.linalg.svds: v0 is the start of a Lanczos iteration; leave it None "
                + "with solver='lobpcg', whose start is a fixed block")
        # SciPy's sides: 'arpack' starts on the shorter side, 'propack' on the left one
        var left = solver == SVDS_PROPACK or m < n
        ask.v0 = _start_vector(who, a, q, m if left else n, 0 if left else m, m + n)
    ask.maxiter = q[_Q_MAXITER]
    if ask.maxiter == 0:
        ask.maxiter = LOBPCG_MAX_ITERATIONS if solver == SVDS_LOBPCG else 10 * p
    if 2 * ask.ncv + 1 > _I32_MAX // (m + n):
        raise Error("ValueError: mojolearn.sparse.linalg.svds: the Lanczos basis passes 2^31 - 1 elements; pass a "
            + "smaller ncv or solver='lobpcg'")
    var op = sparse_operand(ask.address, ask.dtype, m, n, who)
    var turned = sparse_transposed(op.csr, who)
    var kit = _kit(a)
    try:
        svds_run[DEVICE](kit, op.csr, turned.csr, ask, solver, ask.which != 0, fields)
    finally:
        kit.close()
    _ = op^  # read through their addresses above
    _ = turned^


def _fields(operation: Int) -> FnResult:
    """The answer's fields by name, in SciPy's order."""
    var names = List[String]()
    var dtypes = List[Int]()
    if operation <= SL_OP_MINRES:
        names = [String("x"), String("info")]
        dtypes = [FN_F32, FN_I64]
    elif operation == SL_OP_LSQR:
        names = [String("x"), String("istop"), String("itn"), String("r1norm"), String("r2norm"), String("anorm"),
                 String("acond"), String("arnorm"), String("xnorm"), String("var")]
        dtypes = [FN_F32, FN_I64, FN_I64, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32]
    elif operation == SL_OP_LSMR:
        names = [String("x"), String("istop"), String("itn"), String("normr"), String("normar"), String("norma"),
                 String("conda"), String("normx")]
        dtypes = [FN_F32, FN_I64, FN_I64, FN_F32, FN_F32, FN_F32, FN_F32, FN_F32]
    elif operation == SL_OP_SVDS:
        names = [String("u"), String("s"), String("vh")]
        dtypes = [FN_F32, FN_F32, FN_F32]
    else:
        var dtype = FN_C64 if operation == SL_OP_EIGS else FN_F32
        names = [String("w"), String("v")]
        dtypes = [dtype, dtype]
    return FnResult(names^, dtypes^)


def sparse_linalg_fn_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                      result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sparse.linalg.v1" on the column DEVICE names (module note)."""
    try:
        if (na != SL_FN_ADDRESSES or np != SL_FN_INTS or nf != SL_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: mojolearn.sparse.linalg entry: the request layout differs")
        if operation < 0 or operation >= SL_FN_OPERATION_COUNT:
            raise Error("RuntimeError: mojolearn.sparse.linalg entry: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var f = FnF64Ptr(unsafe_from_address=ff)
        var fields = _fields(operation)
        if operation <= SL_OP_LSMR:
            _linear[DEVICE](operation, a, q, f, fields)
        elif operation == SL_OP_SVDS:
            _singular[DEVICE](a, q, f, fields)
        else:
            _eigenvalues[DEVICE](operation, a, q, f, fields)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = fields.mint()
        return 0
    except error:
        native_descriptor_report(error, context, sink)
        return 1
