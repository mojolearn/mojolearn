# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RUNS OF sparse.linalg.eigsh, eigs AND svds (lane w740, 2026-12-23) on the host column and on this library's GPU,
over bodies the library has:

  eigsh  the thick-restart Lanczos of the spectral family (spectral/impl/sparse/solver/detail/lanczos.mojo and its host
         twin in spectral/host/spectral_oracle.mojo), which is ARPACK's method for a symmetric matrix; every `which` is
         its one selection rule (lanczos_types.mojo `lanczos_which_split`)
  svds   the same Lanczos (solver 'arpack' and 'propack') or the LOBPCG (spectral/lobpcg.mojo, 'lobpcg') for the
         largest eigenvalues of [[0, A], [A^T, 0]], which are A's singular values: the Lanczos recursion of that matrix
         from a vector on one side alone IS PROPACK's bidiagonalization of A, and unlike the A^T A of SciPy's 'arpack'
         it does not square the singular values, which in float32 would lose every one below 3e-4 of the largest. Then
         SciPy's own last steps: the vectors of the shorter side made orthonormal by a QR factorization, A applied to
         them, and the SVD of that thin product
  eigs   spectral/krylov.mojo `eigs_solve`

THE DENSE ROUTE. A basis as long as the matrix is no saving over a dense factorization, which is exact in one go: then
eigsh is linalg.eigh's eigensolver and svds linalg.svd's factorization, on the x_decomp kit. svds' smallest singular
values (which='SM') always take it: no Krylov iteration on A or on A^T A resolves them in float32. So do sigma and
eigs' M of a problem no longer than its basis, or as full as its dense form: with a dense factorization all the eigenvalues
cost no more than the inverse SciPy iterates on, so they are computed and the wanted ones taken by SciPy's rule on the
shifted values. Every other one is iterated on, on a sparse factorization (spectral/sparse_shift_solve.mojo).

THE BOUNDS. The iterations run on A 2^k with its norm (the largest row sum of magnitudes) in [1/2, 1), so the solvers'
fixed bounds are relative to it. tol is relative to that norm; 0 (SciPy's machine precision) is EIGS_ATTAIN sqrt(k) for
the residual of the k vectors together, which rounding alone leaves.

State: none."""
from std.memory import bitcast, unsafe_memcpy
from max.gpu.host import DeviceContext
from core.device_lent import LentAnswers
from core.fn_entry_kit import FnResult, fn_lent
from core.identity_trace import IdentityTrace
from core.neural_context import process_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from spectral.checks.device_io import upload_f32
from spectral.dense_pencil import DenseEigen, DenseWords, take_columns
from spectral.host.krylov_host import KrylovHostOps
from spectral.host.lobpcg_host import LobpcgHostOps
from spectral.host.spectral_oracle import HostLaplacian, OracleResult, host_lanczos_smallest, lanczos_v0
from spectral.impl.sparse.linalg.detail.laplacian import DeviceCoo
from spectral.impl.sparse.solver.detail.lanczos import lanczos_smallest_dev
from spectral.impl.sparse.solver.detail.lobpcg_device import lobpcg_eigenpairs_device
from spectral.impl.sparse.solver.lanczos_types import (
    LANCZOS_BE, LANCZOS_LA, LANCZOS_LM, LANCZOS_SA, LANCZOS_SM, LanczosStatus, lanczos_which_split,
)
from spectral.krylov import KrylovCsr, KrylovMatrices, KrylovOps, KrylovWords, OF_A, eigs_sizes, eigs_solve
from spectral.krylov_cells import KRY_HUGE, KW_WORDS, kry_hypot
from spectral.krylov_device import KrylovDeviceOps
from spectral.lobpcg import LOB_S, lobpcg_direct, lobpcg_largest
from spectral.sparse_lent import (
    SolveMatrix, lent_augmented, lent_csr, lent_dense, lent_operand, operand_there,
)
from spectral.sparse_operand import sparse_augmented, sparse_dense_words, sparse_unit_exponent
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_div, tf_fma, tf_ldexp, tf_mul, tf_sqrt, tf_sub
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL, lin_svd_tall_run

#: 2^-20: eight float32 roundings of a matrix of norm 1, for each wanted vector
comptime EIGS_ATTAIN = Float32(9.5367431640625e-07)
#: linalg.svd's rank cut (gemm/linalg_fn_entry.mojo LINALG_FN_SVD_NULL_RTOL): 2^-20
comptime _SVD_NULL_RTOL = 9.5367431640625e-07

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]

comptime SVDS_ARPACK = 0
comptime SVDS_LOBPCG = 1
comptime SVDS_PROPACK = 2

comptime SVDS_BOTH = 1
comptime SVDS_U = 2
comptime SVDS_VH = 3

comptime EIGSH_NORMAL = 0
comptime EIGSH_BUCKLING = 1
comptime EIGSH_CAYLEY = 2


struct EigsAsk(Movable):
    """What the three functions are asked, admitted (spectral/sparse_linalg_fn_entry.mojo)."""
    var address: Int  # A as the caller gave it, with its dtype word
    var dtype: Int
    var k: Int
    var which: Int
    var ncv: Int
    var maxiter: Int
    var tol: Float32
    var seed: UInt64
    var v0: List[Float32]  # empty: the fixed start
    var vectors: Bool
    var side: Int  # svds: SVDS_BOTH, or the one side wanted
    var shifted: Bool  # sigma given
    var sigma: Float32
    var mode: Int  # eigsh: EIGSH_*
    var m: Int  # M as the caller gave it (0: none), with its dtype word
    var m_dtype: Int
    # Minv and OPinv likewise (lane w844; spectral/sparse_pencil_run.mojo)
    var minv: Int
    var minv_dtype: Int
    var opinv: Int
    var opinv_dtype: Int
    var sigma_im: Float32  # eigs' complex sigma, and OPpart 'i'
    var imaginary: Bool
    var laid: Bool  # A is a linear operator's matrix made here (lane w1188): the answers come home wherever it lies

    def __init__(out self):
        self.laid = False
        self.side = SVDS_BOTH
        self.shifted = False
        self.sigma = Float32(0.0)
        self.mode = EIGSH_NORMAL
        self.m = 0
        self.m_dtype = 0
        self.minv = 0
        self.minv_dtype = 0
        self.opinv = 0
        self.opinv_dtype = 0
        self.sigma_im = Float32(0.0)
        self.imaginary = False
        self.address = 0
        self.dtype = 0
        self.k = 0
        self.which = 0
        self.ncv = 0
        self.maxiter = 0
        self.tol = Float32(0.0)
        self.seed = UInt64(0)
        self.v0 = List[Float32]()
        self.vectors = False


def _bound(tol: Float32, k: Int) -> Float32:
    return max(tol, tf_mul(EIGS_ATTAIN, tf_sqrt(Float32(k))))


def _no_convergence(who: String, status: LanczosStatus) -> Error:
    """SciPy's ArpackNoConvergence (a RuntimeError) in its words; its attributes, the pairs that did converge, are not
    returned: the stopping test here is on the wanted pairs together."""
    return Error("ArpackNoConvergence: ARPACK error -1: No convergence (" + String(status.restarts) + " iterations): "
        + "mojolearn.sparse.linalg." + who + " returns no pair (residual " + String(status.residual)
        + " of a matrix scaled to norm 1); raise maxiter or ncv, or pass a larger tol")


def _scaled_back(values: List[Float32], k: Int, dst: Int):
    var p = F32Ptr(unsafe_from_address=dst)
    for i in range(len(values)):  # small-loop(the answered eigenvalues)
        p.unsafe_store(i, tf_ldexp(values[i], -k))


def _kit_words(mut kit: LinKit, m: Int, dst: Int) raises:
    """Kit matrix m's words at host address dst."""
    var count = kit.n(m)
    var src = kit.ptr(m)
    unsafe_memcpy(dest=F32P(unsafe_from_address=dst), src=src, count=count)


def _index_row(mut kit: LinKit, columns: List[Int]) raises -> Int:
    var row = kit.zeros(1, len(columns))
    var p = kit.ptr(row)
    for i in range(len(columns)):  # driver-loop: over the wanted columns
        p[unsafe_offset=i] = Float32(columns[i])
    return row


def _rows_host(mut kit: LinKit, a: KrylovCsr, k: Int, ncv: Int, restarts: Int, tol: Float32, which: Int, v0: List[Float32],
               seed: UInt64, mut values: List[Float32], mut held: List[Float32], mut rows: Int) raises -> LanczosStatus:
    """The Lanczos' k pairs of the symmetric a (n x n, k + 1 < ncv < n) on the host: `values` ascending, `rows` the kit's
    k x n matrix of their vectors, whose words `held` keeps past the kit's last read."""
    var n = a.rows
    var steps = ncv + restarts * (ncv - k)
    var matrix = HostLaplacian[DType.float32](n)
    matrix.indptr = List[Int32](capacity=n + 1)
    matrix.cols = List[Int32](capacity=max(a.entries, 1))
    matrix.vals = List[Float32](capacity=max(a.entries, 1))
    matrix.indptr.extend(fn_lent[DType.int32](a.offsets, n + 1))
    matrix.cols.extend(fn_lent[DType.int32](a.columns, a.entries))
    matrix.vals.extend(fn_lent[DType.float32](a.values, a.entries))
    var result = OracleResult[DType.float32]()
    var start = v0.copy() if len(v0) > 0 else lanczos_v0(seed, n)
    host_lanczos_smallest[DType.float32](matrix, k, steps, ncv, tol, which, start, result, List[Float32]())
    var status = LanczosStatus(restarts=result.restarts, iterations=steps, converged=result.converged,
                               residual=result.restart_res[len(result.restart_res) - 1])
    values = result.ritz.copy()
    swap(held, result.ritz_vectors)
    rows = kit.borrow(Int(held.unsafe_ptr()), k, n)
    return status^


def _rows_device(mut kit: LinKit, ctx: DeviceContext, mut matrix: DeviceCoo, k: Int, ncv: Int, restarts: Int, tol: Float32,
                 which: Int, v0: List[Float32], seed: UInt64, mut values: List[Float32],
                 mut rows: Int) raises -> LanczosStatus:
    """`_rows_host` on the device: the vectors go from the solver's buffer into the kit's pool, one device copy."""
    var n = matrix.n
    var steps = ncv + restarts * (ncv - k)
    var status = LanczosStatus.empty()
    var trace = IdentityTrace()
    var found = ctx.enqueue_create_buffer[DType.float32](k * n)
    var no_rows = List[Float32]()
    _ = lanczos_smallest_dev(ctx, matrix, k, steps, ncv, tol, which, values, no_rows, v0, seed, len(v0) == 0, found, True,
                             trace, status)
    rows = kit.lend(Int(found.unsafe_ptr()), k, n)  # (waits: the solver's buffer may go)
    _ = found^
    return status^


def _block_host(mut kit: LinKit, a: KrylovCsr, k: Int, maxiter: Int, tol: Float32, start: List[Float32], seed: UInt64,
                mut values: List[Float32], mut held: List[Float32], mut rows: Int) raises -> LanczosStatus:
    """The LOBPCG's k largest pairs of the symmetric a of norm at most 1 (n >= 5 k + 1), as `_rows_host`. `start` (n
    words, or empty) is the last vector of the fixed start's block, the place a known vector takes (spectral/lobpcg.mojo
    LOB_CELL_START_NULL)."""
    var n = a.rows
    var ops = LobpcgHostOps(n, a.entries, a.offsets, a.columns, a.values, start, 3 * (k + 1))
    var status = lobpcg_largest(ops, n, k, tol, seed, len(start) > 0, values, maxiter)
    held = List[Float32](capacity=k * n)
    # the wanted vectors are the last k rows of S (spectral/lobpcg.mojo)
    held.extend(Span(ops.buffers[LOB_S])[(2 * k + 3) * n : (3 * k + 3) * n])
    _ = ops^
    rows = kit.borrow(Int(held.unsafe_ptr()), k, n)
    return status^


def _block_device(mut kit: LinKit, ctx: DeviceContext, mut matrix: DeviceCoo, k: Int, maxiter: Int, tol: Float32,
                  start: List[Float32], seed: UInt64, mut values: List[Float32], mut rows: Int) raises -> LanczosStatus:
    """`_block_host` on the device."""
    var n = matrix.n
    var known = upload_f32(ctx, start)
    var found = ctx.enqueue_create_buffer[DType.float32](k * n)
    var status = lobpcg_eigenpairs_device(ctx, matrix, k, tol, seed, len(start) > 0, known, values, found, maxiter)
    rows = kit.lend(Int(found.unsafe_ptr()), k, n)  # (waits)
    _ = found^
    _ = known^
    return status^


def _shifted_columns(all: List[Float32], k: Int, ask: EigsAsk) raises -> List[Int]:
    """The indices, ascending, of the k of the ascending eigenvalues `all` that `which` asks for among SciPy's shifted
    ones: 1 / (w - sigma), or with `mode` w / (w - sigma) = 1 + sigma / (w - sigma), or (w + sigma) / (w - sigma)
    = 1 + 2 sigma / (w - sigma). 1 / (w - sigma) falls from 0 to -inf up to sigma and from inf to 0 after it, so its
    ascending order is the eigenvalues below sigma from the nearest down, then those above it from the largest down."""
    var n = len(all)
    var below = 0
    while below < n and all[below] < ask.sigma:  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
        below += 1
    var weight = Float32(0.0)
    if ask.mode == EIGSH_BUCKLING:
        weight = ask.sigma
    elif ask.mode == EIGSH_CAYLEY:
        weight = tf_mul(Float32(2.0), ask.sigma)
    var places = List[Int](capacity=n)
    var keys = List[Float32](capacity=n)
    for i in range(n):  # small-loop(the eigenvalues of a dense matrix)
        var t = i if weight >= Float32(0.0) else n - 1 - i
        var place = below - 1 - t if t < below else n - 1 - (t - below)
        var gap = tf_sub(all[place], ask.sigma)
        var key = tf_div(Float32(1.0), gap) if gap != Float32(0.0) else KRY_HUGE
        if ask.mode != EIGSH_NORMAL:
            key = tf_fma(weight, key, Float32(1.0))
        places.append(place)
        keys.append(key)
    var split = lanczos_which_split[DType.float32](keys, n, k, ask.which)
    var columns = List[Int]()
    for c in range(k):  # small-loop(the wanted pairs, by insertion: the eigenvalues ascending)
        columns.append(places[c if c < split[0] else split[1] + c])
        var j = c
        while j > 0 and columns[j] < columns[j - 1]:
            columns.swap_elements(j, j - 1)
            j -= 1
    return columns^


def dense_operand[DEVICE: Bool](mut kit: LinKit, address: Int, dtype: Int, rows: Int, cols: Int, who: String,
                                mut held: List[Float32]) raises -> Int:
    """A matrix argument as a dense rows x cols matrix of the kit: a dense array where it lies, a sparse one whose values lie on
    the device laid out there, or a host one, whose words `held` keeps past the kit's last read."""
    comptime if DEVICE:
        if operand_there(address, dtype):
            if (dtype & SPARSE_LAYOUT_BIT) == 0:
                return kit.lend(address, rows, cols)
            var given = lent_csr(address, dtype, rows, cols, who)
            var words = lent_dense(given)
            var made = kit.lend(Int(words.unsafe_ptr()), rows, cols)  # (waits: both may go)
            _ = words^
            _ = given^
            return made
    return kit.borrow(sparse_dense_words(address, dtype, rows, cols, who, held), rows, cols)


def kit_answer(mut kit: LinKit, m: Int, dst: Int, there: Bool) raises:
    """Kit matrix m as the answer at `dst`: device words, published (`there`), or host words."""
    if there:
        kit.land(m, dst)
    else:
        _kit_words(kit, m, dst)


def _answer_columns(mut kit: LinKit, n: Int, all: List[Float32], v: Int, columns: List[Int], ask: EigsAsk,
                    mut answers: LentAnswers, mut fields: FnResult) raises:
    """The fields w and v of a dense eigensolve: the eigenvalues `all` and the columns of the kit's v that `columns` names."""
    var k = ask.k
    var wp = F32Ptr(unsafe_from_address=fields.alloc(0, [k]))
    for c in range(k):  # small-loop(the wanted pairs)
        wp.unsafe_store(c, all[columns[c]])
    if ask.vectors:
        var index = _index_row(kit, columns)
        var taken = kit.take_cols_m(v, index, k)
        var signs = kit.absmax_signs(taken, True)
        var signed = kit.ew(OP_MUL, taken, signs)
        kit_answer(kit, signed, answers.alloc(fields, 1, [n, k]), answers.there)


def eigsh_answer(mut kit: LinKit, n: Int, w: List[Float32], keys: List[Float32], v: Int, ask: EigsAsk, there: Bool,
                 mut fields: FnResult) raises:
    """(lane w844) The k pairs `ask.which` chooses by `keys`, the eigenvalues of what SciPy's iteration runs on, in the
    ascending order of `w`: the furthest out first, 'BE' from the two ends in turn, the high one first. there: the vectors
    stay on the device."""
    var taken = List[Bool](length=n, fill=False)
    var columns = List[Int](capacity=ask.k)
    for c in range(ask.k):  # small-loop(the wanted pairs)
        var by_size = ask.which == LANCZOS_LM or ask.which == LANCZOS_SM
        var low = ask.which == LANCZOS_SM or ask.which == LANCZOS_SA or (ask.which == LANCZOS_BE and c % 2 == 1)
        var best = -1
        for i in range(n):  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
            if taken[i]:
                continue
            var key = abs(keys[i]) if by_size else keys[i]
            var held = (abs(keys[best]) if by_size else keys[best]) if best >= 0 else Float32(0.0)
            if best < 0 or (key < held if low else key > held):
                best = i
        taken[best] = True
        columns.append(best)
        var j = c
        while j > 0 and w[columns[j]] < w[columns[j - 1]]:  # small-loop(the pairs kept, by insertion)
            columns.swap_elements(j, j - 1)
            j -= 1
    if not (abs(w[columns[0]]) < KRY_HUGE and abs(w[columns[ask.k - 1]]) < KRY_HUGE):
        raise Error("ValueError: mojolearn.sparse.linalg.eigsh: M is singular to float32: a wanted eigenvalue is infinite")
    var answers = LentAnswers(there)
    _answer_columns(kit, n, w, v, columns, ask, answers, fields)
    answers.give(fields)


def eigsh_run[DEVICE: Bool](mut kit: LinKit, n: Int, mut a: SolveMatrix[DEVICE], ask: EigsAsk, mut fields: FnResult) raises:
    """eigsh of the n x n A: the fields w (k, ascending: host numbers) and v (n x k, each column's largest entry positive; on
    the device where A was lent there)."""
    comptime who = "eigsh"
    var k = ask.k
    var norm = a.norm(who)
    var answers = LentAnswers(a.there() and not ask.laid)
    if ask.ncv >= n or ask.shifted:
        var held = List[Float32]()
        var v = 0
        var m = dense_operand[DEVICE](kit, ask.address, ask.dtype, n, n, who, held)
        var w = kit.eigh(m, 1, v)
        var all = List[Float32](capacity=n)
        all.extend(fn_lent[DType.float32](kit.addr(w), n))
        var split = lanczos_which_split[DType.float32](all, n, k, ask.which)
        var columns = List[Int]()
        for c in range(k):  # small-loop(the wanted pairs)
            columns.append(c if c < split[0] else split[1] + c)
        if ask.shifted:
            columns = _shifted_columns(all, k, ask)
        _answer_columns(kit, n, all, v, columns, ask, answers, fields)
        answers.give(fields)
        _ = len(held)  # read through its address by the kit above
        return
    var e = sparse_unit_exponent(norm)
    a.scale(e)
    var unit = a.csr()
    var values = List[Float32]()
    var words = List[Float32]()  # a CPU library's vectors: a GPU's are the kit's
    var z = 0
    var status: LanczosStatus
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var matrix = lent_operand(ctx, unit)
        status = _rows_device(kit, ctx, matrix, k, ask.ncv, ask.maxiter, _bound(ask.tol, k), ask.which, ask.v0, ask.seed,
                              values, z)
        _ = matrix^
    else:
        status = _rows_host(kit, unit, k, ask.ncv, ask.maxiter, _bound(ask.tol, k), ask.which, ask.v0, ask.seed, values,
                            words, z)
    a.keep()  # read through its addresses above
    if not status.converged:
        raise _no_convergence(who, status)
    _scaled_back(values, e, fields.alloc(0, [k]))
    if ask.vectors:
        var signs = kit.absmax_signs(z, False)
        var signed = kit.ew(OP_MUL, z, signs)
        var columns = kit.transpose(signed)
        kit_answer(kit, columns, answers.alloc(fields, 1, [n, k]), answers.there)
        answers.give(fields)
    _ = len(words)  # read through its address by the kit above


def _eigs[O: KrylovOps](mut ops: O, n: Int, e: Int, ask: EigsAsk, mut held: LentAnswers, mut fields: FnResult) raises:
    var values = List[Float32]()
    # v is written into its field, which nobody receives when the solve is refused
    var vectors = KrylovWords(held.alloc(fields, 1, [n, ask.k]) if ask.vectors else 0, held.there)
    var status = eigs_solve(ops, n, ask.k, ask.ncv, ask.which, _bound(ask.tol, ask.k), ask.maxiter, ask.v0, ask.seed,
                            values, vectors)
    if not status.converged:
        raise _no_convergence(String("eigs"), status)
    _scaled_back(values, e, fields.alloc(0, [ask.k]))


def eigs_dense[DEVICE: Bool](n: Int, ask: EigsAsk, a: DenseWords[DEVICE], m: DenseWords[DEVICE], there: Bool,
                             mut fields: FnResult) raises:
    """eigs with a real sigma, M, Minv or OPinv: every eigenvalue of the matrix a (A, Minv A, or OPinv M), or of the pencil
    (a, m) when m holds one, by linalg.eig's body, then the k that `which` asks for, the furthest out first: of w, or with
    sigma of SciPy's 1 / (w - sigma). there: the caller lent A on the device, so the vectors stay there."""
    var solved = DenseEigen[DEVICE](n, a, m, ask.vectors)
    a.keep()  # read through their addresses above
    m.keep()
    var w = List[Float32]()
    swap(w, solved.w)
    var kind = ask.which // 2
    var keys = List[Float32](capacity=n)
    if ask.opinv != 0:
        # the eigenvalues nu = 1 / (w - sigma) of OPinv M, which `which` is about; w = sigma + conj(nu) / |nu|^2
        for i in range(n):  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
            var re = w[2 * i]
            var im = w[2 * i + 1]
            var size = kry_hypot(re, im)
            keys.append(size if kind == 0 else (re if kind == 1 else abs(im)))
            if size == Float32(0.0):
                w[2 * i] = bitcast[DType.float32](UInt32(0x7F800000))
            else:
                w[2 * i] = tf_fma(tf_div(re, size), tf_div(Float32(1.0), size), ask.sigma)
                w[2 * i + 1] = -tf_mul(tf_div(im, size), tf_div(Float32(1.0), size))
    for i in range(n if ask.opinv == 0 else 0):  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
        var re = tf_sub(w[2 * i], ask.sigma)  # (sigma is 0 without one)
        var im = abs(w[2 * i + 1])
        var size = kry_hypot(re, im)
        var key = size if kind == 0 else (re if kind == 1 else im)
        if ask.shifted:
            if size == Float32(0.0):
                key = KRY_HUGE if kind != 2 else Float32(0.0)
            elif kind == 0:
                key = tf_div(Float32(1.0), size)
            else:
                key = tf_div(tf_div(key, size), size)
        keys.append(key)
    eigs_answer(n, w, keys, solved.v, solved.width, ask, there, fields)


def eigs_answer[DEVICE: Bool](n: Int, w: List[Float32], keys: List[Float32], v: DenseWords[DEVICE], width: Int, ask: EigsAsk,
                              there: Bool, mut fields: FnResult) raises:
    """The k eigenvalues (pairs of words) that `ask.which` chooses by `keys`, the furthest out first, and their columns of v,
    whose numbers have `width` words; on the device when `there`."""
    var smallest = ask.which % 2 == 1
    var taken = List[Bool](length=n, fill=False)
    var values = F32Ptr(unsafe_from_address=fields.alloc(0, [ask.k]))
    var columns = List[Int32]()
    for c in range(ask.k):  # small-loop(the wanted eigenvalues; a complex pair has one key and stays together)
        var best = -1
        for i in range(n):
            if not taken[i] and (best < 0 or ((keys[i] < keys[best]) if smallest else (keys[i] > keys[best]))):
                best = i
        taken[best] = True
        columns.append(Int32(best))
        if not (abs(w[2 * best]) <= KRY_HUGE and abs(w[2 * best + 1]) <= KRY_HUGE):
            raise Error("ValueError: mojolearn.sparse.linalg.eigs: M is singular to float32: a wanted eigenvalue is "
                + "infinite")
        values.unsafe_store(2 * c, w[2 * best])
        values.unsafe_store(2 * c + 1, w[2 * best + 1])
    if not ask.vectors:
        return
    var answers = LentAnswers(there)
    take_columns(v, width, n, columns, answers.alloc(fields, 1, [n, ask.k]), there)
    answers.give(fields)
    v.keep()  # read through its address above


def eigs_run[DEVICE: Bool](n: Int, mut a: SolveMatrix[DEVICE], ask: EigsAsk, mut fields: FnResult) raises:
    """eigs of the n x n A alone: the fields w (k complex64: host numbers, which the small Schur form answers) and v (n x k
    complex64, on the device where A was lent there)."""
    var norm = a.norm(String("eigs"))
    var e = sparse_unit_exponent(norm)
    a.scale(e)
    var unit = a.csr()
    var held = LentAnswers(a.there())
    var sizes = eigs_sizes(n, ask.k, ask.ncv)
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var ops = KrylovDeviceOps(ctx, KrylovMatrices.of(unit), sizes, ask.ncv + 1)
        _eigs(ops, n, e, ask, held, fields)
        _ = ops^
    else:
        var ops = KrylovHostOps(KrylovMatrices.of(unit), sizes)
        _eigs(ops, n, e, ask, held, fields)
        _ = ops^
    held.give(fields)  # (the vectors' last launch was waited for)
    a.keep()  # read through its addresses above


def _block_product[O: KrylovOps](mut ops: O, a: KrylovCsr, k: Int) raises:
    """The k rows of buffer 2 are A times the k rows of buffer 1."""
    for c in range(k):  # driver-loop: over the block's vectors, one product each
        ops.apply[OF_A](2, c * a.rows, 1, c * a.cols)


def _augmented_rows[DEVICE: Bool](mut kit: LinKit, a: KrylovCsr, turned: KrylovCsr, e: Int, basis: Int, ask: EigsAsk,
                                  solver: Int, mut values: List[Float32], mut held: List[Float32],
                                  mut z: Int) raises -> LanczosStatus:
    """The k largest pairs of [[0, A], [A^T, 0]] 2^e by svds' iteration: their vectors the rows of the kit's z."""
    comptime who = "svds"
    var k = ask.k
    var status: LanczosStatus
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var both = lent_augmented(ctx, a, turned, e, who)
        if solver == SVDS_LOBPCG:
            status = _block_device(kit, ctx, both, k, ask.maxiter, _bound(ask.tol, k), ask.v0, ask.seed, values, z)
        else:
            status = _rows_device(kit, ctx, both, k, basis, ask.maxiter, _bound(ask.tol, k), LANCZOS_LA, ask.v0, ask.seed,
                                  values, z)
        _ = both^
    else:
        var both = sparse_augmented(a, turned, e, who)
        if solver == SVDS_LOBPCG:
            status = _block_host(kit, both.csr, k, ask.maxiter, _bound(ask.tol, k), ask.v0, ask.seed, values, held, z)
        else:
            status = _rows_host(kit, both.csr, k, basis, ask.maxiter, _bound(ask.tol, k), LANCZOS_LA, ask.v0, ask.seed,
                                values, held, z)
        _ = both^  # read through its addresses above
    return status^


def svds_basis(ask: EigsAsk) -> Int:
    """The vectors of the iteration on the augmented matrix: ncv vectors of A^T A span what 2 ncv of its do."""
    return max(2 * ask.ncv, ask.k + 2)


def svds_whole(m: Int, n: Int, ask: EigsAsk, solver: Int, smallest: Bool) -> Bool:
    """Whether svds of an m x n matrix is one dense factorization (module note THE DENSE ROUTE)."""
    return smallest or (svds_basis(ask) >= m + n if solver != SVDS_LOBPCG else lobpcg_direct(m + n, ask.k))


def svds_run[DEVICE: Bool](mut kit: LinKit, m: Int, n: Int, mut of: SolveMatrix[DEVICE], mut of_turned: SolveMatrix[DEVICE],
                           ask: EigsAsk, solver: Int, smallest: Bool, mut fields: FnResult, given: Int = 0) raises:
    """svds of the m x n `of`, `of_turned` its transpose: the fields u (m x k), s (k, ascending: host numbers) and vh (k x n);
    each column of u has its largest entry positive. u and vh are on the device where A was lent there. given: the vectors of
    the iteration, when they are made already (a linear operator's: spectral/sparse_shift_solve.mojo `operator_top_rows`)."""
    comptime who = "svds"
    var a = of.csr()
    var turned = of_turned.csr()
    var answers = LentAnswers(of.there() and not ask.laid)
    var p = min(m, n)
    var q = max(m, n)
    var k = ask.k
    var tall = n <= m
    var basis = svds_basis(ask)
    var norm = max(of.norm(who), of_turned.norm(who)) if given == 0 else Float32(1.0)
    var dense = given == 0 and (norm == Float32(0.0) or svds_whole(m, n, ask, solver, smallest))
    var held = List[Float32]()  # a CPU library's words, borrowed by the kit: the dense A or the vectors, and the product
    var product = List[Float32]()
    var s = 0
    var vt = 0
    var longer = 0  # the vectors of the longer side, q x k, and of the shorter, p x k
    var shorter = 0
    var columns = List[Int]()
    if dense:
        var matrix = dense_operand[DEVICE](kit, ask.address, ask.dtype, m, n, who, held)
        if not tall:
            matrix = kit.transpose(matrix)
        longer = lin_svd_tall_run(kit, matrix, False, _SVD_NULL_RTOL, s, vt)
        shorter = kit.transpose(vt)
        for c in range(k):  # small-loop(the wanted values, ascending)
            columns.append((p if smallest else k) - 1 - c)
    else:
        var e = sparse_unit_exponent(norm)
        var values = List[Float32]()
        var z = given
        var status = LanczosStatus.empty()
        if given != 0:
            status.converged = True
        else:
            status = _augmented_rows[DEVICE](kit, a, turned, e, basis, ask, solver, values, held, z)
        if not status.converged:
            if solver != SVDS_LOBPCG:
                raise _no_convergence(who, status)
            # SciPy's lobpcg returns the vectors in hand with a warning in these words (lane w844: was refused)
            fields.notice(1, "Exited at iteration " + String(status.iterations) + " with accuracies "
                + String(tf_ldexp(status.residual, -e)) + " not reaching the requested tolerance " + String(ask.tol) + ".")
        var first = m if tall else 0
        var half = kit.take_cols(z, first, first + p)
        var part = kit.transpose(half)
        var tau = 0
        var h = kit.geqrf(part, tau)
        var side = kit.orgqr(h, tau, k)
        var matrix = a.copy() if tall else turned.copy()
        var side_rows = kit.transpose(side)
        var thin_rows: Int
        var sizes: List[Int] = [KW_WORDS, k * p, k * q]
        comptime if DEVICE:
            var ops = KrylovDeviceOps(process_ctx[TD_CTX_SLOT](), KrylovMatrices.of(matrix), sizes, 0)
            kit.land(side_rows, ops.place(1, 0))
            _block_product(ops, matrix, k)
            thin_rows = kit.lend(ops.place(2, 0), k, q)  # (waits: the ops' buffers may go)
            _ = ops^
        else:
            product = List[Float32](unsafe_uninit_length=k * q)
            var ops = KrylovHostOps(KrylovMatrices.of(matrix), sizes)
            ops.put(1, kit.addr(side_rows), k * p)
            _block_product(ops, matrix, k)
            ops.fetch(2, k * q, Int(product.unsafe_ptr()))
            _ = ops^
            thin_rows = kit.borrow(Int(product.unsafe_ptr()), k, q)
        var thin = kit.transpose(thin_rows)
        longer = lin_svd_tall_run(kit, thin, False, _SVD_NULL_RTOL, s, vt)
        shorter = kit.mm(side, vt, tb=True)
        for c in range(k):  # small-loop(the wanted values, ascending)
            columns.append(k - 1 - c)
    var index = _index_row(kit, columns)
    var wanted = kit.take_cols_m(s, index, k)
    if not ask.vectors:
        _kit_words(kit, wanted, fields.alloc(1, [k]))
    else:
        longer = kit.take_cols_m(longer, index, k)
        shorter = kit.take_cols_m(shorter, index, k)
        var left = longer if tall else shorter
        var right = shorter if tall else longer
        var signs = kit.absmax_signs(left, True)
        # one side alone (SciPy's 'u' or 'vh') has the signs and the bits it has beside the other
        if ask.side != SVDS_VH:
            var u = kit.ew(OP_MUL, left, signs)
            kit_answer(kit, u, answers.alloc(fields, 0, [m, k]), answers.there)
        _kit_words(kit, wanted, fields.alloc(1, [k]))
        if ask.side != SVDS_U:
            var signed = kit.ew(OP_MUL, right, signs)
            var vh = kit.transpose(signed)
            kit_answer(kit, vh, answers.alloc(fields, 2, [k, n]), answers.there)
        answers.give(fields)
    of.keep()  # read through their addresses above
    of_turned.keep()
    _ = len(held)  # likewise, by the kit
    _ = len(product)
