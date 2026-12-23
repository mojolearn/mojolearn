# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KRYLOV SOLVERS, THE ONE BODY OF BOTH COLUMNS (lane w740, 2026-12-23): sparse.linalg's cg, bicgstab, gmres, minres,
lsqr and lsmr, each SciPy 1.18's algorithm of that name (scipy/sparse/linalg/_isolve), and eigs, the Krylov-Schur form of
ARPACK's restarted Arnoldi iteration (G. W. Stewart, SIAM J. Matrix Anal. Appl. 23 (2001) 601,
doi:10.1137/S0895479800371529).

A solver here is a driver: the vectors and every operation on them belong to a `KrylovOps`, KrylovHostOps
(spectral/host/krylov_host.mojo, the host's cores) or KrylovDeviceOps (spectral/krylov_device.mojo, one launch an
operation). The operations are the library's one sparse matrix-vector product in the order of spectral/spmv_order.mojo,
the identity profile's matrix product (gemm/contract.mojo; a dot product is its 1 x 1 case, one fixed tree over the
elements) and the cells and scalar steps of spectral/krylov_cells.mojo, so the two columns hold the same bits.

ONE READ AN ITERATION. The scalars of an iteration stay with the vectors (the buffer W): a dot product lands there, a
step computes on it, a cell reads its coefficient from it. The host reads the first words of W once an iteration, for the
stopping test: the one wait. eigs reads once a sweep of its basis.

THE PRECONDITIONER is applied as SciPy applies M, the approximate inverse of A: here the inverse of A's diagonal
(Jacobi), or none; without one no vector is copied for it.

WHERE THIS DIFFERS FROM SCIPY'S TEXT, each because its number is float64's or depends on the scale of the data: the
breakdown bounds of bicgstab and the smallest gamma of minres are relative (spectral/krylov_cells.mojo says where); a
residual norm equal to its bound counts as converged (SciPy's documentation; its cg and bicgstab ask for less); minres'
start takes the shift into its residual; the Gram-Schmidt of gmres is the classical one, made twice, which is as
orthogonal as the modified one and is two matrix products instead of j dot products one after another.

The iterations are serial by nature (each is made from the one before); each operation is parallel. State: none."""
from gemm.contract import OP_NN, OP_NT, OP_TN
from decomposition.schur_order_cells import SO_KEYED, so_block, so_key
from spectral.impl.sparse.solver.lanczos_types import LanczosStatus
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_mul, tf_sqrt
from x_decomp.lanczos_step import LZ_BREAK_SALT
from spectral.krylov_cells import (
    KRY_EPS, KRY_HUGE, KW_WORDS,
    KW_STATE, KW_RR, KW_RHO, KW_PQ, KW_ALPHA, KW_BETA, KW_OMEGA, KW_RV, KW_SS, KW_TS, KW_TT, KW_ATOL, KW_BB, KW_START,
    KW_FLAGS,
    MR_STATE, MR_BETA2, MR_ALFA, MR_XX, MR_S, MR_SHIFT, MR_RATIO, MR_OLDEPS, MR_DELTA, MR_PHI, MR_RTOL, MR_LIMIT, MR_BAD,
    BD_STATE, BD_BB, BD_AA, BD_XX, BD_BETA, BD_ALFA, BD_IB, BD_IA, BD_DAMP, BD_NORMB, BD_ATOL, BD_BTOL, BD_CTOL, BD_LIMIT,
    LQ_T1, LQ_T2, LQ_IRHO, LQ_ARNORM, LM_C1, LM_C2, LM_C3, LM_NORMAR,
    GA_STATE, GA_H0, GA_H1, GA_INV, GA_LD, GA_RR, GA_BB, GA_MB, GA_T,
    KC_COPY, KC_MUL, KC_ADD, KC_SUB, KC_LESS, KC_SCALE, KC_AXPY, KC_AXMY, KC_XPBY, KC_XMBY, KC_KEEP, KC_BI_P, KC_TWO,
    KC_MR_Y, KC_MR_W, KC_SQUARE, KC_ZERO_FLAG, KC_RECIP,
    KS_CG_BETA, KS_CG_BETA_PLAIN, KS_CG_ALPHA, KS_BI_BETA, KS_BI_ALPHA, KS_BI_HALF, KS_BI_OMEGA, KS_BI_DONE,
    KS_MR_BEGIN, KS_MR_ALFA, KS_MR_ROTATE, KS_MR_TEST, KS_BD_BETA, KS_BD_ALFA, KS_LQ_BEGIN, KS_LQ_ROTATE,
    KS_LM_BEGIN, KS_LM_ROTATE, KS_LM_TEST, KS_GA_OPEN, KS_GA_SET, KS_GA_ADD, KS_GA_NEXT, KS_GM_START, KS_GM_ROTATE,
    KS_GM_SOLVE,
)

#: buffer 0 of every solve: the words W; buffer 1: the solution x
comptime KB_W = 0
comptime KB_X = 1


@fieldwise_init
struct KrylovCsr(Copyable, Movable):
    """A CSR matrix at three host addresses (int32 offsets and columns, float32 values), borrowed: the caller keeps it
    past the solve."""
    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: Int
    var columns: Int
    var values: Int


@fieldwise_init
struct KrylovAsk(Copyable, Movable):
    """What a solver is asked, admitted (spectral/sparse_linalg_fn_entry.mojo): the addresses of b and of x0 (0: zero),
    float32 words that outlive the solve, and the parameters."""
    var b: Int
    var x0: Int
    var rtol: Float32
    var atol: Float32
    var btol: Float32
    var conlim: Float32
    var damp: Float32
    var shift: Float32
    var maxiter: Int
    var restart: Int
    var jacobi: Bool
    var check: Bool
    var variance: Bool


trait KrylovOps:
    """The matrix A (rows x cols), the vectors of one solve and the operations on them (module note). A vector is a place
    `at` in a buffer; the buffers hold zeros on entry. Operations run in the order they are asked for."""

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        """W[slot] = the dot product of the first `count` elements of buffers a and b."""
        ...

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        """Buffer dst = op(a) op(b), m x n over k terms (gemm/contract.mojo); dst is neither a nor b."""
        ...

    def apply(mut self, turned: Bool, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        """dst = A src, or A^T src when `turned` (the ops were made with the transpose)."""
        ...

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int,
                                         b_at: Int) raises:
        """dst[dst_at + i] = kry_cell[CELL, S, T](W, ..., i), i < count."""
        ...

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        """kry_step[STEP] on W and the buffers a and b."""
        ...

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        """The fixed vector number `seed` (x_decomp/lanczos_step.mojo `lz_break_word`)."""
        ...

    def diagonal(mut self, dst: Int) raises:
        """The diagonal of A, repeated entries summed."""
        ...

    def read(mut self, mut words: List[Float32]) raises:
        """The first len(words) words of W, at one wait."""
        ...

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        """`count` words of the caller's at host address `src` into buffer dst; they may go when it returns."""
        ...

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        """The first `count` of `words` into buffer dst; they may go when it returns."""
        ...

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        """The first `count` words of buffer src to host address `dst`, at one wait."""
        ...

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        """The real Schur form h = z t z^T of a small n x n matrix (row major)."""
        ...

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        """decomposition/eig_general_run.mojo `ge_reorder`."""
        ...

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        """The eigenvalues (n pairs re, im) and unit right eigenvectors (n x n pairs, a column each) of a small
        matrix."""
        ...

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: Int) raises:
        """The n x k complex answer at host address `dst` from the rows of re and im (k x n each), each vector turned so
        that its entry of largest magnitude is real and positive."""
        ...


def _norm_word(x: Float32) -> Float32:
    """The square root of a sum of squares the host has read."""
    return tf_sqrt(x) if x > Float32(0.0) else x


def _left_range(who: String, of: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg." + who + ": the iteration left float32's range" + of)


def _jacobi[O: KrylovOps](mut ops: O, inverse: Int, spare: Int, slot: Int, n: Int) raises:
    """Buffer `inverse` = 1 / diag(A); W[slot] = the number of zeros on the diagonal (`spare` is written)."""
    ops.diagonal(inverse)
    ops.cells[KC_ZERO_FLAG, 0, 0](spare, 0, n, inverse, 0, inverse, 0)
    ops.dot(slot, spare, spare, n)
    ops.cells[KC_RECIP, 0, 0](inverse, 0, n, inverse, 0, inverse, 0)


def _jacobi_check(who: String, zeros: Float32) raises:
    if zeros != Float32(0.0):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": M='jacobi' divides by A's diagonal, which has "
            + "a zero or no entry in some row; pass M=None")


def _residual_start[O: KrylovOps](mut ops: O, ask: KrylovAsk, r: Int, spare: Int, rows: Int, cols: Int) raises:
    """r = b - A x0, x = x0 (0 without one: r is b)."""
    ops.put(r, ask.b, rows)
    if ask.x0 != 0:
        ops.put(KB_X, ask.x0, cols)
        ops.apply(False, spare, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](r, 0, rows, spare, 0, spare, 0)


# ---------------------------------------------------------------- cg and bicgstab

comptime CG_R = 2
comptime CG_P = 3
comptime CG_Q = 4
comptime CG_Z = 5
comptime CG_D = 6


def cg_sizes(n: Int, jacobi: Bool) -> List[Int]:
    var extra = n if jacobi else 1
    var sizes: List[Int] = [KW_WORDS, n, n, n, n, extra, extra]
    return sizes^


def cg_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.cg: x in buffer 1; answers SciPy's info."""
    comptime who = "cg"
    _residual_start(ops, ask, CG_R, CG_Q, n, n)
    ops.dot(KW_RR, CG_R, CG_R, n)
    # norm(b): r is b without a start
    if ask.x0 != 0:
        ops.put(CG_P, ask.b, n)
        ops.dot(KW_BB, CG_P, CG_P, n)
        ops.cells[KC_SUB, 0, 0](CG_P, 0, n, CG_P, 0, CG_P, 0)
    if ask.jacobi:
        _jacobi(ops, CG_D, CG_Z, KW_FLAGS, n)
    var words = List[Float32](length=KW_FLAGS + 1, fill=Float32(0.0))
    ops.read(words)
    if ask.jacobi:
        _jacobi_check(who, words[KW_FLAGS])
    var rnorm = _norm_word(words[KW_RR])
    var bnorm = _norm_word(words[KW_BB]) if ask.x0 != 0 else rnorm
    if bnorm == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
        return 0
    var bound = max(ask.atol, tf_mul(ask.rtol, bnorm))
    var small = List[Float32](length=KW_RR + 1, fill=Float32(0.0))
    var z = CG_Z if ask.jacobi else CG_R
    for iteration in range(ask.maxiter):  # driver-loop: over the iterations, each made from the one before
        if rnorm <= bound:
            return 0
        if ask.jacobi:
            ops.cells[KC_MUL, 0, 0](CG_Z, 0, n, CG_R, 0, CG_D, 0)
            ops.dot(KW_RHO, CG_R, CG_Z, n)
            ops.step[KS_CG_BETA](KB_W, KB_W, iteration)
        else:
            ops.step[KS_CG_BETA_PLAIN](KB_W, KB_W, iteration)
        ops.cells[KC_XPBY, KW_BETA, 0](CG_P, 0, n, z, 0, z, 0)
        ops.apply(False, CG_Q, 0, CG_P, 0)
        ops.dot(KW_PQ, CG_P, CG_Q, n)
        ops.step[KS_CG_ALPHA](KB_W, KB_W, iteration)
        ops.cells[KC_AXPY, KW_ALPHA, 0](KB_X, 0, n, CG_P, 0, CG_P, 0)
        ops.cells[KC_AXMY, KW_ALPHA, 0](CG_R, 0, n, CG_Q, 0, CG_Q, 0)
        ops.dot(KW_RR, CG_R, CG_R, n)
        ops.read(small)
        if not (small[KW_RR] <= KRY_HUGE):
            raise _left_range(who, String(" at iteration ") + String(iteration + 1)
                + "; the method needs a symmetric positive definite A")
        rnorm = _norm_word(small[KW_RR])
    return 0 if rnorm <= bound else ask.maxiter


comptime BI_R = 2
comptime BI_P = 3
comptime BI_V = 4
comptime BI_T = 5
comptime BI_START = 6
comptime BI_PHAT = 7
comptime BI_SHAT = 8
comptime BI_D = 9


def bicgstab_sizes(n: Int, jacobi: Bool) -> List[Int]:
    var extra = n if jacobi else 1
    var sizes: List[Int] = [KW_WORDS, n, n, n, n, n, n, extra, extra, extra]
    return sizes^


def bicgstab_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.bicgstab: x in buffer 1; answers SciPy's info (-10, -11 its breakdowns). r and s are one
    vector, as SciPy's are up to the half step. A step that ends the solve sets alpha or omega to 0, so what is queued
    after it leaves x and r as they are."""
    comptime who = "bicgstab"
    _residual_start(ops, ask, BI_R, BI_T, n, n)
    ops.dot(KW_RR, BI_R, BI_R, n)
    if ask.x0 != 0:
        ops.put(BI_START, ask.b, n)
        ops.dot(KW_BB, BI_START, BI_START, n)
    if ask.jacobi:
        _jacobi(ops, BI_D, BI_PHAT, KW_FLAGS, n)
    ops.cells[KC_COPY, 0, 0](BI_START, 0, n, BI_R, 0, BI_R, 0)
    ops.dot(KW_START, BI_START, BI_START, n)
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    ops.read(words)
    if ask.jacobi:
        _jacobi_check(who, words[KW_FLAGS])
    var rnorm = _norm_word(words[KW_RR])
    var bnorm = _norm_word(words[KW_BB]) if ask.x0 != 0 else rnorm
    if bnorm == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
        return 0
    var bound = max(ask.atol, tf_mul(ask.rtol, bnorm))
    if rnorm <= bound:
        return 0
    words[KW_ATOL] = bound
    ops.load(KB_W, words, KW_WORDS)
    var phat = BI_PHAT if ask.jacobi else BI_P
    var shat = BI_SHAT if ask.jacobi else BI_R
    var small = List[Float32](length=1, fill=Float32(0.0))
    for iteration in range(ask.maxiter):  # driver-loop: over the iterations, each made from the one before
        ops.dot(KW_RHO, BI_START, BI_R, n)
        ops.step[KS_BI_BETA](KB_W, KB_W, iteration)
        ops.cells[KC_BI_P, KW_BETA, KW_OMEGA](BI_P, 0, n, BI_R, 0, BI_V, 0)
        if ask.jacobi:
            ops.cells[KC_MUL, 0, 0](BI_PHAT, 0, n, BI_P, 0, BI_D, 0)
        ops.apply(False, BI_V, 0, phat, 0)
        ops.dot(KW_RV, BI_START, BI_V, n)
        ops.step[KS_BI_ALPHA](KB_W, KB_W, iteration)
        ops.cells[KC_AXMY, KW_ALPHA, 0](BI_R, 0, n, BI_V, 0, BI_V, 0)
        ops.dot(KW_SS, BI_R, BI_R, n)
        ops.step[KS_BI_HALF](KB_W, KB_W, iteration)
        if ask.jacobi:
            ops.cells[KC_MUL, 0, 0](BI_SHAT, 0, n, BI_R, 0, BI_D, 0)
        ops.apply(False, BI_T, 0, shat, 0)
        ops.dot(KW_TS, BI_T, BI_R, n)
        ops.dot(KW_TT, BI_T, BI_T, n)
        ops.step[KS_BI_OMEGA](KB_W, KB_W, iteration)
        ops.cells[KC_TWO, KW_ALPHA, KW_OMEGA](KB_X, 0, n, phat, 0, shat, 0)
        ops.cells[KC_AXMY, KW_OMEGA, 0](BI_R, 0, n, BI_T, 0, BI_T, 0)
        ops.dot(KW_RR, BI_R, BI_R, n)
        ops.step[KS_BI_DONE](KB_W, KB_W, iteration)
        ops.read(small)
        var state = Int(small[KW_STATE])
        if state == 2:
            raise _left_range(who, String(" at iteration ") + String(iteration + 1))
        if state != 0:
            return 0 if state == 1 else state
    return ask.maxiter


# ---------------------------------------------------------------- minres

comptime MB_Y = 2
comptime MB_V = 3
comptime MB_R1 = 4
comptime MB_R2 = 5
comptime MB_NEXT = 6
comptime MB_WA = 7
comptime MB_WB = 8
comptime MB_D = 9


def minres_sizes(n: Int, jacobi: Bool) -> List[Int]:
    var extra = n if jacobi else 1
    var sizes: List[Int] = [KW_WORDS, n, extra, n, n, n, n, n, n, extra]
    return sizes^


def minres_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.minres for (A - shift I) x = b: x in buffer 1; answers SciPy's info."""
    comptime who = "minres"
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    words[MR_SHIFT] = ask.shift
    words[MR_RTOL] = ask.rtol
    words[MR_LIMIT] = Float32(ask.maxiter)
    ops.load(KB_W, words, KW_WORDS)
    # the last residual vector r2, the one before it r1 (zeros, with a coefficient of 0 at the first step)
    var r1 = MB_R1
    var r2 = MB_R2
    var spare = MB_NEXT
    ops.put(r2, ask.b, n)
    ops.dot(MR_XX, r2, r2, n)  # norm(b)^2, read below
    if ask.x0 != 0:
        ops.put(KB_X, ask.x0, n)
        ops.apply(False, spare, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](r2, 0, n, spare, 0, spare, 0)
        ops.cells[KC_AXPY, MR_SHIFT, 0](r2, 0, n, KB_X, 0, KB_X, 0)
    if ask.jacobi:
        _jacobi(ops, MB_D, MB_Y, MR_ALFA, n)
        ops.cells[KC_MUL, 0, 0](MB_Y, 0, n, r2, 0, MB_D, 0)
    var y = MB_Y if ask.jacobi else r2
    ops.dot(MR_BETA2, r2, y, n)
    ops.read(words)
    if ask.jacobi:
        _jacobi_check(who, words[MR_ALFA])
    var square = words[MR_BETA2]
    if square != square:
        raise _left_range(who, String(" at its start"))
    if square < Float32(0.0):
        raise Error("ValueError: indefinite preconditioner")
    if square == Float32(0.0):
        return 0
    if words[MR_XX] == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
        return 0
    if ask.check:
        # SciPy's test of A: (A y) . (A y) = y . (A A y) for a symmetric A, to the cube root of eps
        ops.apply(False, MB_V, 0, y, 0)
        ops.apply(False, spare, 0, MB_V, 0)
        ops.dot(MR_XX, MB_V, MB_V, n)
        ops.dot(MR_ALFA, y, spare, n)
        ops.read(words)
        var gap = abs(tf_add(words[MR_XX], -words[MR_ALFA]))
        if gap > tf_mul(words[MR_XX], Float32(0.004921566601151848)):
            raise Error("ValueError: non-symmetric matrix")
    var last = MB_WA
    var before = MB_WB
    var small = List[Float32](length=1, fill=Float32(0.0))
    var info = ask.maxiter
    for itn in range(1, ask.maxiter + 1):  # driver-loop: over the iterations, each made from the one before
        ops.step[KS_MR_BEGIN](KB_W, KB_W, itn)
        ops.cells[KC_SCALE, MR_S, 0](MB_V, 0, n, y, 0, y, 0)
        ops.apply(False, spare, 0, MB_V, 0)
        ops.cells[KC_MR_Y, MR_SHIFT, MR_RATIO](spare, 0, n, MB_V, 0, r1, 0)
        ops.dot(MR_ALFA, MB_V, spare, n)
        ops.step[KS_MR_ALFA](KB_W, KB_W, itn)
        ops.cells[KC_AXMY, MR_RATIO, 0](spare, 0, n, r2, 0, r2, 0)
        var freed = r1
        r1 = r2
        r2 = spare
        spare = freed
        if ask.jacobi:
            ops.cells[KC_MUL, 0, 0](MB_Y, 0, n, r2, 0, MB_D, 0)
        else:
            y = r2
        ops.dot(MR_BETA2, r2, y, n)
        ops.step[KS_MR_ROTATE](KB_W, KB_W, itn)
        ops.cells[KC_MR_W, MR_OLDEPS, MR_DELTA](before, 0, n, MB_V, 0, last, 0)
        var newest = before
        before = last
        last = newest
        ops.cells[KC_AXPY, MR_PHI, 0](KB_X, 0, n, last, 0, last, 0)
        ops.dot(MR_XX, KB_X, KB_X, n)
        ops.step[KS_MR_TEST](KB_W, KB_W, itn)
        ops.read(small)
        var state = small[MR_STATE]
        if state == MR_BAD:
            raise Error("ValueError: non-symmetric matrix (or, with M='jacobi', a diagonal that is not positive; or an "
                + "iteration that left float32's range, at iteration " + String(itn) + ")")
        if state != Float32(0.0):
            info = ask.maxiter if state == Float32(6.0) else 0
            break
    return info


# ---------------------------------------------------------------- lsqr and lsmr

comptime LS_U = 2
comptime LS_V = 3
comptime LS_AV = 4
comptime LS_ATU = 5
comptime LS_W = 6  # lsqr: w; lsmr: h
comptime LS_EXTRA = 7  # lsqr: the variances; lsmr: hbar


def least_squares_sizes(rows: Int, cols: Int, extra: Bool) -> List[Int]:
    var sizes: List[Int] = [KW_WORDS, cols, rows, cols, rows, cols, cols, cols if extra else 1]
    return sizes^


def _bidiagonal_start[O: KrylovOps](mut ops: O, rows: Int, cols: Int, ask: KrylovAsk) raises:
    """W's parameters, x, beta u = b - A x, alfa v = A^T u."""
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    words[BD_DAMP] = ask.damp
    words[BD_ATOL] = ask.atol
    words[BD_BTOL] = ask.btol
    words[BD_CTOL] = tf_div(Float32(1.0), ask.conlim) if ask.conlim > Float32(0.0) else Float32(0.0)
    words[BD_LIMIT] = Float32(ask.maxiter)
    ops.load(KB_W, words, KW_WORDS)
    ops.put(LS_U, ask.b, rows)
    ops.dot(BD_NORMB, LS_U, LS_U, rows)
    if ask.x0 != 0:
        ops.put(KB_X, ask.x0, cols)
        ops.apply(False, LS_AV, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](LS_U, 0, rows, LS_AV, 0, LS_AV, 0)
    ops.dot(BD_BB, LS_U, LS_U, rows)
    ops.step[KS_BD_BETA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IB, 0](LS_U, 0, rows, LS_U, 0, LS_U, 0)
    ops.apply(True, LS_V, 0, LS_U, 0)
    ops.dot(BD_AA, LS_V, LS_V, cols)
    ops.step[KS_BD_ALFA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IA, 0](LS_V, 0, cols, LS_V, 0, LS_V, 0)
    ops.cells[KC_COPY, 0, 0](LS_W, 0, cols, LS_V, 0, LS_V, 0)


def _bidiagonal_next[O: KrylovOps](mut ops: O, rows: Int, cols: Int) raises:
    """beta u = A v - alfa u, then alfa v = A^T u - beta v (a beta of 0 keeps v and alfa)."""
    ops.apply(False, LS_AV, 0, LS_V, 0)
    ops.cells[KC_XMBY, BD_ALFA, 0](LS_U, 0, rows, LS_AV, 0, LS_AV, 0)
    ops.dot(BD_BB, LS_U, LS_U, rows)
    ops.step[KS_BD_BETA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IB, 0](LS_U, 0, rows, LS_U, 0, LS_U, 0)
    ops.apply(True, LS_ATU, 0, LS_U, 0)
    ops.cells[KC_KEEP, BD_BETA, 0](LS_V, 0, cols, LS_ATU, 0, LS_ATU, 0)
    ops.dot(BD_AA, LS_V, LS_V, cols)
    ops.step[KS_BD_ALFA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IA, 0](LS_V, 0, cols, LS_V, 0, LS_V, 0)


def lsqr_solve[O: KrylovOps](mut ops: O, rows: Int, cols: Int, ask: KrylovAsk, mut words: List[Float32]) raises -> Int:
    """scipy.sparse.linalg.lsqr: x in buffer 1, the variances in buffer LS_EXTRA; `words` (KW_WORDS) W as the solve left
    it, the scalars of SciPy's answer among them; answers the iterations made."""
    comptime who = "lsqr"
    _bidiagonal_start(ops, rows, cols, ask)
    ops.step[KS_LQ_BEGIN](KB_W, KB_W, 0)
    ops.read(words)
    if not (words[LQ_ARNORM] <= KRY_HUGE):
        raise _left_range(who, String(" at its start"))
    if words[LQ_ARNORM] == Float32(0.0):
        return 0
    var small = List[Float32](length=1, fill=Float32(0.0))
    var itn = 0
    while itn < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        itn += 1
        _bidiagonal_next(ops, rows, cols)
        ops.dot(BD_XX, LS_W, LS_W, cols)
        ops.step[KS_LQ_ROTATE](KB_W, KB_W, itn)
        ops.cells[KC_AXPY, LQ_T1, 0](KB_X, 0, cols, LS_W, 0, LS_W, 0)
        if ask.variance:
            ops.cells[KC_SQUARE, LQ_IRHO, 0](LS_EXTRA, 0, cols, LS_W, 0, LS_W, 0)
        ops.cells[KC_XPBY, LQ_T2, 0](LS_W, 0, cols, LS_V, 0, LS_V, 0)
        ops.read(small)
        if small[BD_STATE] < Float32(0.0):
            raise _left_range(who, String(" at iteration ") + String(itn))
        if small[BD_STATE] != Float32(0.0):
            break
    ops.read(words)
    return itn


def lsmr_solve[O: KrylovOps](mut ops: O, rows: Int, cols: Int, ask: KrylovAsk, mut words: List[Float32]) raises -> Int:
    """scipy.sparse.linalg.lsmr, as `lsqr_solve`."""
    comptime who = "lsmr"
    _bidiagonal_start(ops, rows, cols, ask)
    ops.step[KS_LM_BEGIN](KB_W, KB_W, 0)
    ops.read(words)
    if not (words[LM_NORMAR] <= KRY_HUGE):
        raise _left_range(who, String(" at its start"))
    if words[LM_NORMAR] == Float32(0.0):
        return 0
    if words[BD_XX] != Float32(0.0):
        # b is zero: x is zero, whatever the start was
        ops.cells[KC_SUB, 0, 0](KB_X, 0, cols, KB_X, 0, KB_X, 0)
        return 0
    var small = List[Float32](length=1, fill=Float32(0.0))
    var itn = 0
    while itn < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        itn += 1
        _bidiagonal_next(ops, rows, cols)
        ops.step[KS_LM_ROTATE](KB_W, KB_W, itn)
        ops.cells[KC_XPBY, LM_C1, 0](LS_EXTRA, 0, cols, LS_W, 0, LS_W, 0)
        ops.cells[KC_AXPY, LM_C2, 0](KB_X, 0, cols, LS_EXTRA, 0, LS_EXTRA, 0)
        ops.cells[KC_XPBY, LM_C3, 0](LS_W, 0, cols, LS_V, 0, LS_V, 0)
        ops.dot(BD_XX, KB_X, KB_X, cols)
        ops.step[KS_LM_TEST](KB_W, KB_W, itn)
        ops.read(small)
        if small[BD_STATE] < Float32(0.0):
            raise _left_range(who, String(" at iteration ") + String(itn))
        if small[BD_STATE] != Float32(0.0):
            break
    ops.read(words)
    return itn


# ---------------------------------------------------------------- the Arnoldi basis of gmres and eigs

comptime AR_V = 2  # the basis, a row a vector
comptime AR_WV = 3  # A v, on its way to be the next vector
comptime AR_C = 4  # one pass's coefficients
comptime AR_T = 5  # V^T c
comptime AR_Q = 6  # the small array (spectral/krylov_cells.mojo)
comptime GM_R = 7
comptime GM_B = 8
comptime GM_Y = 9
comptime GM_D = 10
comptime EG_NEXT = 7  # the restart's basis
comptime EG_E = 8  # a small matrix on its way up
comptime EG_RE = 9
comptime EG_IM = 10


def _small_array_words(steps: Int) -> Int:
    return steps * (steps + 1) + 2 * steps + steps + 1


def _project_out[O: KrylovOps](mut ops: O, count: Int, n: Int) raises:
    """WV less its part in the span of the basis' first `count` vectors; the coefficients in C."""
    ops.product(AR_C, AR_V, AR_WV, count, 1, n, OP_NT)
    ops.product(AR_T, AR_V, AR_C, n, 1, count, OP_TN)
    ops.cells[KC_SUB, 0, 0](AR_WV, 0, n, AR_T, 0, AR_T, 0)


def _arnoldi_column[O: KrylovOps](mut ops: O, j: Int, n: Int, jacobi: Bool) raises:
    """WV = (M) A v_j orthogonalized twice against v_0 .. v_j, the coefficients of both passes in column j of the small
    array, the squared norms before and after in W."""
    ops.apply(False, AR_WV, 0, AR_V, j * n)
    if jacobi:
        ops.cells[KC_MUL, 0, 0](AR_WV, 0, n, AR_WV, 0, GM_D, 0)
    ops.dot(GA_H0, AR_WV, AR_WV, n)
    _project_out(ops, j + 1, n)
    ops.step[KS_GA_SET](AR_Q, AR_C, j)
    _project_out(ops, j + 1, n)
    ops.step[KS_GA_ADD](AR_Q, AR_C, j)
    ops.dot(GA_H1, AR_WV, AR_WV, n)


def gmres_sizes(n: Int, restart: Int, jacobi: Bool) -> List[Int]:
    var sizes: List[Int] = [
        KW_WORDS, n, (restart + 1) * n, n, restart + 1, n, _small_array_words(restart), n, n, restart + 1,
        n if jacobi else 1,
    ]
    return sizes^


def gmres_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.gmres (maxiter restart cycles of at most `restart` steps, the inner tolerance steered as SciPy
    steers it): x in buffer 1; answers SciPy's info."""
    comptime who = "gmres"
    var steps = ask.restart
    var words = List[Float32](length=GA_T + 1, fill=Float32(0.0))
    words[GA_LD] = Float32(steps + 1)
    ops.load(KB_W, words, GA_T + 1)
    ops.put(GM_B, ask.b, n)
    ops.dot(GA_BB, GM_B, GM_B, n)
    if ask.jacobi:
        _jacobi(ops, GM_D, AR_WV, GA_H0, n)
        ops.cells[KC_MUL, 0, 0](AR_WV, 0, n, GM_B, 0, GM_D, 0)
        ops.dot(GA_MB, AR_WV, AR_WV, n)
    if ask.x0 != 0:
        ops.put(KB_X, ask.x0, n)
        ops.apply(False, GM_R, 0, KB_X, 0)
        ops.cells[KC_LESS, 0, 0](GM_R, 0, n, GM_B, 0, GM_B, 0)
    else:
        ops.cells[KC_COPY, 0, 0](GM_R, 0, n, GM_B, 0, GM_B, 0)
    ops.dot(GA_RR, GM_R, GM_R, n)
    ops.read(words)
    if ask.jacobi:
        _jacobi_check(who, words[GA_H0])
    var bnorm = _norm_word(words[GA_BB])
    if bnorm == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
        return 0
    var mbnorm = _norm_word(words[GA_MB]) if ask.jacobi else bnorm
    var rnorm = _norm_word(words[GA_RR])
    var bound = max(ask.atol, tf_mul(ask.rtol, bnorm))
    if rnorm <= bound:
        return 0
    var one = Float32(1.0)
    var factor = one
    var inner_bound = tf_mul(mbnorm, min(factor, tf_div(bound, bnorm)))
    var small = List[Float32](length=1, fill=Float32(0.0))
    for cycle in range(ask.maxiter):  # driver-loop: over the restart cycles, each made from the one before
        if ask.jacobi:
            ops.cells[KC_MUL, 0, 0](AR_V, 0, n, GM_R, 0, GM_D, 0)
        else:
            ops.cells[KC_COPY, 0, 0](AR_V, 0, n, GM_R, 0, GM_R, 0)
        ops.dot(GA_T, AR_V, AR_V, n)
        ops.step[KS_GM_START](AR_Q, KB_W, 0)
        ops.cells[KC_SCALE, GA_INV, 0](AR_V, 0, n, AR_V, 0, AR_V, 0)
        var inner = Float32(0.0)
        var broke = False
        var columns = 0
        for j in range(steps):  # driver-loop: over the basis' vectors, each made from the one before
            _arnoldi_column(ops, j, n, ask.jacobi)
            ops.step[KS_GM_ROTATE](AR_Q, AR_C, j)
            ops.cells[KC_SCALE, GA_INV, 0](AR_V, (j + 1) * n, n, AR_WV, 0, AR_WV, 0)
            ops.read(small)
            columns = j + 1
            var state = small[GA_STATE]
            if not (state <= KRY_HUGE):
                raise _left_range(who, String(" in cycle ") + String(cycle + 1))
            broke = state < Float32(0.0)
            inner = Float32(0.0) if broke else state
            if inner <= inner_bound:
                break
        ops.step[KS_GM_SOLVE](AR_Q, GM_Y, columns)
        ops.product(AR_T, AR_V, GM_Y, n, 1, columns, OP_TN)
        ops.cells[KC_ADD, 0, 0](KB_X, 0, n, AR_T, 0, AR_T, 0)
        ops.apply(False, GM_R, 0, KB_X, 0)
        ops.cells[KC_LESS, 0, 0](GM_R, 0, n, GM_B, 0, GM_B, 0)
        ops.dot(GA_RR, GM_R, GM_R, n)
        ops.read(words)
        rnorm = _norm_word(words[GA_RR])
        if not (rnorm <= KRY_HUGE):
            raise _left_range(who, String(" in cycle ") + String(cycle + 1))
        if rnorm <= bound:
            return 0
        if broke:
            # an exact solution of the projected problem that misses the bound: no later cycle does better
            break
        if inner <= inner_bound:
            factor = max(KRY_EPS, tf_mul(Float32(0.25), factor))
        else:
            factor = min(one, tf_mul(Float32(1.5), factor))
        inner_bound = tf_mul(inner, min(factor, tf_div(bound, rnorm)))
    return ask.maxiter


# ---------------------------------------------------------------- eigs

#: which eigenvalues: the kind of the key (decomposition/schur_order_cells.mojo SO_KEYED) and whether the small ones
comptime EG_LM = 0
comptime EG_SM = 1
comptime EG_LR = 2
comptime EG_SR = 3
comptime EG_LI = 4
comptime EG_SI = 5


def eigs_sizes(n: Int, k: Int, ncv: Int) -> List[Int]:
    var sizes: List[Int] = [
        KW_WORDS, 1, (ncv + 1) * n, n, ncv + 1, n, _small_array_words(ncv), ncv * n, ncv * ncv, k * n, k * n,
    ]
    return sizes^


def _boundary(t: List[Float32], n: Int, count: Int) -> Int:
    """The first row at or after `count` where no 2 x 2 block of the Schur form t is cut."""
    if count > 0 and count < n and t[count * n + count - 1] != Float32(0.0):
        return count + 1
    return count


def _arnoldi_sweep[O: KrylovOps](mut ops: O, start: Int, ncv: Int, n: Int) raises:
    """Vectors start + 1 .. ncv of the basis and columns start .. ncv - 1 of the small array. A breakdown (A left v_j in
    the space of the basis) goes on with a fixed vector orthogonal to the basis and a zero below the diagonal, so an
    eigenvalue the start vector has no part of is found too; the steps queued after it are made again. One read, and one
    more for each breakdown."""
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = start
    while first < ncv:  # driver-loop: over the breakdowns of one sweep
        ops.step[KS_GA_OPEN](AR_Q, AR_C, 0)
        for j in range(first, ncv):  # driver-loop: over the basis' vectors, each made from the one before
            _arnoldi_column(ops, j, n, False)
            ops.step[KS_GA_NEXT](AR_Q, AR_C, j)
            ops.cells[KC_SCALE, GA_INV, 0](AR_V, (j + 1) * n, n, AR_WV, 0, AR_WV, 0)
        ops.read(small)
        var broke = Int(small[GA_STATE])
        if broke < 0 or broke >= ncv - 1:
            return
        ops.hashed(AR_WV, n, LZ_BREAK_SALT + UInt64(broke + 1))
        _project_out(ops, broke + 1, n)
        _project_out(ops, broke + 1, n)
        ops.dot(GA_T, AR_WV, AR_WV, n)
        ops.step[KS_GM_START](AR_Q, KB_W, 0)
        ops.cells[KC_SCALE, GA_INV, 0](AR_V, (broke + 1) * n, n, AR_WV, 0, AR_WV, 0)
        first = broke + 1


def _keep_wanted[O: KrylovOps](mut ops: O, n: Int, mut t: List[Float32], mut z: List[Float32], which: Int,
                               count: Int) raises:
    """The `count` wanted eigenvalues of the n x n Schur form (or one more, with a pair or a tie at the cut) moved to its
    top. The level between the wanted keys and the others is their midpoint, so the rounding of a swap moves no
    eigenvalue across it."""
    var kind = which // 2
    var small = which % 2 == 1
    var tp = F32Ptr(unsafe_from_address=Int(t.unsafe_ptr()))
    var keys = List[Float32]()
    var sizes = List[Int]()
    var row = 0
    while row < n:  # small-loop(the projected problem's blocks)
        var size = so_block(tp, n, row)
        keys.append(so_key(tp, n, row, size, kind))
        sizes.append(size)
        row += size
    # the blocks in the order they are wanted (insertion: ncv is small)
    for i in range(1, len(keys)):  # small-loop(the projected problem's blocks)
        var j = i
        while j > 0 and ((keys[j] < keys[j - 1]) if small else (keys[j] > keys[j - 1])):
            keys.swap_elements(j, j - 1)
            sizes.swap_elements(j, j - 1)
            j -= 1
    var taken = 0
    var at = 0
    while at < len(keys) and (taken < count or keys[at] == keys[at - 1]):  # small-loop(the blocks)
        taken += sizes[at]
        at += 1
    if at == 0 or at >= len(keys):
        _ = len(t)
        return
    var level = tf_mul(Float32(0.5), tf_add(keys[at - 1], keys[at]))
    if level == keys[at - 1]:
        level = keys[at]
    _ = len(t)  # read through tp above
    ops.reorder(n, t, z, SO_KEYED + 2 * kind + (1 if small else 0), level)


def eigs_solve[O: KrylovOps](
    mut ops: O, n: Int, k: Int, ncv: Int, which: Int, tolerance: Float32, maxiter: Int, v0: Int, seed: UInt64,
    mut values: List[Float32], vectors: Int,
) raises -> LanczosStatus:
    """The k wanted eigenvalues of A (n x n, of norm at most 1; k + 1 < ncv <= n): `values` k pairs (re, im), in the
    order SciPy's words ask for, largest or smallest key first, a complex pair with its positive imaginary part first;
    `vectors` the host address of the n x k complex words of their unit eigenvectors (0: not wanted).

    One restart: the basis V (ncv orthonormal rows) with A V^T = V^T B + v e^T is made; B = Z T Z^T; the wanted
    eigenvalues' blocks go to the top of T. The first `lead` rows of Z^T V span an invariant subspace up to the residual
    beta |Z[ncv - 1, 0:lead]|: the stopping test, on that whole norm. Otherwise the first half of the ordered Schur
    vectors stays as the start of the next basis, their T and the coefficients beta Z[ncv - 1, :] below it as the start
    of the next B: a Krylov-Schur restart keeps the space and needs no shifts."""
    var words = List[Float32](length=GA_T + 1, fill=Float32(0.0))
    var ld = ncv + 1
    words[GA_LD] = Float32(ld)
    ops.load(KB_W, words, GA_T + 1)
    if v0 != 0:
        ops.put(AR_WV, v0, n)
    else:
        ops.hashed(AR_WV, n, seed)
    ops.dot(GA_T, AR_WV, AR_WV, n)
    ops.step[KS_GM_START](AR_Q, KB_W, 0)
    ops.cells[KC_SCALE, GA_INV, 0](AR_V, 0, n, AR_WV, 0, AR_WV, 0)
    var status = LanczosStatus.empty()
    var column_words = ld * ncv
    var h = List[Float32](length=column_words, fill=Float32(0.0))
    var b = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var t = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var z = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var e = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var half = min(max(k, ncv // 2), ncv - 2)
    var start = 0
    var lead = k
    while True:  # driver-loop: over the restarts, each made from the one before
        _arnoldi_sweep(ops, start, ncv, n)
        ops.fetch(AR_Q, column_words, Int(h.unsafe_ptr()))  # h is read below
        for i in range(ncv):  # small-loop(the projected problem)
            for j in range(ncv):
                b[i * ncv + j] = h[j * ld + i]
        var beta = h[(ncv - 1) * ld + ncv]
        ops.schur(ncv, b, t, z)
        if half > k:
            _keep_wanted(ops, ncv, t, z, which, half)
        _keep_wanted(ops, ncv, t, z, which, k)
        lead = _boundary(t, ncv, k)
        var square = Float32(0.0)
        for j in range(lead):  # small-loop(the wanted block)
            var part = tf_mul(beta, z[(ncv - 1) * ncv + j])
            square = tf_fma(part, part, square)
        status.residual = _norm_word(square)
        status.iterations = status.restarts + 1
        if status.residual <= tolerance:
            status.converged = True
            break
        if status.restarts + 1 >= maxiter:
            break
        status.restarts += 1
        start = _boundary(t, ncv, max(half, lead))
        for i in range(ncv):  # small-loop(the kept Schur vectors)
            for j in range(start):
                e[i * start + j] = z[i * ncv + j]
        ops.load(EG_E, e, ncv * start)
        ops.product(EG_NEXT, EG_E, AR_V, start, n, ncv, OP_TN)
        ops.cells[KC_COPY, 0, 0](AR_V, start * n, n, AR_V, ncv * n, AR_V, ncv * n)
        ops.cells[KC_COPY, 0, 0](AR_V, 0, start * n, EG_NEXT, 0, EG_NEXT, 0)
        for j in range(column_words):  # small-loop(the projected problem)
            h[j] = Float32(0.0)
        for j in range(start):  # small-loop(the kept block and the row below it)
            for i in range(start):
                h[j * ld + i] = t[i * ncv + j]
            h[j * ld + start] = tf_mul(beta, z[(ncv - 1) * ncv + j])
        ops.load(AR_Q, h, column_words)
    # the eigenpairs of the leading block
    var block = List[Float32](length=lead * lead, fill=Float32(0.0))
    for i in range(lead):  # small-loop(the wanted block)
        for j in range(lead):
            block[i * lead + j] = t[i * ncv + j]
    var w = List[Float32]()
    var v = List[Float32]()
    ops.eigen(lead, block, w, v)
    var order = List[Int]()
    var keys = List[Float32]()
    for i in range(lead):  # small-loop(the wanted eigenvalues)
        order.append(i)
        var re = w[2 * i]
        var im = abs(w[2 * i + 1])
        var top = max(abs(re), im)
        var key = re
        if which // 2 == 2:
            key = im
        elif which // 2 == 0:
            var part = tf_div(min(abs(re), im), top) if top > Float32(0.0) else Float32(0.0)
            key = tf_mul(top, tf_sqrt(tf_fma(part, part, Float32(1.0))))
        keys.append(key)
    var smallest = which % 2 == 1
    for i in range(1, lead):  # small-loop(the wanted eigenvalues, a stable insertion: a pair stays together)
        var j = i
        while j > 0 and ((keys[j] < keys[j - 1]) if smallest else (keys[j] > keys[j - 1])):
            keys.swap_elements(j, j - 1)
            order.swap_elements(j, j - 1)
            j -= 1
    values = List[Float32](capacity=2 * k)
    for c in range(k):  # small-loop(the answered eigenvalues)
        values.append(w[2 * order[c]])
        values.append(w[2 * order[c] + 1])
    if vectors == 0:
        return status^
    for i in range(ncv):  # small-loop(the wanted Schur vectors)
        for j in range(lead):
            e[i * lead + j] = z[i * ncv + j]
    ops.load(EG_E, e, ncv * lead)
    ops.product(EG_NEXT, EG_E, AR_V, lead, n, ncv, OP_TN)
    for part in range(2):  # small-loop(the real parts, the imaginary parts)
        for c in range(k):
            for i in range(lead):
                e[c * lead + i] = v[2 * (i * lead + order[c]) + part]
        ops.load(EG_E, e, k * lead)
        ops.product(EG_RE if part == 0 else EG_IM, EG_E, EG_NEXT, k, n, lead, OP_NN)
    ops.turned(EG_RE, EG_IM, n, k, vectors)
    return status^
