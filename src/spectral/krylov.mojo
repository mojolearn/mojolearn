# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KRYLOV SOLVERS, THE ONE BODY OF BOTH COLUMNS (lane w740, 2026-12-23): what a solver is made of, and sparse.linalg's
gmres, minres, lsqr and lsmr, each SciPy 1.18's algorithm of that name (scipy/sparse/linalg/_isolve), and eigs, the
Krylov-Schur form of ARPACK's restarted Arnoldi iteration (G. W. Stewart, SIAM J. Matrix Anal. Appl. 23 (2001) 601,
doi:10.1137/S0895479800371529). cg, bicgstab, bicg, cgs, tfqmr and qmr are in spectral/krylov_short.mojo, lgmres and
gcrotmk in spectral/krylov_flexible.mojo.

A solver here is a driver: the vectors and every operation on them belong to a `KrylovOps`, KrylovHostOps
(spectral/host/krylov_host.mojo, the host's cores) or KrylovDeviceOps (spectral/krylov_device.mojo, one launch an
operation). The operations are the library's one sparse matrix-vector product in the order of spectral/spmv_order.mojo,
the identity profile's matrix product (gemm/contract.mojo; a dot product is its 1 x 1 case, one fixed tree over the
elements) and the cells and scalar steps of spectral/krylov_cells.mojo, so the two columns hold the same bits.

ONE READ AN ITERATION. The scalars of an iteration stay with the vectors (the buffer W): a dot product lands there, a
step computes on it, a cell reads its coefficient from it. The host reads the first words of W once an iteration, for the
stopping test: the one wait of a driver. eigs reads once a sweep of its basis. (On NVIDIA the matrix product's own entry
waits for a sum over many elements, gemm/checks/gemm_identical.mojo DEVIATION 2595, as it does in the Lanczos.)

THE MATRICES are asked for by name (OF_*) through one operation, `KrylovOps.apply`: a CSR matrix, whose product is one launch,
or a linear operator (operators/words.mojo; lane w1188), whose product is its own launches on the same buffers. No solver
here knows which: an operator's iteration has the reads a matrix' has.

THE PRECONDITIONER is applied as SciPy applies M, the approximate inverse of A: a matrix (one more product), the inverse
of A's diagonal (Jacobi), or none; without one no vector is copied for it.

THE SCALE. The entry of sparse.linalg solves for A and b times powers of two when their sizes would leave float32 in a square
(spectral/sparse_linalg_fn_entry.mojo: it holds A, and has found b's largest entry when it checked b). Whoever else asks (fem's
solves by spectral/called_run.mojo, the implicit steps of stiff/system.mojo) hands b as it is, so gmres, minres and the short
recurrences look at the norm of b their start has read anyway: where it is outside kry_cells' KRY_LEAST .. KRY_MOST, `bring_in_range`
finds b's largest magnitude, the start is made again from b, x0 and atol times 2^k, and x is given back times 2^-k. All exact, once
a solve; a b inside the range pays one comparison of a word the host holds, and no iteration knows of it (lane w1472). A and M are
taken as they are: both are linear, so they meet vectors times 2^k and nothing else changes. A norm of 0 does not tell a b of zeros
from one whose squares vanished: sparse.linalg's entry knows which (`KrylovAsk.b_scaled`) and pays nothing, an absolute tolerance
of 2^-47 or more answers both by x = 0, and what is left pays the launch and the read of the largest magnitude.

WHERE THIS DIFFERS FROM SCIPY'S TEXT, each because its number is float64's or depends on the scale of the data: the
breakdown bounds of bicgstab, bicg and cgs and the smallest gamma of minres are relative, and minres' norm of A leaves
norm(b) out (spectral/krylov_cells.mojo says where); a residual norm equal to its bound counts as converged (SciPy's
documentation; its short recurrences ask for less); minres' start takes the shift into its residual; the Gram-Schmidt of
the Arnoldi methods is the classical one, made twice, which is as orthogonal as the modified one and is two matrix
products instead of j dot products one after another; a solve that float32 cannot take further ends (RestartWatch here,
the true residual in spectral/krylov_short.mojo) instead of running to maxiter.

The iterations are serial by nature (each is made from the one before); each operation is parallel. State: none."""
from gemm.contract import OP_NN, OP_NT, OP_TN
from decomposition.schur_order_cells import SO_KEYED, so_block, so_key
from operators.words import OperatorView
from spectral.impl.sparse.solver.lanczos_types import LanczosStatus
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_ldexp, tf_mul, tf_sqrt
from x_decomp.lanczos_step import LZ_BREAK_SALT
from spectral.krylov_cells import (
    KRY_EPS, KRY_HUGE, KRY_LEAST, KW_WORDS, kry_exponent, kry_outside, kry_square_outside,
    MR_STATE, MR_TNORM2, MR_BETA2, MR_BETA, MR_OLDB, MR_ALFA, MR_XX, MR_S, MR_SHIFT, MR_RATIO, MR_OLDEPS, MR_DELTA, MR_PHI, MR_RTOL,
    MR_LIMIT, MR_BAD,
    BD_STATE, BD_BB, BD_AA, BD_XX, BD_BETA, BD_ALFA, BD_IB, BD_IA, BD_DAMP, BD_NORMB, BD_ATOL, BD_BTOL, BD_CTOL, BD_LIMIT,
    LQ_T1, LQ_T2, LQ_IRHO, LQ_ARNORM, LM_C1, LM_C2, LM_C3, LM_NORMAR,
    GA_STATE, GA_H0, GA_H1, GA_INV, GA_LD, GA_RR, GA_BB, GA_MB, GA_T, GA_INNER, GA_FRONT, GA_WORDS,
    KC_COPY, KC_MUL, KC_ADD, KC_SUB, KC_LESS, KC_SCALE, KC_AXPY, KC_AXMY, KC_XPBY, KC_XMBY, KC_KEEP,
    KC_MR_Y, KC_MR_W, KC_SQUARE, KC_ZERO_FLAG, KC_RECIP,
    KS_MR_BEGIN, KS_MR_ALFA, KS_MR_ROTATE, KS_MR_TEST, KS_BD_BETA, KS_BD_ALFA, KS_LQ_BEGIN, KS_LQ_ROTATE,
    KS_LM_BEGIN, KS_LM_ROTATE, KS_LM_TEST, KS_GA_OPEN, KS_GA_SET, KS_GA_ADD, KS_GA_NEXT, KS_GM_START, KS_GM_ROTATE,
    KS_GM_SOLVE,
)

#: buffer 0 of every solve: the words W; buffer 1: the solution x
comptime KB_W = 0
comptime KB_X = 1


#: the preconditioner M: none, the inverse of A's diagonal, or the caller's matrix
comptime PRE_NONE = 0
comptime PRE_JACOBI = 1
comptime PRE_MATRIX = 2

#: the matrices of a solve (KrylovMatrices)
comptime OF_A = 0
comptime OF_AT = 1
comptime OF_M = 2
comptime OF_MT = 3
comptime OF_M2 = 4
comptime OF_M2T = 5


struct KrylovCsr(Copyable, Movable):
    """A CSR matrix at three addresses (int32 offsets and columns, float32 values), borrowed: the caller keeps it past the
    solve. `there` (lane w913b): the three are device memory, which the device column's ops read in place
    (spectral/sparse_lent.mojo makes one); else host memory. The three functions below are the one place where a host
    address becomes a pointer."""
    var rows: Int
    var cols: Int
    var entries: Int
    var offsets: Int
    var columns: Int
    var values: Int
    var there: Bool

    def __init__(out self, rows: Int, cols: Int, entries: Int, offsets: Int, columns: Int, values: Int,
                 there: Bool = False):
        self.rows = rows
        self.cols = cols
        self.entries = entries
        self.offsets = offsets
        self.columns = columns
        self.values = values
        self.there = there

    @staticmethod
    def none() -> Self:
        """The matrix a solver never asks for."""
        return Self(0, 0, 0, 0, 0, 0)

    @staticmethod
    def operator(rows: Int, cols: Int, words: Int, count: Int) -> Self:
        """A LINEAR OPERATOR in the matrix' place (lane w1188): its `count` words (operators/words.mojo, admitted) at host
        address `words`, borrowed as a matrix' arrays are. It has no entries (-1): the ops' columns run its own plan."""
        return Self(rows, cols, -1, words, count, 0)

    @always_inline
    def is_operator(self) -> Bool:
        return self.entries < 0

    def view(self) -> OperatorView:
        return OperatorView(self.offsets, self.columns)

    @always_inline
    def offset_words(self) -> I32Ptr:
        return I32Ptr(unsafe_from_address=self.offsets)

    @always_inline
    def column_words(self) -> I32Ptr:
        return I32Ptr(unsafe_from_address=self.columns)

    @always_inline
    def value_words(self) -> F32Ptr:
        return F32Ptr(unsafe_from_address=self.values)


struct KrylovMatrices(Copyable, Movable):
    """A, its transpose, the preconditioner M (qmr's M1) and its transpose, qmr's M2 and its transpose;
    `KrylovCsr.none()` where the solver asks for none."""
    var a: KrylovCsr
    var at: KrylovCsr
    var m: KrylovCsr
    var mt: KrylovCsr
    var m2: KrylovCsr
    var m2t: KrylovCsr

    def __init__(out self, var a: KrylovCsr, var at: KrylovCsr, var m: KrylovCsr, var mt: KrylovCsr):
        self.a = a^
        self.at = at^
        self.m = m^
        self.mt = mt^
        self.m2 = KrylovCsr.none()
        self.m2t = KrylovCsr.none()

    @staticmethod
    def of(a: KrylovCsr) -> Self:
        return Self(a.copy(), KrylovCsr.none(), KrylovCsr.none(), KrylovCsr.none())

    def matrix(self, of: Int) -> KrylovCsr:
        """The six words of matrix `of` (OF_*)."""
        if of == OF_A:
            return self.a.copy()
        if of == OF_AT:
            return self.at.copy()
        if of == OF_M2:
            return self.m2.copy()
        if of == OF_M2T:
            return self.m2t.copy()
        return self.m.copy() if of == OF_M else self.mt.copy()


struct KrylovPlain(ImplicitlyCopyable, Movable):
    """Which of a solve's six places (OF_*) hold a matrix and which a linear operator (lane w1188), found once, when the ops
    are made: bit OF of `acting` is 1 for an operator. A product asks its one bit."""
    var acting: Int

    def __init__(out self, matrices: KrylovMatrices):
        self.acting = 0
        for of in range(OF_M2T + 1):  # small-loop(the six matrices of a solve)
            if matrices.matrix(of).is_operator():
                self.acting |= 1 << of

    @always_inline
    def holds[OF: Int](self) -> Bool:
        """Whether a matrix stands at OF."""
        return self.acting & (1 << OF) == 0


struct KrylovWords(Copyable, Movable):
    """A vector of the call or of its answer (lane w913b): float32 words at `address` (0: not given) that outlive the
    solve, on the device when `there`; `KrylovOps.take` reads them, and `give` writes them, times 2^k. (sparse.linalg's
    entry scales host words itself, before and after, and gives k 0; `bring_in_range` adds to any k.)"""
    var address: Int
    var there: Bool
    var k: Int

    def __init__(out self, address: Int, there: Bool = False, k: Int = 0):
        self.address = address
        self.there = there
        self.k = k

    @always_inline
    def given(self) -> Bool:
        return self.address != 0


@fieldwise_init
struct KrylovAsk(Copyable, Movable):
    """What a solver is asked, admitted (spectral/sparse_linalg_fn_entry.mojo): b and x0 (not given: zero), and the
    parameters."""
    var b: KrylovWords
    var x0: KrylovWords
    var rtol: Float32
    var atol: Float32
    var btol: Float32
    var conlim: Float32
    var damp: Float32
    var shift: Float32
    var maxiter: Int
    var restart: Int  # gmres' restart, lgmres' inner_m, gcrotmk's m
    var pre: Int  # PRE_*
    var check: Bool
    var variance: Bool
    var outer: Int  # lgmres' outer_k, gcrotmk's k
    var front: Bool  # lgmres' prepend_outer_v
    var stored: Bool  # lgmres' store_outer_Av
    var smallest: Bool  # gcrotmk's truncate='smallest'
    var b_scaled: Bool  # the asker found b finite and brought its largest element near 1, or b is zero: its norm is not judged


trait KrylovOps:
    """The matrices, the vectors of one solve and the operations on them (module note). A vector is a place `at` in a
    buffer; the buffers hold zeros on entry. Operations run in the order they are asked for."""

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        """W[slot] = the dot product of the first `count` elements of buffers a and b."""
        ...

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        """Buffer dst = op(a) op(b), m x n over k terms (gemm/contract.mojo); dst is neither a nor b."""
        ...

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        """A product of m x n over k terms will be asked for that the ops' `basis` does not name (the block solvers of
        spectral/lobpcg_block.mojo and spectral/funm_krylov.mojo): once per form, before the solve's first operation."""
        ...

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        """dst = the matrix OF (OF_*, one the ops were made with) times src; dst and src are different buffers. Which matrix is
        a parameter, so a product finds its own without comparisons, and asks one flag: a matrix or a linear operator."""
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

    def said(self, mut words: List[Float32]):
        """The first len(words) words of W as the last `read` found them: that one brought all of W. No copy and no wait."""
        ...

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        """`count` words of the caller's at host address `src` into buffer dst; they may go when it returns."""
        ...

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        """`count` words of a vector of the call into buffer dst, times its 2^k: `put`, or, of one on the device, a copy
        there."""
        ...

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        """The first `count` words of buffer src to an answer that stays on the device, published; nothing waits."""
        ...

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        """The first `count` of `words` into buffer dst; they may go when it returns."""
        ...

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        """The first `count` words of buffer src to host address `dst`, at one wait."""
        ...

    def place(self, b: Int, at: Int) -> Int:
        """The address of word `at` of buffer b on the ops' column, for a step another run makes on the same queue."""
        ...

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        """The largest magnitude of the first `count` words of buffer b, at one wait; no number (an infinity, a NaN) or below 0
        where one of them is none."""
        ...

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        """The first `count` words of buffer b times 2^k, in place."""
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

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int,
             again: Bool) raises:
        """The step of a block solver's small problem (lane w833). Buffer src holds a symmetric d x d matrix C (written
        over), then a q x d matrix L. C = Z diag(w) Z^T by the library's one dense symmetric eigensolver on this column;
        buffer dst and the words said[said_at ..] become spectral/krylov_cells.mojo `kry_ritz_word`'s: the coefficients
        and the diagonal of the k wanted pairs, then the eigenvalues and the solver's verdict (0, 1 not converged, or
        KRY_RITZ_AGAIN). Nothing is waited for: the caller reads `said` with its next read, before it uses an answer. On
        KRY_RITZ_AGAIN (the device's tridiagonal solver refused; the host column answers by itself) it puts src again and
        asks with `again`, the solver every refusal falls back to. The three buffers are different ones; q is the most
        rows the caller will ask for at first."""
        ...

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        """The n x k complex answer at `dst` (on the device: published) from the rows of re and im (k x n each), each
        vector turned so that its entry of largest magnitude is real and positive."""
        ...


def krylov_fetch[O: KrylovOps](mut ops: O, src: Int, count: Int) raises -> List[Float32]:
    """The first `count` words of buffer src as a list, at one wait: the one read of an iteration of the block solvers
    (spectral/lobpcg_block.mojo) and of a cycle of spectral/funm_krylov.mojo, and the one place they take a list's
    address (lane w811)."""
    var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
    ops.fetch(src, count, Int(words.unsafe_ptr()))
    _ = len(words)  # written through its address above
    return words^


def _norm_word(x: Float32) -> Float32:
    """The square root of a sum of squares the host has read."""
    return tf_sqrt(x) if x > Float32(0.0) else x


def bring_in_range[O: KrylovOps](mut ops: O, who: String, buffer: Int, n: Int, norm: Float32, mut ask: KrylovAsk) raises -> Int:
    """For a b whose `norm` is `kry_outside` (module note THE SCALE): the k by which `ask`'s b, x0 and atol are now taken times
    2^k, or 0 for a b of zeros (the solve goes on as it was). `buffer` holds b afterwards. One launch and one wait, for such a b
    alone; for a k that is not 0 the caller makes its start again and gives x back with `ops.ldexp(KB_X, n, -k)`. Refuses a b
    that is not finite; inside the range the finite norm proves that it is."""
    var largest = Float32(-1.0)
    if norm == norm:  # (a norm is NaN for a b that holds one, or infinities beside it, which a column's maximum may pass over)
        ops.take(buffer, ask.b, n)
        largest = ops.largest(buffer, n)
    if not (largest >= Float32(0.0) and largest <= KRY_HUGE):
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": b must not contain infs or NaNs")
    var k = kry_exponent(largest)
    ask.b.k += k
    ask.x0.k += k
    ask.atol = tf_ldexp(ask.atol, k)
    return k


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
        raise Error("ValueError: mojolearn.sparse.linalg." + who + ": preconditioner='jacobi' divides by A's diagonal, "
            + "which has a zero or no entry in some row; pass preconditioner=None")


def _precondition[O: KrylovOps](mut ops: O, pre: Int, dst: Int, dst_at: Int, src: Int, src_at: Int, inverse: Int,
                                n: Int) raises:
    """dst = M src for a solve with a preconditioner: one product, or the elements times buffer `inverse`."""
    if pre == PRE_MATRIX:
        ops.apply[OF_M](dst, dst_at, src, src_at)
    else:
        ops.cells[KC_MUL, 0, 0](dst, dst_at, n, src, src_at, inverse, 0)


# (the short recurrences cg, bicgstab, bicg, cgs, tfqmr and qmr: spectral/krylov_short.mojo)

# ---------------------------------------------------------------- minres

comptime MB_Y = 2
comptime MB_V = 3
comptime MB_R1 = 4
comptime MB_R2 = 5
comptime MB_NEXT = 6
comptime MB_WA = 7
comptime MB_WB = 8
comptime MB_D = 9
#: the cube root of eps: SciPy's bound of `check`
comptime _MR_SYMMETRY = Float32(0.004921566601151848)


def minres_sizes(n: Int, pre: Int) -> List[Int]:
    var sizes: List[Int] = [
        KW_WORDS, n, n if pre != PRE_NONE else 1, n, n, n, n, n, n, n if pre == PRE_JACOBI else 1,
    ]
    return sizes^


def minres_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.minres for (A - shift I) x = b: x in buffer 1; answers SciPy's info."""
    var words = _minres_start(ops, n, ask)
    # (minres has no absolute tolerance)
    if kry_square_outside(words[MR_XX]) and not ask.b_scaled:  # once a solve (module note THE SCALE)
        var within = ask.copy()
        var k = bring_in_range(ops, String("minres"), MB_R2, n, _norm_word(words[MR_XX]), within)
        if k != 0:
            words = _minres_start(ops, n, within)
            var info = _minres_iterated(ops, n, within, words)
            ops.ldexp(KB_X, n, -k)
            return info
    return _minres_iterated(ops, n, ask, words)


def _minres_start[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> List[Float32]:
    """W's parameters, x, the residual r2 = b - (A - shift I) x in MB_R2 and M r2 in MB_Y; answers W: norm(b)^2 at MR_XX and
    r2 . M r2 at MR_BETA2."""
    comptime who = "minres"
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    words[MR_SHIFT] = ask.shift
    words[MR_RTOL] = ask.rtol
    words[MR_LIMIT] = Float32(ask.maxiter)
    ops.load(KB_W, words, KW_WORDS)
    var r2 = MB_R2
    var spare = MB_NEXT
    ops.take(r2, ask.b, n)
    ops.dot(MR_XX, r2, r2, n)  # norm(b)^2, read below
    if ask.x0.given():
        ops.take(KB_X, ask.x0, n)
        ops.apply[OF_A](spare, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](r2, 0, n, spare, 0, spare, 0)
        ops.cells[KC_AXPY, MR_SHIFT, 0](r2, 0, n, KB_X, 0, KB_X, 0)
    if ask.pre == PRE_JACOBI:
        _jacobi(ops, MB_D, MB_Y, MR_ALFA, n)
    if ask.pre != PRE_NONE:
        _precondition(ops, ask.pre, MB_Y, 0, r2, 0, MB_D, n)
    var y = MB_Y if ask.pre != PRE_NONE else r2
    ops.dot(MR_BETA2, r2, y, n)
    ops.read(words)
    if ask.pre == PRE_JACOBI:
        _jacobi_check(who, words[MR_ALFA])
    return words^


def _minres_iterated[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut words: List[Float32]) raises -> Int:
    """`minres_solve` behind its start, whose words these are."""
    comptime who = "minres"
    # the last residual vector r2, the one before it r1 (zeros, with a coefficient of 0 at the first step)
    var r1 = MB_R1
    var r2 = MB_R2
    var spare = MB_NEXT
    var y = MB_Y if ask.pre != PRE_NONE else r2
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
        ops.apply[OF_A](MB_V, 0, y, 0)
        ops.apply[OF_A](spare, 0, MB_V, 0)
        ops.dot(MR_XX, MB_V, MB_V, n)
        ops.dot(MR_ALFA, y, spare, n)
        if ask.pre == PRE_MATRIX:
            # ... and of M: y . y = r1 . (M y) for a symmetric M
            ops.apply[OF_M](spare, 0, y, 0)
            ops.dot(MR_BETA, y, y, n)
            ops.dot(MR_OLDB, r2, spare, n)
        ops.read(words)
        if abs(tf_add(words[MR_XX], -words[MR_ALFA])) > tf_mul(words[MR_XX], _MR_SYMMETRY):
            raise Error("ValueError: non-symmetric matrix")
        if ask.pre == PRE_MATRIX and abs(tf_add(words[MR_BETA], -words[MR_OLDB])) > tf_mul(words[MR_BETA], _MR_SYMMETRY):
            raise Error("ValueError: non-symmetric preconditioner")
    var last = MB_WA
    var before = MB_WB
    var small = List[Float32](length=1, fill=Float32(0.0))
    var info = ask.maxiter
    for itn in range(1, ask.maxiter + 1):  # driver-loop: over the iterations, each made from the one before
        ops.step[KS_MR_BEGIN](KB_W, KB_W, itn)
        ops.cells[KC_SCALE, MR_S, 0](MB_V, 0, n, y, 0, y, 0)
        ops.apply[OF_A](spare, 0, MB_V, 0)
        ops.cells[KC_MR_Y, MR_SHIFT, MR_RATIO](spare, 0, n, MB_V, 0, r1, 0)
        ops.dot(MR_ALFA, MB_V, spare, n)
        ops.step[KS_MR_ALFA](KB_W, KB_W, itn)
        ops.cells[KC_AXMY, MR_RATIO, 0](spare, 0, n, r2, 0, r2, 0)
        var freed = r1
        r1 = r2
        r2 = spare
        spare = freed
        if ask.pre != PRE_NONE:
            _precondition(ops, ask.pre, MB_Y, 0, r2, 0, MB_D, n)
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
            raise Error("ValueError: non-symmetric matrix (or a preconditioner that is not positive definite; or an "
                + "iteration that left float32's range, at iteration " + String(itn) + ")")
        if state != Float32(0.0):
            info = ask.maxiter if state == Float32(6.0) else 0
            if state < Float32(0.0):  # (the first step is said to be exact)
                ops.said(words)
                if words[MR_TNORM2] < KRY_LEAST * KRY_LEAST:
                    _minres_end_checked(ops, n, ask, words)
            break
    return info


def _minres_end_checked[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut words: List[Float32]) raises:
    """Of a solve that ended at its first step because beta_2 was 0, where the matrix is so small (norm(T) under 2^-23) that beta_2's square
    may have vanished in float32: the true residual says which. An eigenvector b leaves rounding; anything else is refused, and not
    answered by a wrong x. One product and one read, for such a matrix alone."""
    ops.take(MB_R1, ask.b, n)
    ops.dot(MR_ALFA, MB_R1, MB_R1, n)
    ops.apply[OF_A](MB_V, 0, KB_X, 0)
    ops.cells[KC_SUB, 0, 0](MB_R1, 0, n, MB_V, 0, MB_V, 0)
    ops.cells[KC_AXPY, MR_SHIFT, 0](MB_R1, 0, n, KB_X, 0, KB_X, 0)
    ops.dot(MR_XX, MB_R1, MB_R1, n)
    ops.read(words)
    var least = tf_mul(max(ask.rtol, Float32(1.52587890625e-05)), _norm_word(words[MR_ALFA]))  # (2^-16: float32's rounding, and room)
    if not (_norm_word(words[MR_XX]) <= least):
        raise _left_range(String("minres"), String(" at its first iteration: the matrix is so small that its squares vanish"))


# ---------------------------------------------------------------- lsqr and lsmr

comptime LS_U = 2
comptime LS_V = 3
comptime LS_AV = 4
comptime LS_ATU = 5
comptime LS_W = 6  # lsqr: w; lsmr: h
comptime LS_EXTRA = 7  # lsqr: the variances; lsmr: hbar


def least_squares_sizes(rows: Int, cols: Int) -> List[Int]:
    var sizes: List[Int] = [KW_WORDS, cols, rows, cols, rows, cols, cols, cols]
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
    ops.take(LS_U, ask.b, rows)
    ops.dot(BD_NORMB, LS_U, LS_U, rows)
    if ask.x0.given():
        ops.take(KB_X, ask.x0, cols)
        ops.apply[OF_A](LS_AV, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](LS_U, 0, rows, LS_AV, 0, LS_AV, 0)
    ops.dot(BD_BB, LS_U, LS_U, rows)
    ops.step[KS_BD_BETA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IB, 0](LS_U, 0, rows, LS_U, 0, LS_U, 0)
    ops.apply[OF_AT](LS_V, 0, LS_U, 0)
    ops.dot(BD_AA, LS_V, LS_V, cols)
    ops.step[KS_BD_ALFA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IA, 0](LS_V, 0, cols, LS_V, 0, LS_V, 0)
    ops.cells[KC_COPY, 0, 0](LS_W, 0, cols, LS_V, 0, LS_V, 0)


def _bidiagonal_next[O: KrylovOps](mut ops: O, rows: Int, cols: Int) raises:
    """beta u = A v - alfa u, then alfa v = A^T u - beta v (a beta of 0 keeps v and alfa)."""
    ops.apply[OF_A](LS_AV, 0, LS_V, 0)
    ops.cells[KC_XMBY, BD_ALFA, 0](LS_U, 0, rows, LS_AV, 0, LS_AV, 0)
    ops.dot(BD_BB, LS_U, LS_U, rows)
    ops.step[KS_BD_BETA](KB_W, KB_W, 0)
    ops.cells[KC_SCALE, BD_IB, 0](LS_U, 0, rows, LS_U, 0, LS_U, 0)
    ops.apply[OF_AT](LS_ATU, 0, LS_U, 0)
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
    return steps * (steps + 1) + 2 * steps + steps + 1 + steps


def _project_out[O: KrylovOps](mut ops: O, count: Int, n: Int) raises:
    """WV less its part in the span of the basis' first `count` vectors; the coefficients in C."""
    ops.product(AR_C, AR_V, AR_WV, count, 1, n, OP_NT)
    ops.product(AR_T, AR_V, AR_C, n, 1, count, OP_TN)
    ops.cells[KC_SUB, 0, 0](AR_WV, 0, n, AR_T, 0, AR_T, 0)


def _arnoldi_image[O: KrylovOps](mut ops: O, src: Int, src_at: Int, pre: Int, n: Int) raises:
    """WV = A v, or M A v, for the vector v at `src_at` of buffer `src`."""
    if pre == PRE_NONE:
        ops.apply[OF_A](AR_WV, 0, src, src_at)
        return
    ops.apply[OF_A](AR_T, 0, src, src_at)
    _precondition(ops, pre, AR_WV, 0, AR_T, 0, GM_D, n)


def _arnoldi_column[O: KrylovOps](mut ops: O, rows: Int, j: Int, n: Int) raises:
    """WV orthogonalized twice against the basis' first `rows` vectors, the coefficients of both passes in column j of
    the small array, the squared norms before and after in W."""
    ops.dot(GA_H0, AR_WV, AR_WV, n)
    _project_out(ops, rows, n)
    ops.step[KS_GA_SET](AR_Q, AR_C, j)
    _project_out(ops, rows, n)
    ops.step[KS_GA_ADD](AR_Q, AR_C, j)
    ops.dot(GA_H1, AR_WV, AR_WV, n)


struct RestartWatch(Movable):
    """The stagnation test of the restarted methods. Every cycle minimizes a residual norm over a space that holds the
    last iterate, so the norm its next cycle starts from is never larger, and an equal one repeats the same cycle for
    ever: three cycles in a row that do not lower it are float32's rounding (or a true stagnation), and no later one
    does better. SciPy goes on to maxiter."""
    var best: Float32
    var still: Int

    def __init__(out self):
        self.best = KRY_HUGE
        self.still = 0

    def stuck(mut self, norm: Float32) -> Bool:
        if norm < self.best:
            self.best = norm
            self.still = 0
        else:
            self.still += 1
        return self.still >= 3


def _general_start[O: KrylovOps](mut ops: O, who: String, ld: Int, n: Int,
                                 ask: KrylovAsk) raises -> SIMD[DType.float32, 4]:
    """The start gmres, lgmres and gcrotmk share: W's parameters, b, x, r = b - A x and M; answers norm(b), norm(r) and
    norm(M b) (x is 0 when norm(b) is)."""
    var words = List[Float32](length=GA_WORDS, fill=Float32(0.0))
    words[GA_LD] = Float32(ld)
    words[GA_INNER] = Float32(ask.restart)
    words[GA_FRONT] = Float32(1.0) if ask.front else Float32(0.0)
    ops.load(KB_W, words, GA_WORDS)
    ops.take(GM_B, ask.b, n)
    ops.dot(GA_BB, GM_B, GM_B, n)
    if ask.pre == PRE_JACOBI:
        _jacobi(ops, GM_D, AR_WV, GA_H0, n)
    if ask.pre != PRE_NONE:
        _precondition(ops, ask.pre, AR_WV, 0, GM_B, 0, GM_D, n)
        ops.dot(GA_MB, AR_WV, AR_WV, n)
    if ask.x0.given():
        ops.take(KB_X, ask.x0, n)
    _true_residual(ops, n, ask.x0.given())
    ops.read(words)
    if ask.pre == PRE_JACOBI:
        _jacobi_check(who, words[GA_H0])
    var bnorm = _norm_word(words[GA_BB])
    if bnorm == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
    return SIMD[DType.float32, 4](bnorm, _norm_word(words[GA_RR]),
                                  _norm_word(words[GA_MB]) if ask.pre != PRE_NONE else bnorm, Float32(0.0))


def _true_residual[O: KrylovOps](mut ops: O, n: Int, moved: Bool = True) raises:
    """R = b - A x (b when x has not `moved` from 0), its square in W."""
    if moved:
        ops.apply[OF_A](GM_R, 0, KB_X, 0)
        ops.cells[KC_LESS, 0, 0](GM_R, 0, n, GM_B, 0, GM_B, 0)
    else:
        ops.cells[KC_COPY, 0, 0](GM_R, 0, n, GM_B, 0, GM_B, 0)
    ops.dot(GA_RR, GM_R, GM_R, n)


def _cycle_start[O: KrylovOps](mut ops: O, n: Int, pre: Int) raises:
    """The basis' first vector, M r made a unit one, and the projected problem's right side."""
    if pre != PRE_NONE:
        _precondition(ops, pre, AR_V, 0, GM_R, 0, GM_D, n)
    else:
        ops.cells[KC_COPY, 0, 0](AR_V, 0, n, GM_R, 0, GM_R, 0)
    ops.dot(GA_T, AR_V, AR_V, n)
    ops.step[KS_GM_START](AR_Q, KB_W, 0)
    ops.cells[KC_SCALE, GA_INV, 0](AR_V, 0, n, AR_V, 0, AR_V, 0)


def gmres_sizes(n: Int, restart: Int, pre: Int) -> List[Int]:
    var sizes: List[Int] = [
        KW_WORDS, n, (restart + 1) * n, n, restart + 1, n, _small_array_words(restart), n, n, restart + 1,
        n if pre == PRE_JACOBI else 1,
    ]
    return sizes^


def gmres_solve[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """scipy.sparse.linalg.gmres (maxiter restart cycles of at most `restart` steps, the inner tolerance steered as SciPy
    steers it): x in buffer 1; answers SciPy's info."""
    var norms = _general_start(ops, String("gmres"), ask.restart + 1, n, ask)
    if kry_outside(norms[0], ask.atol) and not ask.b_scaled:  # once a solve (module note THE SCALE)
        var within = ask.copy()
        var k = bring_in_range(ops, String("gmres"), GM_B, n, norms[0], within)
        if k != 0:
            norms = _general_start(ops, String("gmres"), ask.restart + 1, n, within)
            var info = _gmres_cycles(ops, n, within, norms)
            ops.ldexp(KB_X, n, -k)
            return info
    return _gmres_cycles(ops, n, ask, norms)


def _gmres_cycles[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, norms: SIMD[DType.float32, 4]) raises -> Int:
    """`gmres_solve` behind its start, whose norms these are."""
    comptime who = "gmres"
    var steps = ask.restart
    var bnorm = norms[0]
    if bnorm == Float32(0.0):
        return 0
    var rnorm = norms[1]
    var bound = max(ask.atol, tf_mul(ask.rtol, bnorm))
    if rnorm <= bound:
        return 0
    var one = Float32(1.0)
    var factor = one
    var inner_bound = tf_mul(norms[2], min(factor, tf_div(bound, bnorm)))
    var small = List[Float32](length=1, fill=Float32(0.0))
    var words = List[Float32](length=GA_WORDS, fill=Float32(0.0))
    var watch = RestartWatch()
    for cycle in range(ask.maxiter):  # driver-loop: over the restart cycles, each made from the one before
        _cycle_start(ops, n, ask.pre)
        var inner = Float32(0.0)
        var broke = False
        var columns = 0
        for j in range(steps):  # driver-loop: over the basis' vectors, each made from the one before
            _arnoldi_image(ops, AR_V, j * n, ask.pre, n)
            _arnoldi_column(ops, j + 1, j, n)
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
        _true_residual(ops, n)
        ops.read(words)
        rnorm = _norm_word(words[GA_RR])
        if not (rnorm <= KRY_HUGE):
            raise _left_range(who, String(" in cycle ") + String(cycle + 1))
        if rnorm <= bound:
            return 0
        if broke or watch.stuck(words[GA_T]):
            # broke: an exact solution of the projected problem that misses the bound: no later cycle does better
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
            _arnoldi_image(ops, AR_V, j * n, PRE_NONE, n)
            _arnoldi_column(ops, j + 1, j, n)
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
    mut ops: O, n: Int, k: Int, ncv: Int, which: Int, tolerance: Float32, maxiter: Int, v0: List[Float32], seed: UInt64,
    mut values: List[Float32], vectors: KrylovWords,
) raises -> LanczosStatus:
    """The k wanted eigenvalues of A (n x n, of norm at most 1; k + 1 < ncv <= n): `values` k pairs (re, im), in the
    order SciPy's words ask for, largest or smallest key first, a complex pair with its positive imaginary part first;
    `vectors` where the n x k complex words of their unit eigenvectors go (not given: not wanted)."""
    var t = List[Float32]()
    var z = List[Float32]()
    var lead = k
    var status = schur_iteration(ops, n, k, ncv, which, tolerance, maxiter, v0, seed, t, z, lead)
    general_pairs(ops, n, k, ncv, lead, which, t, z, False, vectors.given(), values, vectors)
    return status^


def schur_iteration[O: KrylovOps](
    mut ops: O, n: Int, k: Int, ncv: Int, which: Int, tolerance: Float32, maxiter: Int, v0: List[Float32], seed: UInt64,
    mut t: List[Float32], mut z: List[Float32], mut lead: Int,
) raises -> LanczosStatus:
    """`eigs_solve`'s restarts from the n words v0 (none: a fixed start): the last Schur form T and its vectors Z of the basis
    AR_V, the k wanted eigenvalues' blocks in its first `lead` rows (k, or k + 1 when a pair stands at the cut).

    One restart: the basis V (ncv orthonormal rows) with A V^T = V^T B + v e^T is made; B = Z T Z^T; the wanted
    eigenvalues' blocks go to the top of T. The first `lead` rows of Z^T V span an invariant subspace up to the residual
    beta |Z[ncv - 1, 0:lead]|: the stopping test, on that whole norm. Otherwise the first half of the ordered Schur
    vectors stays as the start of the next basis, their T and the coefficients beta Z[ncv - 1, :] below it as the start
    of the next B: a Krylov-Schur restart keeps the space and needs no shifts."""
    var words = List[Float32](length=GA_T + 1, fill=Float32(0.0))
    var ld = ncv + 1
    words[GA_LD] = Float32(ld)
    ops.load(KB_W, words, GA_T + 1)
    if len(v0) > 0:
        ops.load(AR_WV, v0, n)
    else:
        ops.hashed(AR_WV, n, seed)
    ops.dot(GA_T, AR_WV, AR_WV, n)
    ops.step[KS_GM_START](AR_Q, KB_W, 0)
    ops.cells[KC_SCALE, GA_INV, 0](AR_V, 0, n, AR_WV, 0, AR_WV, 0)
    var status = LanczosStatus.empty()
    var column_words = ld * ncv
    var h = List[Float32](length=column_words, fill=Float32(0.0))
    var b = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    t = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    z = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var e = List[Float32](length=ncv * ncv, fill=Float32(0.0))
    var half = min(max(k, ncv // 2), ncv - 2)
    var start = 0
    lead = k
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
    return status^


def general_pairs[O: KrylovOps](
    mut ops: O, n: Int, k: Int, ncv: Int, lead: Int, which: Int, t: List[Float32], z: List[Float32], inverted: Bool,
    rows: Bool, mut values: List[Float32], vectors: KrylovWords,
) raises:
    """The eigenpairs of the leading block of `schur_iteration`'s answer, in `eigs_solve`'s form. inverted: the caller's
    eigenvalues are the inverses of these, whose imaginary parts have the other sign, so a pair stands with its negative
    one first. rows: the vectors' real and imaginary parts are made, a row a vector, in EG_RE and EG_IM."""
    var e = List[Float32](length=ncv * ncv, fill=Float32(0.0))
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
    if inverted:
        for i in range(lead - 1):  # small-loop(the wanted eigenvalues: a pair is two neighbours, the positive part first)
            if w[2 * order[i] + 1] > Float32(0.0) and w[2 * order[i + 1] + 1] == -w[2 * order[i] + 1] and (
                    w[2 * order[i + 1]] == w[2 * order[i]]):
                order.swap_elements(i, i + 1)
    values = List[Float32](capacity=2 * k)
    for c in range(k):  # small-loop(the answered eigenvalues)
        values.append(w[2 * order[c]])
        values.append(w[2 * order[c] + 1])
    if not rows:
        return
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
    if vectors.given():
        ops.turned(EG_RE, EG_IM, n, k, vectors)
