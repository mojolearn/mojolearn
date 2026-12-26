# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCIPY'S LOBPCG, THE ONE BODY OF BOTH COLUMNS (lane w811, 2026-12-24): scipy.sparse.linalg.lobpcg(A, X, B, M, Y, tol,
maxiter, largest, ..., restartControl) as scipy/sparse/linalg/_eigen/lobpcg/lobpcg.py of SciPy 1.18.1 states it: Knyazev's
locally optimal block preconditioned conjugate gradient method (doi:10.1137/S1064827500366124) for the k largest or
smallest eigenpairs of A x = w B x, from the block X of initial approximations, with a preconditioner M applied to the
residuals and constraints Y the iterates stay B-orthogonal to.

Searched before adding: spectral/lobpcg.mojo (`lobpcg_largest`, the eigensolver of SpectralEmbedding, SpectralClustering
and svds) takes no X, B, M or Y, starts from a hashed block, keeps a guard vector and assumes an operator of norm at
most 1 or a negated Laplacian; it keeps its callers and its bits. This file is SciPy's function, a different operation
(the caller's start, a generalized problem, a preconditioner, constraints, soft locking, the histories).

A driver, as the solvers of spectral/krylov.mojo: the vectors and every operation on them belong to a `KrylovOps`
(KrylovHostOps on the host's cores, KrylovDeviceOps one launch an operation), whose operations are the library's one
sparse matrix-vector product (spectral/spmv_order.mojo), the identity profile's matrix product (gemm/contract.mojo: one
fixed tree over the terms, so every Gram matrix has one reduction order) and the element cells of
spectral/krylov_cells.mojo. So the two columns hold the same bits.

THE VECTORS are rows: a block of k vectors is k x n words. S holds [X; P; W] (3 k rows: the iterates, the directions,
the preconditioned residuals), A S and B S beside it (B S is S itself without a B). Three S buffers take turns as the
current one, the next one and the best one, so neither an update nor SciPy's "best so far" copies a vector.

ONE ITERATION, ONE READ. The device makes, for the block in hand: the residuals R = A X - B X diag(w) and their squared
norms; W = M R for the columns not yet locked; W less its part along the constraints; W less its B-projection on X; A W
and B W; the Gram matrices S (A S)^T and S (B S)^T (9 k^2 words each). The host reads those and the k norms at one wait
and does the rest on a handful of words (spectral/small_sym.mojo says why it is the host on both columns): the stopping
test, the "best so far" and restart bookkeeping, the active mask (soft locking: a column whose residual passed tol is
left out of W and P from then on), the Cholesky factors that B-orthonormalize the active W and P (applied to the Gram
matrices, which is the same algebra as applying them to the vectors), the Rayleigh-Ritz problem on span[X, W, P] by the
generalized symmetric eigensolver up to its symmetric matrix, which goes back in one upload with the map L of its
eigenvectors into the rows of S. `KrylovOps.ritz` solves it on the ops' column and makes the coefficients C of the next X
and P from L and the eigenvectors there; the device then forms [X'; P'] = C S, A and B of them by the same C, and the next
residuals. The eigenvalues and the solver's own verdict come home with the NEXT read (lane w833), so the solve adds no wait:
a solve that did not converge is seen there, the blocks it was applied to are still whole (an update writes the spare
buffers), and the iteration is made again without P.
  (On NVIDIA the matrix product's own entry waits for a sum over many elements, gemm/checks/gemm_identical.mojo
  DEVIATION 2595, as it does for every solver of spectral/krylov.mojo.)

WHAT THE ONE READ COSTS: W, A W and the Gram matrices of an iteration are made before the host has seen that
iteration's norms, so the iteration that finds every column converged has made them for nothing (once a call), and an
iteration that restarts by restartControl makes them twice (it reads twice).

WHERE THIS DIFFERS FROM SCIPY'S TEXT, each stated in the function's doc:
  - A W is A applied to W before its orthonormalization, and the factor is applied to the products; SciPy applies A after
    it. The same vectors in exact arithmetic.
  - The Gram matrices are always the explicit ones (SciPy's explicitGramFlag, which for float32 it takes as soon as the
    largest residual is at most 1; before that it writes identities and diag(w) in their place).
  - A residual norm that is not finite raises ValueError; SciPy goes on with NaN.
  - The arithmetic is float32 on every column.

State: none. The iterations are serial by nature (each is made from the one before); each operation is parallel."""
from gemm.contract import OP_NN, OP_NT, OP_TN
from spectral.krylov import KB_W, KrylovOps, OF_A, OF_AT, OF_M, krylov_fetch
from spectral.krylov_cells import (
    KC_AMB, KC_COPY, KC_MUL, KC_SUB, KC_ZERO_FLAG, KRY_HUGE, KRY_RITZ_AGAIN, KW_WORDS,
)
from spectral.small_sym import (
    ss_cholesky_upper, ss_from_lower, ss_product, ss_reduced, ss_symmetric_part, ss_upper_inverse,
)
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_ldexp, tf_mul, tf_sqrt

#: B rides in the ops' second matrix (a transpose for the solvers that ask for one; lobpcg asks for none)
comptime LB_OF_B = OF_AT

#: the buffers of a solve (`lobpcg_block_sizes`); buffer 0 is the ops' words W
comptime LB_S0 = 1
comptime LB_S1 = 2
comptime LB_S2 = 3
comptime LB_AS0 = 4
comptime LB_AS1 = 5
comptime LB_BS0 = 6
comptime LB_BS1 = 7
comptime LB_R = 8  # the residuals, k x n
comptime LB_WB = 9  # M R (one word without an M)
comptime LB_T = 10  # k x n scratch
comptime LB_ONES = 11  # n ones: a row sum is a product with them
comptime LB_YR = 12  # the constraints, sizeY x n
comptime LB_BYR = 13  # B Y (one word without a B)
comptime LB_ZR = 14  # (Y^T B Y)^-1 Y^T, sizeY x n
comptime LB_E = 15  # k x max(k, sizeY) coefficients
comptime LB_GA = 16
comptime LB_GB = 17
comptime LB_NRM = 18  # the k squared residual norms
#: what an iteration reads: the k squared norms, the eigen words of `KrylovOps.ritz` (q = 3 k and one), S (A S)^T, S (B S)^T
comptime LB_OUT = 19
comptime LB_IN = 20  # the coefficients C (2 k x 3 k), then diag(w) as k x k
comptime LB_LAM = 21
comptime LB_IO = 22  # X and Y as the caller holds them (n x k, n x sizeY), and the answer
comptime LB_EYE = 23  # an identity: the transposes are products with it
comptime LB_GY = 24
comptime LB_SMALL = 25  # what an iteration uploads: the symmetric matrix of its small problem, then the map L
comptime LB_BUFFERS = 26

#: W[LB_W_ONE] is 1: `KC_AMB` with it is a - b
comptime LB_W_ONE = 0

comptime _RITZ_OK = 0
comptime _RITZ_FACTOR = 1  # the active residuals are dependent to float32 (SciPy's "Failed at iteration")
comptime _RITZ_EIGH = 2  # the Rayleigh-Ritz problem failed without the directions P too


@fieldwise_init
struct LobpcgAsk(Copyable, Movable):
    """What the function is asked, admitted (spectral/sparse_block_fn_entry.mojo): n >= 5 k + sizeY, tol > 0."""
    var n: Int
    var k: Int
    var size_y: Int
    var x: Int  # the address of X, n x k float32 words, where the ops read the call's arrays (KrylovOps.given)
    var y: Int  # ... of Y, n x sizeY (unread when sizeY is 0)
    var has_b: Bool
    var has_m: Bool
    var tol: Float32
    var maxiter: Int
    var largest: Bool
    var restart_control: Int


struct LobpcgAnswer(Movable):
    """The eigenvalues, both histories (`rows` x k each, SciPy's rows) and the warnings SciPy raises, in its words."""
    var values: List[Float32]
    var lambda_history: List[Float32]
    var norm_history: List[Float32]
    var rows: Int
    var notices: List[String]

    def __init__(out self):
        self.values = List[Float32]()
        self.lambda_history = List[Float32]()
        self.norm_history = List[Float32]()
        self.rows = 0
        self.notices = List[String]()


struct _Block(Movable):
    """Where a solve stands: which buffers are the current S, A S and B S, which S holds the best X, and the mask."""
    var n: Int
    var k: Int
    var size_y: Int
    var has_b: Bool
    var has_m: Bool
    var largest: Bool
    var s_cur: Int
    var s_best: Int
    var as_cur: Int
    var bs_cur: Int
    var byr: Int
    var active: List[Bool]

    def __init__(out self, ask: LobpcgAsk):
        self.n = ask.n
        self.k = ask.k
        self.size_y = ask.size_y
        self.has_b = ask.has_b
        self.has_m = ask.has_m
        self.largest = ask.largest
        self.s_cur = LB_S0
        self.s_best = -1
        self.as_cur = LB_AS0
        self.bs_cur = LB_BS0 if ask.has_b else LB_S0
        self.byr = LB_BYR if ask.has_b else LB_YR
        self.active = List[Bool](length=ask.k, fill=True)

    def spare(self) -> Int:
        """The S buffer that is neither the current one nor the best one."""
        if LB_S0 != self.s_cur and LB_S0 != self.s_best:
            return LB_S0
        return LB_S1 if (LB_S1 != self.s_cur and LB_S1 != self.s_best) else LB_S2


def lobpcg_block_sizes(n: Int, k: Int, size_y: Int, has_b: Bool, has_m: Bool) -> List[Int]:
    """The words of each buffer of a solve (LB_*)."""
    var q = 3 * k
    var wide = max(k, size_y)
    var sizes: List[Int] = [
        KW_WORDS, q * n, q * n, q * n, q * n, q * n, q * n if has_b else 1, q * n if has_b else 1, k * n,
        k * n if has_m else 1, k * n, n, size_y * n, size_y * n if has_b else 1, size_y * n, k * wide, q * q, q * q, k,
        k + q + 1 + 2 * q * q, 2 * k * q + k * k, k * k, n * wide, wide * wide, size_y * size_y, 2 * q * q,
    ]
    return sizes^


def _reserve[O: KrylovOps](mut ops: O, n: Int, k: Int, size_y: Int) raises:
    """Every product form of a solve (m x n over k terms), once."""
    var q = 3 * k
    ops.reserve(k, n, k)
    ops.reserve(n, k, k)
    ops.reserve(k, k, n)
    ops.reserve(k, 1, n)
    ops.reserve(2 * k, n, q)
    ops.reserve(q, q, n)
    if size_y > 0:
        ops.reserve(size_y, n, size_y)
        ops.reserve(size_y, size_y, n)
        ops.reserve(k, size_y, n)
        ops.reserve(k, n, size_y)


def _identity(n: Int) -> List[Float32]:
    var eye = List[Float32](length=n * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the block's vectors)
        eye[i * n + i] = Float32(1.0)
    return eye^


def _part(words: List[Float32], at: Int, count: Int) -> List[Float32]:
    var part = List[Float32](capacity=count)
    for i in range(count):  # small-loop(a small matrix' words)
        part.append(words[at + i])
    return part^


def _sub(g: List[Float32], q: Int, index: List[Int]) -> List[Float32]:
    """The rows and columns `index` of the q x q matrix g."""
    var c = len(index)
    var part = List[Float32](capacity=c * c)
    for i in range(c):  # small-loop(the active columns)
        for j in range(c):
            part.append(g[index[i] * q + index[j]])
    return part^


def _numbers(values: List[Float32]) -> String:
    """A vector as a warning prints it."""
    var text = String("[")
    for i in range(len(values)):  # small-loop(the block's vectors)
        if i > 0:
            text = text + " "
        text = text + String(values[i])
    return text + "]"


def _set_row(mut history: List[Float32], row: Int, values: List[Float32], k: Int):
    """Row `row` of a history of k columns (the rows before it that nothing wrote are zeros, as SciPy's array)."""
    while len(history) < (row + 1) * k:  # small-loop(the history's new words)
        history.append(Float32(0.0))
    for j in range(k):  # small-loop(the block's vectors)
        history[row * k + j] = values[j]


def _norms(squares: List[Float32], at: Int, k: Int, mut norms: List[Float32]) raises -> Float32:
    """The k residual norms from their squares at `at`; answers their mean, SciPy's residualNorm."""
    var total = Float32(0.0)
    for j in range(k):  # small-loop(the block's vectors)
        var norm = tf_sqrt(abs(squares[at + j]))
        if not (norm <= KRY_HUGE):
            raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: the iteration left float32's range (a residual "
                + "norm is not finite); scale A and B, or pass X in a smaller range")
        norms[j] = norm
        total = tf_add(total, norm)
    return tf_div(total, Float32(k))


def _largest(values: List[Float32]) -> Float32:
    var top = Float32(0.0)
    for j in range(len(values)):  # small-loop(the block's vectors)
        top = max(top, abs(values[j]))
    return top


def _constrain[O: KrylovOps](mut ops: O, st: _Block, block: Int) raises:
    """SciPy's _applyConstraints on the first k rows of buffer `block`: V -= Y (Y^T B Y)^-1 (B Y)^T V."""
    var k = st.k
    var n = st.n
    ops.product(LB_E, block, st.byr, k, st.size_y, n, OP_NT)
    ops.product(LB_T, LB_E, LB_ZR, k, n, st.size_y, OP_NN)
    ops.cells[KC_SUB, 0, 0](block, 0, k * n, LB_T, 0, LB_T, 0)


def _rows_image[O: KrylovOps](mut ops: O, of: Int, dst: Int, src: Int, first: Int, st: _Block, every: Bool) raises:
    """Rows first .. first + k of dst = the matrix `of` times the same rows of src; without `every`, of the active
    columns alone."""
    var n = st.n
    for j in range(st.k):  # driver-loop: over the block's vectors, one product each
        if every or st.active[j]:
            ops.apply(of, dst, (first + j) * n, src, (first + j) * n)


def _combine[O: KrylovOps](mut ops: O, mut st: _Block, with_a: Bool) raises:
    """[X'; P'] = C S, and A and B of them by the same C (LB_IN); the next buffers become current."""
    var k = st.k
    var n = st.n
    var q = 3 * k
    var s_next = st.spare()
    ops.product(s_next, LB_IN, st.s_cur, 2 * k, n, q, OP_NN)
    if with_a:
        var as_next = LB_AS1 if st.as_cur == LB_AS0 else LB_AS0
        ops.product(as_next, LB_IN, st.as_cur, 2 * k, n, q, OP_NN)
        st.as_cur = as_next
    if st.has_b:
        var bs_next = LB_BS1 if st.bs_cur == LB_BS0 else LB_BS0
        ops.product(bs_next, LB_IN, st.bs_cur, 2 * k, n, q, OP_NN)
        st.bs_cur = bs_next
    else:
        st.bs_cur = s_next
    st.s_cur = s_next


def _residual[O: KrylovOps](mut ops: O, st: _Block) raises:
    """R = A X - diag(w) B X of the current X (diag(w) in LB_LAM), and the squared norms of its rows in LB_NRM."""
    var k = st.k
    var n = st.n
    ops.product(LB_T, LB_LAM, st.bs_cur, k, n, k, OP_NN)
    ops.cells[KC_AMB, LB_W_ONE, 0](LB_R, 0, k * n, st.as_cur, 0, LB_T, 0)
    ops.cells[KC_MUL, 0, 0](LB_T, 0, k * n, LB_R, 0, LB_R, 0)
    ops.product(LB_NRM, LB_T, LB_ONES, k, 1, n, OP_NN)


def _stepped[O: KrylovOps](mut ops: O, mut st: _Block, small: List[Float32], d: Int, last: Bool) raises -> List[Float32]:
    """`_advance`, then the iteration's one read: `_prepare`'s, or after the `last` step the norms and the eigen words. A
    column whose first eigensolver refused the small problem (KRY_RITZ_AGAIN, seen in that read) makes the step again with
    its other one: the blocks before the step are still whole, and become current first."""
    var s_was = st.s_cur
    var as_was = st.as_cur
    var bs_was = st.bs_cur
    var head = st.k + 3 * st.k + 1
    _advance(ops, st, small, d, False)
    var pack = _outcome(ops, st.k, head) if last else _prepare(ops, st)
    if pack[head - 1] == KRY_RITZ_AGAIN:
        st.s_cur = s_was
        st.as_cur = as_was
        st.bs_cur = bs_was
        _advance(ops, st, small, d, True)
        pack = _outcome(ops, st.k, head) if last else _prepare(ops, st)
    return pack^


def _advance[O: KrylovOps](mut ops: O, mut st: _Block, small: List[Float32], d: Int, again: Bool) raises:
    """One Rayleigh-Ritz update of the vectors and the residuals of the new X. `small`: the symmetric d x d matrix of the
    small problem, then the 3 k x d map of its eigenvectors into the rows of S. No wait past the upload's: the eigenvalues
    and the solver's verdict are read with the next read (`_ritz_values`). `again`: `_stepped`'s second step."""
    var k = st.k
    ops.load(LB_SMALL, small, d * d + 3 * k * d)
    ops.ritz(LB_SMALL, d, 3 * k, k, st.largest, LB_IN, LB_OUT, k, again)
    _combine(ops, st, True)
    ops.cells[KC_COPY, 0, 0](LB_LAM, 0, k * k, LB_IN, 6 * k * k, LB_IN, 0)
    _residual(ops, st)


def _prepare[O: KrylovOps](mut ops: O, st: _Block) raises -> List[Float32]:
    """W of the active columns from the residuals in hand (the preconditioner, the constraints, the B-projection on X),
    A W and B W, and the iteration's one read (LB_OUT): the k squared norms, the last small problem's eigen words, then
    S (A S)^T and S (B S)^T (q x q each, q = 3 k)."""
    var k = st.k
    var n = st.n
    var q = 3 * k
    var w = LB_R
    if st.has_m:
        # the preconditioner is applied to the active residuals
        _rows_image(ops, OF_M, LB_WB, LB_R, 0, st, False)
        w = LB_WB
    if st.size_y > 0:
        _constrain(ops, st, w)
    # W -= X ((B X)^T W)
    ops.product(LB_E, w, st.bs_cur, k, k, n, OP_NT)
    ops.product(LB_T, LB_E, st.s_cur, k, n, k, OP_NN)
    ops.cells[KC_AMB, LB_W_ONE, 0](st.s_cur, 2 * k * n, k * n, w, 0, LB_T, 0)
    _rows_image(ops, OF_A, st.as_cur, st.s_cur, 2 * k, st, False)
    if st.has_b:
        _rows_image(ops, LB_OF_B, st.bs_cur, st.s_cur, 2 * k, st, False)
    ops.product(LB_GA, st.s_cur, st.as_cur, q, q, n, OP_NT)
    ops.product(LB_GB, st.s_cur, st.bs_cur, q, q, n, OP_NT)
    var head = k + q + 1
    ops.cells[KC_COPY, 0, 0](LB_OUT, head, q * q, LB_GA, 0, LB_GA, 0)
    ops.cells[KC_COPY, 0, 0](LB_OUT, head + q * q, q * q, LB_GB, 0, LB_GB, 0)
    return _outcome(ops, k, head + 2 * q * q)


def _outcome[O: KrylovOps](mut ops: O, k: Int, count: Int) raises -> List[Float32]:
    """The first `count` words of LB_OUT at one wait, the k squared norms put at its front."""
    ops.cells[KC_COPY, 0, 0](LB_OUT, 0, k, LB_NRM, 0, LB_NRM, 0)
    return krylov_fetch(ops, LB_OUT, count)


def _ritz_values(pack: List[Float32], d: Int, q: Int, k: Int, largest: Bool, mut values: List[Float32]) -> Bool:
    """The k wanted eigenvalues of the last small problem (d x d, of an ops.ritz with q) from a read; False, `values` left as
    they were, when its solver did not converge or an eigenvalue is not finite."""
    if pack[k + q] != Float32(0.0):
        return False
    for i in range(d):  # small-loop(the eigenvalues)
        if not (abs(pack[k + i]) <= KRY_HUGE):
            return False
    for t in range(k):  # small-loop(the wanted pairs: SciPy's _get_indx)
        values[t] = pack[k + (d - 1 - t if largest else t)]
    return True


def _assemble(mut g: List[Float32], d: Int, k: Int, c: Int, average: Bool):
    """SciPy's block matrix of the Rayleigh-Ritz problem from the congruence g (d x d; blocks X: k, W: c, P: the rest):
    a block below the diagonal is the transpose of the one above it; a diagonal block is its symmetric part (gramA's)
    or its lower triangle on both sides (gramB's, which scipy.linalg.eigh reads so)."""
    for i in range(d):  # small-loop(the problem's rows)
        var bi = 0 if i < k else (1 if i < k + c else 2)
        for j in range(i):  # small-loop(the entries below the diagonal)
            var bj = 0 if j < k else (1 if j < k + c else 2)
            if bi != bj:
                g[i * d + j] = g[j * d + i]
            elif average:
                var mean = tf_mul(Float32(0.5), tf_add(g[i * d + j], g[j * d + i]))
                g[i * d + j] = mean
                g[j * d + i] = mean
            else:
                g[j * d + i] = g[i * d + j]


def _iterate[O: KrylovOps](mut ops: O, mut st: _Block, mut pack: List[Float32], use_p: Bool, forced: Bool, last: Bool,
                           mut restart: Bool, mut values: List[Float32], mut why: String) raises -> Int:
    """One iteration (module note) from the two Gram matrices in `pack`: the B-orthonormalization of
    the active W and P by Cholesky with SciPy's fallbacks (a P that fails restarts without it; a W that fails ends the
    iteration), the Rayleigh-Ritz problem (which restarts without P when it fails with it) and the update of the vectors.
    `pack` becomes the next iteration's read (after the `last` one, its norms and eigen words alone), `values` the k wanted
    Ritz values."""
    var k = st.k
    var q = 3 * k
    var head = k + q + 1
    var ga = _part(pack, head, q * q)
    var gb = _part(pack, head + q * q, q * q)
    var ir = List[Int]()
    var ip = List[Int]()
    for j in range(k):  # small-loop(the block's vectors)
        if st.active[j]:
            ip.append(k + j)
            ir.append(2 * k + j)
    var c = len(ir)
    var ur = _sub(gb, q, ir)
    if not ss_cholesky_upper(ur, c):
        return _RITZ_FACTOR
    var uir = ss_upper_inverse(ur, c)
    var uip = List[Float32]()
    if use_p:
        var up = _sub(gb, q, ip)
        if ss_cholesky_upper(up, c):
            uip = ss_upper_inverse(up, c)
            restart = forced
        else:
            restart = True
    for _ in range(2):  # small-loop(with the directions P, then without them)
        var d = (k + c) if restart else (k + 2 * c)
        # the columns of the basis [X, W U_W^-1, P U_P^-1] in the rows of S
        var basis = List[Float32](length=q * d, fill=Float32(0.0))
        for i in range(k):  # small-loop(the block's vectors)
            basis[i * d + i] = Float32(1.0)
        for s in range(c):  # small-loop(the active columns)
            for u in range(s + 1):
                basis[ir[u] * d + k + s] = uir[u * c + s]
                if not restart:
                    basis[ip[u] * d + k + c + s] = uip[u * c + s]
        var a = ss_product(basis, ss_product(ga, basis, q, q, d), d, q, d, True)
        var b = ss_product(basis, ss_product(gb, basis, q, q, d), d, q, d, True)
        _assemble(a, d, k, c, True)
        _assemble(b, d, k, c, False)
        var small = List[Float32]()
        if ss_reduced(a, b, basis, d, q, small):
            var s_was = st.s_cur
            var as_was = st.as_cur
            var bs_was = st.bs_cur
            var fresh = _stepped(ops, st, small, d, last)
            if _ritz_values(fresh, d, q, k, st.largest, values):
                pack = fresh^
                return _RITZ_OK
            # the update was made from no eigenvectors: the blocks before it are untouched and become current again
            st.s_cur = s_was
            st.as_cur = as_was
            st.bs_cur = bs_was
            why = String("the symmetric eigensolver did not converge")
        else:
            why = String("the Gram matrix of the basis is not positive definite")
        if restart:
            break
        restart = True
    return _RITZ_EIGH


def lobpcg_block[O: KrylovOps](mut ops: O, ask: LobpcgAsk, vectors: Int, mut answer: LobpcgAnswer) raises:
    """scipy.sparse.linalg.lobpcg's iteration branch (module note) on ops made with `lobpcg_block_sizes` and the
    matrices A, B (LB_OF_B) and M: the eigenvectors, n x k float32 words, at address `vectors` (where the ops' own
    arrays lie: KrylovOps.answer), the rest in `answer`."""
    var n = ask.n
    var k = ask.k
    var size_y = ask.size_y
    var q = 3 * k
    var tol = ask.tol
    _reserve(ops, n, k, size_y)
    var st = _Block(ask)
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    words[LB_W_ONE] = Float32(1.0)
    ops.load(KB_W, words, KW_WORDS)
    ops.cells[KC_ZERO_FLAG, 0, 0](LB_ONES, 0, n, LB_ONES, 0, LB_ONES, 0)
    if size_y > 0:
        # the constraints as rows, B Y, and (Y^T B Y)^-1 Y^T by the Cholesky factor of the small Gram matrix
        ops.load(LB_EYE, _identity(size_y), size_y * size_y)
        ops.given(LB_IO, ask.y, n * size_y)
        ops.product(LB_YR, LB_EYE, LB_IO, size_y, n, size_y, OP_NT)
        if ask.has_b:
            for j in range(size_y):  # driver-loop: over the constraints, one product each
                ops.apply(LB_OF_B, LB_BYR, j * n, LB_YR, j * n)
        ops.product(LB_GY, LB_YR, st.byr, size_y, size_y, n, OP_NT)
        var gram_y = krylov_fetch(ops, LB_GY, size_y * size_y)
        if not ss_cholesky_upper(gram_y, size_y):
            raise Error("ValueError: Linearly dependent constraints")
        var factor_y = ss_upper_inverse(gram_y, size_y)
        var turned = List[Float32](length=size_y * size_y, fill=Float32(0.0))
        for i in range(size_y):  # small-loop(the constraints)
            for j in range(size_y):
                turned[i * size_y + j] = factor_y[j * size_y + i]
        ops.load(LB_GY, ss_product(factor_y, turned, size_y, size_y, size_y), size_y * size_y)
        ops.product(LB_ZR, LB_GY, LB_YR, size_y, n, size_y, OP_NN)
    # X as rows, the constraints applied, then B-orthonormal by the Cholesky factor of X^T B X
    ops.load(LB_EYE, _identity(k), k * k)
    ops.given(LB_IO, ask.x, n * k)
    ops.product(LB_S0, LB_EYE, LB_IO, k, n, k, OP_NT)
    if size_y > 0:
        _constrain(ops, st, LB_S0)
    if ask.has_b:
        _rows_image(ops, LB_OF_B, LB_BS0, LB_S0, 0, st, True)
    ops.product(LB_GB, LB_S0, st.bs_cur, k, k, n, OP_NT)
    var gram_x = krylov_fetch(ops, LB_GB, k * k)
    if not ss_cholesky_upper(gram_x, k):
        raise Error("ValueError: Linearly dependent initial approximations")
    var factor_x = ss_upper_inverse(gram_x, k)
    var coef = List[Float32](length=2 * k * q + k * k, fill=Float32(0.0))
    for t in range(k):  # small-loop(the block's vectors)
        for r in range(t + 1):
            coef[t * q + r] = factor_x[r * k + t]
    ops.load(LB_IN, coef, 2 * k * q + k * k)
    _combine(ops, st, False)
    _rows_image(ops, OF_A, st.as_cur, st.s_cur, 0, st, True)
    # the initial Ritz vectors: the eigenvectors of X^T A X
    ops.product(LB_GA, st.s_cur, st.as_cur, k, k, n, OP_NT)
    var gram_a = krylov_fetch(ops, LB_GA, k * k)
    ss_from_lower(gram_a, k)
    for i in range(q):  # small-loop(the rows of S: the first k are X)
        for j in range(k):
            gram_a.append(Float32(1.0 if i == j else 0.0))
    var pack = _stepped(ops, st, gram_a, k, False)
    var values = List[Float32](length=k, fill=Float32(0.0))
    if not _ritz_values(pack, k, q, k, st.largest, values):
        raise Error("ValueError: mojolearn.sparse.linalg.lobpcg: X^T A X of the initial approximations is not finite "
            + "in float32, or its eigensolver did not converge; scale A, or pass X in a smaller range")
    _set_row(answer.lambda_history, 0, values, k)
    var norms = List[Float32](length=k, fill=Float32(0.0))
    var smallest = KRY_HUGE
    var best = ask.maxiter
    var restart = True
    var forced = False
    var ended = False
    var why = String("")
    var it = -1
    while it < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        it += 1
        var mean = _norms(pack, 0, k, norms)
        _set_row(answer.norm_history, it, norms, k)
        if mean < smallest:
            smallest = mean
            best = it
            st.s_best = st.s_cur
        elif mean > tf_ldexp(smallest, ask.restart_control):
            # SciPy's restart: A X and B X are made again from X, and the directions P are left out from now on
            forced = True
            _rows_image(ops, OF_A, st.as_cur, st.s_cur, 0, st, True)
            if ask.has_b:
                _rows_image(ops, LB_OF_B, st.bs_cur, st.s_cur, 0, st, True)
            pack = _prepare(ops, st)
        var left = 0
        for j in range(k):  # small-loop(the block's vectors: the soft locking)
            if not (norms[j] > tol):
                st.active[j] = False
            if st.active[j]:
                left += 1
        if left == 0:
            ended = True
            break
        var status = _iterate(ops, st, pack, it > 0, forced, it == ask.maxiter, restart, values, why)
        if status == _RITZ_FACTOR:
            answer.notices.append("Failed at iteration " + String(it) + " with accuracies " + _numbers(norms)
                + "\n not reaching the requested tolerance " + String(tol) + ".")
            ended = True
            break
        if status == _RITZ_EIGH:
            answer.notices.append("eigh failed at iteration " + String(it) + " with error\n" + why + "\n")
            ended = True
            break
        _set_row(answer.lambda_history, it + 1, values, k)
    if not ended:
        # the loop ran out: the residuals of the last X
        var mean = _norms(pack, 0, k, norms)
        if mean < smallest:
            smallest = mean
            best = it + 1
            st.s_best = st.s_cur
    _set_row(answer.lambda_history, it + 1, values, k)
    _set_row(answer.norm_history, it + 1, norms, k)
    if _largest(norms) > tol:
        answer.notices.append("Exited at iteration " + String(it) + " with accuracies \n" + _numbers(norms)
            + "\nnot reaching the requested tolerance " + String(tol) + ".\nUse iteration " + String(best)
            + " instead with accuracy \n" + String(smallest) + ".\n")
    # the postprocessing of the best X: the constraints again, then one exact Rayleigh-Ritz on it
    var s_x = st.s_best
    if size_y > 0:
        _constrain(ops, st, s_x)
    _rows_image(ops, OF_A, st.as_cur, s_x, 0, st, True)
    var bs_x = s_x
    if ask.has_b:
        _rows_image(ops, LB_OF_B, st.bs_cur, s_x, 0, st, True)
        bs_x = st.bs_cur
    ops.product(LB_GA, s_x, st.as_cur, k, k, n, OP_NT)
    ops.product(LB_GB, s_x, bs_x, k, k, n, OP_NT)
    ops.cells[KC_COPY, 0, 0](LB_OUT, 0, k * k, LB_GA, 0, LB_GA, 0)
    ops.cells[KC_COPY, 0, 0](LB_OUT, k * k, k * k, LB_GB, 0, LB_GB, 0)
    var last = krylov_fetch(ops, LB_OUT, 2 * k * k)
    var xax = _part(last, 0, k * k)
    var xbx = _part(last, k * k, k * k)
    ss_symmetric_part(xax, k)
    ss_symmetric_part(xbx, k)
    var small = List[Float32]()
    if not ss_reduced(xax, xbx, _identity(k), k, k, small):
        raise Error("ValueError: eigh has failed in lobpcg postprocessing")
    var as_x = st.as_cur
    var bs_last = st.bs_cur
    var s_out = LB_S0 if s_x != LB_S0 else LB_S1
    var as_out = LB_AS1 if as_x == LB_AS0 else LB_AS0
    var bs_out = s_out
    if ask.has_b:
        bs_out = LB_BS1 if bs_last == LB_BS0 else LB_BS0
    st.s_cur = s_out
    st.as_cur = as_out
    st.bs_cur = bs_out
    var final = List[Float32]()
    for attempt in range(2):  # small-loop(the column's first eigensolver, then its other one where that refused)
        ops.load(LB_SMALL, small, 2 * k * k)
        ops.ritz(LB_SMALL, k, k, k, ask.largest, LB_IN, LB_OUT, k, attempt > 0)
        ops.cells[KC_COPY, 0, 0](LB_LAM, 0, k * k, LB_IN, 2 * k * k, LB_IN, 0)
        ops.product(s_out, LB_IN, s_x, k, n, k, OP_NN)
        ops.product(as_out, LB_IN, as_x, k, n, k, OP_NN)
        if ask.has_b:
            ops.product(bs_out, LB_IN, bs_last, k, n, k, OP_NN)
        _residual(ops, st)
        final = _outcome(ops, k, 2 * k + 1)
        if final[2 * k] != KRY_RITZ_AGAIN:
            break
    if not _ritz_values(final, k, k, k, ask.largest, values):
        raise Error("ValueError: eigh has failed in lobpcg postprocessing")
    _ = _norms(final, 0, k, norms)
    # the answer as columns: a product with the identity
    ops.product(LB_IO, s_out, LB_EYE, n, k, k, OP_TN)
    ops.answer(LB_IO, n * k, vectors, 0)
    answer.rows = best + 2
    _set_row(answer.lambda_history, best + 1, values, k)
    _set_row(answer.norm_history, best + 1, norms, k)
    var kept_values = _part(answer.lambda_history, 0, answer.rows * k)
    var kept_norms = _part(answer.norm_history, 0, answer.rows * k)
    answer.lambda_history = kept_values^
    answer.norm_history = kept_norms^
    answer.values = values.copy()
    if _largest(norms) > tol:
        answer.notices.append("Exited postprocessing with accuracies \n" + _numbers(norms)
            + "\nnot reaching the requested tolerance " + String(tol) + ".")
