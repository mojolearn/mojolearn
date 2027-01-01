# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LOBPCG, THE ONE BODY OF BOTH COLUMNS (lane w709; scikit-learn's eigen_solver='lobpcg' of SpectralEmbedding and
SpectralClustering): the locally optimal block preconditioned conjugate gradient method (Knyazev 2001,
doi:10.1137/S1064827500366124; SciPy's scipy.sparse.linalg.lobpcg), without a preconditioner ('lobpcg') or with a multigrid
cycle M of the Laplacian for one ('amg'; PRECONDITIONED: M times the residuals, less its part along the iterates, takes their
place in the basis, and the stopping test reads the residuals themselves), for the k largest algebraic eigenpairs of the
NEGATED graph Laplacian, which are the k smallest of the Laplacian (the operator the Lanczos of
spectral/impl/sparse/solver/detail/lanczos.mojo is given too).

`lobpcg_largest` is the method; the vectors and every operation on them belong to a `LobpcgOps`: LobpcgHostOps
(spectral/host/lobpcg_host.mojo, every core) and LobpcgDeviceOps (spectral/impl/sparse/solver/detail/lobpcg_device.mojo,
one launch an operation). The operations are the identity profile's matrix product (gemm/contract.mojo), the Laplacian's
matrix-vector product in the order of spectral/spmv_order.mojo, the one dense symmetric eigensolver
(x_decomp `eigh_into` / `eigh_op_sym_host`) and the element cells below, so the two columns hold the same bits.

ONE ITERATION. The basis S is 3 m rows of n: the previous directions P, the residuals W, the iterates X (m = k + 1: one
guard vector past the wanted ones, as scikit-learn asks of SciPy's). With A the operator:
  G = S S^T; the diagonal of its W block is the squared residual norms of the X in hand: the stopping test
  A W (m products; A P is carried along with P, A X was taken for the residual), H = S (A S)^T
  the Rayleigh-Ritz step on span(S): G scaled to a unit diagonal, G = U s U^T, the directions with s <= LOBPCG_CUT
    dropped (nearly dependent rows, and the zero rows of the first pass), T = D U s^(-1/2), T^T H T = Y theta Y^T
  X' = the top m rows of (T Y)^T S; P' = the same combinations without their X part
  A X' by m products, W' = A X' - theta X'

A repeated eigenvalue (a graph of several components has a 0 for each) needs no special case: the block holds its
eigenvectors side by side.

THE START: hashed uniform rows centred on 0, and, for the normalized Laplacian, D^(1/2) 1 as the last one, its exact null
vector (scikit-learn sets the first column of X to `dd` for the same reason).

THE STOPPING TEST is SciPy's: the residual norm of EVERY row of the block, the guard row too, at most `tolerance`
(absolute). The guard is not returned, but while it still moves the block may hold a wrong pair: a wanted row can sit at
an eigenvector further in (its residual is small there) until the direction it missed grows out of the guard. SciPy
remembers a row that passed once and leaves it out of the next residuals and directions; here all rows must pass at one
iteration, which is no weaker. A norm at most LOBPCG_ATTAIN times the largest Rayleigh quotient met passes too: below it
a float32 residual is rounding. At most LOBPCG_MAX_ITERATIONS (scikit-learn's maxiter).

THE TOLERANCE of eigen_tol='auto' is the 1e-5 of the Lanczos route, not SciPy's n * sqrt(eps): in float32 that is 0.35
at a thousand rows, and in float64 it is looser than 1e-5 from 672 rows on, so an unset tolerance here is the tighter of
the two wherever the size matters.

State: none. The iterations are serial by nature (each is made from the one before); each operation is parallel.
"""
from std.math import isfinite
from checks.numerics import ftz, identical_div, identical_mul, identical_mul_add, identical_sqrt
from core.splitmix64 import splitmix64_finalizer
from gemm.contract import OP_NN, OP_NT, OP_TN
from spectral.impl.sparse.solver.lanczos_types import LanczosStatus

#: The buffers of a LobpcgOps: S and A S (3 m x n), their next values, and the q x q (q = 3 m) small matrices.
comptime LOB_S = 0
comptime LOB_AS = 1
comptime LOB_S_NEXT = 2
comptime LOB_AS_NEXT = 3
comptime LOB_G = 4
comptime LOB_H = 5
comptime LOB_W = 6  # q eigenvalues
comptime LOB_U = 7
comptime LOB_T = 8
comptime LOB_B = 9
comptime LOB_C = 10
comptime LOB_D = 11  # n: D^(1/2) 1 of the normalized Laplacian (unread for the plain one)
comptime LOB_R = 12  # 2 q: the stopping test's words (`LOB_CELL_STOP`)
comptime LOB_BUFFERS = 13
#: m x n: the residuals of a preconditioned solve, which alone has it (`take_cycle`; its LOB_R holds m words more)
comptime LOB_E = LOB_BUFFERS

#: The element cells (`lobpcg_cell`).
comptime LOB_CELL_GRAM = 0
comptime LOB_CELL_BASIS = 1
comptime LOB_CELL_PROJECT = 2
comptime LOB_CELL_COEF_X = 3
comptime LOB_CELL_COEF_P = 4
comptime LOB_CELL_RESIDUAL = 5
comptime LOB_CELL_START = 6
comptime LOB_CELL_START_NULL = 7  # LOB_CELL_START with D^(1/2) 1 as the last row
comptime LOB_CELL_STOP = 8
comptime LOB_CELL_STOP_APART = 9  # LOB_CELL_STOP, then the squares of the residuals that stand apart
comptime LOB_CELL_LESS = 10
comptime LOB_CELL_SHIFT = 11

#: THE TRUNCATED SVD AHEAD OF THE ITERATION (lane w1289d; UMAP's init='tswspectral'). The negated normalized Laplacian A has
#: its eigenvalues in [-2, 0], so 2 I + A = I + D^(-1/2) W D^(-1/2) is positive semidefinite: its singular vectors are A's
#: eigenvectors, and its k largest singular values belong to the k eigenvectors that are wanted. The randomized truncated
#: SVD (Halko, Martinsson and Tropp 2011, doi:10.1137/090771806, algorithm 4.3): the block of k + 1 hashed rows, one row of
#: oversampling, goes through this many products by 2 I + A, and the projected problem on the span found is the iteration's
#: own first Rayleigh-Ritz step, whose answer is the block the conjugate gradients go on from. A product at most doubles a
#: row, so four leave float32's range untouched, and a direction of singular value 1 keeps (1/2)^8 = 0.0039 of a squared
#: length beside one of 2, above LOBPCG_CUT: no wanted direction is taken for a dependent one.
comptime LOBPCG_SVD_PASSES = 4

#: WHICH DIRECTIONS OF THE BASIS THE RAYLEIGH-RITZ STEP KEEPS: those whose eigenvalue s of the unit-diagonal Gram matrix
#: is above this. SciPy's lobpcg meets a dependent basis as a Cholesky factor that fails, and restarts without the
#: directions P; here the dependent combination alone is left out. The value is sqrt(eps), eps = 2^-23 of float32,
#: from the two errors a cut c trades: a kept direction is divided by sqrt(s), so the rounding eps of the Gram matrix
#: reaches the small eigenproblem as eps / s, at most eps / c; a dropped one takes at most c (of the unit-length rows,
#: squared) out of the span. eps / c + c is least at c = sqrt(eps). It needs no size: the diagonal is 1, so the
#: eigenvalues average 1 whatever n, k and the graph's scale. (SciPy's own default tolerance, n * sqrt(eps), bounds a
#: residual, not a rank, and is no rule here: it passes 1, which drops everything, at 2897 rows.)
comptime LOBPCG_CUT = Float32(3.4526698300124393e-04)
#: WHEN A RESIDUAL IS ROUNDING: at most this times the largest Rayleigh quotient met (at most the operator's norm). The
#: residual of a unit row x is A x - theta x in float32, whose unit roundoff is u = 2^-24, and eight operations round at
#: that scale: the operator's product, the residual's fused multiply-add, and the six that make theta (the Gram matrices
#: G and H, the basis T, the products H T and T^T (H T), the small eigenproblem). 8 u = 2^-21. Counted from the
#: operations, not from any graph: the rows are of unit length and the quotient carries the operator's scale, so neither n,
#: k nor the weights enter. It is an estimate of the floor and no bound (a row of many entries rounds more than once), and
#: it decides only below `tolerance` / 2^-21: a graph whose residual stays above both stops at LOBPCG_MAX_ITERATIONS and
#: says it did not converge.
comptime LOBPCG_ATTAIN = Float32(4.76837158203125e-07)
comptime LOBPCG_MAX_ITERATIONS = 2000

comptime LobPtr = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _root_recip(x: Float32) -> Float32:
    """1 / sqrt(x) for x > 0, else 0."""
    return ftz(identical_div(Float32(1), ftz(identical_sqrt(x)))) if x > Float32(0) else Float32(0)


@always_inline
def _start(seed: UInt64, i: Int) -> Float32:
    """Element `i` of the start: the hash of `lanczos_v0`, its top 24 bits scaled by 2^-24, minus 0.5 (exact)."""
    var z = splitmix64_finalizer(seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1))
    var top = Int32(UInt32((z >> 40) & UInt64(0xFFFFFF))) - Int32(8388608)
    return Float32(top) * Float32(5.9604644775390625e-08)


@always_inline
def lobpcg_cell[CELL: Int](a: LobPtr, b: LobPtr, c: LobPtr, at: Int, q: Int, m: Int, n: Int, seed: UInt64) -> Float32:
    """Element `at` of one elementwise step, a pure function of its operands' bits (q = 3 m):
      GRAM      q x q: a = G; the symmetric unit-diagonal form D G D, D = diag(G)^(-1/2), a zero row left zero
      BASIS     q x q: a = U, b = s, c = G; T[i, j] = D[i] U[i, j] s[j]^(-1/2), a dropped direction 0
      PROJECT   q x q: a = T^T H T, b = s; its symmetric part, a dropped direction decoupled below every eigenvalue
      COEF_X    m x q: a = T Y; row i the coefficients of the i-th of the top m Ritz vectors
      COEF_P    m x q: the same with the X part of the basis (its last m entries) left out
      RESIDUAL  m x n: a = A X, b = X, c = the m Ritz values; A x - theta x
      START     m x n: the hashed start; START_NULL: its last row a = D^(1/2) 1
      STOP      2 q: a = G, b = H; diag(G), then diag(H). STOP_APART: 2 q + m, then the diagonal of the m x m c.
      LESS      m x n: a - b
      SHIFT     m x n: a = A X, b = X; (2 I + A) x, one pass of the truncated SVD's range (`LOBPCG_SVD_PASSES`)."""
    comptime if CELL == LOB_CELL_GRAM or CELL == LOB_CELL_BASIS or CELL == LOB_CELL_PROJECT:
        var i = at // q
        var j = at - i * q
        comptime if CELL == LOB_CELL_GRAM:
            var gi = a.unsafe_load(i * q + i)
            var gj = a.unsafe_load(j * q + j)
            if i == j:
                return Float32(1) if gi > Float32(0) else Float32(0)
            var mean = ftz(identical_mul(Float32(0.5), ftz(a.unsafe_load(i * q + j) + a.unsafe_load(j * q + i))))
            return ftz(identical_mul(ftz(identical_mul(mean, _root_recip(gi))), _root_recip(gj)))
        elif CELL == LOB_CELL_BASIS:
            var s = b.unsafe_load(j)
            if not (s > LOBPCG_CUT):
                return Float32(0)
            var scaled = ftz(identical_mul(a.unsafe_load(i * q + j), _root_recip(c.unsafe_load(i * q + i))))
            return ftz(identical_mul(scaled, _root_recip(s)))
        else:
            var kept = b.unsafe_load(i) > LOBPCG_CUT and b.unsafe_load(j) > LOBPCG_CUT
            if kept:
                return ftz(identical_mul(Float32(0.5), ftz(a.unsafe_load(i * q + j) + a.unsafe_load(j * q + i))))
            if i != j:
                return Float32(0)
            # below every eigenvalue: of a negative semidefinite operator none lies below minus the sum of its diagonal's
            # sizes, of one of norm at most 1 none below -1 (`sizes` starts at 1)
            var sizes = Float32(1)
            for r in range(q):  # driver-loop: over the small matrix's diagonal
                sizes = ftz(sizes + abs(a.unsafe_load(r * q + r)))
            return ftz(identical_mul(Float32(-2), sizes))
    elif CELL == LOB_CELL_COEF_X or CELL == LOB_CELL_COEF_P:
        var i = at // q
        var j = at - i * q
        comptime if CELL == LOB_CELL_COEF_P:
            if j >= 2 * m:
                return Float32(0)
        return a.unsafe_load(j * q + (q - m + i))
    elif CELL == LOB_CELL_STOP or CELL == LOB_CELL_STOP_APART:
        comptime if CELL == LOB_CELL_STOP_APART:
            if at >= 2 * q:
                return c.unsafe_load((at - 2 * q) * (m + 1))
        return a.unsafe_load(at * (q + 1)) if at < q else b.unsafe_load((at - q) * (q + 1))
    elif CELL == LOB_CELL_SHIFT:
        return ftz(identical_mul_add(Float32(2), b.unsafe_load(at), a.unsafe_load(at)))
    elif CELL == LOB_CELL_LESS:
        return ftz(a.unsafe_load(at) - b.unsafe_load(at))
    elif CELL == LOB_CELL_RESIDUAL:
        return ftz(identical_mul_add(-c.unsafe_load(at // n), b.unsafe_load(at), a.unsafe_load(at)))
    else:
        comptime if CELL == LOB_CELL_START_NULL:
            if at >= (m - 1) * n:
                return a.unsafe_load(at - (m - 1) * n)
        return _start(seed, at)


trait LobpcgOps:
    """The vectors of one solve and the operations on them (module note). A buffer is one of LOB_*; `*_row` is an offset
    in rows of its width. Operations run in the order they are asked for."""

    def product(mut self, dst: Int, dst_row: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        """dst[dst_row ..] = op(a) op(b), m x n over k terms (gemm/contract.mojo); dst is neither a nor b, and dst_row
        is 0, or 2 m with dst LOB_S_NEXT (its X rows)."""
        ...

    def apply(mut self, row: Int, count: Int) raises:
        """A S[row + i] into A S's row row + i, i < count."""
        ...

    def precondition(mut self, m: Int) raises:
        """M times the m rows of LOB_E into the first m rows of LOB_S_NEXT (a preconditioned solve alone, as the next)."""
        ...

    def product_x(mut self, dst: Int, a: Int, m: Int, n: Int, k: Int, op: Int) raises:
        """`product` into dst's first rows with the X rows of S for b."""
        ...

    def eigh(mut self, a: Int, w: Int, v: Int, q: Int) raises:
        """The symmetric q x q `a` (consumed): eigenvalues ascending into w, eigenvectors in the columns of v."""
        ...

    def cells[CELL: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int, b_at: Int, c: Int,
                         c_at: Int, q: Int, m: Int, n: Int, seed: UInt64) raises:
        """dst[dst_at + i] = lobpcg_cell[CELL](a + a_at, b + b_at, c + c_at, i, ...), i < count."""
        ...

    def advance(mut self) raises:
        """The next S and A S become the current ones."""
        ...

    def stop(mut self, mut words: List[Float32]) raises:
        """LOB_R read back into `words` (2 q, or 2 q + m, the caller's): the one read of an iteration. An eigensolve asked
        for since the last one that did not converge raises here at the latest."""
        ...

    def values(mut self, q: Int) raises -> List[Float32]:
        """The q words of LOB_W, read back."""
        ...


def lobpcg_direct(n: Int, k: Int) -> Bool:
    """The graph is too small for a block of 3 (k + 1) vectors: scikit-learn (manifold/_spectral_embedding.py) takes the
    dense eigensolver below 5 k + 1 nodes, and so do both columns."""
    return n < 5 * k + 1


def lobpcg_largest[O: LobpcgOps, PRECONDITIONED: Bool = False, TRUNCATED_SVD: Bool = False](
    mut ops: O, n: Int, k: Int, tolerance: Float32, seed: UInt64, null_start: Bool, mut eigenvalues: List[Float32],
    max_iterations: Int = LOBPCG_MAX_ITERATIONS,
) raises -> LanczosStatus:
    """The k largest algebraic eigenpairs (module note) for n >= 5 k + 1 rows. S and A S hold zeros on entry. On return
    the eigenvectors are the last k rows of S (3 (k + 1) x n), ascending, orthonormal; `eigenvalues` their values. The
    status says how the solve ended: its residual is the block's largest (the guard's included), `restarts` 0. The
    operator is negative semidefinite (the negated Laplacian) or of norm at most 1 (sparse.linalg.svds, lane w740).
    PRECONDITIONED: `ops` has taken a cycle. TRUNCATED_SVD: the block is warmed by one (`LOBPCG_SVD_PASSES`; A the negated
    normalized Laplacian)."""
    var m = k + 1
    var q = 3 * m
    var x_at = 2 * m * n
    var squares = 2 * q if PRECONDITIONED else m  # where the residuals' m squares stand among `stop`'s words
    if null_start:
        ops.cells[LOB_CELL_START_NULL](LOB_S, x_at, m * n, LOB_D, 0, LOB_D, 0, LOB_D, 0, q, m, n, seed)
    else:
        ops.cells[LOB_CELL_START](LOB_S, x_at, m * n, LOB_D, 0, LOB_D, 0, LOB_D, 0, q, m, n, seed)
    ops.apply(2 * m, m)
    comptime if TRUNCATED_SVD:
        for _ in range(LOBPCG_SVD_PASSES):  # driver-loop: over the passes, each a product by the one before
            ops.cells[LOB_CELL_SHIFT](LOB_S, x_at, m * n, LOB_AS, x_at, LOB_S, x_at, LOB_S, x_at, q, m, n, seed)
            ops.apply(2 * m, m)
    var status = LanczosStatus.empty()
    var largest = Float32(0)
    var before = List[Float32](length=q, fill=Float32(0))  # diag(G) of the pass that made the H read now
    # diag(G), diag(H) and, of a preconditioned solve, the residuals' squares: `stop`'s words
    var small = List[Float32](length=2 * q + m if PRECONDITIONED else 2 * q, fill=Float32(0))
    var step = 0
    while True:  # driver-loop: over the iterations, each made from the one before
        ops.product(LOB_G, 0, LOB_S, LOB_S, q, q, n, OP_NT)
        if step > 0:
            comptime if PRECONDITIONED:
                ops.product(LOB_C, 0, LOB_E, LOB_E, m, m, n, OP_NT)
                ops.cells[LOB_CELL_STOP_APART](LOB_R, 0, 2 * q + m, LOB_G, 0, LOB_H, 0, LOB_C, 0, q, m, n, seed)
            else:
                ops.cells[LOB_CELL_STOP](LOB_R, 0, 2 * q, LOB_G, 0, LOB_H, 0, LOB_H, 0, q, m, n, seed)
            ops.stop(small)
            for i in range(q):  # small-loop(3 (k + 1) Rayleigh quotients of the pass before)
                if before[i] > Float32(0):
                    largest = max(largest, abs(small[q + i] / before[i]))
                before[i] = small[i]
            var worst = Float32(0)
            for r in range(squares, squares + m):  # small-loop(the block's k + 1 residuals)
                var square = small[r]
                if not isfinite(square):
                    var asked = String("eigen_solver='lobpcg'")
                    comptime if TRUNCATED_SVD:
                        asked = String("init='tswspectral'")
                    elif PRECONDITIONED:
                        asked = String("eigen_solver='amg'")
                    raise Error("ValueError: " + asked + ": the iteration left float32's range")
                worst = max(worst, square)
            worst = ftz(identical_sqrt(worst))
            status.iterations = step
            status.residual = worst
            if worst <= max(tolerance, LOBPCG_ATTAIN * largest):
                status.converged = True
                break
            if step >= max_iterations:
                break
            ops.apply(m, m)
        ops.product(LOB_H, 0, LOB_S, LOB_AS, q, q, n, OP_NT)
        ops.cells[LOB_CELL_GRAM](LOB_B, 0, q * q, LOB_G, 0, LOB_G, 0, LOB_G, 0, q, m, n, seed)
        ops.eigh(LOB_B, LOB_W, LOB_U, q)
        ops.cells[LOB_CELL_BASIS](LOB_T, 0, q * q, LOB_U, 0, LOB_W, 0, LOB_G, 0, q, m, n, seed)
        ops.product(LOB_B, 0, LOB_H, LOB_T, q, q, q, OP_NN)
        ops.product(LOB_C, 0, LOB_T, LOB_B, q, q, q, OP_TN)
        ops.cells[LOB_CELL_PROJECT](LOB_B, 0, q * q, LOB_C, 0, LOB_W, 0, LOB_C, 0, q, m, n, seed)
        ops.eigh(LOB_B, LOB_W, LOB_U, q)
        ops.product(LOB_C, 0, LOB_T, LOB_U, q, q, q, OP_NN)
        ops.cells[LOB_CELL_COEF_X](LOB_B, 0, m * q, LOB_C, 0, LOB_C, 0, LOB_C, 0, q, m, n, seed)
        ops.product(LOB_S_NEXT, 2 * m, LOB_B, LOB_S, m, n, q, OP_NN)
        ops.cells[LOB_CELL_COEF_P](LOB_B, 0, m * q, LOB_C, 0, LOB_C, 0, LOB_C, 0, q, m, n, seed)
        ops.product(LOB_S_NEXT, 0, LOB_B, LOB_S, m, n, q, OP_NN)
        ops.product(LOB_AS_NEXT, 0, LOB_B, LOB_AS, m, n, q, OP_NN)
        ops.advance()
        ops.apply(2 * m, m)
        comptime if PRECONDITIONED:
            ops.cells[LOB_CELL_RESIDUAL](LOB_E, 0, m * n, LOB_AS, x_at, LOB_S, x_at, LOB_W, q - m, q, m, n, seed)
            # W = M R less its part along X, as SciPy's: M enlarges what rounding leaves of R along the vector the Laplacian
            # takes to 0 by up to 1e5, which would bury the direction that is wanted. (The next S and A S are free here)
            ops.precondition(m)
            ops.product_x(LOB_C, LOB_S_NEXT, m, m, n, OP_NT)
            ops.product_x(LOB_AS_NEXT, LOB_C, m, n, m, OP_NN)
            ops.cells[LOB_CELL_LESS](LOB_S, m * n, m * n, LOB_S_NEXT, 0, LOB_AS_NEXT, 0, LOB_AS_NEXT, 0, q, m, n, seed)
        else:
            ops.cells[LOB_CELL_RESIDUAL](LOB_S, m * n, m * n, LOB_AS, x_at, LOB_S, x_at, LOB_W, q - m, q, m, n, seed)
        step += 1
    var words = ops.values(q)
    eigenvalues = List[Float32](capacity=k)
    for i in range(q - k, q):  # small-loop(the k eigenvalues)
        eigenvalues.append(words[i])
    return status^
