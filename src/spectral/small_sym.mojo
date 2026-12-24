# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SMALL SYMMETRIC PROBLEMS OF THE BLOCK SOLVERS (lane w811, 2026-12-24; spectral/lobpcg_block.mojo): the Cholesky
factor of a Gram matrix, the inverse of that factor, and the symmetric-definite generalized eigenproblem
A v = w B v of two matrices of a few rows (at most three times the block), as LAPACK's sygvd solves it for
scipy.linalg.eigh(A, B): B = U^T U, C = U^-T A U^-1, C = Z diag(w) Z^T by the library's one dense symmetric eigensolver
on the solve's column (lane w830: spectral/krylov.mojo `KrylovOps.symmetric`, linalg.eigh's and PCA's solve on the
device, its twin x_decomp/eigh_ops_host.mojo on the host), V = U^-1 Z, so that V^T B V = I.

WHY THE REST IS ON THE HOST, ON BOTH COLUMNS. These matrices are a handful of words (q^2 for q <= 3 k, k the block), they
arrive with the one read of an iteration that the stopping test needs anyway, and their answer decides what the host does
next (a factor that fails restarts the iteration or ends it). Both columns run this file, so the bits are the same by
construction; every product and sum is one rounded float32 operation in a written order (x_decomp/eigh_tridiag_cells.mojo
`tf_*`), so the x86-64 and the Arm host agree too.

Searched before adding: linalg.eigh refuses b ("no generalized symmetric eigensolver", gemm/linalg_fn_entry.mojo); the
Cholesky kernels of cholesky/ factor a device matrix of data size, one launch a panel, and wait.

A matrix is a list of n * n words, row major. State: none. The matrices are small (n <= 3 k), but a block of a few
hundred vectors makes them a few hundred rows: the products' rows and the triangular inverse's columns, which are
independent, are split over the host's cores (core/host_parallel.mojo; the grain rule keeps a small one on the calling
thread). The Cholesky factor is a chain by nature: each row is made from the ones before."""
from core.host_parallel import host_parallelize
from spectral.krylov import KrylovOps
from spectral.krylov_cells import KRY_HUGE
from spectral.krylov_small import f32_words
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_mul, tf_sqrt

#: `ss_generalized`'s answers
comptime SS_OK = 0
comptime SS_NOT_DEFINITE = 1  # B's factor met a pivot that is not positive (scipy's LinAlgError)
comptime SS_NO_CONVERGENCE = 2  # the eigensolver did not converge, or an entry is not finite


def ss_cholesky_upper(mut a: List[Float32], n: Int) -> Bool:
    """a = U^T U, U upper triangular, in place (scipy.linalg.cholesky's default: the upper triangle is read, the part
    below the diagonal is set to 0). False when a pivot is not a positive finite number: the matrix is not positive
    definite to float32 (LinAlgError)."""
    for j in range(n):  # small-loop(the factor's rows)
        var s = a[j * n + j]
        for k in range(j):  # small-loop(the rows above)
            s = tf_fma(-a[k * n + j], a[k * n + j], s)
        if not (s > Float32(0.0)) or not (s <= KRY_HUGE):
            return False
        var d = tf_sqrt(s)
        a[j * n + j] = d
        for i in range(j + 1, n):  # small-loop(the row's entries right of the diagonal)
            var t = a[j * n + i]
            for k in range(j):  # small-loop(the rows above)
                t = tf_fma(-a[k * n + j], a[k * n + i], t)
            a[j * n + i] = tf_div(t, d)
    for i in range(n):  # small-loop(the part below the diagonal)
        for j in range(i):
            a[i * n + j] = Float32(0.0)
    return True


def ss_upper_inverse(u: List[Float32], n: Int) -> List[Float32]:
    """The inverse of the upper triangular u (nonzero diagonal), upper triangular. A column is one back substitution
    and no column reads another, so the columns are split over the host's cores."""
    var x = List[Float32](length=n * n, fill=Float32(0.0))
    var pu = f32_words(u)
    var px = f32_words(x)

    def column(j: Int) {imm pu, imm px, imm n}:
        px.unsafe_store(j * n + j, tf_div(Float32(1.0), pu.unsafe_load(j * n + j)))
        for i in range(j - 1, -1, -1):  # the column's entries above the diagonal, upward
            var s = Float32(0.0)
            for k in range(i + 1, j + 1):  # the solved entries below
                s = tf_fma(pu.unsafe_load(i * n + k), px.unsafe_load(k * n + j), s)
            px.unsafe_store(i * n + j, tf_div(-s, pu.unsafe_load(i * n + i)))

    host_parallelize(column, n, n * n * n // 6)
    _ = len(u)  # read and written through their addresses by the tasks above
    _ = len(x)
    return x^


def ss_product(a: List[Float32], b: List[Float32], m: Int, k: Int, n: Int, a_turned: Bool = False) -> List[Float32]:
    """The m x n product of a (m x k; with `a_turned` the transpose of a k x m matrix) and b (k x n), each entry one
    ascending chain of fused steps; the rows are split over the host's cores (a small product stays on the calling
    thread by the split's grain rule), which changes no bit: a row is made of its own chains."""
    var c = List[Float32](length=m * n, fill=Float32(0.0))
    var pa = f32_words(a)
    var pb = f32_words(b)
    var pc = f32_words(c)

    def row(i: Int) {imm pa, imm pb, imm pc, imm m, imm k, imm n, imm a_turned}:
        for j in range(n):  # the row's entries
            var s = Float32(0.0)
            if a_turned:
                for t in range(k):  # the terms
                    s = tf_fma(pa.unsafe_load(t * m + i), pb.unsafe_load(t * n + j), s)
            else:
                for t in range(k):  # the terms
                    s = tf_fma(pa.unsafe_load(i * k + t), pb.unsafe_load(t * n + j), s)
            pc.unsafe_store(i * n + j, s)

    host_parallelize(row, m, m * n * k)
    _ = len(a)  # read and written through their addresses by the tasks above
    _ = len(b)
    _ = len(c)
    return c^


def ss_symmetric_part(mut a: List[Float32], n: Int):
    """a = (a + a^T) / 2 in place."""
    for i in range(n):  # small-loop(the rows)
        for j in range(i):  # small-loop(the entries below the diagonal)
            var mean = tf_mul(Float32(0.5), tf_add(a[i * n + j], a[j * n + i]))
            a[i * n + j] = mean
            a[j * n + i] = mean


def ss_from_lower(mut a: List[Float32], n: Int):
    """The upper triangle takes the lower one's entries (scipy.linalg.eigh reads the lower triangle alone)."""
    for i in range(n):  # small-loop(the rows)
        for j in range(i):  # small-loop(the entries below the diagonal)
            a[j * n + i] = a[i * n + j]


def ss_eigh[O: KrylovOps](mut ops: O, a: List[Float32], n: Int, mut w: List[Float32], mut v: List[Float32]) raises -> Int:
    """The symmetric a = V diag(w) V^T: w ascending, eigenvector c in column c of v, on the solve's column (`ops`).
    SS_OK or SS_NO_CONVERGENCE."""
    w = List[Float32](length=n, fill=Float32(0.0))
    v = List[Float32](length=n * n, fill=Float32(0.0))
    if not ops.symmetric(n, a, w, v):
        return SS_NO_CONVERGENCE
    for i in range(n):  # small-loop(the eigenvalues)
        if not (abs(w[i]) <= KRY_HUGE):
            return SS_NO_CONVERGENCE
    return SS_OK


def ss_generalized[O: KrylovOps](mut ops: O, a: List[Float32], b: List[Float32], n: Int, mut w: List[Float32],
                                 mut v: List[Float32]) raises -> Int:
    """A v = w B v for the symmetric a and the symmetric positive definite b (both whole, n x n): w ascending, the
    eigenvectors in the columns of v with V^T B V = I (module note). SS_OK, SS_NOT_DEFINITE or SS_NO_CONVERGENCE."""
    var u = b.copy()
    if not ss_cholesky_upper(u, n):
        return SS_NOT_DEFINITE
    var inverse = ss_upper_inverse(u, n)
    var right = ss_product(a, inverse, n, n, n)
    var c = ss_product(inverse, right, n, n, n, True)
    ss_symmetric_part(c, n)
    var z = List[Float32]()
    var status = ss_eigh(ops, c, n, w, z)
    if status != SS_OK:
        return status
    v = ss_product(inverse, z, n, n, n)
    return SS_OK
