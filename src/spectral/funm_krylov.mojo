# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RESTARTED KRYLOV METHOD FOR f(t A) b, THE ONE BODY OF BOTH COLUMNS (lane w811, 2026-12-24):
scipy.sparse.linalg.funm_multiply_krylov as scipy/sparse/linalg/_funm_multiply_krylov.py of SciPy 1.18.1 states it (M.
Eiermann and O. G. Ernst, SIAM J. Numer. Anal. 44 (2006) 2481, doi:10.1137/050633846; Afanasjew, Eiermann, Ernst and
Guettel, Linear Algebra Appl. 429 (2008) 2293): cycles of m Arnoldi steps; after cycle r the projected matrix H is the
(r m) x (r m) block lower triangular matrix of the cycles' Hessenberg matrices, each joined to the one before by its
last subdiagonal entry; y += norm(b) V_r f(t H)[rows of cycle r, 0]; a cycle starts from the last basis vector of the
one before, and the method stops when an update's norm is at most max(atol, rtol norm(b)), at max_restarts cycles, or at
a breakdown (the basis spans an invariant subspace, so the answer is exact).

Searched before adding: sparse.linalg.expm_multiply (pkpd/expm_bodies.mojo `pk_expm_affine`) is the truncated Taylor
series of the exponential alone; linalg.funm (decomposition/matrix_fn_entry.mojo) takes the dense matrix. Nothing
evaluated a named function of a sparse matrix on a vector.

A driver, as the solvers of spectral/krylov.mojo, on a `KrylovOps` (the two columns hold the same bits):
  - THE ARNOLDI STEP IS THE LIBRARY'S ONE (spectral/krylov.mojo `_arnoldi_image`, `_arnoldi_column`, the steps of
    spectral/krylov_cells.mojo: gmres' and eigs'): the classical Gram-Schmidt made twice, two matrix products a pass in
    place of SciPy's modified Gram-Schmidt of j dot products one after another, as orthogonal and parallel; a breakdown
    is a new vector of norm at most eps times its norm before the orthogonalization (SciPy: below eps^2, an absolute
    number).
  - assume_a='hermitian' takes the diagonal and the subdiagonal of each cycle's matrix and mirrors the subdiagonal
    (SciPy's Lanczos writes exactly these entries); the basis is kept orthogonal by the full passes, which the
    three-term recurrence loses in float32 after a few steps.
  - f(t H) is linalg.funm's answer for the named function (decomposition/seam_matrix_fn.mojo: the dense body, on the
    column's kit), once a cycle.
  - ON A BREAKDOWN THE WHOLE BASIS FOUND IS USED: after a breakdown at step j the vectors v_0 .. v_j span the invariant
    subspace and H[:j + 1, :j + 1] is A on it. SciPy's text takes H[:j, :j] and leaves v_j out, which for
    exp(t [[0, -1], [1, 0]]) (1, 0) answers (1, 0) for every t; this file answers (cos t, sin t).

ONE READ A CYCLE: the small array of the cycle's Hessenberg matrix (with norm(b), which the start left in it). The host
then holds H, asks for f(t H), and uploads the m coefficients of the update; the update itself is one matrix product on
the device.

State: none. The cycles and their steps are serial by nature (each is made from the one before); each operation is
parallel."""
from core.fn_entry_kit import FN_F32
from core.result_store import result_at, result_release
from decomposition.matrix_fn_request import MATRIX_FN_FUNM, matrix_fn_addresses, matrix_fn_floats, matrix_fn_ints
from decomposition.seam_matrix_fn import seam_matrix_fn
from gemm.contract import OP_TN
from spectral.krylov import (
    AR_C, AR_Q, AR_T, AR_V, AR_WV, KB_W, KB_X, KrylovOps, PRE_NONE, _arnoldi_column, _arnoldi_image,
    _small_array_words,
)
from spectral.krylov_cells import (
    GA_INV, GA_LD, GA_T, GA_WORDS, KC_ADD, KC_COPY, KC_SCALE, KRY_HUGE, KS_GA_NEXT, KS_GA_OPEN, KS_GM_START, KW_WORDS,
)
from x_decomp.eigh_tridiag_cells import tf_fma, tf_mul, tf_sqrt


@fieldwise_init
struct FunmAsk(Copyable, Movable):
    """What the function is asked, admitted (spectral/sparse_block_fn_entry.mojo)."""
    var n: Int
    var b: Int  # the host address of b, n float32 words
    var word: Int  # the function: linalg.funm's word (decomposition/matrix_fn_request.mojo)
    var hermitian: Bool
    var t: Float32
    var atol: Float32
    var rtol: Float32
    var m: Int  # restart_every_m
    var max_restarts: Int  # SciPy's min(max_restarts, n // m + 1)
    # the addresses of the column's linalg, x_decomp and pkpd tables (the route row's companions), for the matrix function
    var lin: Int
    var xd: Int
    var pkpd: Int


def funm_krylov_sizes(n: Int, m: Int) -> List[Int]:
    """The buffers of a solve: W, y, the basis (m + 1 rows), A v, a pass's coefficients, V^T c and the small array (the
    places spectral/krylov.mojo gives its Arnoldi basis)."""
    var sizes: List[Int] = [KW_WORDS, n, (m + 1) * n, n, m + 1, n, _small_array_words(m)]
    return sizes^


def funm_krylov_basis(m: Int) -> Int:
    """The `basis` the device ops are made with: the rows of the basis."""
    return m + 1


def _word_name(word: Int) -> String:
    var names: List[String] = [
        String("exp"), String("log"), String("sqrt"), String("sin"), String("cos"), String("sinh"), String("cosh"),
        String("tanh"),
    ]
    return names[word].copy()


def _function_column(ask: FunmAsk, matrix: List[Float32], d: Int) raises -> List[Float32]:
    """Column 0 of f(matrix) for the d x d `matrix`, by linalg.funm's entry (once a cycle)."""
    var handle = seam_matrix_fn(MATRIX_FN_FUNM,
                                matrix_fn_addresses(ask.lin, ask.xd, ask.pkpd, Int(matrix.unsafe_ptr())),
                                matrix_fn_ints(ask.word, d), matrix_fn_floats())
    _ = len(matrix)  # read through its address above
    if handle == 0:
        raise Error("RuntimeError: mojolearn.sparse.linalg.funm_multiply_krylov: the matrix function answered no field")
    var column = List[Float32](length=d, fill=Float32(0.0))
    try:
        var held = result_at(handle)
        if held[].arrays[0].dtype != FN_F32:
            raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: f='" + _word_name(ask.word)
                + "' of the projected matrix is complex (an eigenvalue of t A on the negative real axis, or near it); "
                + "this function answers a real float32 vector. mojolearn.linalg.funm of the dense matrix answers the "
                + "complex one")
        var words = held[].arrays[0].data.unsafe_ptr().bitcast[Float32]()
        for i in range(d):  # small-loop(the projected matrix' rows)
            column[i] = words[i * d]
    finally:
        result_release(handle)
    return column^


def _fetch[O: KrylovOps](mut ops: O, src: Int, count: Int) raises -> List[Float32]:
    """The first `count` words of buffer src, at one wait."""
    var words = List[Float32](length=max(count, 1), fill=Float32(0.0))
    ops.fetch(src, count, Int(words.unsafe_ptr()))
    _ = len(words)  # written through its address above
    return words^


def funm_krylov[O: KrylovOps](mut ops: O, ask: FunmAsk, dst: Int) raises:
    """y = f(t A) b (module note) on ops made with `funm_krylov_sizes` and `funm_krylov_basis` over A: the n float32
    words of y at host address `dst`."""
    var n = ask.n
    var m = ask.m
    var ld = m + 1
    var words = List[Float32](length=GA_WORDS, fill=Float32(0.0))
    words[GA_LD] = Float32(ld)
    ops.load(KB_W, words, GA_WORDS)
    # v_0 = b / norm(b); the start leaves norm(b) in the small array
    ops.put(AR_WV, ask.b, n)
    ops.dot(GA_T, AR_WV, AR_WV, n)
    ops.step[KS_GM_START](AR_Q, KB_W, 0)
    ops.cells[KC_SCALE, GA_INV, 0](AR_V, 0, n, AR_WV, 0, AR_WV, 0)
    var order = m * ask.max_restarts
    var h = List[Float32](length=order * order, fill=Float32(0.0))  # H of the cycles so far, row major
    var norm_b = Float32(0.0)
    var bound = Float32(0.0)
    var restart = 0
    while True:  # driver-loop: over the restart cycles, each made from the one before
        var begin = restart * m
        if restart > 0:
            ops.cells[KC_COPY, 0, 0](AR_V, 0, n, AR_V, m * n, AR_V, m * n)
        ops.step[KS_GA_OPEN](AR_Q, AR_C, 0)
        for j in range(m):  # driver-loop: over the basis' vectors, each made from the one before
            _arnoldi_image(ops, AR_V, j * n, PRE_NONE, n)
            _arnoldi_column(ops, j + 1, j, n)
            ops.step[KS_GA_NEXT](AR_Q, AR_C, j)
            ops.cells[KC_SCALE, GA_INV, 0](AR_V, (j + 1) * n, n, AR_WV, 0, AR_WV, 0)
        var small = _fetch(ops, AR_Q, _small_array_words(m))  # the cycle's one read
        if restart == 0:
            norm_b = small[m * ld + 2 * m]
            if not (norm_b <= KRY_HUGE):
                raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: the norm of b leaves float32's "
                    + "range; scale b (the answer scales with it)")
            if norm_b == Float32(0.0):
                break  # y = b = 0
            bound = max(ask.atol, tf_mul(ask.rtol, norm_b))
        # the steps before a breakdown (a subdiagonal entry the step set to zero)
        var steps = m
        var broke = False
        for j in range(m):  # small-loop(the cycle's steps)
            if small[j * ld + j + 1] == Float32(0.0):
                steps = j + 1
                broke = True
                break
        for j in range(steps):  # small-loop(the cycle's matrix: column j has rows 0 .. j + 1)
            var top = min(j + 2, steps)
            for i in range(top):
                var value = small[j * ld + i]
                if ask.hermitian and i < j:
                    # the subdiagonal entry of the column before, mirrored; zero above it
                    value = small[(j - 1) * ld + j] if i == j - 1 else Float32(0.0)
                h[(begin + i) * order + begin + j] = value
        if not broke and begin + m < order:
            # the entry that joins the next cycle's matrix to this one
            h[(begin + m) * order + begin + m - 1] = small[(m - 1) * ld + m]
        var end = begin + steps
        var scaled = List[Float32](length=end * end, fill=Float32(0.0))
        for i in range(end):  # small-loop(t H)
            for j in range(end):
                scaled[i * end + j] = tf_mul(ask.t, h[i * order + j])
        var first = _function_column(ask, scaled, end)
        # the update: norm(b) V f(t H)[the cycle's rows, 0]
        var coefs = List[Float32](length=ld, fill=Float32(0.0))
        var square = Float32(0.0)
        for i in range(steps):  # small-loop(the cycle's steps)
            var c = tf_mul(norm_b, first[begin + i])
            if not (abs(c) <= KRY_HUGE):
                raise Error("ValueError: mojolearn.sparse.linalg.funm_multiply_krylov: f='" + _word_name(ask.word)
                    + "' of the projected matrix is not finite in float32 (a singular t A for 'log', or values out of "
                    + "range); pass a smaller t or another restart_every_m")
            coefs[i] = c
            square = tf_fma(c, c, square)
        ops.load(AR_C, coefs, ld)
        ops.product(AR_T, AR_V, AR_C, n, 1, m, OP_TN)
        ops.cells[KC_ADD, 0, 0](KB_X, 0, n, AR_T, 0, AR_T, 0)
        restart += 1
        if broke or restart >= ask.max_restarts or not (tf_sqrt(square) > bound):
            break
    ops.fetch(KB_X, n, dst)
