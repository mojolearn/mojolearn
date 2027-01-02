# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CELLS AND SCALAR STEPS OF THE KRYLOV SOLVERS (lane w740, 2026-12-23): sparse.linalg's cg, bicgstab, bicg, cgs,
tfqmr, qmr, gmres, lgmres, gcrotmk, minres, lsqr, lsmr and eigs. spectral/krylov.mojo sequences them;
spectral/host/krylov_host.mojo and spectral/krylov_device.mojo run the same functions on the host's cores and in the
kernels, so every column makes the same words.

  kry_cell   one element of a vector update, from the words W and at most three vectors at that element
  kry_step   the scalars of one step, by one thread, on W and the small arrays of a restart cycle
  kry_peak_* the entry of largest magnitude of a complex vector (eigs' phase rule), in slices then over the slices
  kry_ritz_* one word of a block solver's step, from the eigenvectors of its small problem

W is one float32 buffer of KW_WORDS words: the dot products land in it (spectral/krylov.mojo `dot`), the steps read and
write it, the cells take their coefficients from it. So no scalar of an iteration goes to the host but the one its
stopping test reads. A solver uses its own names for the words below; solvers never share a W.

Every arithmetic step is a flushed, pinned float32 operation (x_decomp/eigh_tridiag_cells.mojo `tf_*`). No launch, no
allocation and no state in this file."""
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import td_pow2_exponent, tf_add, tf_sub, tf_mul, tf_fma, tf_div, tf_sqrt

#: float32's machine epsilon (SciPy's finfo(xtype).eps)
comptime KRY_EPS = Float32(1.1920928955078125e-07)
comptime KRY_HUGE = Float32(3.4028234663852886e38)

comptime KW_WORDS = 40

# ---- cg, bicgstab, bicg, cgs, tfqmr and qmr
comptime KW_STATE = 0  # 0 go on, 1 converged, 2 out of float32's range, below 0 SciPy's breakdown codes (cg: unread)
comptime KW_RR = 1
comptime KW_RHO = 2
comptime KW_BEFORE = 3
comptime KW_PQ = 4
comptime KW_ALPHA = 5
comptime KW_BETA = 6
comptime KW_OMEGA = 7
comptime KW_RV = 8
comptime KW_SS = 9
comptime KW_TS = 10
comptime KW_TT = 11
comptime KW_ATOL = 12
comptime KW_BB = 13
comptime KW_START = 14  # r~ . r~
comptime KW_FLAGS = 15
comptime KW_COEF = 16  # tfqmr: of d; qmr: of p
comptime KW_COEF2 = 17  # qmr: of q
comptime KW_TAU = 18
comptime KW_THETA = 19
comptime KW_ETA = 20
comptime KW_WW = 21
comptime QM_DELTA = 22
comptime QM_EPS = 23
comptime QM_VV = 24
comptime QM_RHO = 25
comptime QM_XI = 26
comptime QM_GAMMA = 27
comptime QM_ADD = 28
comptime QM_KEEP = 29
comptime QM_IV = 30
comptime QM_IW = 31

# ---- minres
comptime MR_STATE = 0  # SciPy's istop; MR_BAD when M or A is no operator the method takes
comptime MR_BETA2 = 1
comptime MR_ALFA = 2
comptime MR_XX = 3
comptime MR_BETA = 4
comptime MR_OLDB = 5
comptime MR_BETA1 = 6
comptime MR_DBAR = 7
comptime MR_EPSLN = 8
comptime MR_PHIBAR = 9
comptime MR_TNORM2 = 10
comptime MR_GMAX = 11
comptime MR_GMIN = 12
comptime MR_CS = 13
comptime MR_SN = 14
comptime MR_S = 15
comptime MR_SHIFT = 16
comptime MR_RATIO = 17
comptime MR_OLDEPS = 18
comptime MR_DELTA = 19
comptime MR_DENOM = 20  # the word after MR_DELTA (KC_MR_W)
comptime MR_PHI = 21
comptime MR_ROOT = 22
comptime MR_RTOL = 23
comptime MR_LIMIT = 24
comptime MR_EARLY = 25
comptime MR_BAD = Float32(-9.0)

# ---- lsqr and lsmr: the Golub-Kahan bidiagonalization they share, then each one's own words
comptime BD_STATE = 0  # istop
comptime BD_BB = 1
comptime BD_AA = 2
comptime BD_XX = 3  # lsqr: w . w; lsmr: x . x
comptime BD_BETA = 4
comptime BD_ALFA = 5
comptime BD_IB = 6
comptime BD_IA = 7
comptime BD_BEFORE = 8  # alfa of the step before
comptime BD_DAMP = 9
comptime BD_NORMB = 10
comptime BD_ATOL = 11
comptime BD_BTOL = 12
comptime BD_CTOL = 13
comptime BD_LIMIT = 14
comptime LQ_RHOBAR = 15
comptime LQ_PHIBAR = 16
comptime LQ_T1 = 17
comptime LQ_T2 = 18
comptime LQ_IRHO = 19
comptime LQ_ANORM = 20
comptime LQ_ACOND = 21
comptime LQ_DDNORM = 22
comptime LQ_RES2 = 23
comptime LQ_XNORM = 24
comptime LQ_XXNORM = 25
comptime LQ_Z = 26
comptime LQ_CS2 = 27
comptime LQ_SN2 = 28
comptime LQ_R1NORM = 29
comptime LQ_R2NORM = 30
comptime LQ_ARNORM = 31
comptime LM_ZETABAR = 15
comptime LM_ALPHABAR = 16
comptime LM_RHO = 17
comptime LM_RHOBAR = 18
comptime LM_CBAR = 19
comptime LM_SBAR = 20
comptime LM_BETADD = 21
comptime LM_BETAD = 22
comptime LM_RHODOLD = 23
comptime LM_TAUTILDE = 24
comptime LM_THETATILDE = 25
comptime LM_ZETA = 26
comptime LM_D = 27
comptime LM_NORMA2 = 28
comptime LM_MAXR = 29
comptime LM_MINR = 30
comptime LM_NORMA = 31
comptime LM_CONDA = 32
comptime LM_NORMR = 33
comptime LM_NORMAR = 34
comptime LM_NORMX = 35
comptime LM_C1 = 36
comptime LM_C2 = 37
comptime LM_C3 = 38

# ---- the Arnoldi basis of gmres, lgmres, gcrotmk and eigs. The small array Q of a cycle of at most R steps, LD = R + 1:
# column j of the Hessenberg matrix at j LD (its LD rows contiguous), then the R rotations (cosine, sine), the LD right
# sides and the R unknowns y of the last solve. gcrotmk's basis starts with W[GA_LEAD] vectors that are none of the
# Arnoldi ones (its C): the first GA_LEAD rows of a column are their coefficients (GCROT's B), the Hessenberg rows follow
comptime GA_STATE = 0  # |residual| of the projected problem, -1 at a breakdown; eigs: the first breakdown, -1
comptime GA_H0 = 1
comptime GA_H1 = 2
comptime GA_INV = 3
comptime GA_LD = 4
comptime GA_RR = 5
comptime GA_BB = 6
comptime GA_MB = 7
comptime GA_T = 8  # the square of the norm a cycle starts from
comptime GA_LEAD = 9
comptime GA_OUTER = 10  # lgmres: the augmentation vectors held,
comptime GA_INNER = 11  # the Krylov steps before them,
comptime GA_FRONT = 12  # or 1: they come first
comptime GA_NX = 13
comptime GA_SX = 14
comptime GA_GAMMA = 15
comptime GA_WORDS = 16

# ---- the cells: d[i] is the element's old value, S and T slots of W
comptime KC_COPY = 0  # a
comptime KC_MUL = 1  # a b
comptime KC_ADD = 2  # d + a
comptime KC_SUB = 3  # d - a
comptime KC_LESS = 4  # a - d
comptime KC_SCALE = 5  # W[S] a
comptime KC_AXPY = 6  # d + W[S] a
comptime KC_AXMY = 7  # d - W[S] a
comptime KC_XPBY = 8  # a + W[S] d
comptime KC_KEEP = 9  # a - W[S] d, or d where W[S] is 0
comptime KC_BI_P = 10  # a + W[S] (d - W[T] b)
comptime KC_TWO = 11  # d + W[S] a + W[T] b
comptime KC_MR_Y = 12  # d - W[S] a - W[T] b
comptime KC_MR_W = 13  # (a - W[S] d - W[T] b) W[T + 1]
comptime KC_SQUARE = 14  # d + (W[S] a)^2
comptime KC_ZERO_FLAG = 15  # 1 where a is 0, else 0
comptime KC_RECIP = 16  # 1 / a, 0 where a is 0
comptime KC_XMBY = 17  # a - W[S] d
comptime KC_SUM = 18  # a + b
comptime KC_APB = 19  # a + W[S] b
comptime KC_AMB = 20  # a - W[S] b
comptime KC_CGS_P = 21  # a + W[S] (b + W[S] d)
comptime KC_TF_V = 22  # W[S] (a + W[S] d)
comptime KC_LIN = 23  # W[S] a + W[T] d

# ---- the scalar steps
comptime KS_CG_BETA = 0
comptime KS_CG_BETA_PLAIN = 1  # without a preconditioner rho is r . r, already there
comptime KS_CG_ALPHA = 2
comptime KS_BI_BETA = 3
comptime KS_BI_ALPHA = 4
comptime KS_BI_HALF = 5
comptime KS_BI_OMEGA = 6
comptime KS_BI_DONE = 7
comptime KS_MR_BEGIN = 8
comptime KS_MR_ALFA = 9
comptime KS_MR_ROTATE = 10
comptime KS_MR_TEST = 11
comptime KS_BD_BETA = 12
comptime KS_BD_ALFA = 13
comptime KS_LQ_BEGIN = 14
comptime KS_LQ_ROTATE = 15
comptime KS_LM_BEGIN = 16
comptime KS_LM_ROTATE = 17
comptime KS_LM_TEST = 18
comptime KS_GA_SET = 19  # column j of H = the first pass's coefficients
comptime KS_GA_ADD = 20  # ... plus the second pass's
comptime KS_GA_NEXT = 21
comptime KS_GM_START = 22
comptime KS_GM_ROTATE = 23
comptime KS_GM_SOLVE = 24
comptime KS_GA_OPEN = 25  # eigs: no breakdown yet
comptime KS_BC_BETA = 26  # bicg and cgs
comptime KS_TF_OPEN = 27
comptime KS_TF_COEF = 28
comptime KS_TF_TURN = 29
comptime KS_TF_BETA = 30
comptime KS_QM_START = 31
comptime KS_QM_OPEN = 32
comptime KS_QM_COEF = 33
comptime KS_QM_BETA = 34
comptime KS_QM_STEP = 35
comptime KS_FG_HY = 36  # lgmres and gcrotmk: the images of a cycle's solution y (kept at the small array's end)
comptime KS_FG_BY = 37
comptime KS_FG_YV = 38
comptime KS_FG_UNIT = 39
comptime KS_LG_YV = 40
comptime KS_LG_YO = 41


@always_inline
def _ratio(a: Float32, b: Float32) -> Float32:
    """a / b, or 0 where b is 0."""
    return tf_div(a, b) if b != Float32(0.0) else Float32(0.0)


@always_inline
def _root(x: Float32) -> Float32:
    """sqrt(max(x, 0)); a NaN stays one."""
    if x < Float32(0.0):
        return Float32(0.0)
    return tf_sqrt(x)


# THE RANGE OF A RIGHT SIDE (lane w1472). A solve squares b and everything of b's size. Float32's squares are whole from 2^-126 to
# 2^128, and below a square is 0: the norm of a b under 2^-63 is then 0, which reads as a solved system, and that of a b over 2^64
# is infinite. The range inside which a solve runs on b as it is comes from those two exponents alone:
#   KRY_LEAST  the least residual a solve is asked for is some 2^-24 |b| (float32's rounding), its square spread over at most 2^31
#              elements (an int32 index): |b|^2 2^-48 2^-31 >= 2^-126 asks for |b| >= 2^-23.5; 2^-23 is the power above. Of b itself
#              the squares that are flushed, each under 2^-126, are together under 2^-95, and 2^-49 of |b|^2 >= 2^-46: no rounding.
#   KRY_MOST   the norm is that of all n elements, so no n takes its square past 2^52; the vectors A v have |A| |b| for a norm, and
#              2^26 leaves |A| a factor 2^38 under 2^64.
# A norm outside is that of a b which the solve takes times a power of two: the same bits wherever both stay in range, since
# every test of a solve is relative to |b| or to a tolerance scaled with it. The b it runs on has its largest element in [1/2, 1), so a norm
# in [1/2, 2^15.5] for any n up to 2^31: inside. The iterations are float32's in every call: the float64 norms that fem's corrections
# take have a range and a power of two of their own, from float64's exponents (fem/solve.mojo `_corrected`).
comptime KRY_LEAST = Float32(1.1920928955078125e-07)  # 2^-23
comptime KRY_MOST = Float32(67108864.0)  # 2^26
#: what the squares that vanished can hide of a norm: sqrt(2^31 2^-126) is under 2^-47
comptime KRY_HIDDEN = Float32(7.105427357601002e-15)  # 2^-47
#: float32's least normal number: below it a word is a zero to every step
comptime _KRY_NORMAL = Float32(1.1754943508222875e-38)


@always_inline
def kry_outside(norm: Float32, atol: Float32) -> Bool:
    """Whether a right side of this norm, as float32 found it, has to be brought into range, or is not finite (a NaN). One under the
    absolute tolerance `atol` has not: x = 0 is its answer."""
    if not (norm <= KRY_MOST):
        return True
    return norm < KRY_LEAST and atol < tf_add(norm, KRY_HIDDEN)


@always_inline
def kry_square_outside(square: Float32) -> Bool:
    """`kry_outside` of a norm's square where there is no absolute tolerance: the bounds' squares, 2^-46 and 2^52, are exact."""
    return not (square >= KRY_LEAST * KRY_LEAST and square <= KRY_MOST * KRY_MOST)


@always_inline
def kry_exponent(largest: Float32) -> Int:
    """The k with largest 2^k in [1/2, 1), for the largest magnitude of a right side; 0 for a zero (a subnormal number is one) or a number
    that is none."""
    return td_pow2_exponent(largest) - 1 if largest >= _KRY_NORMAL and largest <= KRY_HUGE else 0


@always_inline
def kry_hypot(a: Float32, b: Float32) -> Float32:
    """sqrt(a^2 + b^2) without leaving float32's range on the way."""
    var p = max(abs(a), abs(b))
    var q = min(abs(a), abs(b))
    if p == Float32(0.0):
        return p
    var t = tf_div(q, p)
    return tf_mul(p, tf_sqrt(tf_fma(t, t, Float32(1.0))))


@always_inline
def kry_sym_ortho(a: Float32, b: Float32) -> SIMD[DType.float32, 4]:
    """(c, s, r, 0) with c a + s b = r >= 0 and c b = s a: SciPy's `_sym_ortho` (scipy/sparse/linalg/_isolve/lsqr.py),
    the stable Givens rotation of S.-C. Choi's thesis."""
    if b == Float32(0.0):
        var sign = Float32(0.0)
        if a > Float32(0.0):
            sign = Float32(1.0)
        elif a < Float32(0.0):
            sign = Float32(-1.0)
        return SIMD[DType.float32, 4](sign, Float32(0.0), abs(a), Float32(0.0))
    if a == Float32(0.0):
        return SIMD[DType.float32, 4](Float32(0.0), Float32(1.0) if b > Float32(0.0) else Float32(-1.0), abs(b),
                                      Float32(0.0))
    if abs(b) > abs(a):
        var tau = tf_div(a, b)
        var s = tf_div(Float32(1.0) if b > Float32(0.0) else Float32(-1.0), tf_sqrt(tf_fma(tau, tau, Float32(1.0))))
        return SIMD[DType.float32, 4](tf_mul(s, tau), s, tf_div(b, s), Float32(0.0))
    var tau = tf_div(b, a)
    var c = tf_div(Float32(1.0) if a > Float32(0.0) else Float32(-1.0), tf_sqrt(tf_fma(tau, tau, Float32(1.0))))
    return SIMD[DType.float32, 4](c, tf_mul(c, tau), tf_div(a, c), Float32(0.0))


@always_inline
def kry_cell[CELL: Int, S: Int, T: Int](w: F32Ptr, d: F32Ptr, a: F32Ptr, b: F32Ptr, i: Int) -> Float32:
    """The new d[i] of cell CELL (the list above)."""
    var x = a.unsafe_load(i)
    comptime if CELL == KC_COPY:
        return x
    elif CELL == KC_MUL:
        return tf_mul(x, b.unsafe_load(i))
    elif CELL == KC_ADD:
        return tf_add(d.unsafe_load(i), x)
    elif CELL == KC_SUB:
        return tf_sub(d.unsafe_load(i), x)
    elif CELL == KC_LESS:
        return tf_sub(x, d.unsafe_load(i))
    elif CELL == KC_SCALE:
        return tf_mul(w.unsafe_load(S), x)
    elif CELL == KC_AXPY:
        return tf_fma(w.unsafe_load(S), x, d.unsafe_load(i))
    elif CELL == KC_AXMY:
        return tf_fma(-w.unsafe_load(S), x, d.unsafe_load(i))
    elif CELL == KC_XPBY:
        return tf_fma(w.unsafe_load(S), d.unsafe_load(i), x)
    elif CELL == KC_XMBY:
        return tf_fma(-w.unsafe_load(S), d.unsafe_load(i), x)
    elif CELL == KC_KEEP:
        var s = w.unsafe_load(S)
        var old = d.unsafe_load(i)
        return tf_fma(-s, old, x) if s != Float32(0.0) else old
    elif CELL == KC_BI_P:
        return tf_fma(w.unsafe_load(S), tf_fma(-w.unsafe_load(T), b.unsafe_load(i), d.unsafe_load(i)), x)
    elif CELL == KC_TWO:
        return tf_fma(w.unsafe_load(T), b.unsafe_load(i), tf_fma(w.unsafe_load(S), x, d.unsafe_load(i)))
    elif CELL == KC_MR_Y:
        return tf_fma(-w.unsafe_load(T), b.unsafe_load(i), tf_fma(-w.unsafe_load(S), x, d.unsafe_load(i)))
    elif CELL == KC_MR_W:
        var left = tf_fma(-w.unsafe_load(T), b.unsafe_load(i), tf_fma(-w.unsafe_load(S), d.unsafe_load(i), x))
        return tf_mul(left, w.unsafe_load(T + 1))
    elif CELL == KC_SQUARE:
        var s = tf_mul(w.unsafe_load(S), x)
        return tf_fma(s, s, d.unsafe_load(i))
    elif CELL == KC_SUM:
        return tf_add(x, b.unsafe_load(i))
    elif CELL == KC_APB:
        return tf_fma(w.unsafe_load(S), b.unsafe_load(i), x)
    elif CELL == KC_AMB:
        return tf_fma(-w.unsafe_load(S), b.unsafe_load(i), x)
    elif CELL == KC_CGS_P:
        var s = w.unsafe_load(S)
        return tf_fma(s, tf_fma(s, d.unsafe_load(i), b.unsafe_load(i)), x)
    elif CELL == KC_TF_V:
        var s = w.unsafe_load(S)
        return tf_mul(s, tf_fma(s, d.unsafe_load(i), x))
    elif CELL == KC_LIN:
        return tf_fma(w.unsafe_load(S), x, tf_mul(w.unsafe_load(T), d.unsafe_load(i)))
    elif CELL == KC_ZERO_FLAG:
        return Float32(1.0) if x == Float32(0.0) else Float32(0.0)
    else:
        return _ratio(Float32(1.0), x)


@always_inline
def kry_diagonal_cell(offsets: I32Ptr, columns: I32Ptr, values: F32Ptr, r: Int) -> Float32:
    """The diagonal entry of row r of a CSR matrix, repeated entries summed in stored order (0 without one)."""
    var d = Float32(0.0)
    for e in range(Int(offsets.unsafe_load(r)), Int(offsets.unsafe_load(r + 1))):  # the row's entries
        if Int(columns.unsafe_load(e)) == r:
            d = tf_add(d, values.unsafe_load(e))
    return d


# ---------------------------------------------------------------- the scalar steps


@always_inline
def _least_squares_stop(w: F32Ptr, itn: Int, test1: Float32, test2: Float32, test3: Float32, product: Float32):
    """SciPy's stopping rules of lsqr and lsmr, the last one that holds winning (`product`: norm(A) norm(x) /
    norm(b)): 7 the iteration limit, 6 / 5 / 4 the tests at float32's own precision, 3 / 2 / 1 the caller's
    tolerances."""
    var one = Float32(1.0)
    var t1 = tf_div(test1, tf_add(one, product))
    var rtol = tf_fma(w.unsafe_load(BD_ATOL), product, w.unsafe_load(BD_BTOL))
    var state = Float32(0.0)
    if Float32(itn) >= w.unsafe_load(BD_LIMIT):
        state = Float32(7.0)
    if tf_add(one, test3) <= one:
        state = Float32(6.0)
    if tf_add(one, test2) <= one:
        state = Float32(5.0)
    if tf_add(one, t1) <= one:
        state = Float32(4.0)
    if test3 <= w.unsafe_load(BD_CTOL):
        state = Float32(3.0)
    if test2 <= w.unsafe_load(BD_ATOL):
        state = Float32(2.0)
    if test1 <= rtol:
        state = Float32(1.0)
    if not (test1 <= KRY_HUGE):
        state = Float32(-1.0)  # an overflow or a NaN: the driver refuses in words
    w.unsafe_store(BD_STATE, state)


@always_inline
def _bicgstab_step[STEP: Int](w: F32Ptr, j: Int):
    var zero = Float32(0.0)
    comptime if STEP == KS_BI_BETA:
        var rho = w.unsafe_load(KW_RHO)
        var state = zero
        # SciPy's bounds are eps^2 on |rho| itself, which a small right side meets by its scale alone; here rho is
        # measured against the two vectors it is the product of
        var least = tf_mul(tf_mul(KRY_EPS, KRY_EPS),
                           tf_mul(_root(w.unsafe_load(KW_START)), _root(w.unsafe_load(KW_RR))))
        var beta = zero
        if abs(rho) <= least:
            state = Float32(-10.0)
        elif j > 0:
            if w.unsafe_load(KW_OMEGA) == zero:
                state = Float32(-11.0)
            else:
                beta = tf_mul(tf_div(rho, w.unsafe_load(KW_BEFORE)),
                              tf_div(w.unsafe_load(KW_ALPHA), w.unsafe_load(KW_OMEGA)))
        w.unsafe_store(KW_BETA, beta)
        w.unsafe_store(KW_STATE, state)
    elif STEP == KS_BI_ALPHA:
        var rv = w.unsafe_load(KW_RV)
        var alpha = zero
        if w.unsafe_load(KW_STATE) == zero:
            if rv == zero:
                w.unsafe_store(KW_STATE, Float32(-11.0))
            else:
                alpha = tf_div(w.unsafe_load(KW_RHO), rv)
        w.unsafe_store(KW_ALPHA, alpha)
    elif STEP == KS_BI_HALF:
        if w.unsafe_load(KW_STATE) == zero and _root(w.unsafe_load(KW_SS)) <= w.unsafe_load(KW_ATOL):
            w.unsafe_store(KW_STATE, Float32(1.0))
    elif STEP == KS_BI_OMEGA:
        var omega = zero
        if w.unsafe_load(KW_STATE) == zero:
            omega = _ratio(w.unsafe_load(KW_TS), w.unsafe_load(KW_TT))
        w.unsafe_store(KW_OMEGA, omega)
        w.unsafe_store(KW_BEFORE, w.unsafe_load(KW_RHO))
    else:
        var rr = w.unsafe_load(KW_RR)
        if not (rr <= KRY_HUGE):
            w.unsafe_store(KW_STATE, Float32(2.0))
        elif w.unsafe_load(KW_STATE) == zero and _root(rr) <= w.unsafe_load(KW_ATOL):
            w.unsafe_store(KW_STATE, Float32(1.0))


@always_inline
def _transpose_free_step[STEP: Int](w: F32Ptr, j: Int):
    """bicg's and cgs' beta (iterative.py) and tfqmr's scalars (tfqmr.py), step j of the run (from 0)."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_BC_BETA:
        # the breakdown bound is relative, as bicgstab's (`_bicgstab_step`)
        var rho = w.unsafe_load(KW_RHO)
        var least = tf_mul(tf_mul(KRY_EPS, KRY_EPS),
                           tf_mul(_root(w.unsafe_load(KW_START)), _root(w.unsafe_load(KW_RR))))
        var broke = abs(rho) <= least
        w.unsafe_store(KW_STATE, Float32(-10.0) if broke else zero)
        w.unsafe_store(KW_BETA, tf_div(rho, w.unsafe_load(KW_BEFORE)) if j > 0 and not broke else zero)
        w.unsafe_store(KW_BEFORE, rho)
    elif STEP == KS_TF_OPEN:
        var rr = w.unsafe_load(KW_RR)
        w.unsafe_store(KW_STATE, zero)
        w.unsafe_store(KW_RHO, rr)
        w.unsafe_store(KW_BEFORE, rr)
        w.unsafe_store(KW_TAU, _root(rr))
        w.unsafe_store(KW_THETA, zero)
        w.unsafe_store(KW_ETA, zero)
    elif STEP == KS_TF_COEF:
        if j % 2 == 0:
            var rv = w.unsafe_load(KW_RV)
            var rho = w.unsafe_load(KW_RHO)
            var broke = rv == zero or rho == zero
            w.unsafe_store(KW_STATE, Float32(-1.0) if broke else zero)
            w.unsafe_store(KW_ALPHA, zero if broke else tf_div(rho, rv))
        var theta = w.unsafe_load(KW_THETA)
        w.unsafe_store(KW_COEF, tf_mul(tf_mul(theta, theta),
                                       _ratio(w.unsafe_load(KW_ETA), w.unsafe_load(KW_ALPHA))))
    elif STEP == KS_TF_TURN:
        var ww = w.unsafe_load(KW_WW)
        var alpha = w.unsafe_load(KW_ALPHA)
        var tau = w.unsafe_load(KW_TAU)
        var theta = _ratio(_root(ww), tau)
        var c2 = tf_div(one, tf_fma(theta, theta, one))
        tau = tf_mul(tau, tf_mul(theta, tf_sqrt(c2)))
        w.unsafe_store(KW_THETA, theta)
        w.unsafe_store(KW_TAU, tau)
        w.unsafe_store(KW_ETA, tf_mul(c2, alpha))
        if not (ww <= KRY_HUGE and abs(alpha) <= KRY_HUGE):
            w.unsafe_store(KW_STATE, Float32(2.0))
        elif w.unsafe_load(KW_STATE) == zero:
            # tau sqrt(j + 1) bounds the residual's norm (Freund, SIAM J. Sci. Comput. 14 (1993) 470)
            if tf_mul(tau, tf_sqrt(Float32(j + 1))) <= w.unsafe_load(KW_ATOL):
                w.unsafe_store(KW_STATE, one)
    else:
        var rho = w.unsafe_load(KW_RHO)
        w.unsafe_store(KW_BETA, _ratio(rho, w.unsafe_load(KW_BEFORE)))
        w.unsafe_store(KW_BEFORE, rho)


@always_inline
def _qmr_step[STEP: Int](w: F32Ptr, j: Int):
    """scipy/sparse/linalg/_isolve/iterative.py qmr, step j of the run (without M1 and M2 y is v~ and z is w~). y and z
    are unit vectors, so delta is measured against float32's eps as SciPy measures it; rho, xi and epsilon carry the
    scale of A and are breakdowns at 0 alone."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_QM_START:
        # j 1 (lane w844): with M1 and M2 the norms of M1 r and of M2^T r, else both are r's
        w.unsafe_store(QM_RHO, _root(w.unsafe_load(QM_VV if j == 1 else KW_RR)))
        w.unsafe_store(QM_XI, _root(w.unsafe_load(KW_WW if j == 1 else KW_RR)))
        w.unsafe_store(QM_GAMMA, one)
        w.unsafe_store(KW_ETA, Float32(-1.0))
        w.unsafe_store(KW_THETA, zero)
    elif STEP == KS_QM_OPEN:
        var rho = w.unsafe_load(QM_RHO)
        var xi = w.unsafe_load(QM_XI)
        var state = zero
        if xi == zero:
            state = Float32(-15.0)
        if rho == zero:
            state = Float32(-10.0)
        w.unsafe_store(KW_STATE, state)
        w.unsafe_store(QM_IV, _ratio(one, rho))
        w.unsafe_store(QM_IW, _ratio(one, xi))
    elif STEP == KS_QM_COEF:
        var delta = w.unsafe_load(QM_DELTA)
        if w.unsafe_load(KW_STATE) == zero and abs(delta) <= KRY_EPS:
            w.unsafe_store(KW_STATE, Float32(-13.0))
        var share = zero
        if j > 0 and w.unsafe_load(KW_STATE) == zero:
            share = _ratio(delta, w.unsafe_load(QM_EPS))
        w.unsafe_store(KW_COEF, tf_mul(w.unsafe_load(QM_XI), share))
        w.unsafe_store(KW_COEF2, tf_mul(w.unsafe_load(QM_RHO), share))
    elif STEP == KS_QM_BETA:
        var epsilon = w.unsafe_load(QM_EPS)
        if w.unsafe_load(KW_STATE) == zero and epsilon == zero:
            w.unsafe_store(KW_STATE, Float32(-14.0))
        w.unsafe_store(KW_BETA, _ratio(epsilon, w.unsafe_load(QM_DELTA))
                                if w.unsafe_load(KW_STATE) == zero else zero)
    else:
        var add = zero
        var keep = zero
        var before = w.unsafe_load(QM_RHO)
        var rho = _root(w.unsafe_load(QM_VV))
        w.unsafe_store(QM_RHO, rho)
        w.unsafe_store(QM_XI, _root(w.unsafe_load(KW_WW)))
        if w.unsafe_load(KW_STATE) == zero:
            var beta = w.unsafe_load(KW_BETA)
            var last = w.unsafe_load(QM_GAMMA)
            var theta = tf_div(rho, tf_mul(last, abs(beta)))
            var gamma = tf_div(one, tf_sqrt(tf_fma(theta, theta, one)))
            if gamma <= KRY_EPS:
                w.unsafe_store(KW_STATE, Float32(-12.0))
            else:
                var share = tf_div(gamma, last)
                add = tf_mul(tf_mul(-w.unsafe_load(KW_ETA), tf_div(before, beta)), tf_mul(share, share))
                keep = tf_mul(w.unsafe_load(KW_THETA), gamma)
                keep = tf_mul(keep, keep)
                w.unsafe_store(KW_THETA, theta)
                w.unsafe_store(QM_GAMMA, gamma)
                w.unsafe_store(KW_ETA, add)
        w.unsafe_store(QM_ADD, add)
        w.unsafe_store(QM_KEEP, keep)


@always_inline
def _minres_step[STEP: Int](w: F32Ptr, j: Int):
    """scipy/sparse/linalg/_isolve/minres.py, iteration j (from 1)."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_MR_BEGIN:
        # j 1: beta and the start's words; later: s and the ratio beta / oldb of the next step
        if j == 1:
            var beta = _root(w.unsafe_load(MR_BETA2))
            w.unsafe_store(MR_BETA, beta)
            w.unsafe_store(MR_BETA1, beta)
            w.unsafe_store(MR_PHIBAR, beta)
            w.unsafe_store(MR_CS, Float32(-1.0))
            w.unsafe_store(MR_GMIN, KRY_HUGE)
            w.unsafe_store(MR_RATIO, zero)
        else:
            w.unsafe_store(MR_RATIO, tf_div(w.unsafe_load(MR_BETA), w.unsafe_load(MR_OLDB)))
        w.unsafe_store(MR_S, tf_div(one, w.unsafe_load(MR_BETA)))
    elif STEP == KS_MR_ALFA:
        w.unsafe_store(MR_RATIO, tf_div(w.unsafe_load(MR_ALFA), w.unsafe_load(MR_BETA)))
    elif STEP == KS_MR_ROTATE:
        var square = w.unsafe_load(MR_BETA2)
        var state = zero
        if square < zero or square != square:
            state = MR_BAD
        w.unsafe_store(MR_STATE, state)
        var alfa = w.unsafe_load(MR_ALFA)
        var oldb = w.unsafe_load(MR_BETA)
        var beta = _root(square)
        w.unsafe_store(MR_OLDB, oldb)
        w.unsafe_store(MR_BETA, beta)
        var sum = tf_fma(alfa, alfa, w.unsafe_load(MR_TNORM2))
        # norm(T)^2 sums T's entries. SciPy's sum also takes beta_1 at the first step, which is norm(b) and no entry of T:
        # with a b much larger than A every bound made from norm(T) is then b's, and the solve stops far too early
        if j > 1:
            sum = tf_fma(oldb, oldb, sum)
        w.unsafe_store(MR_TNORM2, tf_fma(beta, beta, sum))
        if j == 1:
            # beta_2 = 0: b is an eigenvector, the step that follows is exact. beta_2 is a rounding of A v_1's norm
            # (SciPy measures it against norm(b), which has another scale: a small A would end here with a wrong x)
            w.unsafe_store(MR_EARLY,
                           one if beta <= tf_mul(tf_mul(Float32(10.0), KRY_EPS), kry_hypot(alfa, beta)) else zero)
        var cs = w.unsafe_load(MR_CS)
        var sn = w.unsafe_load(MR_SN)
        var dbar = w.unsafe_load(MR_DBAR)
        w.unsafe_store(MR_OLDEPS, w.unsafe_load(MR_EPSLN))
        w.unsafe_store(MR_DELTA, tf_fma(sn, alfa, tf_mul(cs, dbar)))
        var gbar = tf_fma(-cs, alfa, tf_mul(sn, dbar))
        w.unsafe_store(MR_EPSLN, tf_mul(sn, beta))
        dbar = tf_mul(-cs, beta)
        w.unsafe_store(MR_DBAR, dbar)
        w.unsafe_store(MR_ROOT, kry_hypot(gbar, dbar))
        # SciPy raises gamma to eps itself; a small A would meet that by its scale, so the bound is eps norm(T)
        var gamma = max(kry_hypot(gbar, beta), tf_mul(KRY_EPS, _root(w.unsafe_load(MR_TNORM2))))
        cs = _ratio(gbar, gamma)
        sn = _ratio(beta, gamma)
        w.unsafe_store(MR_CS, cs)
        w.unsafe_store(MR_SN, sn)
        var phibar = w.unsafe_load(MR_PHIBAR)
        w.unsafe_store(MR_PHI, tf_mul(cs, phibar))
        w.unsafe_store(MR_PHIBAR, tf_mul(sn, phibar))
        w.unsafe_store(MR_DENOM, _ratio(one, gamma))
        w.unsafe_store(MR_GMAX, max(w.unsafe_load(MR_GMAX), gamma))
        w.unsafe_store(MR_GMIN, min(w.unsafe_load(MR_GMIN), gamma))
    else:
        if w.unsafe_load(MR_STATE) == MR_BAD:
            return
        var anorm = _root(w.unsafe_load(MR_TNORM2))
        var ynorm = _root(w.unsafe_load(MR_XX))
        var rtol = w.unsafe_load(MR_RTOL)
        var both = tf_mul(anorm, ynorm)
        var test1 = tf_div(w.unsafe_load(MR_PHIBAR), both) if both > zero else KRY_HUGE
        var test2 = tf_div(w.unsafe_load(MR_ROOT), anorm) if anorm > zero else KRY_HUGE
        var state = zero
        if w.unsafe_load(MR_EARLY) != zero:
            state = Float32(-1.0)
        else:
            if tf_add(one, test2) <= one:
                state = Float32(2.0)
            if tf_add(one, test1) <= one:
                state = one
            if Float32(j) >= w.unsafe_load(MR_LIMIT):
                state = Float32(6.0)
            if tf_div(w.unsafe_load(MR_GMAX), w.unsafe_load(MR_GMIN)) >= tf_div(Float32(0.1), KRY_EPS):
                state = Float32(4.0)
            if tf_mul(both, KRY_EPS) >= w.unsafe_load(MR_BETA1):
                state = Float32(3.0)
            if test2 <= rtol:
                state = Float32(2.0)
            if test1 <= rtol:
                state = one
        if not (both <= KRY_HUGE):
            state = MR_BAD
        w.unsafe_store(MR_STATE, state)


@always_inline
def _bidiagonal_step[STEP: Int](w: F32Ptr):
    """One norm of the bidiagonalization and the factor that makes its vector a unit one; a zero vector is left."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_BD_BETA:
        var beta = _root(w.unsafe_load(BD_BB))
        w.unsafe_store(BD_BETA, beta)
        w.unsafe_store(BD_IB, tf_div(one, beta) if beta > zero else one)
        w.unsafe_store(BD_BEFORE, w.unsafe_load(BD_ALFA))
    else:
        # beta 0 keeps v and alfa as they are (SciPy's `if beta > 0`)
        var inverse = one
        if w.unsafe_load(BD_BETA) > zero:
            var alfa = _root(w.unsafe_load(BD_AA))
            w.unsafe_store(BD_ALFA, alfa)
            if alfa > zero:
                inverse = tf_div(one, alfa)
        w.unsafe_store(BD_IA, inverse)


@always_inline
def _right_side_norm(w: F32Ptr, beta: Float32):
    """BD_NORMB from b . b to norm(b), or, for a b of zero (a start other than 0 then has the residual norm beta), to
    beta, so the tests' ratios keep a meaning; BD_XX tells the driver a zero b by 1."""
    var norm = _root(w.unsafe_load(BD_NORMB))
    w.unsafe_store(BD_XX, Float32(1.0) if norm == Float32(0.0) else Float32(0.0))
    w.unsafe_store(BD_NORMB, norm if norm != Float32(0.0) else beta)


@always_inline
def _lsqr_step[STEP: Int](w: F32Ptr, j: Int):
    """scipy/sparse/linalg/_isolve/lsqr.py: the words after the start, then iteration j's rotations and tests (BD_XX
    holds w . w, the norm of dk = w / rho without a vector of its own)."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_LQ_BEGIN:
        var alfa = w.unsafe_load(BD_ALFA)
        var beta = w.unsafe_load(BD_BETA)
        w.unsafe_store(LQ_RHOBAR, alfa)
        w.unsafe_store(LQ_PHIBAR, beta)
        w.unsafe_store(LQ_CS2, Float32(-1.0))
        w.unsafe_store(LQ_R1NORM, beta)
        w.unsafe_store(LQ_R2NORM, beta)
        w.unsafe_store(LQ_ARNORM, tf_mul(alfa, beta))
        _right_side_norm(w, beta)
    else:
        var alfa = w.unsafe_load(BD_ALFA)
        var beta = w.unsafe_load(BD_BETA)
        var damp = w.unsafe_load(BD_DAMP)
        var anorm = w.unsafe_load(LQ_ANORM)
        if beta > zero:
            anorm = kry_hypot(kry_hypot(anorm, w.unsafe_load(BD_BEFORE)), kry_hypot(beta, damp))
            w.unsafe_store(LQ_ANORM, anorm)
        var rhobar1 = w.unsafe_load(LQ_RHOBAR)
        var phibar = w.unsafe_load(LQ_PHIBAR)
        var psi = zero
        if damp > zero:
            var rhobar = rhobar1
            rhobar1 = kry_hypot(rhobar, damp)
            psi = tf_mul(tf_div(damp, rhobar1), phibar)
            phibar = tf_mul(tf_div(rhobar, rhobar1), phibar)
        var turn = kry_sym_ortho(rhobar1, beta)
        var cs = turn[0]
        var sn = turn[1]
        var rho = turn[2]
        var theta = tf_mul(sn, alfa)
        w.unsafe_store(LQ_RHOBAR, tf_mul(-cs, alfa))
        var phi = tf_mul(cs, phibar)
        phibar = tf_mul(sn, phibar)
        w.unsafe_store(LQ_PHIBAR, phibar)
        var tau = tf_mul(sn, phi)
        var inverse = _ratio(one, rho)
        w.unsafe_store(LQ_T1, _ratio(phi, rho))
        w.unsafe_store(LQ_T2, -_ratio(theta, rho))
        w.unsafe_store(LQ_IRHO, inverse)
        var step = tf_mul(inverse, _root(w.unsafe_load(BD_XX)))
        var ddnorm = tf_fma(step, step, w.unsafe_load(LQ_DDNORM))
        w.unsafe_store(LQ_DDNORM, ddnorm)
        var delta = tf_mul(w.unsafe_load(LQ_SN2), rho)
        var gambar = tf_mul(-w.unsafe_load(LQ_CS2), rho)
        var rhs = tf_fma(-delta, w.unsafe_load(LQ_Z), phi)
        var zbar = _ratio(rhs, gambar)
        var xxnorm = w.unsafe_load(LQ_XXNORM)
        var xnorm = _root(tf_fma(zbar, zbar, xxnorm))
        w.unsafe_store(LQ_XNORM, xnorm)
        var gamma = kry_hypot(gambar, theta)
        w.unsafe_store(LQ_CS2, _ratio(gambar, gamma))
        w.unsafe_store(LQ_SN2, _ratio(theta, gamma))
        var z = _ratio(rhs, gamma)
        w.unsafe_store(LQ_Z, z)
        xxnorm = tf_fma(z, z, xxnorm)
        w.unsafe_store(LQ_XXNORM, xxnorm)
        var acond = tf_mul(anorm, _root(ddnorm))
        w.unsafe_store(LQ_ACOND, acond)
        var res2 = tf_fma(psi, psi, w.unsafe_load(LQ_RES2))
        w.unsafe_store(LQ_RES2, res2)
        var rnorm = _root(tf_fma(phibar, phibar, res2))
        var arnorm = tf_mul(alfa, abs(tau))
        w.unsafe_store(LQ_ARNORM, arnorm)
        w.unsafe_store(LQ_R2NORM, rnorm)
        var r1norm = rnorm
        if damp > zero:
            var r1sq = tf_fma(-tf_mul(damp, damp), xxnorm, tf_mul(rnorm, rnorm))
            r1norm = _root(abs(r1sq))
            if r1sq < zero:
                r1norm = -r1norm
        w.unsafe_store(LQ_R1NORM, r1norm)
        # (SciPy adds eps to the denominators of test2 and test3: float32's eps would weigh against a small A, so a
        # zero denominator is answered by itself)
        var bnorm = w.unsafe_load(BD_NORMB)
        var test3 = tf_div(one, acond) if acond > zero else KRY_HUGE
        _least_squares_stop(w, j, tf_div(rnorm, bnorm), _ratio(arnorm, tf_mul(anorm, rnorm)), test3,
                            tf_div(tf_mul(anorm, xnorm), bnorm))


@always_inline
def _lsmr_step[STEP: Int](w: F32Ptr, j: Int):
    """scipy/sparse/linalg/_isolve/lsmr.py: the words after the start; iteration j's rotations and the estimate of
    norm(r); then, with x . x in BD_XX, its tests."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    comptime if STEP == KS_LM_BEGIN:
        var alpha = w.unsafe_load(BD_ALFA)
        var beta = w.unsafe_load(BD_BETA)
        w.unsafe_store(LM_ZETABAR, tf_mul(alpha, beta))
        w.unsafe_store(LM_ALPHABAR, alpha)
        w.unsafe_store(LM_RHO, one)
        w.unsafe_store(LM_RHOBAR, one)
        w.unsafe_store(LM_CBAR, one)
        w.unsafe_store(LM_BETADD, beta)
        w.unsafe_store(LM_RHODOLD, one)
        w.unsafe_store(LM_NORMA2, tf_mul(alpha, alpha))
        w.unsafe_store(LM_NORMA, alpha)
        w.unsafe_store(LM_MINR, KRY_HUGE)
        w.unsafe_store(LM_CONDA, one)
        w.unsafe_store(LM_NORMR, beta)
        w.unsafe_store(LM_NORMAR, tf_mul(alpha, beta))
        _right_side_norm(w, beta)
    elif STEP == KS_LM_ROTATE:
        var alpha = w.unsafe_load(BD_ALFA)
        var beta = w.unsafe_load(BD_BETA)
        var hat = kry_sym_ortho(w.unsafe_load(LM_ALPHABAR), w.unsafe_load(BD_DAMP))
        var rhoold = w.unsafe_load(LM_RHO)
        var turn = kry_sym_ortho(hat[2], beta)
        var c = turn[0]
        var s = turn[1]
        var rho = turn[2]
        w.unsafe_store(LM_RHO, rho)
        var thetanew = tf_mul(s, alpha)
        w.unsafe_store(LM_ALPHABAR, tf_mul(c, alpha))
        var rhobarold = w.unsafe_load(LM_RHOBAR)
        var zetaold = w.unsafe_load(LM_ZETA)
        var thetabar = tf_mul(w.unsafe_load(LM_SBAR), rho)
        var rhotemp = tf_mul(w.unsafe_load(LM_CBAR), rho)
        var bar = kry_sym_ortho(rhotemp, thetanew)
        w.unsafe_store(LM_CBAR, bar[0])
        w.unsafe_store(LM_SBAR, bar[1])
        var rhobar = bar[2]
        w.unsafe_store(LM_RHOBAR, rhobar)
        var zetabar = w.unsafe_load(LM_ZETABAR)
        var zeta = tf_mul(bar[0], zetabar)
        w.unsafe_store(LM_ZETA, zeta)
        zetabar = tf_mul(-bar[1], zetabar)
        w.unsafe_store(LM_ZETABAR, zetabar)
        w.unsafe_store(LM_NORMAR, abs(zetabar))
        # hbar = h + C1 hbar, x = x + C2 hbar, h = v + C3 h
        w.unsafe_store(LM_C1, -_ratio(tf_mul(thetabar, _ratio(rho, rhoold)), rhobarold))
        w.unsafe_store(LM_C2, _ratio(_ratio(zeta, rho), rhobar))
        w.unsafe_store(LM_C3, -_ratio(thetanew, rho))
        # norm(r)
        var betadd = w.unsafe_load(LM_BETADD)
        var betaacute = tf_mul(hat[0], betadd)
        var betacheck = tf_mul(-hat[1], betadd)
        var betahat = tf_mul(c, betaacute)
        betadd = tf_mul(-s, betaacute)
        w.unsafe_store(LM_BETADD, betadd)
        var thetatildeold = w.unsafe_load(LM_THETATILDE)
        var tilde = kry_sym_ortho(w.unsafe_load(LM_RHODOLD), thetabar)
        var thetatilde = tf_mul(tilde[1], rhobar)
        w.unsafe_store(LM_THETATILDE, thetatilde)
        var rhodold = tf_mul(tilde[0], rhobar)
        w.unsafe_store(LM_RHODOLD, rhodold)
        var betad = tf_fma(tilde[0], betahat, tf_mul(-tilde[1], w.unsafe_load(LM_BETAD)))
        w.unsafe_store(LM_BETAD, betad)
        var tautilde = _ratio(tf_fma(-thetatildeold, w.unsafe_load(LM_TAUTILDE), zetaold), tilde[2])
        w.unsafe_store(LM_TAUTILDE, tautilde)
        var taud = _ratio(tf_fma(-thetatilde, tautilde, zeta), rhodold)
        var d = tf_fma(betacheck, betacheck, w.unsafe_load(LM_D))
        w.unsafe_store(LM_D, d)
        var gap = tf_sub(betad, taud)
        w.unsafe_store(LM_NORMR, _root(tf_fma(betadd, betadd, tf_fma(gap, gap, d))))
        # norm(A) and cond(A)
        var norma2 = tf_fma(beta, beta, w.unsafe_load(LM_NORMA2))
        w.unsafe_store(LM_NORMA, _root(norma2))
        w.unsafe_store(LM_NORMA2, tf_fma(alpha, alpha, norma2))
        var maxr = max(w.unsafe_load(LM_MAXR), rhobarold)
        w.unsafe_store(LM_MAXR, maxr)
        var minr = w.unsafe_load(LM_MINR)
        if j > 1:
            minr = min(minr, rhobarold)
            w.unsafe_store(LM_MINR, minr)
        var low = min(minr, rhotemp)
        w.unsafe_store(LM_CONDA, tf_div(max(maxr, rhotemp), low) if low > zero else KRY_HUGE)
    else:
        var normx = _root(w.unsafe_load(BD_XX))
        w.unsafe_store(LM_NORMX, normx)
        var normb = w.unsafe_load(BD_NORMB)
        var norma = w.unsafe_load(LM_NORMA)
        var normr = w.unsafe_load(LM_NORMR)
        var both = tf_mul(norma, normr)
        var test2 = tf_div(w.unsafe_load(LM_NORMAR), both) if both != zero else KRY_HUGE
        _least_squares_stop(w, j, tf_div(normr, normb), test2, tf_div(one, w.unsafe_load(LM_CONDA)),
                            tf_div(tf_mul(norma, normx), normb))


@always_inline
def _arnoldi_step[STEP: Int](w: F32Ptr, a: F32Ptr, b: F32Ptr, j: Int):
    """The small array Q at `a`; `b` the pass's coefficients (KS_GA_SET / _ADD), the solution (KS_GM_SOLVE) or one of
    its images."""
    var zero = Float32(0.0)
    var one = Float32(1.0)
    var ld = Int(w.unsafe_load(GA_LD))
    var lead = Int(w.unsafe_load(GA_LEAD))
    var steps = ld - 1
    var whole = a.unsafe_offset(j * ld)
    var column = whole.unsafe_offset(lead)
    var turns = a.unsafe_offset(steps * ld)
    var right = turns.unsafe_offset(2 * steps)
    var y = right.unsafe_offset(ld)
    comptime if STEP == KS_GA_SET:
        for i in range(lead + j + 1):  # small-loop(the basis' vectors so far)
            whole.unsafe_store(i, b.unsafe_load(i))
    elif STEP == KS_GA_ADD:
        for i in range(lead + j + 1):  # small-loop(the basis' vectors so far)
            whole.unsafe_store(i, tf_add(whole.unsafe_load(i), b.unsafe_load(i)))
    elif STEP == KS_GA_OPEN:
        w.unsafe_store(GA_STATE, Float32(-1.0))
    elif STEP == KS_GA_NEXT:
        # h_{j+1, j}; a vector that A left in the space of the basis is a breakdown (gmres' own test, KS_GM_ROTATE)
        var h1 = _root(w.unsafe_load(GA_H1))
        var inverse = zero
        if h1 <= tf_mul(KRY_EPS, _root(w.unsafe_load(GA_H0))):
            h1 = zero
            if w.unsafe_load(GA_STATE) < zero:
                w.unsafe_store(GA_STATE, Float32(j))
        else:
            inverse = tf_div(one, h1)
        column.unsafe_store(j + 1, h1)
        w.unsafe_store(GA_INV, inverse)
    elif STEP == KS_GM_START:
        var beta = _root(w.unsafe_load(GA_T))
        w.unsafe_store(GA_INV, _ratio(one, beta))
        right.unsafe_store(0, beta)
        for i in range(1, ld):  # small-loop(the projected problem's right side)
            right.unsafe_store(i, zero)
    elif STEP == KS_GM_ROTATE:
        var h1 = _root(w.unsafe_load(GA_H1))
        var broke = h1 <= tf_mul(KRY_EPS, _root(w.unsafe_load(GA_H0)))
        if broke:
            h1 = zero
        w.unsafe_store(GA_INV, zero if broke else tf_div(one, h1))
        for k in range(j):  # small-loop(the rotations of the columns before)
            var c = turns.unsafe_load(2 * k)
            var s = turns.unsafe_load(2 * k + 1)
            var n0 = column.unsafe_load(k)
            var n1 = column.unsafe_load(k + 1)
            column.unsafe_store(k, tf_fma(c, n0, tf_mul(s, n1)))
            column.unsafe_store(k + 1, tf_fma(-s, n0, tf_mul(c, n1)))
        var turn = kry_sym_ortho(column.unsafe_load(j), h1)
        turns.unsafe_store(2 * j, turn[0])
        turns.unsafe_store(2 * j + 1, turn[1])
        column.unsafe_store(j, turn[2])
        column.unsafe_store(j + 1, zero)
        var held = right.unsafe_load(j)
        var next = tf_mul(-turn[1], held)
        right.unsafe_store(j, tf_mul(turn[0], held))
        right.unsafe_store(j + 1, next)
        w.unsafe_store(GA_STATE, Float32(-1.0) if broke else abs(next))
    elif STEP == KS_FG_HY:
        # after `lead` zeros H y, j + 1 words: R y by the kept triangle, then the rotations undone, last first
        for i in range(lead):  # small-loop(the vectors before the Arnoldi ones)
            b.unsafe_store(i, zero)
        var u = b.unsafe_offset(lead)
        for i in range(j):  # small-loop(the cycle's columns)
            var row = zero
            for k in range(i, j):
                row = tf_fma((a.unsafe_offset(k * ld).unsafe_offset(lead)).unsafe_load(i), y.unsafe_load(k), row)
            u.unsafe_store(i, row)
        u.unsafe_store(j, zero)
        for back in range(j):  # small-loop(the cycle's rotations)
            var k = j - 1 - back
            var c = turns.unsafe_load(2 * k)
            var s = turns.unsafe_load(2 * k + 1)
            var p = u.unsafe_load(k)
            var q = u.unsafe_load(k + 1)
            u.unsafe_store(k, tf_fma(c, p, -tf_mul(s, q)))
            u.unsafe_store(k + 1, tf_fma(s, p, tf_mul(c, q)))
    elif STEP == KS_FG_BY:
        # -B y, `lead` words
        for i in range(lead):  # small-loop(the vectors before the Arnoldi ones)
            var row = zero
            for k in range(j):
                row = tf_fma(-(a.unsafe_offset(k * ld)).unsafe_load(i), y.unsafe_load(k), row)
            b.unsafe_store(i, row)
    elif STEP == KS_FG_YV:
        for i in range(lead):  # small-loop(the vectors before the Arnoldi ones)
            b.unsafe_store(i, zero)
        for i in range(j):  # small-loop(the cycle's columns)
            b.unsafe_store(lead + i, y.unsafe_load(i))
    elif STEP == KS_FG_UNIT:
        w.unsafe_store(GA_SX, _ratio(one, _root(w.unsafe_load(GA_NX))))
    elif STEP == KS_LG_YV or STEP == KS_LG_YO:
        # y parted: the coefficients of the basis' vectors (j words) and of the augmentation vectors (GA_OUTER words)
        var held = Int(w.unsafe_load(GA_OUTER))
        var first = 0 if w.unsafe_load(GA_FRONT) != zero else Int(w.unsafe_load(GA_INNER))
        for i in range(j if STEP == KS_LG_YV else held):  # small-loop(the destination)
            b.unsafe_store(i, zero)
        for i in range(j):  # small-loop(the cycle's columns)
            var at = i - first
            comptime if STEP == KS_LG_YO:
                if at >= 0 and at < held:
                    b.unsafe_store(at, y.unsafe_load(i))
            else:
                if at < 0:
                    b.unsafe_store(i, y.unsafe_load(i))
                elif at >= held:
                    # (they came first) the step after them starts the Krylov vectors at row 0; row `held` follows it
                    b.unsafe_store(0 if at == held else i, y.unsafe_load(i))
    else:
        # y (at b, and kept) with R y = the right side, j columns; a singular last pivot leaves its unknown 0 (SciPy's
        # trsv)
        for back in range(j):  # small-loop(the cycle's columns, last first)
            var c = j - 1 - back
            var row = right.unsafe_load(c)
            for k in range(c + 1, j):
                row = tf_fma(-(a.unsafe_offset(k * ld).unsafe_offset(lead)).unsafe_load(c), b.unsafe_load(k), row)
            b.unsafe_store(c, _ratio(row, (a.unsafe_offset(c * ld).unsafe_offset(lead)).unsafe_load(c)))
            y.unsafe_store(c, b.unsafe_load(c))


@always_inline
def kry_step[STEP: Int](w: F32Ptr, a: F32Ptr, b: F32Ptr, j: Int):
    """Scalar step STEP by one thread (the list above); a, b the small arrays of the Arnoldi steps."""
    comptime if STEP == KS_CG_BETA or STEP == KS_CG_BETA_PLAIN:
        comptime if STEP == KS_CG_BETA_PLAIN:
            w.unsafe_store(KW_RHO, w.unsafe_load(KW_RR))
        var rho = w.unsafe_load(KW_RHO)
        w.unsafe_store(KW_BETA, tf_div(rho, w.unsafe_load(KW_BEFORE)) if j > 0 else Float32(0.0))
        w.unsafe_store(KW_BEFORE, rho)
    elif STEP == KS_CG_ALPHA:
        w.unsafe_store(KW_ALPHA, tf_div(w.unsafe_load(KW_RHO), w.unsafe_load(KW_PQ)))
    elif STEP >= KS_BI_BETA and STEP <= KS_BI_DONE:
        _bicgstab_step[STEP](w, j)
    elif STEP >= KS_BC_BETA and STEP <= KS_TF_BETA:
        _transpose_free_step[STEP](w, j)
    elif STEP >= KS_QM_START and STEP <= KS_QM_STEP:
        _qmr_step[STEP](w, j)
    elif STEP >= KS_MR_BEGIN and STEP <= KS_MR_TEST:
        _minres_step[STEP](w, j)
    elif STEP == KS_BD_BETA or STEP == KS_BD_ALFA:
        _bidiagonal_step[STEP](w)
    elif STEP == KS_LQ_BEGIN or STEP == KS_LQ_ROTATE:
        _lsqr_step[STEP](w, j)
    elif STEP >= KS_LM_BEGIN and STEP <= KS_LM_TEST:
        _lsmr_step[STEP](w, j)
    else:
        _arnoldi_step[STEP](w, a, b, j)


# ---------------------------------------------------------------- eigs' phase rule

#: elements of one slice of a vector's search for its largest entry
comptime KRY_PEAK_BLOCK = 256


@always_inline
def kry_peak_part(re: F32Ptr, im: F32Ptr, lo: Int, hi: Int, dst: F32Ptr):
    """The entry of largest magnitude among [lo, hi), the first one on a tie: (|x|^2, re, im) at dst."""
    var best = Float32(-1.0)
    var at = lo
    for i in range(lo, hi):  # this slice's entries
        var x = re.unsafe_load(i)
        var y = im.unsafe_load(i)
        var size = tf_fma(x, x, tf_mul(y, y))
        if size > best:
            best = size
            at = i
    dst.unsafe_store(0, best)
    dst.unsafe_store(1, re.unsafe_load(at))
    dst.unsafe_store(2, im.unsafe_load(at))


@always_inline
def kry_peak_fold(parts: F32Ptr, count: Int, dst: F32Ptr):
    """The unit number (re, im) of the largest of `count` slices, ascending, a later one only when strictly larger."""
    var best = Float32(-1.0)
    var re = Float32(1.0)
    var im = Float32(0.0)
    for k in range(count):  # the vector's slices
        var size = parts.unsafe_load(3 * k)
        if size > best:
            best = size
            re = parts.unsafe_load(3 * k + 1)
            im = parts.unsafe_load(3 * k + 2)
    var size = kry_hypot(re, im)
    if size == Float32(0.0):
        re = Float32(1.0)
        im = Float32(0.0)
        size = Float32(1.0)
    dst.unsafe_store(0, tf_div(re, size))
    dst.unsafe_store(1, tf_div(im, size))


@always_inline
def kry_phase_cell(re: F32Ptr, im: F32Ptr, unit: F32Ptr, n: Int, k: Int, t: Int) -> Float32:
    """Word t of the n x k complex answer (interleaved): vector c is row c of re / im (k x n), turned so that its
    entry of largest magnitude is real and positive."""
    var element = t // 2
    var p = element // k
    var c = element - p * k
    var x = re.unsafe_load(c * n + p)
    var y = im.unsafe_load(c * n + p)
    var ur = unit.unsafe_load(2 * c)
    var ui = unit.unsafe_load(2 * c + 1)
    if t == 2 * element:
        return tf_fma(x, ur, tf_mul(y, ui))
    return tf_fma(y, ur, -tf_mul(x, ui))


#: the verdict of a column whose enqueued eigensolver refused the small problem: ask `KrylovOps.ritz` again (0: answered;
#: 1: did not converge)
comptime KRY_RITZ_AGAIN = Float32(2.0)


@always_inline
def kry_ritz_words(q: Int, k: Int) -> Int:
    """How many words `kry_ritz_word` makes before the eigen words: the coefficients and the diagonal."""
    return 2 * k * q + k * k


@always_inline
def kry_ritz_word(left: F32Ptr, z: F32Ptr, w: F32Ptr, bad: Float32, d: Int, q: Int, k: Int, largest: Bool,
                  t: Int) -> Float32:
    """Word t of a block solver's step (lane w833; spectral/krylov.mojo `KrylovOps.ritz`) from L (q x d), the eigenvectors
    in the columns of z (d x d) and the eigenvalues w, ascending:
      [0, 2 k q)      the 2 k x q coefficients: row p < k is column p of L Z for the p-th wanted pair (from the largest end
                      with `largest`), row k + p the same without its first k words (the next directions)
      [.., + k^2)     the k x k diagonal matrix of the wanted eigenvalues
      [.., + q)       the d eigenvalues, zeros after them;  the last word: `bad`.
    Each coefficient is one ascending chain of fused steps."""
    var coefficients = 2 * k * q
    if t < coefficients:
        var row = t // q
        var r = t - row * q
        var pair = row
        if row >= k:
            if r < k:
                return Float32(0.0)
            pair = row - k
        var column = d - 1 - pair if largest else pair
        var s = Float32(0.0)
        for j in range(d):  # the small problem's rows
            s = tf_fma(left.unsafe_load(r * d + j), z.unsafe_load(j * d + column), s)
        return s
    var at = t - coefficients
    if at < k * k:
        var i = at // k
        if at - i * k != i:
            return Float32(0.0)
        return w.unsafe_load(d - 1 - i if largest else i)
    at -= k * k
    if at < d:
        return w.unsafe_load(at)
    return bad if at == q else Float32(0.0)
