# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHORT RECURRENCES OF sparse.linalg (lanes w740 and w740a, 2026-12-23), one body of both columns on spectral/
krylov.mojo's operations: cg, bicgstab, bicg, cgs and qmr (scipy/sparse/linalg/_isolve/iterative.py) and tfqmr
(tfqmr.py). They share one start and one end (`short_solve`); a method is its `_*_run`.

THE END. A run stops when its recurrence's residual meets the bound. In float32 that residual goes on falling after the
true one has stopped, so the true residual b - A x is made once there (one product, one read a solve): below the bound the
solve has converged; else the method starts again from this x, with what is left of maxiter, as long as each start halves
the true residual; then the tolerance is out of float32's reach and info is the iterations made. SciPy answers 0 on the
recurrence's word.

PRODUCTS AN ITERATION: cg 1, bicgstab 2, bicg 2 (A and A^T), cgs 2, qmr 2 (A and A^T), tfqmr 1 (SciPy counts its half
steps); with a preconditioner as many applications of M, tfqmr and cg one. ONE READ an iteration, the state word (cg: the
square of the residual).

TWO DEPARTURES of tfqmr from SciPy's text: M is applied on the right (the iteration runs on A M and x takes M's image of
the step), because SciPy's mix of M A inside the recurrence with M on the step solves the system only for an M that
commutes with A; and rtol is relative to norm(b), as its documentation says, where its code takes the first residual.

The iterations are serial by nature; each operation is parallel. State: none."""
from spectral.krylov import (
    KB_W, KB_X, KrylovAsk, KrylovOps, OF_A, OF_AT, OF_M, OF_M2, OF_M2T, OF_MT, PRE_JACOBI, PRE_MATRIX, PRE_NONE, _jacobi,
    _jacobi_check, _left_range, _norm_word, _precondition, bring_in_range,
)
from spectral.krylov_cells import (
    KRY_HUGE, KW_WORDS, kry_outside,
    KW_STATE, KW_RR, KW_RHO, KW_PQ, KW_ALPHA, KW_BETA, KW_OMEGA, KW_RV, KW_SS, KW_TS, KW_TT, KW_ATOL, KW_BB, KW_START,
    KW_FLAGS, KW_COEF, KW_COEF2, KW_ETA, KW_WW, QM_DELTA, QM_EPS, QM_VV, QM_ADD, QM_KEEP, QM_IV, QM_IW,
    KC_COPY, KC_ADD, KC_SUB, KC_LESS, KC_SCALE, KC_AXPY, KC_AXMY, KC_XPBY, KC_XMBY, KC_BI_P, KC_TWO, KC_SUM, KC_APB,
    KC_AMB, KC_CGS_P, KC_TF_V, KC_LIN,
    KS_CG_BETA, KS_CG_BETA_PLAIN, KS_CG_ALPHA, KS_BI_BETA, KS_BI_ALPHA, KS_BI_HALF, KS_BI_OMEGA, KS_BI_DONE, KS_BC_BETA,
    KS_TF_OPEN, KS_TF_COEF, KS_TF_TURN, KS_TF_BETA, KS_QM_START, KS_QM_OPEN, KS_QM_COEF, KS_QM_BETA, KS_QM_STEP,
)
from x_decomp.eigh_tridiag_cells import tf_mul

comptime SHORT_CG = 0
comptime SHORT_BICGSTAB = 1
comptime SHORT_BICG = 2
comptime SHORT_CGS = 3
comptime SHORT_TFQMR = 4
comptime SHORT_QMR = 5

#: the buffers every method has: the residual r, a working vector (free when a run starts), 1 / diag(A)
comptime SH_R = 2
comptime SH_SPARE = 3
comptime SH_D = 4

comptime CG_Q = SH_SPARE
comptime CG_P = 5
comptime CG_Z = 6

comptime BI_T = SH_SPARE
comptime BI_P = 5
comptime BI_V = 6
comptime BI_START = 7
comptime BI_PHAT = 8
comptime BI_SHAT = 9

comptime BC_Q = SH_SPARE
comptime BC_P = 5
comptime BC_PT = 6
comptime BC_RT = 7
comptime BC_QT = 8
comptime BC_Z = 9
comptime BC_ZT = 10

comptime CS_T = SH_SPARE
comptime CS_P = 5
comptime CS_U = 6
comptime CS_Q = 7
comptime CS_V = 8
comptime CS_RT = 9
comptime CS_B = 10
comptime CS_M = 11

comptime TF_V = SH_SPARE
comptime TF_U = 5
comptime TF_W = 6
comptime TF_UH = 7
comptime TF_DD = 8
comptime TF_PU = 9

comptime QM_PT = SH_SPARE
comptime QM_P = 5
comptime QM_Q = 6
comptime QM_V = 7
comptime QM_W = 8
comptime QM_VTILDE = 9
comptime QM_WTILDE = 10
comptime QM_D = 11
comptime QM_S = 12
comptime QM_Y = 13
comptime QM_Z = 14


def short_sizes(method: Int, n: Int, pre: Int) -> List[Int]:
    """The words of each buffer of a solve: the shared ones, the method's vectors, then those of a preconditioner."""
    var plain = 1
    var extra = 1
    if method == SHORT_BICGSTAB:
        plain = 3
        extra = 2
    elif method == SHORT_BICG:
        plain = 4
        extra = 2
    elif method == SHORT_CGS:
        plain = 6
    elif method == SHORT_TFQMR:
        plain = 4
    elif method == SHORT_QMR:
        plain = 8
        extra = 2
    var sizes: List[Int] = [KW_WORDS, n, n, n, n if pre == PRE_JACOBI else 1]
    for _ in range(plain):  # small-loop(the method's vectors)
        sizes.append(n)
    for _ in range(extra):  # small-loop(the preconditioner's)
        sizes.append(n if pre != PRE_NONE else 1)
    return sizes^


def short_name(method: Int) -> String:
    var names: List[String] = ["cg", "bicgstab", "bicg", "cgs", "tfqmr", "qmr"]
    return names[method].copy()


def _out_of_range(method: Int, made: Int) -> Error:
    var of = String(" at iteration ") + String(made)
    if method == SHORT_CG:
        of += "; the method needs a symmetric positive definite A"
    return _left_range(short_name(method), of)


def _answered(method: Int, state: Int, made: Int) raises -> Bool:
    """Whether the state word ends the run (2: refused)."""
    if state == 2:
        raise _out_of_range(method, made)
    return state != 0


def short_solve[METHOD: Int, O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk) raises -> Int:
    """x in buffer 1; answers SciPy's info (below 0 its breakdown codes)."""
    var words = List[Float32](length=KW_WORDS, fill=Float32(0.0))
    var bnorm = _short_start[METHOD](ops, n, ask, words)
    if kry_outside(bnorm, ask.atol) and not ask.b_scaled:  # once a solve (spectral/krylov.mojo's module note THE SCALE)
        var within = ask.copy()
        var k = bring_in_range(ops, short_name(METHOD), SH_R, n, bnorm, within)
        if k != 0:
            bnorm = _short_start[METHOD](ops, n, within, words)
            var info = _short_runs[METHOD](ops, n, within, bnorm, words)
            ops.ldexp(KB_X, n, -k)
            return info
    return _short_runs[METHOD](ops, n, ask, bnorm, words)


def _short_start[METHOD: Int, O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut words: List[Float32]) raises -> Float32:
    """x, the residual r = b - A x and its square at KW_RR of `words`, which are W read; answers norm(b)."""
    ops.take(SH_R, ask.b, n)
    if ask.x0.given():
        ops.dot(KW_BB, SH_R, SH_R, n)
        ops.take(KB_X, ask.x0, n)
        ops.apply[OF_A](SH_SPARE, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](SH_R, 0, n, SH_SPARE, 0, SH_SPARE, 0)
    ops.dot(KW_RR, SH_R, SH_R, n)
    if ask.pre == PRE_JACOBI:
        _jacobi(ops, SH_D, SH_SPARE, KW_FLAGS, n)
    ops.read(words)
    if ask.pre == PRE_JACOBI:
        _jacobi_check(short_name(METHOD), words[KW_FLAGS])
    return _norm_word(words[KW_BB]) if ask.x0.given() else _norm_word(words[KW_RR])


def _short_runs[METHOD: Int, O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, bnorm: Float32,
                                           mut words: List[Float32]) raises -> Int:
    """`short_solve` behind its start."""
    var rnorm = _norm_word(words[KW_RR])
    if bnorm == Float32(0.0):
        ops.cells[KC_SUB, 0, 0](KB_X, 0, n, KB_X, 0, KB_X, 0)
        return 0
    var bound = max(ask.atol, tf_mul(ask.rtol, bnorm))
    var made = 0
    while True:  # driver-loop: over the starts (one, unless the tolerance is near float32's limit)
        if not (rnorm <= KRY_HUGE):
            raise _out_of_range(METHOD, made)
        if rnorm <= bound:
            return 0
        if made >= ask.maxiter:
            return ask.maxiter
        words[KW_ATOL] = bound
        ops.load(KB_W, words, KW_WORDS)
        var state = 0
        comptime if METHOD == SHORT_CG:
            state = _cg_run(ops, n, ask, bound, made)
        elif METHOD == SHORT_BICGSTAB:
            state = _bicgstab_run(ops, n, ask, made)
        elif METHOD == SHORT_BICG:
            state = _bicg_run(ops, n, ask, made)
        elif METHOD == SHORT_CGS:
            state = _cgs_run(ops, n, ask, made)
        elif METHOD == SHORT_TFQMR:
            state = _tfqmr_run(ops, n, ask, made)
        else:
            state = _qmr_run(ops, n, ask, made)
        if state <= 0:
            return state if state < 0 else ask.maxiter
        # the recurrence's residual met the bound: the true one
        ops.take(SH_R, ask.b, n)
        ops.apply[OF_A](SH_SPARE, 0, KB_X, 0)
        ops.cells[KC_SUB, 0, 0](SH_R, 0, n, SH_SPARE, 0, SH_SPARE, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.read(words)
        var before = rnorm
        rnorm = _norm_word(words[KW_RR])
        if rnorm > bound and rnorm > tf_mul(Float32(0.5), before):
            return made


# A run goes from r (its square in W) and x to a state: 1 the bound is met, 0 maxiter iterations are `made`, below 0 a
# breakdown. A step that ends a run by a breakdown sets its coefficients to 0, so what is queued after it leaves x as it is.


def _cg_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, bound: Float32, mut made: Int) raises -> Int:
    var with_m = ask.pre != PRE_NONE
    var z = CG_Z if with_m else SH_R
    var small = List[Float32](length=KW_RR + 1, fill=Float32(0.0))
    var first = made
    while made < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        if with_m:
            _precondition(ops, ask.pre, CG_Z, 0, SH_R, 0, SH_D, n)
            ops.dot(KW_RHO, SH_R, CG_Z, n)
            ops.step[KS_CG_BETA](KB_W, KB_W, made - first)
        else:
            ops.step[KS_CG_BETA_PLAIN](KB_W, KB_W, made - first)
        ops.cells[KC_XPBY, KW_BETA, 0](CG_P, 0, n, z, 0, z, 0)
        ops.apply[OF_A](CG_Q, 0, CG_P, 0)
        ops.dot(KW_PQ, CG_P, CG_Q, n)
        ops.step[KS_CG_ALPHA](KB_W, KB_W, 0)
        ops.cells[KC_AXPY, KW_ALPHA, 0](KB_X, 0, n, CG_P, 0, CG_P, 0)
        ops.cells[KC_AXMY, KW_ALPHA, 0](SH_R, 0, n, CG_Q, 0, CG_Q, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.read(small)
        made += 1
        if not (small[KW_RR] <= KRY_HUGE):
            raise _out_of_range(SHORT_CG, made)
        if _norm_word(small[KW_RR]) <= bound:
            return 1
    return 0


def _bicgstab_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut made: Int) raises -> Int:
    """r and s are one vector, as SciPy's are up to the half step."""
    var with_m = ask.pre != PRE_NONE
    var phat = BI_PHAT if with_m else BI_P
    var shat = BI_SHAT if with_m else SH_R
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = made
    ops.cells[KC_COPY, 0, 0](BI_START, 0, n, SH_R, 0, SH_R, 0)
    ops.dot(KW_START, BI_START, BI_START, n)
    while made < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        ops.dot(KW_RHO, BI_START, SH_R, n)
        ops.step[KS_BI_BETA](KB_W, KB_W, made - first)
        ops.cells[KC_BI_P, KW_BETA, KW_OMEGA](BI_P, 0, n, SH_R, 0, BI_V, 0)
        if with_m:
            _precondition(ops, ask.pre, BI_PHAT, 0, BI_P, 0, SH_D, n)
        ops.apply[OF_A](BI_V, 0, phat, 0)
        ops.dot(KW_RV, BI_START, BI_V, n)
        ops.step[KS_BI_ALPHA](KB_W, KB_W, 0)
        ops.cells[KC_AXMY, KW_ALPHA, 0](SH_R, 0, n, BI_V, 0, BI_V, 0)
        ops.dot(KW_SS, SH_R, SH_R, n)
        ops.step[KS_BI_HALF](KB_W, KB_W, 0)
        if with_m:
            _precondition(ops, ask.pre, BI_SHAT, 0, SH_R, 0, SH_D, n)
        ops.apply[OF_A](BI_T, 0, shat, 0)
        ops.dot(KW_TS, BI_T, SH_R, n)
        ops.dot(KW_TT, BI_T, BI_T, n)
        ops.step[KS_BI_OMEGA](KB_W, KB_W, 0)
        ops.cells[KC_TWO, KW_ALPHA, KW_OMEGA](KB_X, 0, n, phat, 0, shat, 0)
        ops.cells[KC_AXMY, KW_OMEGA, 0](SH_R, 0, n, BI_T, 0, BI_T, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.step[KS_BI_DONE](KB_W, KB_W, 0)
        ops.read(small)
        made += 1
        if _answered(SHORT_BICGSTAB, Int(small[KW_STATE]), made):
            return Int(small[KW_STATE])
    return 0


def _bicg_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut made: Int) raises -> Int:
    var with_m = ask.pre != PRE_NONE
    var z = BC_Z if with_m else SH_R
    var zt = BC_ZT if with_m else BC_RT
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = made
    ops.cells[KC_COPY, 0, 0](BC_RT, 0, n, SH_R, 0, SH_R, 0)
    ops.dot(KW_START, BC_RT, BC_RT, n)
    while made < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        if with_m:
            _precondition(ops, ask.pre, BC_Z, 0, SH_R, 0, SH_D, n)
            if ask.pre == PRE_MATRIX:
                ops.apply[OF_MT](BC_ZT, 0, BC_RT, 0)
            else:
                _precondition(ops, ask.pre, BC_ZT, 0, BC_RT, 0, SH_D, n)
        ops.dot(KW_RHO, BC_RT, z, n)
        ops.step[KS_BC_BETA](KB_W, KB_W, made - first)
        ops.cells[KC_XPBY, KW_BETA, 0](BC_P, 0, n, z, 0, z, 0)
        ops.cells[KC_XPBY, KW_BETA, 0](BC_PT, 0, n, zt, 0, zt, 0)
        ops.apply[OF_A](BC_Q, 0, BC_P, 0)
        ops.apply[OF_AT](BC_QT, 0, BC_PT, 0)
        ops.dot(KW_RV, BC_PT, BC_Q, n)
        ops.step[KS_BI_ALPHA](KB_W, KB_W, 0)
        ops.cells[KC_AXPY, KW_ALPHA, 0](KB_X, 0, n, BC_P, 0, BC_P, 0)
        ops.cells[KC_AXMY, KW_ALPHA, 0](SH_R, 0, n, BC_Q, 0, BC_Q, 0)
        ops.cells[KC_AXMY, KW_ALPHA, 0](BC_RT, 0, n, BC_QT, 0, BC_QT, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.dot(KW_START, BC_RT, BC_RT, n)
        ops.step[KS_BI_DONE](KB_W, KB_W, 0)
        ops.read(small)
        made += 1
        if _answered(SHORT_BICG, Int(small[KW_STATE]), made):
            return Int(small[KW_STATE])
    return 0


def _cgs_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut made: Int) raises -> Int:
    """The residual is made from x at every iteration, as SciPy makes it, so b stays beside it."""
    var with_m = ask.pre != PRE_NONE
    var phat = CS_M if with_m else CS_P
    var uhat = CS_M if with_m else CS_T
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = made
    if made == 0:
        ops.take(CS_B, ask.b, n)
    ops.cells[KC_COPY, 0, 0](CS_RT, 0, n, SH_R, 0, SH_R, 0)
    ops.dot(KW_START, CS_RT, CS_RT, n)
    while made < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        ops.dot(KW_RHO, CS_RT, SH_R, n)
        ops.step[KS_BC_BETA](KB_W, KB_W, made - first)
        ops.cells[KC_APB, KW_BETA, 0](CS_U, 0, n, SH_R, 0, CS_Q, 0)
        ops.cells[KC_CGS_P, KW_BETA, 0](CS_P, 0, n, CS_U, 0, CS_Q, 0)
        if with_m:
            _precondition(ops, ask.pre, CS_M, 0, CS_P, 0, SH_D, n)
        ops.apply[OF_A](CS_V, 0, phat, 0)
        ops.dot(KW_RV, CS_RT, CS_V, n)
        ops.step[KS_BI_ALPHA](KB_W, KB_W, 0)
        ops.cells[KC_AMB, KW_ALPHA, 0](CS_Q, 0, n, CS_U, 0, CS_V, 0)
        ops.cells[KC_SUM, 0, 0](CS_T, 0, n, CS_U, 0, CS_Q, 0)
        if with_m:
            _precondition(ops, ask.pre, CS_M, 0, CS_T, 0, SH_D, n)
        ops.cells[KC_AXPY, KW_ALPHA, 0](KB_X, 0, n, uhat, 0, uhat, 0)
        ops.apply[OF_A](SH_R, 0, KB_X, 0)
        ops.cells[KC_LESS, 0, 0](SH_R, 0, n, CS_B, 0, CS_B, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.step[KS_BI_DONE](KB_W, KB_W, 0)
        ops.read(small)
        made += 1
        if _answered(SHORT_CGS, Int(small[KW_STATE]), made):
            return Int(small[KW_STATE])
    return 0


def _tfqmr_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut made: Int) raises -> Int:
    """r stays the start's residual (Freund's r*). `pu` is M u (u without M); d is kept as M's image of SciPy's d, so M
    is applied once a half step."""
    var with_m = ask.pre != PRE_NONE
    var pu = TF_PU if with_m else TF_U
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = made
    ops.step[KS_TF_OPEN](KB_W, KB_W, 0)
    ops.cells[KC_COPY, 0, 0](TF_U, 0, n, SH_R, 0, SH_R, 0)
    ops.cells[KC_COPY, 0, 0](TF_W, 0, n, SH_R, 0, SH_R, 0)
    if with_m:
        _precondition(ops, ask.pre, TF_PU, 0, TF_U, 0, SH_D, n)
    ops.apply[OF_A](TF_UH, 0, pu, 0)
    ops.cells[KC_COPY, 0, 0](TF_V, 0, n, TF_UH, 0, TF_UH, 0)
    while made < ask.maxiter:  # driver-loop: over the half steps, each made from the one before
        var half = made - first
        var even = half % 2 == 0
        if even:
            ops.dot(KW_RV, SH_R, TF_V, n)
        ops.step[KS_TF_COEF](KB_W, KB_W, half)
        ops.cells[KC_AXMY, KW_ALPHA, 0](TF_W, 0, n, TF_UH, 0, TF_UH, 0)
        ops.cells[KC_XPBY, KW_COEF, 0](TF_DD, 0, n, pu, 0, pu, 0)
        ops.dot(KW_WW, TF_W, TF_W, n)
        ops.step[KS_TF_TURN](KB_W, KB_W, half)
        ops.cells[KC_AXPY, KW_ETA, 0](KB_X, 0, n, TF_DD, 0, TF_DD, 0)
        ops.read(small)
        made += 1
        if _answered(SHORT_TFQMR, Int(small[KW_STATE]), made):
            return Int(small[KW_STATE])
        if made >= ask.maxiter:
            break
        if even:
            ops.cells[KC_AXMY, KW_ALPHA, 0](TF_U, 0, n, TF_V, 0, TF_V, 0)
        else:
            ops.dot(KW_RHO, SH_R, TF_W, n)
            ops.step[KS_TF_BETA](KB_W, KB_W, 0)
            ops.cells[KC_XPBY, KW_BETA, 0](TF_U, 0, n, TF_W, 0, TF_W, 0)
            ops.cells[KC_TF_V, KW_BETA, 0](TF_V, 0, n, TF_UH, 0, TF_UH, 0)
        if with_m:
            _precondition(ops, ask.pre, TF_PU, 0, TF_U, 0, SH_D, n)
        ops.apply[OF_A](TF_UH, 0, pu, 0)
        if not even:
            ops.cells[KC_ADD, 0, 0](TF_V, 0, n, TF_UH, 0, TF_UH, 0)
    return 0


def _qmr_run[O: KrylovOps](mut ops: O, n: Int, ask: KrylovAsk, mut made: Int) raises -> Int:
    """With M1 and M2 (lane w844; OF_M and OF_M2, both or neither) y = M1 v~ and z = M2^T w~ have rho and xi, and the
    directions start from M2 y and M1^T z; without them y is v~ and z is w~."""
    var with_m = ask.pre == PRE_MATRIX
    var y = QM_Y if with_m else QM_V
    var z = QM_Z if with_m else QM_W
    var small = List[Float32](length=1, fill=Float32(0.0))
    var first = made
    ops.cells[KC_COPY, 0, 0](QM_VTILDE, 0, n, SH_R, 0, SH_R, 0)
    ops.cells[KC_COPY, 0, 0](QM_WTILDE, 0, n, SH_R, 0, SH_R, 0)
    if with_m:
        ops.apply[OF_M](QM_Y, 0, QM_VTILDE, 0)
        ops.apply[OF_M2T](QM_Z, 0, QM_WTILDE, 0)
        ops.dot(QM_VV, QM_Y, QM_Y, n)
        ops.dot(KW_WW, QM_Z, QM_Z, n)
    ops.step[KS_QM_START](KB_W, KB_W, 1 if with_m else 0)
    while made < ask.maxiter:  # driver-loop: over the iterations, each made from the one before
        ops.step[KS_QM_OPEN](KB_W, KB_W, 0)
        ops.cells[KC_SCALE, QM_IV, 0](QM_V, 0, n, QM_VTILDE, 0, QM_VTILDE, 0)
        ops.cells[KC_SCALE, QM_IW, 0](QM_W, 0, n, QM_WTILDE, 0, QM_WTILDE, 0)
        if with_m:
            ops.cells[KC_SCALE, QM_IV, 0](QM_Y, 0, n, QM_Y, 0, QM_Y, 0)
            ops.cells[KC_SCALE, QM_IW, 0](QM_Z, 0, n, QM_Z, 0, QM_Z, 0)
        ops.dot(QM_DELTA, z, y, n)
        ops.step[KS_QM_COEF](KB_W, KB_W, made - first)
        if with_m:
            ops.apply[OF_M2](QM_PT, 0, QM_Y, 0)
            ops.cells[KC_XMBY, KW_COEF, 0](QM_P, 0, n, QM_PT, 0, QM_PT, 0)
            ops.apply[OF_MT](QM_PT, 0, QM_Z, 0)
            ops.cells[KC_XMBY, KW_COEF2, 0](QM_Q, 0, n, QM_PT, 0, QM_PT, 0)
        else:
            ops.cells[KC_XMBY, KW_COEF, 0](QM_P, 0, n, QM_V, 0, QM_V, 0)
            ops.cells[KC_XMBY, KW_COEF2, 0](QM_Q, 0, n, QM_W, 0, QM_W, 0)
        ops.apply[OF_A](QM_PT, 0, QM_P, 0)
        ops.dot(QM_EPS, QM_Q, QM_PT, n)
        ops.step[KS_QM_BETA](KB_W, KB_W, 0)
        ops.cells[KC_AMB, KW_BETA, 0](QM_VTILDE, 0, n, QM_PT, 0, QM_V, 0)
        ops.apply[OF_AT](QM_WTILDE, 0, QM_Q, 0)
        ops.cells[KC_AXMY, KW_BETA, 0](QM_WTILDE, 0, n, QM_W, 0, QM_W, 0)
        if with_m:
            ops.apply[OF_M](QM_Y, 0, QM_VTILDE, 0)
            ops.apply[OF_M2T](QM_Z, 0, QM_WTILDE, 0)
        ops.dot(QM_VV, QM_Y if with_m else QM_VTILDE, QM_Y if with_m else QM_VTILDE, n)
        ops.dot(KW_WW, QM_Z if with_m else QM_WTILDE, QM_Z if with_m else QM_WTILDE, n)
        ops.step[KS_QM_STEP](KB_W, KB_W, 0)
        ops.cells[KC_LIN, QM_ADD, QM_KEEP](QM_D, 0, n, QM_P, 0, QM_P, 0)
        ops.cells[KC_LIN, QM_ADD, QM_KEEP](QM_S, 0, n, QM_PT, 0, QM_PT, 0)
        ops.cells[KC_ADD, 0, 0](KB_X, 0, n, QM_D, 0, QM_D, 0)
        ops.cells[KC_SUB, 0, 0](SH_R, 0, n, QM_S, 0, QM_S, 0)
        ops.dot(KW_RR, SH_R, SH_R, n)
        ops.step[KS_BI_DONE](KB_W, KB_W, 0)
        ops.read(small)
        made += 1
        if _answered(SHORT_QMR, Int(small[KW_STATE]), made):
            return Int(small[KW_STATE])
    return 0
