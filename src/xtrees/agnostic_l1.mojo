# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""KernelExplainer's l1_reg: which features the weighted regression keeps, and the regression on them (lane w1060).

As shap's `KernelExplainer.solve` (Lundberg and Lee 2017): the constraint that a row's values add up to T = f(x) -
E[f] is written into the regression by doubling the samples. Sample s of c features on, weight w and centred output e
gives the two rows sqrt(w (M - c)) (mask, e) and sqrt(w c) (mask - 1, e - T); a feature selection is run on those 2 m
rows, and the features it keeps are fitted by the constrained weighted least squares, the others getting 0. The
selections:

  KL1_FEATURES   'num_features(r)': the first r features the least angle regression path takes (`lars_path`, the rows
                 as they are).
  KL1_CRITERION  'aic', 'bic': the rows' columns divided by their standard deviations and centred, the lasso path over
                 them, and the step of the smallest RSS / sigma^2 + factor * (features in it), factor 2 or log(2 m),
                 sigma^2 the residual variance of the least squares on every feature (scikit-learn's `LassoLarsIC`).
  KL1_LASSO      a number a: the features of the lasso solution at penalty a (the rows centred, not scaled), read off
                 the same path, which passes through it exactly.

The path is Efron et al. 2004, "Least angle regression", over the 2 m rows' normal matrix: the most correlated feature
joins (the lowest index on a tie), the step goes to the next tie or to the first coefficient that reaches zero (the
lasso, which drops it there). Its tolerances are scikit-learn's: the path ends when the correlation over 2 m is within
the float32 epsilon of the penalty, and a feature whose pivot is below 1e-7 is left out for good.

THE LINEAR ALGEBRA is one operation, the symmetric sweep (Goodnight 1979) of a feature into or out of the normal matrix:
with the features A swept, S holds -inverse(H_AA), inverse(H_AA) H_AI and what is left of H_II. A joining feature is
swept in and a dropped one out, the path's direction and every feature's correlation with it are one product of S and
the signs, and both least squares (sigma^2's, and the regression on the kept features) are the sweeps of their features
in turn. A sweep is a constant number of operations in each of the M x M cells, all of them independent.

UNITS AND ORDER. A sum is one unit's own chain in ascending index, binary64 on integer words (core/soft_f64.mojo), so
the device (xtrees/agnostic_device.mojo `_kselect_core`) and the host column (xtrees/agnostic_host.mojo `kselect_one`)
write the same words. The rows' matrices are one unit a cell. An (explained row, output) has its own block of words and
goes along its path in steps, every such pair at once: a unit a pair for the choices (M operations each), a unit a cell
for the sweep, a unit a feature for the product."""
from core.soft_f64 import (
    SF64_ZERO, SF64_ONE, SF64_SIGN, sf64_add, sf64_sub, sf64_mul, sf64_div, sf64_lt, sf64_gt, sf64_from_int, sf64_sqrt,
)
from xtrees.agnostic import I32P, U64P, sf_zero, sf_abs

comptime KL1_NONE = 0
comptime KL1_FEATURES = 1
comptime KL1_CRITERION = 2
comptime KL1_LASSO = 3
#: the path's step limit (LassoLarsIC's max_iter)
comptime KL1_STEPS = 500
#: float32's epsilon 2^-23, float32's smallest normal 2^-126, 1e-7 squared (a pivot is a square), and 2^-50, as
#: binary64 words
comptime _TOL = UInt64(0x3E80000000000000)
comptime _TINY32 = UInt64(0x3810000000000000)
comptime _DEGENERATE = UInt64(0x3D06849B86A12B9B)
comptime _ROUNDING = UInt64(0x3CD0000000000000)

# THE BLOCK of one (explained row, output): the M x M matrix S, eight vectors of M words, eight words; and int32 words,
# three vectors of M and nine words.
comptime _V_CV = 0      # each feature's product with the output
comptime _V_COV = 1     # its correlation with what the path has not explained; the right side of a least squares
comptime _V_BETA = 2
comptime _V_PREV = 3    # beta before the last step
comptime _V_KEEP = 4    # beta at the best step of the criterion; the smallest pivot a least squares takes, a feature
comptime _V_DIR = 5
comptime _V_SIGN = 6
comptime _V_COL = 7     # the swept feature's column before its sweep
comptime _X_TOP = 0     # the largest correlation
comptime _X_PENALTY = 1
comptime _X_LAST = 2    # the penalty before the last step
comptime _X_REST = 3    # the residual sum of squares of the least squares, then sigma^2
comptime _X_SPREAD = 4  # the output's sum of squares about its mean
comptime _X_LEAST = 5
comptime _I_STATE = 0   # 0 out, 1 in the path, 2 left out for good, 3 at zero and still swept in
comptime _I_KEPT = 1
comptime _I_SOLVED = 2  # its pivot was taken by the least squares
comptime _J_RUNS = 0    # the path goes on
comptime _J_PIVOT = 1   # the feature to sweep, or -1
comptime _J_OUT = 2     # 1: out of S
comptime _J_MOVES = 3   # 1: this turn makes a step
comptime _J_STEPS = 4
comptime _J_ACTIVE = 5
comptime _J_DROPPED = 6  # 1: the last step ended where a coefficient reached zero
comptime _J_HOLDS = 7   # 1: more of those to sweep out before the next step
comptime _J_END = 8     # the last kept feature, which the regression's constraint eliminates; -1: none is kept


@always_inline
def kl1_words(M: Int) -> Int:
    """The binary64 words of one block."""
    return M * M + 8 * M + 8


@always_inline
def kl1_ints(M: Int) -> Int:
    """Its int32 words."""
    return 3 * M + 9


@always_inline
def kl1_turns(mode: Int, limit: Int) -> Int:
    """The most turns of a path: one a step, one a dropped feature (each joined in a step), and the one that ends it."""
    return 2 * (KL1_STEPS if mode != KL1_FEATURES else limit) + 2


@always_inline
def kl1_runs(M: Int, iw: I32P) -> Bool:
    return iw[unsafe_offset=3 * M + _J_RUNS] != 0


# ------------------------------------------------------------- the doubled rows' matrices, one unit a cell


def kl1_sample_unit(t: Int, M: Int, masks: I32P, w: U64P, aug: U64P):
    """t = row * m + sample: aug[4 t ..] = w (M - c), w c and their square roots."""
    var c = 0
    for f in range(M):
        c += Int(masks[unsafe_offset=t * M + f])
    for side in range(2):
        var v = sf64_mul(w[unsafe_offset=t], sf64_from_int(c if side == 1 else M - c))
        aug[unsafe_offset=4 * t + side] = v
        aug[unsafe_offset=4 * t + 2 + side] = sf64_sqrt(v)


def kl1_gram_unit(t: Int, M: Int, m: Int, masks: I32P, w: U64P, aug: U64P, G: U64P, P: U64P):
    """t = (row * M + f) * M + g: G = the doubled rows' normal matrix (a sample with both on adds w (M - c), with both
    off w c), P = the samples' own, the sum of w over the samples with both on."""
    var g = t % M
    var rf = t // M
    var f = rf % M
    var row = rf // M
    var both = SF64_ZERO
    var own = SF64_ZERO
    for s in range(m):
        var at = row * m + s
        var on = masks[unsafe_offset=at * M + f] != 0
        if on != (masks[unsafe_offset=at * M + g] != 0):
            continue
        both = sf64_add(both, aug[unsafe_offset=4 * at + (0 if on else 1)])
        if on:
            own = sf64_add(own, w[unsafe_offset=at])
    G[unsafe_offset=t] = both
    P[unsafe_offset=t] = own


def kl1_rhs_unit(t: Int, M: Int, m: Int, k: Int, masks: I32P, w: U64P, aug: U64P, ey: U64P, fx: U64P, fnull: U64P,
                 xy: U64P, q: U64P):
    """t = (row * M + f) * k + j: xy = the doubled rows' product of feature f and output j, q = the samples' own."""
    var j = t % k
    var rf = t // k
    var f = rf % M
    var row = rf // M
    var total = sf64_sub(fx[unsafe_offset=row * k + j], fnull[unsafe_offset=j])
    var a = SF64_ZERO
    var b = SF64_ZERO
    for s in range(m):
        var at = row * m + s
        var e = sf64_sub(ey[unsafe_offset=at * k + j], fnull[unsafe_offset=j])
        if masks[unsafe_offset=at * M + f] != 0:
            a = sf64_add(a, sf64_mul(aug[unsafe_offset=4 * at], e))
            b = sf64_add(b, sf64_mul(w[unsafe_offset=at], e))
        else:
            a = sf64_sub(a, sf64_mul(aug[unsafe_offset=4 * at + 1], sf64_sub(e, total)))
    xy[unsafe_offset=t] = a
    q[unsafe_offset=t] = b


def kl1_output_unit(t: Int, m: Int, k: Int, aug: U64P, ey: U64P, fx: U64P, fnull: U64P, tot: U64P):
    """t = row * k + j: tot[2 t] = the sum of the doubled rows' output j, tot[2 t + 1] = the sum of its squares."""
    var row = t // k
    var j = t - row * k
    var total = sf64_sub(fx[unsafe_offset=t], fnull[unsafe_offset=j])
    var a = SF64_ZERO
    var b = SF64_ZERO
    for s in range(m):
        var at = row * m + s
        var e = sf64_sub(ey[unsafe_offset=at * k + j], fnull[unsafe_offset=j])
        for side in range(2):
            var v = sf64_mul(aug[unsafe_offset=4 * at + 2 + side], sf64_sub(e, total) if side == 1 else e)
            a = sf64_add(a, v)
            b = sf64_add(b, sf64_mul(v, v))
    tot[unsafe_offset=2 * t] = a
    tot[unsafe_offset=2 * t + 1] = b


def kl1_scale_unit(t: Int, M: Int, m: Int, mode: Int, masks: I32P, aug: U64P, G: U64P, mu: U64P, sd: U64P):
    """t = row * M + f: mu = the mean of column f of the 2 m doubled rows; sd = what the column is divided by: its
    standard deviation (KL1_CRITERION), else 1; 0 for a column of one value, which is centred away."""
    var f = t % M
    var row = t // M
    var a = SF64_ZERO
    for s in range(m):
        var at = row * m + s
        if masks[unsafe_offset=at * M + f] != 0:
            a = sf64_add(a, aug[unsafe_offset=4 * at + 2])
        else:
            a = sf64_sub(a, aug[unsafe_offset=4 * at + 3])
    var n = sf64_from_int(2 * m)
    var mean = sf64_div(a, n)
    var square = sf64_div(G[unsafe_offset=t * M + f], n)
    var spread = sf64_sub(square, sf64_mul(mean, mean))
    mu[unsafe_offset=t] = mean
    if not sf64_gt(spread, sf64_mul(square, _ROUNDING)):
        sd[unsafe_offset=t] = SF64_ZERO
    elif mode == KL1_CRITERION:
        sd[unsafe_offset=t] = sf64_sqrt(spread)
    else:
        sd[unsafe_offset=t] = SF64_ONE


def kl1_center_unit(t: Int, M: Int, m: Int, G: U64P, mu: U64P, sd: U64P, H: U64P):
    """t = (row * M + f) * M + g: H = the normal matrix of the centred and scaled columns."""
    var g = t % M
    var rf = t // M
    var rg = rf - rf % M + g
    var a = sd[unsafe_offset=rf]
    var b = sd[unsafe_offset=rg]
    if sf_zero(a) or sf_zero(b):
        H[unsafe_offset=t] = SF64_ZERO
        return
    var c = sf64_mul(sf64_from_int(2 * m), sf64_mul(mu[unsafe_offset=rf], mu[unsafe_offset=rg]))
    H[unsafe_offset=t] = sf64_div(sf64_sub(G[unsafe_offset=t], c), sf64_mul(a, b))


# ------------------------------------------------------------- the sweep and the least squares of a block


@always_inline
def _vector(M: Int, w: U64P, which: Int) -> U64P:
    return w.unsafe_offset(M * M + which * M)


@always_inline
def _words(M: Int, w: U64P) -> U64P:
    return w.unsafe_offset(M * M + 8 * M)


@always_inline
def kl1_copy_cell(cell: Int, H: U64P, w: U64P):
    """S = the row's normal matrix H, one cell."""
    w[unsafe_offset=cell] = H[unsafe_offset=cell]


@always_inline
def kl1_sweep_cell(cell: Int, M: Int, w: U64P, iw: I32P):
    """One cell of S after feature p is swept in (or out: the same with the signs of its row and column turned), from the
    cell itself and p's column before the sweep. Nothing when the block has no feature to sweep this turn."""
    var p = Int(iw[unsafe_offset=3 * M + _J_PIVOT])
    if p < 0:
        return
    var col = _vector(M, w, _V_COL)
    var i = cell // M
    var j = cell - i * M
    var d = col[unsafe_offset=p]
    if i != p and j != p:
        w[unsafe_offset=cell] = sf64_sub(w[unsafe_offset=cell], sf64_div(
            sf64_mul(col[unsafe_offset=i], col[unsafe_offset=j]), d))
        return
    if i == j:
        w[unsafe_offset=cell] = sf64_div(SF64_ONE, d) ^ SF64_SIGN
        return
    var v = sf64_div(col[unsafe_offset=j if i == p else i], d)
    w[unsafe_offset=cell] = v ^ (SF64_SIGN if iw[unsafe_offset=3 * M + _J_OUT] != 0 else UInt64(0))


@always_inline
def _take(p: Int, leaves: Bool, M: Int, w: U64P, iw: I32P):
    """Feature p is the one to sweep: its column kept."""
    var col = _vector(M, w, _V_COL)
    for i in range(M):
        col[unsafe_offset=i] = w[unsafe_offset=i * M + p]
    iw[unsafe_offset=3 * M + _J_PIVOT] = Int32(p)
    iw[unsafe_offset=3 * M + _J_OUT] = Int32(1) if leaves else Int32(0)


def kl1_pivot_unit(f: Int, M: Int, w: U64P, iw: I32P):
    """A least squares takes feature f, unless what is left of its pivot is not above its floor (the rows do not tell it
    from those before it): the right side after its sweep, and what it takes off the residual. The right side of a
    solved feature is its coefficient."""
    var d = w[unsafe_offset=f * M + f]
    if not sf64_gt(d, _vector(M, w, _V_KEEP)[unsafe_offset=f]):
        iw[unsafe_offset=3 * M + _J_PIVOT] = -1
        return
    _take(f, False, M, w, iw)
    iw[unsafe_offset=_I_SOLVED * M + f] = 1
    var c = _vector(M, w, _V_COV)
    var col = _vector(M, w, _V_COL)
    var own = c[unsafe_offset=f]
    var x = sf64_div(own, d)
    var rest = _words(M, w).unsafe_offset(_X_REST)
    rest[unsafe_offset=0] = sf64_sub(rest[unsafe_offset=0], sf64_mul(own, x))
    for i in range(M):
        c[unsafe_offset=i] = x if i == f else sf64_sub(c[unsafe_offset=i], sf64_mul(col[unsafe_offset=i], x))


# ------------------------------------------------------------- the path of a block


def kl1_begin_unit(M: Int, m: Int, k: Int, mode: Int, xy: U64P, mu: U64P, sd: U64P, tot: U64P, w: U64P, iw: I32P):
    """The products of one output with the features (xy: f at f * k; mu and sd the row's, tot the output's two sums), and
    the least squares on every feature set up for sigma^2."""
    var cv = _vector(M, w, _V_CV)
    var c = _vector(M, w, _V_COV)
    var floor = _vector(M, w, _V_KEEP)
    for f in range(M):
        var v = xy[unsafe_offset=f * k]
        if mode != KL1_FEATURES:
            var s = sd[unsafe_offset=f]
            v = SF64_ZERO if sf_zero(s) else sf64_div(sf64_sub(v, sf64_mul(mu[unsafe_offset=f], tot[unsafe_offset=0])), s)
        cv[unsafe_offset=f] = v
        c[unsafe_offset=f] = v
        floor[unsafe_offset=f] = _DEGENERATE
        iw[unsafe_offset=_I_SOLVED * M + f] = 0
    var spread = SF64_ZERO
    if mode == KL1_CRITERION:
        spread = sf64_sub(tot[unsafe_offset=1], sf64_div(sf64_mul(tot[unsafe_offset=0], tot[unsafe_offset=0]),
                                                         sf64_from_int(2 * m)))
    var x = _words(M, w)
    x[unsafe_offset=_X_SPREAD] = spread
    x[unsafe_offset=_X_REST] = spread


def kl1_start_unit(M: Int, m: Int, mode: Int, w: U64P, iw: I32P):
    """sigma^2 from the least squares' residual (never below the rounding of the sums it is the difference of), and the
    path at its start."""
    var x = _words(M, w)
    if mode == KL1_CRITERION:
        var least = sf64_mul(sf_abs(x[unsafe_offset=_X_SPREAD]), _ROUNDING)
        var rest = x[unsafe_offset=_X_REST]
        x[unsafe_offset=_X_REST] = sf64_div(least if sf64_lt(rest, least) else rest, sf64_from_int(2 * m - M - 1))
    x[unsafe_offset=_X_LAST] = SF64_ZERO
    x[unsafe_offset=_X_LEAST] = SF64_ZERO
    for f in range(M):
        _vector(M, w, _V_COV)[unsafe_offset=f] = _vector(M, w, _V_CV)[unsafe_offset=f]
        _vector(M, w, _V_BETA)[unsafe_offset=f] = SF64_ZERO
        _vector(M, w, _V_PREV)[unsafe_offset=f] = SF64_ZERO
        _vector(M, w, _V_KEEP)[unsafe_offset=f] = SF64_ZERO
        _vector(M, w, _V_SIGN)[unsafe_offset=f] = SF64_ZERO
        iw[unsafe_offset=_I_STATE * M + f] = 0
    for i in range(9):
        iw[unsafe_offset=3 * M + i] = Int32(1) if i == _J_RUNS else Int32(0)


@always_inline
def _weigh(M: Int, word: UInt64, first: Bool, w: U64P):
    """The criterion at this step of the path; the coefficients kept when it is the smallest so far. With no residual
    (sigma^2 0) the first step stands."""
    var x = _words(M, w)
    var cv = _vector(M, w, _V_CV)
    var cov = _vector(M, w, _V_COV)
    var beta = _vector(M, w, _V_BETA)
    var noise = x[unsafe_offset=_X_REST]
    if sf_zero(noise):
        return
    var r = x[unsafe_offset=_X_SPREAD]
    var size = 0
    for f in range(M):
        if not sf_zero(beta[unsafe_offset=f]):
            size += 1
            r = sf64_sub(r, sf64_mul(beta[unsafe_offset=f], sf64_add(cv[unsafe_offset=f], cov[unsafe_offset=f])))
    var v = sf64_mul(word, sf64_from_int(size))
    if sf64_gt(r, SF64_ZERO):
        v = sf64_add(sf64_div(r, noise), v)
    if first or sf64_lt(v, x[unsafe_offset=_X_LEAST]):
        x[unsafe_offset=_X_LEAST] = v
        for f in range(M):
            _vector(M, w, _V_KEEP)[unsafe_offset=f] = beta[unsafe_offset=f]


def kl1_lead_unit(M: Int, m: Int, mode: Int, limit: Int, word: UInt64, w: U64P, iw: I32P):
    """A turn of the path before its step: where it stands (the largest correlation, the criterion, its end), then the
    feature that joins, or the lowest of those that reached zero, to sweep. word: KL1_CRITERION's factor or KL1_LASSO's
    penalty; limit: KL1_FEATURES' r."""
    var st = iw
    var on = iw.unsafe_offset(3 * M)
    on[unsafe_offset=_J_PIVOT] = -1
    on[unsafe_offset=_J_MOVES] = 0
    if on[unsafe_offset=_J_RUNS] == 0:
        return
    var x = _words(M, w)
    var cov = _vector(M, w, _V_COV)
    var beta = _vector(M, w, _V_BETA)
    var lasso = mode != KL1_FEATURES
    var stop = word if mode == KL1_LASSO else SF64_ZERO
    var steps = KL1_STEPS if lasso else limit
    var it = Int(on[unsafe_offset=_J_STEPS])
    var dropped = on[unsafe_offset=_J_DROPPED] != 0
    if on[unsafe_offset=_J_HOLDS] == 0:
        while True:  # (again only past a feature left out for good: at most M times)
            var top = SF64_ZERO
            var lead = -1
            for f in range(M):
                if st[unsafe_offset=f] == 0 or st[unsafe_offset=f] == 3:
                    var v = sf_abs(cov[unsafe_offset=f])
                    if lead < 0 or sf64_gt(v, top):
                        top = v
                        lead = f
            var penalty = sf64_div(top, sf64_from_int(2 * m))
            var last = x[unsafe_offset=_X_LAST]
            if mode == KL1_CRITERION:
                _weigh(M, word, it == 0, w)
            if not sf64_gt(penalty, sf64_add(stop, _TOL)):
                if it > 0 and sf64_gt(sf64_sub(stop, penalty), _TOL):
                    # the penalty lies inside the last step: the solution there
                    var part = sf64_div(sf64_sub(last, stop), sf64_sub(last, penalty))
                    for f in range(M):
                        var from_v = _vector(M, w, _V_PREV)[unsafe_offset=f]
                        beta[unsafe_offset=f] = sf64_add(
                            from_v, sf64_mul(part, sf64_sub(beta[unsafe_offset=f], from_v)))
                on[unsafe_offset=_J_RUNS] = 0
                return
            if it >= steps or Int(on[unsafe_offset=_J_ACTIVE]) >= M:
                on[unsafe_offset=_J_RUNS] = 0
                return
            if not dropped and not sf64_gt(w[unsafe_offset=lead * M + lead], _DEGENERATE):
                st[unsafe_offset=lead] = 2
                cov[unsafe_offset=lead] = SF64_ZERO
                continue
            if lasso and it > 0 and sf64_lt(last, penalty):
                on[unsafe_offset=_J_RUNS] = 0  # (the penalty grows: what is left is the rounding of the correlations)
                return
            x[unsafe_offset=_X_TOP] = top
            x[unsafe_offset=_X_PENALTY] = penalty
            if not dropped:
                st[unsafe_offset=lead] = 1
                _vector(M, w, _V_SIGN)[unsafe_offset=lead] = SF64_ONE | (cov[unsafe_offset=lead] & SF64_SIGN)
                on[unsafe_offset=_J_ACTIVE] += 1
                _take(lead, False, M, w, iw)
            elif on[unsafe_offset=_J_ACTIVE] == 0:
                on[unsafe_offset=_J_RUNS] = 0
                return
            break
    if dropped:
        var out_of = -1
        var more = False
        for f in range(M):
            if st[unsafe_offset=f] == 3:
                if out_of < 0:
                    out_of = f
                else:
                    more = True
        st[unsafe_offset=out_of] = 0
        _take(out_of, True, M, w, iw)
        on[unsafe_offset=_J_HOLDS] = Int32(1) if more else Int32(0)
        if more:
            return
        on[unsafe_offset=_J_DROPPED] = 0
    on[unsafe_offset=_J_MOVES] = 1


def kl1_product_unit(f: Int, M: Int, w: U64P, iw: I32P):
    """Feature f's row of S times the signs of the features in the path: its correlation with the direction, or for one of
    them its own coefficient's direction with the sign turned."""
    if iw[unsafe_offset=3 * M + _J_MOVES] == 0:
        return
    var sgn = _vector(M, w, _V_SIGN)
    var acc = SF64_ZERO
    for a in range(M):
        if iw[unsafe_offset=a] == 1:
            acc = sf64_add(acc, w[unsafe_offset=f * M + a] ^ (sgn[unsafe_offset=a] & SF64_SIGN))
    _vector(M, w, _V_DIR)[unsafe_offset=f] = acc


@always_inline
def _zero_at(beta: UInt64, towards: UInt64) -> UInt64:
    """The step at which a coefficient reaches zero."""
    return sf64_div(beta ^ SF64_SIGN, sf64_add(towards, _TINY32))


def kl1_step_unit(M: Int, mode: Int, w: U64P, iw: I32P):
    """The step along the direction: to the first feature that ties with the path's correlation (or whose negative does),
    or under the lasso to the first coefficient that reaches zero."""
    var st = iw
    var on = iw.unsafe_offset(3 * M)
    if on[unsafe_offset=_J_MOVES] == 0:
        return
    var x = _words(M, w)
    var cov = _vector(M, w, _V_COV)
    var beta = _vector(M, w, _V_BETA)
    var prev = _vector(M, w, _V_PREV)
    var dirn = _vector(M, w, _V_DIR)
    var sgn = _vector(M, w, _V_SIGN)
    var norm = SF64_ZERO
    for f in range(M):
        if st[unsafe_offset=f] == 1:
            norm = sf64_sub(norm, dirn[unsafe_offset=f] ^ (sgn[unsafe_offset=f] & SF64_SIGN))
    if not sf64_gt(norm, SF64_ZERO):
        on[unsafe_offset=_J_RUNS] = 0
        return
    var slope = sf64_div(SF64_ONE, sf64_sqrt(norm))
    var top = x[unsafe_offset=_X_TOP]
    var step = sf64_div(top, slope)
    for f in range(M):
        var v = sf64_mul(dirn[unsafe_offset=f], slope)
        if st[unsafe_offset=f] == 1:
            v = v ^ SF64_SIGN
        dirn[unsafe_offset=f] = v
        if st[unsafe_offset=f] != 0:
            continue
        for side in range(2):
            var turned = SF64_SIGN if side == 1 else UInt64(0)
            var t = sf64_div(sf64_sub(top, cov[unsafe_offset=f] ^ turned),
                             sf64_add(sf64_sub(slope, v ^ turned), _TINY32))
            if sf64_gt(t, SF64_ZERO) and sf64_lt(t, step):
                step = t
    var dropped = False
    if mode != KL1_FEATURES:
        for f in range(M):
            if st[unsafe_offset=f] == 1:
                var t = _zero_at(beta[unsafe_offset=f], dirn[unsafe_offset=f])
                if sf64_gt(t, SF64_ZERO) and sf64_lt(t, step):
                    step = t
                    dropped = True
    var falls = sf64_mul(step, slope)  # the correlation of every feature in the path
    for f in range(M):
        var old = beta[unsafe_offset=f]
        prev[unsafe_offset=f] = old
        if st[unsafe_offset=f] == 0:
            cov[unsafe_offset=f] = sf64_sub(cov[unsafe_offset=f], sf64_mul(step, dirn[unsafe_offset=f]))
        elif st[unsafe_offset=f] == 1:
            cov[unsafe_offset=f] = sf64_sub(cov[unsafe_offset=f], falls ^ (sgn[unsafe_offset=f] & SF64_SIGN))
            beta[unsafe_offset=f] = sf64_add(old, sf64_mul(step, dirn[unsafe_offset=f]))
            if dropped and _zero_at(old, dirn[unsafe_offset=f]) == step:
                st[unsafe_offset=f] = 3
                beta[unsafe_offset=f] = SF64_ZERO
                on[unsafe_offset=_J_ACTIVE] -= 1
    x[unsafe_offset=_X_LAST] = x[unsafe_offset=_X_PENALTY]
    on[unsafe_offset=_J_STEPS] += 1
    on[unsafe_offset=_J_DROPPED] = Int32(1) if dropped else Int32(0)


# ------------------------------------------------------------- the regression on the kept features


def kl1_keep_unit(M: Int, k: Int, mode: Int, P: U64P, y: U64P, total: UInt64, w: U64P, iw: I32P):
    """The features the path leaves, and the weighted least squares on them under the constraint that they add up to
    total, the last one eliminated by it: its right side and each pivot's floor. P: the row's samples' normal matrix, y
    their products with this output (f at f * k)."""
    var kept = iw.unsafe_offset(_I_KEPT * M)
    var chosen = _vector(M, w, _V_KEEP if mode == KL1_CRITERION else _V_BETA)
    var end = -1
    for f in range(M):
        var on = (iw[unsafe_offset=f] == 1) if mode == KL1_FEATURES else (not sf_zero(chosen[unsafe_offset=f]))
        kept[unsafe_offset=f] = Int32(1) if on else Int32(0)
        iw[unsafe_offset=_I_SOLVED * M + f] = 0
        if on:
            end = f
    iw[unsafe_offset=3 * M + _J_END] = Int32(end)
    var c = _vector(M, w, _V_COV)
    var floor = _vector(M, w, _V_KEEP)
    for f in range(M):
        c[unsafe_offset=f] = SF64_ZERO
        floor[unsafe_offset=f] = SF64_ZERO
        if kept[unsafe_offset=f] == 0 or f == end:
            continue
        var edge = sf64_sub(P[unsafe_offset=f * M + end], P[unsafe_offset=end * M + end])
        c[unsafe_offset=f] = sf64_sub(sf64_sub(y[unsafe_offset=f * k], y[unsafe_offset=end * k]), sf64_mul(total, edge))
        floor[unsafe_offset=f] = sf64_mul(
            sf64_sub(sf64_sub(P[unsafe_offset=f * M + f], P[unsafe_offset=f * M + end]), edge), _ROUNDING)


def kl1_reduce_cell(cell: Int, M: Int, P: U64P, w: U64P, iw: I32P):
    """S = the reduced normal matrix of that regression, one cell (both halves from the lower one's operands), 0 in the
    rows and columns of the features it does not fit, whose pivots `kl1_pivot_unit` then passes by."""
    var end = Int(iw[unsafe_offset=3 * M + _J_END])
    var i = cell // M
    var j = cell - i * M
    var f = max(i, j)
    var g = min(i, j)
    var v = SF64_ZERO
    if iw[unsafe_offset=_I_KEPT * M + f] != 0 and iw[unsafe_offset=_I_KEPT * M + g] != 0 and f != end and g != end:
        v = sf64_sub(sf64_sub(P[unsafe_offset=f * M + g], P[unsafe_offset=g * M + end]),
                     sf64_sub(P[unsafe_offset=f * M + end], P[unsafe_offset=end * M + end]))
    w[unsafe_offset=cell] = v


def kl1_answer_unit(M: Int, k: Int, total: UInt64, w: U64P, iw: I32P, phi: U64P):
    """phi (f at f * k): the coefficients, what is left of total for the last kept feature, 0 for the others (for every
    feature when none is kept)."""
    var end = Int(iw[unsafe_offset=3 * M + _J_END])
    var c = _vector(M, w, _V_COV)
    var rest = total
    for f in range(M):
        phi[unsafe_offset=f * k] = SF64_ZERO
        if iw[unsafe_offset=_I_SOLVED * M + f] != 0:
            phi[unsafe_offset=f * k] = c[unsafe_offset=f]
            rest = sf64_sub(rest, c[unsafe_offset=f])
    if end >= 0:
        phi[unsafe_offset=end * k] = rest
