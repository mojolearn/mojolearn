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

UNITS AND ORDER. Every sum below is one unit's own chain in ascending index, binary64 on integer words
(core/soft_f64.mojo), so the device (xtrees/agnostic_device.mojo `_kselect_core`, one thread a unit) and the host column
(xtrees/agnostic_host.mojo, ascending units) write the same words. The rows' matrices are one unit a cell; the path and
the regression are one unit an (explained row, output), a sequence by nature."""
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
#: float32's epsilon 2^-23, float32's smallest normal 2^-126, 1e-7, and 2^-50, as binary64 words
comptime _TOL = UInt64(0x3E80000000000000)
comptime _TINY32 = UInt64(0x3810000000000000)
comptime _DEGENERATE = UInt64(0x3E7AD7F29ABCAF48)
comptime _ROUNDING = UInt64(0x3CD0000000000000)


@always_inline
def kl1_words(M: Int, mode: Int) -> Int:
    """The binary64 scratch words of one `kl1_select_unit` or `kl1_solve_unit`."""
    return 8 * M + M * M + (KL1_STEPS + 1 if mode == KL1_CRITERION else 0)


@always_inline
def kl1_ints(M: Int, mode: Int) -> Int:
    """Its int32 scratch words."""
    return 2 * M + (KL1_STEPS + 1 if mode == KL1_CRITERION else 0)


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


# ------------------------------------------------------------- the path and the regression, one unit an output


@always_inline
def _factor_row(M: Int, H: U64P, L: U64P, act: I32P, r: Int) -> UInt64:
    """Row r of the lower factor of H over the features act[0 .. r], the rows above it done; its pivot."""
    var p = Int(act[unsafe_offset=r])
    var pivot = SF64_ZERO
    for j in range(r + 1):
        var acc = H[unsafe_offset=p * M + Int(act[unsafe_offset=j])]
        for i in range(j):
            acc = sf64_sub(acc, sf64_mul(L[unsafe_offset=r * M + i], L[unsafe_offset=j * M + i]))
        if j < r:
            L[unsafe_offset=r * M + j] = sf64_div(acc, L[unsafe_offset=j * M + j])
        else:
            pivot = sf64_sqrt(sf_abs(acc))
            L[unsafe_offset=r * M + r] = pivot
    return pivot


@always_inline
def _factor_solve(M: Int, L: U64P, n: Int, b: U64P):
    """b[0 .. n) = the solution of L L' x = b, forward then back; an unknown whose pivot is 0 is 0."""
    for turn in range(2):
        for step in range(n):
            var i = step if turn == 0 else n - 1 - step
            var acc = b[unsafe_offset=i]
            for o in range(i if turn == 0 else n - 1 - i):
                var j = o if turn == 0 else i + 1 + o
                var v = L[unsafe_offset=i * M + j] if turn == 0 else L[unsafe_offset=j * M + i]
                acc = sf64_sub(acc, sf64_mul(v, b[unsafe_offset=j]))
            var pivot = L[unsafe_offset=i * M + i]
            b[unsafe_offset=i] = SF64_ZERO if sf_zero(pivot) else sf64_div(acc, pivot)


def kl1_select_unit(M: Int, m: Int, k: Int, mode: Int, limit: Int, word: UInt64, H: U64P, xy: U64P, mu: U64P,
                    sd: U64P, tot: U64P, wk: U64P, iw: I32P, sel: I32P):
    """One explained row's output: sel[f] = 1 for the features kept, else 0. H, mu and sd are the row's, xy its products
    with this output (f at f * k), tot its two sums; limit: KL1_FEATURES' r; word: KL1_CRITERION's factor or KL1_LASSO's
    penalty; wk and iw the unit's scratch (`kl1_words`, `kl1_ints`). The criterion walks the path twice, to choose the
    step and to stop at it: the same words both times."""
    var cv = wk
    var cov = wk.unsafe_offset(M)
    var beta = wk.unsafe_offset(2 * M)
    var prev = wk.unsafe_offset(3 * M)
    var dirn = wk.unsafe_offset(4 * M)
    var cor = wk.unsafe_offset(5 * M)
    var sgn = wk.unsafe_offset(6 * M)
    var zero_at = wk.unsafe_offset(7 * M)
    var L = wk.unsafe_offset(8 * M)
    var rss = wk.unsafe_offset(8 * M + M * M)
    var act = iw
    var st = iw.unsafe_offset(M)    # 0 out, 1 in the path, 2 left out for good
    var held = iw.unsafe_offset(2 * M)
    var lasso = mode != KL1_FEATURES
    var criterion = mode == KL1_CRITERION
    var n = sf64_from_int(2 * m)
    var stop = word if mode == KL1_LASSO else SF64_ZERO
    var steps = KL1_STEPS if lasso else limit
    for f in range(M):
        var v = xy[unsafe_offset=f * k]
        if lasso:
            var s = sd[unsafe_offset=f]
            v = SF64_ZERO if sf_zero(s) else sf64_div(sf64_sub(v, sf64_mul(mu[unsafe_offset=f], tot[unsafe_offset=0])), s)
        cv[unsafe_offset=f] = v
    var spread = SF64_ZERO
    var noise = SF64_ZERO
    if criterion:
        # the least squares on every feature: its residual sum of squares over its degrees of freedom, never below the
        # rounding of the sums it is the difference of
        spread = sf64_sub(tot[unsafe_offset=1], sf64_div(sf64_mul(tot[unsafe_offset=0], tot[unsafe_offset=0]), n))
        var rest = spread
        var count = 0
        for f in range(M):
            act[unsafe_offset=count] = Int32(f)
            var pivot = _factor_row(M, H, L, act, count)
            if sf64_lt(pivot, _DEGENERATE):
                continue
            var acc = cv[unsafe_offset=f]
            for i in range(count):
                acc = sf64_sub(acc, sf64_mul(L[unsafe_offset=count * M + i], dirn[unsafe_offset=i]))
            acc = sf64_div(acc, pivot)
            dirn[unsafe_offset=count] = acc
            rest = sf64_sub(rest, sf64_mul(acc, acc))
            count += 1
        var least = sf64_mul(sf_abs(spread), _ROUNDING)
        if sf64_lt(rest, least):
            rest = least
        noise = sf64_div(rest, sf64_from_int(2 * m - M - 1))
    var best = -1
    for turn in range(2 if criterion else 1):
        for f in range(M):
            beta[unsafe_offset=f] = SF64_ZERO
            cov[unsafe_offset=f] = cv[unsafe_offset=f]
            st[unsafe_offset=f] = 0
        var active = 0
        var it = 0
        var dropped = False
        var last = SF64_ZERO
        while True:
            var top = SF64_ZERO
            var lead = -1
            for f in range(M):
                if st[unsafe_offset=f] == 0:
                    var v = sf_abs(cov[unsafe_offset=f])
                    if lead < 0 or sf64_gt(v, top):
                        top = v
                        lead = f
            var penalty = sf64_div(top, n)
            if criterion:
                if turn == 1 and it == best:
                    break
                if turn == 0:
                    var r = spread
                    var size = 0
                    for f in range(M):
                        if not sf_zero(beta[unsafe_offset=f]):
                            size += 1
                            r = sf64_sub(r, sf64_mul(beta[unsafe_offset=f],
                                                     sf64_add(cv[unsafe_offset=f], cov[unsafe_offset=f])))
                    rss[unsafe_offset=it] = r if sf64_gt(r, SF64_ZERO) else SF64_ZERO
                    held[unsafe_offset=it] = Int32(size)
            if not sf64_gt(penalty, sf64_add(stop, _TOL)):
                if it > 0 and sf64_gt(sf64_sub(stop, penalty), _TOL):
                    # the penalty lies inside the last step: the solution there
                    var part = sf64_div(sf64_sub(last, stop), sf64_sub(last, penalty))
                    for f in range(M):
                        var from_v = prev[unsafe_offset=f]
                        beta[unsafe_offset=f] = sf64_add(
                            from_v, sf64_mul(part, sf64_sub(beta[unsafe_offset=f], from_v)))
                break
            if it >= steps or active >= M:
                break
            if not dropped:
                act[unsafe_offset=active] = Int32(lead)
                if sf64_lt(_factor_row(M, H, L, act, active), _DEGENERATE):
                    st[unsafe_offset=lead] = 2
                    cov[unsafe_offset=lead] = SF64_ZERO
                    continue
                st[unsafe_offset=lead] = 1
                sgn[unsafe_offset=lead] = SF64_ONE | (cov[unsafe_offset=lead] & SF64_SIGN)
                active += 1
            if active == 0 or (lasso and it > 0 and sf64_lt(last, penalty)):
                break  # (the penalty grows: what is left is the rounding of the correlations)
            for a in range(active):
                dirn[unsafe_offset=a] = sgn[unsafe_offset=Int(act[unsafe_offset=a])]
            _factor_solve(M, L, active, dirn)
            var norm = SF64_ZERO
            for a in range(active):
                norm = sf64_add(norm, sf64_mul(dirn[unsafe_offset=a], sgn[unsafe_offset=Int(act[unsafe_offset=a])]))
            if not sf64_gt(norm, SF64_ZERO):
                break
            var slope = sf64_div(SF64_ONE, sf64_sqrt(norm))
            for a in range(active):
                dirn[unsafe_offset=a] = sf64_mul(dirn[unsafe_offset=a], slope)
            var step = sf64_div(top, slope)
            for f in range(M):
                var acc = SF64_ZERO
                for a in range(active):
                    acc = sf64_add(acc, sf64_mul(H[unsafe_offset=f * M + Int(act[unsafe_offset=a])],
                                                 dirn[unsafe_offset=a]))
                cor[unsafe_offset=f] = acc
                if st[unsafe_offset=f] != 0:
                    continue
                for side in range(2):  # the feature ties with the path's correlation, or its negative does
                    var c = cov[unsafe_offset=f] ^ (SF64_SIGN if side == 1 else UInt64(0))
                    var r = acc ^ (SF64_SIGN if side == 1 else UInt64(0))
                    var v = sf64_div(sf64_sub(top, c), sf64_add(sf64_sub(slope, r), _TINY32))
                    if sf64_gt(v, SF64_ZERO) and sf64_lt(v, step):
                        step = v
            dropped = False
            if lasso:
                for a in range(active):
                    var v = sf64_div(beta[unsafe_offset=Int(act[unsafe_offset=a])] ^ SF64_SIGN,
                                     sf64_add(dirn[unsafe_offset=a], _TINY32))
                    zero_at[unsafe_offset=a] = v
                    if sf64_gt(v, SF64_ZERO) and sf64_lt(v, step):
                        step = v
                        dropped = True
            it += 1
            last = penalty
            for f in range(M):
                prev[unsafe_offset=f] = beta[unsafe_offset=f]
                if st[unsafe_offset=f] != 2:
                    cov[unsafe_offset=f] = sf64_sub(cov[unsafe_offset=f], sf64_mul(step, cor[unsafe_offset=f]))
            for a in range(active):
                var f = Int(act[unsafe_offset=a])
                beta[unsafe_offset=f] = sf64_add(beta[unsafe_offset=f], sf64_mul(step, dirn[unsafe_offset=a]))
            if dropped:
                var kept = 0
                var first = active
                for a in range(active):
                    var f = act[unsafe_offset=a]
                    if zero_at[unsafe_offset=a] == step:
                        first = min(first, a)
                        st[unsafe_offset=Int(f)] = 0
                        beta[unsafe_offset=Int(f)] = SF64_ZERO
                        continue
                    act[unsafe_offset=kept] = f
                    kept += 1
                active = kept
                for r in range(first, active):
                    _ = _factor_row(M, H, L, act, r)
        if criterion and turn == 0:
            best = 0
            var least = SF64_ZERO
            if not sf_zero(noise):
                for i in range(it + 1):
                    var v = sf64_add(sf64_div(rss[unsafe_offset=i], noise),
                                     sf64_mul(word, sf64_from_int(Int(held[unsafe_offset=i]))))
                    if i == 0 or sf64_lt(v, least):
                        least = v
                        best = i
    for f in range(M):
        var on = (not sf_zero(beta[unsafe_offset=f])) if lasso else st[unsafe_offset=f] == 1
        sel[unsafe_offset=f] = Int32(1) if on else Int32(0)


def kl1_solve_unit(t: Int, M: Int, k: Int, P: U64P, q: U64P, fx: U64P, fnull: U64P, sel: I32P, wk: U64P, iw: I32P,
                   phi: U64P):
    """t = row * k + j: phi[row, :, j] from the features sel keeps: the weighted least squares under the constraint that
    they add up to T, the last kept feature eliminated by it; 0 for the others, and for every feature when none is
    kept. P and q are the row's samples' normal matrix and products (`kl1_gram_unit`, `kl1_rhs_unit`)."""
    var row = t // k
    var j = t - row * k
    var total = sf64_sub(fx[unsafe_offset=t], fnull[unsafe_offset=j])
    var ph = phi.unsafe_offset(row * M * k + j)
    var p = P.unsafe_offset(row * M * M)
    var y = q.unsafe_offset(row * M * k + j)
    var n = 0
    for f in range(M):
        ph[unsafe_offset=f * k] = SF64_ZERO
        if sel[unsafe_offset=f] != 0:
            iw[unsafe_offset=n] = Int32(f)
            n += 1
    if n == 0:
        return
    n -= 1
    var end = Int(iw[unsafe_offset=n])
    var b = wk
    var A = wk.unsafe_offset(M)
    var L = wk.unsafe_offset(8 * M)
    var corner = p[unsafe_offset=end * M + end]
    for r in range(n):
        # row r of the reduced normal matrix (its lower half) into A, its factor's row into L
        var f = Int(iw[unsafe_offset=r])
        var edge = sf64_sub(p[unsafe_offset=f * M + end], corner)
        b[unsafe_offset=r] = sf64_sub(sf64_sub(y[unsafe_offset=f * k], y[unsafe_offset=end * k]), sf64_mul(total, edge))
        for c in range(r + 1):
            var g = Int(iw[unsafe_offset=c])
            A[unsafe_offset=c] = sf64_sub(sf64_sub(p[unsafe_offset=f * M + g], p[unsafe_offset=g * M + end]), edge)
        var own = A[unsafe_offset=r]
        for c in range(r + 1):
            var acc = A[unsafe_offset=c]
            for i in range(c):
                acc = sf64_sub(acc, sf64_mul(L[unsafe_offset=r * M + i], L[unsafe_offset=c * M + i]))
            if c < r:
                var pivot = L[unsafe_offset=c * M + c]
                L[unsafe_offset=r * M + c] = SF64_ZERO if sf_zero(pivot) else sf64_div(acc, pivot)
            elif sf64_gt(acc, sf64_mul(own, _ROUNDING)):
                L[unsafe_offset=r * M + r] = sf64_sqrt(acc)
            else:
                L[unsafe_offset=r * M + r] = SF64_ZERO  # the samples do not tell this feature from those before it
    _factor_solve(M, L, n, b)
    var rest = total
    for r in range(n):
        ph[unsafe_offset=Int(iw[unsafe_offset=r]) * k] = b[unsafe_offset=r]
        rest = sf64_sub(rest, b[unsafe_offset=r])
    ph[unsafe_offset=end * k] = rest
