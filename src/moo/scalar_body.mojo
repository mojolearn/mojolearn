# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE NUMBER OUT OF M OBJECTIVES, each to be made small: the one body of moo.scalarize, of its gradient and of the replacement of MOEA/D. With weights w
and a point z (the ideal point; 0 where none is given):

  weighted_sum        sum w_k f_k
  tchebycheff         max w_k |f_k - z_k| + rho sum w_k |f_k - z_k|
  pbi                 s + theta |e|, s = (f - z)'w / |w| and e = f - z - s w / |w| (Q. Zhang and H. Li, 2007; z no larger than f)
  asf                 max (f_k - z_k) / w_k + rho sum (f_k - z_k) / w_k (A. Wierzbicki, 1980), a w_k below 1e-6 counted as 1e-6: a direction along
                      an axis has weights of 0
  epsilon_constraint  w_q f_q + sum over the others of w_k max(f_k - z_k, 0), z the bounds and w their penalties

Of equal largest terms the first is taken, whose slope stands for the corner. No allocation, no state."""
from core.d64_words import D64, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfma, dgt, dlt, dmax, dmul, dneg, dsqrt, dsub
from optimize.word_column import WordP
from moo.words import MG_OBJECTIVE, MG_RHO, MG_THETA, MK_ASF, MK_EPSILON, MK_PBI, MK_WEIGHTED_SUM

comptime _LEAST_WEIGHT = UInt64(0x3EB0C6F7A0B5ED8D)  # 1e-6


@always_inline
def _less(f: WordP, z: WordP, given: Bool, k: Int) -> D64:
    return dsub(f[unsafe_offset=k], z[unsafe_offset=k]) if given else f[unsafe_offset=k]


@always_inline
def _term[KIND: Int](f: WordP, wt: WordP, z: WordP, given: Bool, k: Int) -> D64:
    """What the largest is taken of."""
    var d = _less(f, z, given, k)
    comptime if KIND == MK_ASF:
        return ddiv(d, dmax(wt[unsafe_offset=k], _LEAST_WEIGHT))
    else:
        return dmul(wt[unsafe_offset=k], dabs(d))


@always_inline
def moo_scalar[KIND: Int](f: WordP, wt: WordP, z: WordP, given: Bool, g: WordP, m: Int) -> D64:
    """The number of the objectives f. g: the settings (MG_*)."""
    var total = D64_ZERO
    comptime if KIND == MK_WEIGHTED_SUM:
        for k in range(m):  # the objectives
            total = dfma(wt[unsafe_offset=k], f[unsafe_offset=k], total)
        return total
    elif KIND == MK_EPSILON:
        var q = Int(g[unsafe_offset=MG_OBJECTIVE])
        for k in range(m):  # the objectives
            if k == q:
                total = dfma(wt[unsafe_offset=k], f[unsafe_offset=k], total)
                continue
            var over = _less(f, z, given, k)
            if dgt(over, D64_ZERO):
                total = dfma(wt[unsafe_offset=k], over, total)
        return total
    elif KIND == MK_PBI:
        var along = D64_ZERO
        var norm = D64_ZERO
        for k in range(m):  # the objectives
            along = dfma(wt[unsafe_offset=k], _less(f, z, given, k), along)
            norm = dfma(wt[unsafe_offset=k], wt[unsafe_offset=k], norm)
        var step = ddiv(along, norm)  # s / |w|
        for k in range(m):  # the objectives
            var e = dsub(_less(f, z, given, k), dmul(step, wt[unsafe_offset=k]))
            total = dfma(e, e, total)
        return dfma(g[unsafe_offset=MG_THETA], dsqrt(total), dmul(step, dsqrt(norm)))
    else:
        var most = D64_NEG_INF
        for k in range(m):  # the objectives
            var term = _term[KIND](f, wt, z, given, k)
            total = dadd(total, term)
            if dgt(term, most):
                most = term
        return dfma(g[unsafe_offset=MG_RHO], total, most)


@always_inline
def moo_scalar_pull[KIND: Int](f: WordP, wt: WordP, z: WordP, given: Bool, g: WordP, m: Int, seed: D64, to: WordP):
    """The gradient, times `seed`: m numbers in the objectives, m in the weights, m in the point."""
    var in_w = to.unsafe_offset(m)
    var in_z = to.unsafe_offset(2 * m)
    comptime if KIND == MK_WEIGHTED_SUM:
        for k in range(m):  # the objectives
            to[unsafe_offset=k] = dmul(seed, wt[unsafe_offset=k])
            in_w[unsafe_offset=k] = dmul(seed, f[unsafe_offset=k])
            in_z[unsafe_offset=k] = D64_ZERO
    elif KIND == MK_EPSILON:
        var q = Int(g[unsafe_offset=MG_OBJECTIVE])
        for k in range(m):  # the objectives
            var value = f[unsafe_offset=k] if k == q else _less(f, z, given, k)
            var live = k == q or dgt(value, D64_ZERO)
            to[unsafe_offset=k] = dmul(seed, wt[unsafe_offset=k]) if live else D64_ZERO
            in_w[unsafe_offset=k] = dmul(seed, value) if live else D64_ZERO
            in_z[unsafe_offset=k] = dneg(to[unsafe_offset=k]) if live and k != q else D64_ZERO
    elif KIND == MK_PBI:
        var along = D64_ZERO
        var norm = D64_ZERO
        for k in range(m):  # the objectives
            along = dfma(wt[unsafe_offset=k], _less(f, z, given, k), along)
            norm = dfma(wt[unsafe_offset=k], wt[unsafe_offset=k], norm)
        var step = ddiv(along, norm)
        var total = D64_ZERO
        for k in range(m):  # e, where the gradient in the objectives will stand
            var e = dsub(_less(f, z, given, k), dmul(step, wt[unsafe_offset=k]))
            to[unsafe_offset=k] = e
            total = dfma(e, e, total)
        var root = dsqrt(norm)
        var off = dsqrt(total)
        # |e| has the slope e / |e| in f and -s e / (|e| |w|) in w; s has w / |w| and e / |w|
        var turn = ddiv(g[unsafe_offset=MG_THETA], off) if dgt(off, D64_ZERO) else D64_ZERO
        for k in range(m):  # the objectives
            var e = to[unsafe_offset=k]
            to[unsafe_offset=k] = dmul(seed, dfma(turn, e, ddiv(wt[unsafe_offset=k], root)))
            in_w[unsafe_offset=k] = dmul(seed, dmul(ddiv(e, root), dsub(D64_ONE, dmul(turn, dmul(step, root)))))
            in_z[unsafe_offset=k] = dneg(to[unsafe_offset=k])
    else:
        var place = 0
        var most = D64_NEG_INF
        for k in range(m):  # the objectives
            var term = _term[KIND](f, wt, z, given, k)
            if dgt(term, most):
                most = term
                place = k
        for k in range(m):  # the objectives
            var share = dmul(seed, dadd(g[unsafe_offset=MG_RHO], D64_ONE if k == place else D64_ZERO))
            var d = _less(f, z, given, k)
            var weight = wt[unsafe_offset=k]
            comptime if KIND == MK_ASF:
                var least = dlt(weight, _LEAST_WEIGHT)  # (the divisor is then a constant)
                weight = dmax(weight, _LEAST_WEIGHT)
                to[unsafe_offset=k] = ddiv(share, weight)
                in_w[unsafe_offset=k] = D64_ZERO if least else dneg(dmul(share, ddiv(ddiv(d, weight), weight)))
            else:
                var signed = dneg(weight) if dlt(d, D64_ZERO) else weight
                to[unsafe_offset=k] = dmul(share, signed)
                in_w[unsafe_offset=k] = dmul(share, dabs(d))
            in_z[unsafe_offset=k] = dneg(to[unsafe_offset=k])
