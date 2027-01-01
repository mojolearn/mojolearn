# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF design.expected_information_gain AND OF ITS GRADIENT (sensitivity/design_words.mojo lists the steps SC_EG_*;
sensitivity/cells.mojo `sens_cell` is the one door).

THE GAIN of a design whose observations at the sample s of the parameters are Y_s, with independent normal errors sigma_m, over S samples of
weights w_s: the mean, over the samples and K draws z of the errors of each, of log p(y | s) - log sum_l w_l p(y | l) at y = Y_s + sigma z.
With e_l = log w_l - 1/2 sum_m r_m (r_m + 2 z_m), r = (Y_s - Y_l) / sigma, in which z'z has cancelled, a draw's number is - log sum_l exp e_l:
  the lower bound  the sum holds s itself. Its mean is the information about which sample is the true one, at most log S, and is under the
                   gain of the distribution the samples were drawn from (Foster and others 2020)
  the upper bound  the sum leaves s out, its weights over 1 - w_s: nested Monte Carlo, whose mean is above that gain (Ryan 2003)
Every design takes the same draws, so two designs differ by what they are and not by their errors.

ITS GRADIENT. With q_l = exp(e_l) over the sum, a draw's number moves by sum_l q_l (r_m + z_m) dr_m, and dr_m is dY_s / sigma, - dY_l / sigma
and - r_m dsigma_m / sigma_m. So a prediction Y_s has a part of its own draws (SC_EG_OWN) and one of all the others' (SC_EG_BACK). In the log
weights v, w = exp(v) over its sum: v_l's slope is h_l - w_l sum h, h_l = w_l (the mean of l's draws) - the sum over all draws of w_s q_l.

CARE: a unit's sum over the samples is one thread's, in their order; the units are the draws of all the samples of all the designs. No state,
no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dexp, dfrom_int, dgt, dlog, dmul, dneg, dsub,
)
from core.resample_index_map import draw_permutation_key
from core.special_d64 import sd_ndtri
from core.words_up import TailsP
from sensitivity.cells_order import _n
from sensitivity.design_words import (
    GP_D, GP_K, GP_KEY, GP_M, GP_S, GP_SIGMA, SC_EG_BACK, SC_EG_CENTRE, SC_EG_GAIN, SC_EG_NOISE, SC_EG_OWN, SC_EG_SCALED, SC_EG_TO_SIGMA,
    SC_EG_TO_WEIGHTS, SC_EG_TO_Y, SC_EG_WEIGHTS,
)

#: 2^-52, the unit of a draw
comptime _UNIT = D64(0x3CB0000000000000)


@always_inline
def _more(mut top: D64, mut rest: D64, e: D64):
    """One more term of a sum of exponentials, kept as exp(top) rest, `top` the largest exponent so far."""
    if deq(e, D64_NEG_INF):
        return
    if dgt(e, top):
        rest = dadd(dmul(rest, dexp(dsub(top, e))), D64_ONE)
        top = e
    else:
        rest = dadd(rest, dexp(dsub(e, top)))


@always_inline
def _logarithm(top: D64, rest: D64) -> D64:
    return dadd(top, dlog(rest)) if not deq(rest, D64_ZERO) else D64_NEG_INF


@always_inline
def _exponent(own: TailsP, z: TailsP, c: TailsP, m: Int, s: Int, l: Int) -> D64:
    """e_l of a draw z of the sample s (module note)."""
    var total = D64_ZERO
    for j in range(m):  # the observations
        var r = dsub(own[unsafe_offset=s * m + j], own[unsafe_offset=l * m + j])
        var at = z[unsafe_offset=j]
        total = dadd(total, dmul(r, dadd(r, dadd(at, at))))
    return dsub(c[unsafe_offset=l], dmul(D64_HALF, total))


@always_inline
def _weights[KIND: Int](p: TailsP, a: TailsP, d0: TailsP):
    """The samples' log weights less the logarithm of their sum, and the weights; equal ones where none are given."""
    var s = _n(p, GP_S)
    var less = dlog(dfrom_int(s))
    comptime if KIND == 1:
        var top = D64_NEG_INF
        var rest = D64_ZERO
        for l in range(s):  # the samples
            _more(top, rest, a[unsafe_offset=l])
        less = _logarithm(top, rest)
    for l in range(s):  # the samples
        var own = dsub(a[unsafe_offset=l] if KIND == 1 else D64_ZERO, less)
        d0[unsafe_offset=l] = own
        d0[unsafe_offset=s + l] = dexp(own)


@always_inline
def _noise(i: Int, p: TailsP, d0: TailsP):
    """A standard normal number: the quantile at the middle of one of 2^52 parts of (0, 1), so never infinite."""
    var m = _n(p, GP_M)
    var draw = i // m
    var key = draw_permutation_key(p[unsafe_offset=GP_KEY], draw, i - draw * m)
    d0[unsafe_offset=i] = sd_ndtri(dmul(dadd(dfrom_int(Int(key >> UInt64(12))), D64_HALF), _UNIT))


@always_inline
def _gain(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Draw u: its share of the two bounds into d0, a line a design and bound, and the logarithms of its two sums into d1."""
    var designs = _n(p, GP_D)
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var each = s * k
    var design = u // each
    var draw = u - design * each
    var sample = draw // k
    var own = a.unsafe_offset(design * s * m)
    var z = b.unsafe_offset(draw * m)
    var top = D64_NEG_INF
    var rest = D64_ZERO
    for l in range(s):  # the other samples
        if l != sample:
            _more(top, rest, _exponent(own, z, c, m, sample, l))
    var others = _logarithm(top, rest)
    _more(top, rest, c[unsafe_offset=sample])
    var whole = _logarithm(top, rest)
    var units = designs * each
    d1[unsafe_offset=u] = whole
    d1[unsafe_offset=units + u] = others
    var weight = c[unsafe_offset=s + sample]
    var low = D64_ZERO
    var high = D64_ZERO
    if not deq(weight, D64_ZERO):
        var share = ddiv(weight, dfrom_int(k))
        low = dneg(dmul(share, whole))
        high = D64_INF
        if not deq(others, D64_NEG_INF):
            high = dmul(share, dsub(dlog(dsub(D64_ONE, weight)), others))
    d0[unsafe_offset=u] = low
    d0[unsafe_offset=units + u] = high


@always_inline
def _own[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Draw u: for each observation the sums over the samples of q (r + z), and of q (r + z) r. d1 is read: `_gain`'s."""
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var each = s * k
    var design = u // each
    var draw = u - design * each
    var sample = draw // k
    var own = a.unsafe_offset(design * s * m)
    var z = b.unsafe_offset(draw * m)
    var whole = d1[unsafe_offset=KIND * _n(p, GP_D) * each + u]
    var made = d0.unsafe_offset(2 * u * m)
    for j in range(2 * m):  # the observations
        made[unsafe_offset=j] = D64_ZERO
    for l in range(s):  # the samples
        if KIND == 1 and l == sample:
            continue
        var q = dexp(dsub(_exponent(own, z, c, m, sample, l), whole))
        if deq(q, D64_ZERO):
            continue
        for j in range(m):  # the observations
            var r = dsub(own[unsafe_offset=sample * m + j], own[unsafe_offset=l * m + j])
            var part = dmul(q, dadd(r, z[unsafe_offset=j]))
            made[unsafe_offset=j] = dadd(made[unsafe_offset=j], part)
            made[unsafe_offset=m + j] = dadd(made[unsafe_offset=m + j], dmul(part, r))


@always_inline
def _back[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Sample l of a design: for each observation the sum over every draw of w_s / K q_l (r + z), and behind them that of w_s / K q_l. d1 is
    read: `_gain`'s."""
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var each = s * k
    var design = i // s
    var l = i - design * s
    var own = a.unsafe_offset(design * s * m)
    var wholes = d1.unsafe_offset((KIND * _n(p, GP_D) + design) * each)
    var made = d0.unsafe_offset(i * (m + 1))
    for j in range(m + 1):  # the observations
        made[unsafe_offset=j] = D64_ZERO
    for sample in range(s):  # the samples
        var weight = c[unsafe_offset=s + sample]
        if deq(weight, D64_ZERO) or (KIND == 1 and l == sample):
            continue
        var share = ddiv(weight, dfrom_int(k))
        for t in range(k):  # the sample's draws
            var draw = sample * k + t
            var z = b.unsafe_offset(draw * m)
            var q = dmul(share, dexp(dsub(_exponent(own, z, c, m, sample, l), wholes[unsafe_offset=draw])))
            if deq(q, D64_ZERO):
                continue
            for j in range(m):  # the observations
                var r = dsub(own[unsafe_offset=sample * m + j], own[unsafe_offset=l * m + j])
                made[unsafe_offset=j] = dadd(made[unsafe_offset=j], dmul(q, dadd(r, z[unsafe_offset=j])))
            made[unsafe_offset=m] = dadd(made[unsafe_offset=m], q)


@always_inline
def _to_y(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """The gradient in a prediction, from `_own`'s a and `_back`'s b. d1 is read: sigma."""
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var row = i // m
    var j = i - row * m
    var design = row // s
    var sample = row - design * s
    var total = D64_ZERO
    for t in range(k):  # the sample's draws
        total = dadd(total, a[unsafe_offset=2 * (row * k + t) * m + j])
    var mean = dmul(ddiv(c[unsafe_offset=s + sample], dfrom_int(k)), total)
    var made = dsub(mean, b[unsafe_offset=row * (m + 1) + j])
    var error = d1[unsafe_offset=j if _n(p, GP_SIGMA) > 1 else 0]
    d0[unsafe_offset=i] = ddiv(dmul(c[unsafe_offset=2 * s + design], made), error)


@always_inline
def _to_sigma(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """A draw's and an observation's part of the gradient in sigma b, in a line for each number of it."""
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var u = i // m
    var j = i - u * m
    var apart = _n(p, GP_SIGMA) > 1
    var design = u // (s * k)
    var sample = (u - design * s * k) // k
    var share = ddiv(c[unsafe_offset=s + sample], dfrom_int(k))
    var part = dmul(dmul(c[unsafe_offset=2 * s + design], share), a[unsafe_offset=(2 * u + 1) * m + j])
    var made = dneg(ddiv(part, b[unsafe_offset=j if apart else 0]))
    d0[unsafe_offset=j * _n(p, GP_D) * s * k + u if apart else i] = made


@always_inline
def _to_weights[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Sample l's h in a design, times the design's gradient, a line a sample. a: `_gain`'s shares; b: `_back`'s."""
    var designs = _n(p, GP_D)
    var s = _n(p, GP_S)
    var m = _n(p, GP_M)
    var k = _n(p, GP_K)
    var l = i // designs
    var design = i - l * designs
    var own = a.unsafe_offset((KIND * designs + design) * s * k + l * k)
    var total = D64_ZERO
    for t in range(k):  # the sample's draws
        total = dadd(total, own[unsafe_offset=t])
    total = dsub(total, b[unsafe_offset=(design * s + l) * (m + 1) + m])
    comptime if KIND == 1:  # (1 - w_s, over which the others' weights stand, moves too)
        var weight = c[unsafe_offset=s + l]
        total = dsub(total, ddiv(dmul(weight, weight), dsub(D64_ONE, weight)))
    d0[unsafe_offset=i] = dmul(c[unsafe_offset=2 * s + design], total)


@always_inline
def sens_cell_gain[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step SC_EG_*."""
    comptime if CELL == SC_EG_WEIGHTS:
        _weights[KIND](p, a, d0)
    elif CELL == SC_EG_SCALED:
        var m = _n(p, GP_M)
        d0[unsafe_offset=i] = ddiv(a[unsafe_offset=i], b[unsafe_offset=i % m if _n(p, GP_SIGMA) > 1 else 0])
    elif CELL == SC_EG_NOISE:
        _noise(i, p, d0)
    elif CELL == SC_EG_GAIN:
        _gain(i, p, a, b, c, d0, d1)
    elif CELL == SC_EG_OWN:
        _own[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_EG_BACK:
        _back[KIND](i, p, a, b, c, d0, d1)
    elif CELL == SC_EG_TO_Y:
        _to_y(i, p, a, b, c, d0, d1)
    elif CELL == SC_EG_TO_SIGMA:
        _to_sigma(i, p, a, b, c, d0)
    elif CELL == SC_EG_TO_WEIGHTS:
        _to_weights[KIND](i, p, a, b, c, d0)
    else:
        comptime assert CELL == SC_EG_CENTRE, "sensitivity/cells_gain.mojo: unknown step"
        # the slopes a less their sum b times the weight
        d0[unsafe_offset=i] = dsub(a[unsafe_offset=i], dmul(c[unsafe_offset=_n(p, GP_S) + i], b[unsafe_offset=0]))
