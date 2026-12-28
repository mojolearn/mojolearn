# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE KS TESTS' TAILS (out of x_prep/scorecard.mojo, lane w962, 2026-12-27): scipy's kstwo.sf and smirnov as the tests call them,
and the one stage that forms the asymptotic two-sided p-value of ks_2samp.

SciPy 1.18.1 `ks_2samp(method='asymp')` two-sided is `kstwo.sf(D, round(n1 n2 / (n1 + n2)))`, the EXACT distribution
of the one-sample two-sided statistic at that n (scipy/stats/_ksstats.py `_kolmogn`, Simard & L'Ecuyer 2011), not
the Kolmogorov limit the test's unit once used (oracle-1, 2026-12-05: p 0.0272 against scipy's 0.0238 at n 86). The body is the
law stats.kstwo's own (core/contin_laws_integral.mojo `kstwo_tail`, exact at every n), so ks_1samp's 'exact' and 'auto' run the
law they name (lane w841: a second body here answered by Pelz and Good's expansion for n above 140).

WHY A STAGE OF ITS OWN. `sc_ks_unit` called the law where it stood, so the unit that runs the prep programs and the scorecard
compiled core/contin_laws_integral.mojo and everything it imports for this one number a column, and every edit of a law rebuilt
it. The unit writes the statistic's record now, and op word KS_TAIL_WORD (core/prep_stage_words.mojo) finishes it: the same
function on the same integers, so the same words. The stage is reached through x_prep/host/seam_ks_tail.mojo and
x_prep/seam_ks_tail.mojo, once a call that asked for that p-value and never by another; in a split library it is compiled where
the laws' rows are.

No state, no allocation, no launch."""
from std.math import nan
from core.contin_laws_integral import kstwo_tail, smirnov_upper
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, dfrom_int, dto_int, dfloor, dge, dle, dlt, dgt, dadd, dsub, dmul, ddiv,
)
from core.soft_f64 import sf64_to_f32
from x_prep.common import FP, IP
from x_prep.ks_record import SC_KS_ASYMP, SC_KS_OF, SC_KS_OI, sc_ks_k


@always_inline
def _kd(i: Int) -> D64:
    return dfrom_int(i)


def _ks_smirnov(n: Int, x: D64) -> D64:
    """scipy.special.smirnov(n, x) = Pr(D+_n >= x), 1 at and below 0 and 0 from 1 on: stats.ksone's upper tail
    (core/contin_laws_integral.mojo `smirnov_upper`; above 10^6 values its expansion, SciPy's own bound), with the sum's early
    stop."""
    if dge(x, D64_ONE):
        return D64_ZERO
    if dle(x, D64_ZERO):
        return D64_ONE
    # THE EARLY STOP, BOUNDED (audit-o1, 2026-12-05): on every (n, x) the two-sided tail calls this for (x >= 0.5;
    # n <= 140 with n x^2 > 4; n > 140 with 2.2 <= n x^2 < 370) the terms are unimodal in j (checked in
    # exact logarithms on 339,723 such points, n 2..100000, x on a 0.001 grid: no rise after a fall;
    # logs/audit-o1/smirnov_unimodal.txt). Past the mode each later term is below the current one, so the terms left sum
    # to less than it times their number: stopping when that is below 1e-17 of the sum bounds the dropped tail by 1e-17
    # relative for every n. (A one-sided test at a smaller n x^2 has no term that small: nothing stops early there.)
    return smirnov_upper[True](_kd(n), x)


def sc_kstwo_sf(n: Int, x: D64) -> D64:
    """scipy.stats.kstwo.sf(x, n) at any x: 1 up to 1 / (2 n), 0 from 1 on, `kstwo_tail` between."""
    if dge(x, D64_ONE):
        return D64_ZERO
    var size = _kd(n)
    if dle(dmul(size, x), D64_HALF):
        return D64_ONE
    return kstwo_tail(x, size, True)


def _ks_two_sided_asymp(n1: Int, n2: Int, kstat: Int) -> Float32:
    """ks_2samp(method='asymp') two-sided: kstwo.sf(D, round(en)), en = m n / (m + n) with m >= n (scipy sorts
    them), round half to even (np.round); D = kstat / (n1 n2) in the double."""
    var big = _kd(max(n1, n2))
    var small = _kd(min(n1, n2))
    var en = ddiv(dmul(big, small), dadd(big, small))
    var fl = dfloor(en)
    var frac = dsub(en, fl)
    var nn = dto_int(fl)
    if dgt(frac, D64_HALF) or (not dlt(frac, D64_HALF) and nn % 2 == 1):
        nn += 1
    if nn < 1:
        return nan[DType.float32]()  # kstwo at n 0 (one row in each sample: en 0.5 rounds to 0) is NaN in scipy
    var d = ddiv(_kd(kstat), dmul(_kd(n1), _kd(n2)))
    return sf64_to_f32(sc_kstwo_sf(nn, d))


@always_inline
def ks_tail_unit(t: Int, f: FP, q: IP):
    """The stage of KS_TAIL_WORD. f: the tests' SC_KS_OF result words each, q: their SC_KS_OI record words each
    (x_prep/ks_record.mojo; q is that array and no list of offsets); t = test. The p-value of a test whose method word is the
    asymptotic one; a test with another method word (exact, or -1 for a NaN in its samples) is left as it is. Launched for
    two-sided calls alone (`sc_ks_tail_asked`): a one-sided p-value is `sc_ks_unit`'s own."""
    var oi = q.unsafe_offset(t * SC_KS_OI)
    if Int(oi[unsafe_offset=1]) == SC_KS_ASYMP:
        f[unsafe_offset=t * SC_KS_OF + 1] = _ks_two_sided_asymp(Int(oi[unsafe_offset=2]), Int(oi[unsafe_offset=3]), sc_ks_k(oi))
