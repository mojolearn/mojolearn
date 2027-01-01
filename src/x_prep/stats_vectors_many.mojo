# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE DISCRETE DISTRIBUTIONS OF VECTORS UNDER ARRAYS OF PARAMETERS (lane w816, 2026-12-24): SciPy 1.18.1's multinomial,
dirichlet_multinomial and multivariate_hypergeom with several numbers of trials and several vectors of parameters a call, in the prep
lane's program model. x_prep/stats_vectors_entry.mojo stages them; their op words are rows of x_prep/stats_nulls.mojo's table
(SN_VECTORS + VM_*).

A SET is one vector of k parameters and one number of trials. The parameters are spread to one set for each point, answer or draw first
(NumPy's broadcasting), so unit t reads set t. Every mass, moment and draw is the body of the call with one vector
(x_prep/stats_vectors.mojo `mass_at`, `moment_of`, `count_entropy_run`, `count_draws_at`): a set's answer is that call's, bit for bit.

THE NUMBERS are binary64 words. No state, no allocation, no launch."""
from x_prep.common import FP, IP, ld, p, st
from x_prep.stats_measures import _dk, _get_d, _put_d
from x_prep.stats_vectors import (
    SHD_DIRICHLET_MULTINOMIAL, SHD_HYPERGEOM, SHD_MULTINOMIAL, SHD_N, components_sum, count_draws_at, count_entropy_run, mass_at, moment_of,
)
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, deq, dfloor, dgt, dle, dlt, dneg, dsub
from core.special_d64 import sd_gammaln

#: a set's parameters checked
comptime VM_CHECK = 0
#: a row a distribution (x_prep/stats_vectors.mojo SHD_*)
comptime VM_MASS = 1
comptime VM_MOMENT = VM_MASS + SHD_N
comptime VM_ENTROPY_TERM = VM_MOMENT + SHD_N
comptime VM_ENTROPY = VM_ENTROPY_TERM + 1
comptime VM_COUNT_DRAW = VM_ENTROPY_TERM + 2
comptime VM_N = VM_ENTROPY_TERM + 3

#: the planes of VM_CHECK's flags: the set's answers are NaN, its vector is refused, its number of trials is refused
comptime VM_BAD = 0
comptime VM_VECTOR = 1
comptime VM_TRIALS = 2
comptime VM_PLANES = 3


@always_inline
def _is_whole(x: D64) -> Bool:
    """A whole number a double holds exactly."""
    return dle(dabs(x), _dk[9007199254740992.0]()) and deq(dfloor(x), x)


def vm_check_unit(t: Int, f: FP, q: IP):
    """q = [PAR, k, N, DIST, FLAGS, SETS, TRIALS]; t = set: the checks of x_prep/stats_vectors_entry.mojo `_parameters`, a float32 word in
    each of VM_PLANES planes of SETS words. TRIALS: the number of trials, without its fraction for the multinomial (SciPy's
    conversion to an integer)."""
    var k = p(q, 1)
    var n = _get_d(f, p(q, 2) + 2 * t)
    var bad = False
    var vector = False
    var narrow = True
    var total = D64_ZERO
    for i in range(k):  # the components
        var v = _get_d(f, p(q, 0) + 2 * (k * t + i))
        total = dadd(total, v)
        if p(q, 3) == SHD_MULTINOMIAL:
            # (a float32's word: no bit below its 23)
            narrow = narrow and (v & UInt64(0x1FFFFFFF)) == 0
            bad = bad or dlt(v, D64_ZERO) or dgt(v, D64_ONE)
        elif p(q, 3) == SHD_HYPERGEOM:
            vector = vector or not _is_whole(v)
            bad = bad or dlt(v, D64_ZERO)
        else:
            vector = vector or dle(v, D64_ZERO)
    if p(q, 3) == SHD_MULTINOMIAL:
        # (SciPy: ten epsilon of p's own type)
        var slack = _dk[1.1920928955078125e-06]() if narrow else _dk[2.220446049250313e-15]()
        bad = bad or not dle(dabs(dsub(D64_ONE, total)), slack)
        n = dneg(dfloor(dneg(n))) if dlt(n, D64_ZERO) else dfloor(n)
    var trials = not _is_whole(n)
    if dlt(n, D64_ZERO):
        if p(q, 3) == SHD_DIRICHLET_MULTINOMIAL:
            trials = True
        bad = True
    if p(q, 3) == SHD_HYPERGEOM and dgt(n, total):
        bad = True
    _put_d(f, p(q, 6) + 2 * t, n)
    st(f, p(q, 4) + VM_BAD * p(q, 5) + t, Float32(1.0) if bad else Float32(0.0))
    st(f, p(q, 4) + VM_VECTOR * p(q, 5) + t, Float32(1.0) if vector else Float32(0.0))
    st(f, p(q, 4) + VM_TRIALS * p(q, 5) + t, Float32(1.0) if trials else Float32(0.0))


@always_inline
def _is_bad(f: FP, at: Int) -> Bool:
    return ld(f, at) != 0.0


@always_inline
def _mass_of_set[DIST: Int](t: Int, f: FP, q: IP):
    """q = `mass_at`'s, PAR and N one set a point, then the sets' BAD plane."""
    mass_at[DIST](t, f, q, p(q, 4) + 2 * p(q, 1) * t, p(q, 5) + 2 * t)
    if _is_bad(f, p(q, 11) + t):
        _put_d(f, p(q, 7) + 2 * t, D64_NAN)


@always_inline
def _moment_of_set[DIST: Int](t: Int, f: FP, q: IP):
    """q = [PAR, k, N, WHICH, OUT, BAD, SIZE]; t = b SIZE + u: element u of set b's moment, of SIZE elements."""
    var k = p(q, 1)
    var b = t // p(q, 6)
    var r = D64_NAN
    if not _is_bad(f, p(q, 5) + b):
        var par = p(q, 0) + 2 * k * b
        r = moment_of[DIST](t - b * p(q, 6), f, par, k, _get_d(f, p(q, 2) + 2 * b), p(q, 3), components_sum(f, par, k))
    _put_d(f, p(q, 4) + 2 * t, r)


def vm_entropy_term_unit(t: Int, f: FP, q: IP):
    """q = [PAR, RUNS, N, k, OUT]; t = (b k + i) RUNS + u: run u of the part of outcome i in set b's multinomial entropy."""
    var i = t // p(q, 1)
    var r = count_entropy_run(t - i * p(q, 1), _get_d(f, p(q, 2) + 2 * (i // p(q, 3))), _get_d(f, p(q, 0) + 2 * i))
    _put_d(f, p(q, 4) + 2 * t, r)


def vm_entropy_unit(t: Int, f: FP, q: IP):
    """q = [TERMS, PARTS, N, OUT, BAD]; t = set: its multinomial entropy from its PARTS parts."""
    var s = D64_ZERO
    for u in range(p(q, 1)):  # the parts
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (p(q, 1) * t + u)))
    s = dsub(s, sd_gammaln(dadd(_get_d(f, p(q, 2) + 2 * t), D64_ONE)))
    _put_d(f, p(q, 3) + 2 * t, D64_NAN if _is_bad(f, p(q, 4) + t) else s)


def vm_count_draw_unit(t: Int, f: FP, q: IP):
    """q = `sh_count_draw_unit`'s, PAR and N one set a sample."""
    count_draws_at(t, f, q, p(q, 0) + 2 * p(q, 1) * t, p(q, 2) + 2 * t)


@always_inline
def run_vm_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == VM_CHECK:
        vm_check_unit(t, f, q)
    elif OP >= VM_MASS and OP < VM_MASS + SHD_N:
        _mass_of_set[OP - VM_MASS](t, f, q)
    elif OP >= VM_MOMENT and OP < VM_MOMENT + SHD_N:
        _moment_of_set[OP - VM_MOMENT](t, f, q)
    elif OP == VM_ENTROPY_TERM:
        vm_entropy_term_unit(t, f, q)
    elif OP == VM_ENTROPY:
        vm_entropy_unit(t, f, q)
    elif OP == VM_COUNT_DRAW:
        vm_count_draw_unit(t, f, q)
