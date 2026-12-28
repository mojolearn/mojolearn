# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POLE PLACEMENT (lane w804, 2026-12-23): scipy.signal's place_poles (SciPy 1.18.1, _ltisys.py). The gain K for which A - B K
has the poles asked for, by the two published methods SciPy has, each its own:

  'KNV0'  Kautsky, Nichols and van Dooren's method 0: one column of the matrix X of eigenvectors at a time is replaced by the
          vector of its own space nearest to the normal of the others. Real poles only.
  'YT'    Tits and Yang's: two columns at a time, a pair of real poles or a conjugate pair (their sections 6.1 and 6.2), in
          the order of their page 1442; a single real pole takes KNV0's step.

Both raise |det X| until it changes by less than rtol, from the start SciPy takes (the sum of the vectors of each space, whose
base is LAPACK's Householder one). Where B has as many independent columns as A has rows X is the identity. K is not unique
when B has several columns, so its last digits, and with a long iteration its numbers, can differ from SciPy's; the poles do
not. An even number of real poles takes the updates SciPy makes; every iteration reads the one before.

WHERE. Every matrix is worked on by signal/pole_cells.mojo's steps on the library's column (lane w842): the ranks and the
spaces, the updates, the determinants, the gain and the poles A - B K has. Those are the diagonal of X^-1 (A - B K) X, X the
eigenvectors but for rounding: right to the square of what they lack (lane w831; the roots of the characteristic polynomial,
which stood here, lose the digits of a dozen states), and where X is the identity the matrix's own diagonal and 2 x 2 blocks.
The host has the poles' order and the list of the updates, and the number that ends the turns. float64, every product pinned.
No state."""
from checks.numerics import _nd_nan
from core.d64_words import dv, dw
from core.fn_entry_kit import FN_C128, FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from signal.design_cells import StepArgs
from signal.design_run import DesignRun
from signal.filter_forms import matrix_given
from signal.more_request import mo_array, mo_complex, mo_word
from signal.pole_cells import (
    PH_LOST, PH_SIZE, POLE_UPDATES, PQ_EXACT, PQ_GAIN, PQ_SIZE, PQ_SPACES, PQ_SPREAD, PQ_UPDATES, PoleWords, pole_run,
    pole_two,
)
from signal.result_put import put_complex, put_f64, put_number
from signal.sig_math import C64, c64_conj, m64

#: the spacing of 1, and its square root
comptime _EPS = 2.220446049250313e-16
comptime _ROOT_EPS = 1.4901161193847656e-08
#: the steps one launch of PQ_UPDATES takes, about: it stays short of a display GPU's time limit
comptime _LAUNCH_STEPS = 20000
comptime _LOST = ("ValueError: The poles you've chosen can't be placed. Check the controllability matrix and try another "
                  "set of poles")


def _add(mut order: List[Int], i: Int, j: Int):
    """The paper's pair (i, j), which counts from 1."""
    order.append(i - 1)
    order.append(j - 1)


def _add_rest(mut order: List[Int], reals: Int, count: Int):
    """The lone real pole, where there is just one, and every conjugate pair."""
    if reals == 1:
        _add(order, 1, 1)
    for r in range(reals, count, 2):  # small-loop(the conjugate pairs)
        _add(order, r + 1, r + 2)


def _update_order(reals: Int, count: Int) -> List[Int]:
    """YT's pairs, from 0, one after another."""
    var order = List[Int]()
    var half = reals // 2
    if reals > 0:
        _add(order, reals, 1)
    for r in range(1, half + reals % 2):  # small-loop(the real poles)
        _add(order, 2 * r, 2 * r + 1)
    for r in range(reals, count, 2):  # small-loop(the conjugate pairs)
        _add(order, r + 1, r + 2)
    for r in range(1, half + 1):  # small-loop(the real poles)
        _add(order, 2 * r - 1, 2 * r)
    _add_rest(order, reals, count)
    for j in range(2, half + reals % 2):  # small-loop(the real poles)
        for i in range(1, half + 1):  # small-loop(the real poles)
            _add(order, i, i + j)
    _add_rest(order, reals, count)
    for j in range(2, half + reals % 2):  # small-loop(the real poles)
        for i in range(half + 1, reals + 1):  # small-loop(the real poles)
            _add(order, i, i + j if i + j <= reals else i + j - reals)
    _add_rest(order, reals, count)
    for i in range(1, half + 1):  # small-loop(the real poles)
        _add(order, i, i + half)
    _add_rest(order, reals, count)
    return order^


def _before(a: C64, b: C64) -> Bool:
    return a.re < b.re or (a.re == b.re and a.im < b.im)


def _placed(mut into: List[C64], z: C64):
    """z in its place in a rising list."""
    var at = len(into)
    while at > 0 and _before(z, into[at - 1]):  # small-loop(the poles)
        at -= 1
    into.insert(at, z)


def _ordered(given: List[C64]) raises -> List[C64]:
    """The real poles rising, then the pairs, the one below the axis first."""
    var reals = List[C64]()
    var pairs = List[C64]()
    for k in range(len(given)):  # small-loop(the poles)
        if given[k].im == 0.0:
            _placed(reals, given[k])
        elif given[k].im < 0.0:
            var found = False
            for l in range(len(given)):  # small-loop(the poles)
                found = found or (given[l].re == given[k].re and given[l].im == -given[k].im)
            if found:
                _placed(pairs, given[k])
    for k in range(len(pairs)):  # small-loop(the pairs)
        reals.append(pairs[k])
        reals.append(c64_conj(pairs[k]))
    if len(reals) != len(given):
        raise Error("ValueError: Complex poles must come with their conjugates")
    return reals^


def place_poles[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Arrays 0 A, 1 B, 2 the poles; words 0 the method (0 'YT', 1 'KNV0'), 1 maxiter; float 0 rtol."""
    var ax = mo_array(a, q, 0)
    var bx = mo_array(a, q, 1)
    var px = mo_array(a, q, 2)
    if px.rank() > 1:
        raise Error("ValueError: Poles must be a 1D array like.")
    var poles = _ordered(mo_complex(px, String("poles")))
    var n = 0
    var cols = 0
    var a_values = matrix_given(ax, String("A"), n, cols)
    if n != cols:
        raise Error("ValueError: A must be square")
    var rows = 0
    var p = 0
    var b_values = matrix_given(bx, String("B"), rows, p)
    if rows != n or p < 1 or n < 1:
        raise Error("ValueError: mojolearn.signal.place_poles: A and B must have the same rows, got shapes "
                    + fn_shape_text(ax.dims) + " and " + fn_shape_text(bx.dims))
    if len(poles) > n:
        raise Error("ValueError: maximum number of poles is " + String(n) + " but you asked for " + String(len(poles)))
    if len(poles) < n:
        raise Error("ValueError: number of poles is " + String(len(poles)) + " but you should provide " + String(n))
    var single = mo_word(q, 0) == 1
    var reals = 0
    while reals < n and poles[reals].im == 0.0:  # small-loop(the poles)
        reals += 1
    var order = List[Int]()
    if single:
        for k in range(n):  # small-loop(the poles, each alone)
            _add(order, k + 1, k + 1)
    else:
        order = _update_order(reals, n)
    var updates = len(order) // 2
    if updates >= POLE_UPDATES:
        raise Error("ValueError: mojolearn.signal.place_poles: " + String(n) + " poles are too many for one call")
    var l = PoleWords(n, p, updates)
    var words = List[UInt64](capacity=l.given)
    for k in range(n * n):  # small-loop(one word each, once per call)
        words.append(dw(a_values[k]))
    for k in range(n * p):  # small-loop(one word each, once per call)
        words.append(dw(b_values[k]))
    for k in range(n):  # small-loop(the poles)
        words.append(dw(poles[k].re))
        words.append(dw(poles[k].im))
    words.resize(l.order, UInt64(0))
    for k in range(len(order)):  # small-loop(the updates)
        words.append(UInt64(order[k]))
    var run = DesignRun[DEVICE](words^, l.total)
    run.team[PQ_SPREAD](StepArgs(n, p, pole_two(0, reals), pole_run(updates)))
    var spread = run.take(l.size, l.l)
    var widest = 0.0
    for k in range(l.l):  # small-loop(the singular values)
        widest = max(widest, dv(spread[k]))
    var rank = 0
    for k in range(l.l):  # small-loop(the singular values)
        if dv(spread[k]) > m64(m64(widest, Float64(max(n, p))), _EPS):
            rank += 1
    for k in range(n):  # small-loop(the poles)
        var same = 0
        for j in range(n):  # small-loop(the poles)
            same += 1 if poles[j].re == poles[k].re and poles[j].im == poles[k].im else 0
        if same > rank:
            raise Error("ValueError: at least one of the requested pole is repeated more than rank(B) times")
    if single and reals < n:
        raise Error("ValueError: Complex poles are not supported by KNV0")
    var maxiter = mo_word(q, 1)
    var rtol = f[unsafe_offset=0]
    if maxiter < 1:
        raise Error("ValueError: maxiter must be at least equal to 1")
    if rtol > 1.0:
        raise Error("ValueError: rtol can not be greater than 1")
    var got = 0.0
    var turns = 0.0
    var slow = False
    var x = List[C64](length=n * n, fill=C64(0.0, 0.0))
    var args = StepArgs(n, p, pole_two(rank, reals), pole_run(updates))
    if rank == n:
        # X is the identity; K of least size
        run.team[PQ_EXACT](args)
        for k in range(n):  # small-loop(the states)
            x[k * n + k] = C64(1.0, 0.0)
        got = Float64(_nd_nan())
        turns = got
    else:
        run.team[PQ_SPACES](args)
        if rank > 1:
            run.team[PQ_SIZE](args)
            var before = dv(run.take(l.head + PH_SIZE, 1)[0])
            var each = max(1, _LAUNCH_STEPS // (2 * n + 10 * rank + 10))
            var stop = False
            while turns < Float64(maxiter) and not stop:  # driver-loop: over the iterations
                for first in range(0, updates, each):  # driver-loop: over the launches of one turn's updates
                    run.team[PQ_UPDATES](StepArgs(n, p, pole_two(rank, reals),
                                                  pole_run(updates, first, min(first + each, updates))))
                run.team[PQ_SIZE](args)
                var size = dv(run.take(l.head + PH_SIZE, 1)[0])
                var after = max(_ROOT_EPS, size)
                got = abs((after - before) / after)
                stop = got < rtol and after > _ROOT_EPS
                before = size
                turns += 1.0
            slow = not stop and rtol > 0.0
        if rank != p:
            raise Error(_LOST)
        run.team[PQ_GAIN](args)
        var held = run.take(l.x, n * n)
        for i in range(n):  # small-loop(the states)
            for k in range(reals):  # small-loop(the real poles)
                x[i * n + k] = C64(dv(held[i * n + k]), 0.0)
            for k in range(reals, n - 1, 2):  # small-loop(the pairs): from (re, im) to the pair's own vectors
                var re = dv(held[i * n + k])
                var im = dv(held[i * n + k + 1])
                x[i * n + k] = C64(re, -im)
                x[i * n + k + 1] = C64(re, im)
    if run.take(l.head + PH_LOST, 1)[0] != 0:
        raise Error(_LOST)
    var names: List[String] = [
        String("gain_matrix"), String("computed_poles"), String("requested_poles"), String("X"), String("rtol"), String("nb_iter"),
    ]
    var kinds: List[Int] = [FN_F64, FN_C128, FN_C128, FN_C128, FN_F64, FN_F64]
    var made = FnResult(names^, kinds^)
    var answer = run.take(l.gain, p * n + 2 * n)  # the gain, then the poles A - B K has (PO_POLE)
    var gain = List[Float64](capacity=p * n)
    for k in range(p * n):  # small-loop(the gain)
        gain.append(dv(answer[k]))
    var found = List[C64](capacity=n)
    for k in range(reals):  # small-loop(the real poles)
        found.append(C64(dv(answer[p * n + 2 * k]), 0.0))
    for k in range(reals, n - 1, 2):  # small-loop(the pairs): the first one's pole, and its conjugate
        var pole = C64(dv(answer[p * n + 2 * k]), dv(answer[p * n + 2 * k + 1]))
        found.append(pole)
        found.append(c64_conj(pole))
    put_f64(made, 0, gain, [p, n])
    put_complex(made, 1, _ordered(found), [n])
    put_complex(made, 2, poles, [n])
    put_complex(made, 3, x, [n, n])
    put_number(made, 4, got)
    put_number(made, 5, turns)
    if slow:
        made.notice(1, "Convergence was not reached after maxiter iterations.\nYou asked for a tolerance of " + String(rtol)
                    + ", we got " + String(got) + ".")
    return made^
