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
The host has the list of the updates, and the number that ends the turns. float64, every product pinned.
No state."""
from checks.numerics import _nd_nan
from core.d64_words import dv
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_C128, FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_shape_text
from signal.design_cells import StepArgs
from signal.filter_forms import matrix_shaped
from signal.form_cells import FORM_HEAD
from signal.form_run import FORM_PAIRS, FORM_WORDS, FormRun
from signal.more_request import mo_array, mo_lent, mo_word
from signal.pole_cells import (
    PH_LOST, PH_SIZE, POLE_UPDATES, PQ_EXACT, PQ_GAIN, PQ_SIZE, PQ_SPACES, PQ_SPREAD, PQ_UPDATES, PoleWords, pole_run,
    pole_two,
)
from signal.sig_math import m64
from signal.system_cells import SC_ORDERED, SC_POLES, SC_VECTORS
from signal.system_run import hand_over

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


comptime _CONJUGATES = "ValueError: Complex poles must come with their conjugates"


def place_poles[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """Arrays 0 A, 1 B, 2 the poles; words 0 the method (0 'YT', 1 'KNV0'), 1 maxiter; float 0 rtol. Of a call lent one of the arrays
    on the device (lane w1281) every array is read where it lies and the six answers stay there; what comes home is what the
    turns are decided by: how many poles are real, B's singular values, and the size of X's determinant once a turn."""
    var there = mo_lent(q)
    var ax = mo_array(a, q, 0)
    var bx = mo_array(a, q, 1)
    var px = mo_array(a, q, 2)
    if px.rank() > 1:
        raise Error("ValueError: Poles must be a 1D array like.")
    # the poles in their order (signal/system_cells.mojo SC_ORDERED), in a run of their own: the real ones' count says how many
    # updates the other run holds
    var given = px.count() if px.address != 0 else 0
    var in_order = FORM_HEAD + 2 * given
    var facts = in_order + 4 * given
    var sorting = FormRun[DEVICE](facts + 3, given)
    sorting.pairs(FORM_HEAD, px)
    sorting.run.run[SC_ORDERED](1, 4 * given * given, StepArgs(FORM_HEAD, given, in_order, facts))
    var told = sorting.run.take(facts, 3)
    if Int(told[0]) != given:
        raise Error(_CONJUGATES)
    var reals = Int(told[1])
    var n = 0
    var cols = 0
    matrix_shaped(ax, String("A"), n, cols)
    if n != cols:
        raise Error("ValueError: A must be square")
    var rows = 0
    var p = 0
    matrix_shaped(bx, String("B"), rows, p)
    if rows != n or p < 1 or n < 1:
        raise Error("ValueError: mojolearn.signal.place_poles: A and B must have the same rows, got shapes "
                    + fn_shape_text(ax.dims) + " and " + fn_shape_text(bx.dims))
    if given > n:
        raise Error("ValueError: maximum number of poles is " + String(n) + " but you asked for " + String(given))
    if given < n:
        raise Error("ValueError: number of poles is " + String(given) + " but you should provide " + String(n))
    var single = mo_word(q, 0) == 1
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
    # behind the method's words: the poles found, those in their order, SC_ORDERED's facts, X as pairs, the two numbers answered
    var found = l.total
    var computed = found + 2 * n
    var kept = computed + 4 * n
    var vectors = kept + 3
    var numbers = vectors + 2 * n * n
    var t = FormRun[DEVICE](numbers + 2, 1)
    t.stay = LentAnswers(there)
    t.numbers(l.a, ax)
    t.numbers(l.b, bx)
    hand_over(t, l.poles, sorting, in_order, 2 * n)
    t.run.clear(l.head, l.order - l.head)
    var places = List[UInt64](capacity=len(order))
    for k in range(len(order)):  # small-loop(the updates)
        places.append(UInt64(order[k]))
    t.run.put(l.order, places)
    t.run.team[PQ_SPREAD](StepArgs(n, p, pole_two(0, reals), pole_run(updates)))
    var spread = t.run.take(l.size, l.l)
    _ = sorting^  # its words are read by the copy above, which is done
    var widest = 0.0
    for k in range(l.l):  # small-loop(the singular values)
        widest = max(widest, dv(spread[k]))
    var rank = 0
    for k in range(l.l):  # small-loop(the singular values)
        if dv(spread[k]) > m64(m64(widest, Float64(max(n, p))), _EPS):
            rank += 1
    if Int(told[2]) > rank:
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
    var args = StepArgs(n, p, pole_two(rank, reals), pole_run(updates))
    if rank == n:
        # X is the identity; K of least size
        t.run.team[PQ_EXACT](args)
        got = Float64(_nd_nan())
        turns = got
    else:
        t.run.team[PQ_SPACES](args)
        if rank > 1:
            t.run.team[PQ_SIZE](args)
            var before = dv(t.run.take(l.head + PH_SIZE, 1)[0])
            var each = max(1, _LAUNCH_STEPS // (2 * n + 10 * rank + 10))
            var stop = False
            while turns < Float64(maxiter) and not stop:  # driver-loop: over the iterations
                for first in range(0, updates, each):  # driver-loop: over the launches of one turn's updates
                    t.run.team[PQ_UPDATES](StepArgs(n, p, pole_two(rank, reals),
                                                    pole_run(updates, first, min(first + each, updates))))
                t.run.team[PQ_SIZE](args)
                var size = dv(t.run.take(l.head + PH_SIZE, 1)[0])
                var after = max(_ROOT_EPS, size)
                got = abs((after - before) / after)
                stop = got < rtol and after > _ROOT_EPS
                before = size
                turns += 1.0
            slow = not stop and rtol > 0.0
        if rank != p:
            raise Error(_LOST)
        t.run.team[PQ_GAIN](args)
    if t.run.take(l.head + PH_LOST, 1)[0] != 0:
        raise Error(_LOST)
    t.run.run[SC_VECTORS](n * n, 4 * n * n, StepArgs(l.x, n, reals, vectors, 1 if rank == n else 0))
    t.run.run[SC_POLES](n, 4 * n, StepArgs(l.found, reals, found))
    t.run.run[SC_ORDERED](1, 4 * n * n, StepArgs(found, n, computed, kept))
    if Int(t.run.take(kept, 1)[0]) != n:
        raise Error(_CONJUGATES)
    t.number(numbers, got)
    t.number(numbers + 1, turns)
    var names: List[String] = [
        String("gain_matrix"), String("computed_poles"), String("requested_poles"), String("X"), String("rtol"), String("nb_iter"),
    ]
    var kinds: List[Int] = [FN_F64, FN_C128, FN_C128, FN_C128, FN_F64, FN_F64]
    var made = FnResult(names^, kinds^)
    t.answer(made, 0, l.gain, [p, n], FORM_WORDS)
    t.answer(made, 1, computed, [n], FORM_PAIRS)
    t.answer(made, 2, l.poles, [n], FORM_PAIRS)
    t.answer(made, 3, vectors, [n, n], FORM_PAIRS)
    t.answer(made, 4, numbers, List[Int](), FORM_WORDS)
    t.answer(made, 5, numbers + 1, List[Int](), FORM_WORDS)
    t.give(made)
    if slow:
        made.notice(1, "Convergence was not reached after maxiter iterations.\nYou asked for a tolerance of " + String(rtol)
                    + ", we got " + String(got) + ".")
    return made^
