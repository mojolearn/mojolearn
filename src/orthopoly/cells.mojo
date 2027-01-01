# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF THE POLYNOMIALS over binary64 words: a coefficient, a node of a rule, a value at a point, a term of
a sum of polynomials. `orth_cell[CELL, KIND]` is called alike by the host's loop and by the kernel (core/cell_call.mojo), so
every column makes the same words. A unit reads the step's numbers `p`, up to three arrays and writes its own places of up to
two.

THE COEFFICIENTS (OC_COEFFICIENT). Coefficient i of n + 1, of x^(n - i), runs the family's recurrence from the leading one
down to its own by itself (orthopoly/families.mojo THE COEFFICIENTS): at most n steps a unit, a small part of what a node of
the same rule takes, and no unit waits for another.

THE QUOTIENT OF TWO POLYNOMIALS (OC_QUOTIENT) is the one chain here: each coefficient needs those before it, so one unit
makes them all; a unit a row of polynomials, so many divisions run at once. The remainder's (OC_REMAINDER) are independent.

A POLYNOMIAL OF A POLYNOMIAL (OC_COMPOSE) joins the coefficients two by two: the block of the powers 2^l j .. 2^l j + 2^l - 1 is
the lower half plus the upper half times other^(2^(l - 1)), so p(q) takes as many levels as the count of p has bits.
OC_UNCOMPOSE is the same tree read back, for the gradient in p's coefficients: the lower half gets the block's last places, the
upper half the block correlated with that power.

THE GRADIENT OF THE ROOTS IN THE COEFFICIENTS (OC_ROOT_PULL, OC_ROOT_MOMENT). p(z) = 0 gives dz / dc_k = - z^k / p'(z) for the
coefficient of x^k. With G the gradient of a real loss in the root (G = d / d real + i d / d imaginary) the coefficient's is the
sum over the roots of - Re(conj(G) z^k / p'(z)). Outside the unit circle p'(z) = z^(n - 1) d(1 / z), so z^k / p'(z) is a power
of 1 / z over d. Five words a root: z or 1 / z, conj(G) over the slope there, and 0 (inside), 1 (outside) or 2, a root where
others meet: the slope is below n 2^-23 of the size of its terms, which is what a root of float32's digits leaves of a double one.

THE ROOTS (OC_ROOT_STEP). Every root is a unit: O. Aberth's step (1973), Newton's correction less the pull of the other roots
as they stood when the launch began. A point outside the unit circle is looked at through the reversed polynomial, whose
argument is then inside, so no power leaves float64's range. A root whose value is below the rounding of its own evaluation
is done and stays.

CARE: a kernel is a cell and a kind fixed at compile time; the loops are over a polynomial's degree. No state, no allocation,
no launch."""
from core.cell_call import CellBody
from core.d64_math import dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_int, dgt, dle, dlog, dlt, dmul,
    dneg, dpow, dsub, dto_int,
)
from core.special_orth_d64 import (
    sx_eval_chebyt, sx_eval_chebyu, sx_eval_gegenbauer, sx_eval_genlaguerre, sx_eval_hermite, sx_eval_legendre,
    sx_whole_jacobi,
)
from core.special_orth_rule import orth_rule_node
from core.special_poly_d64 import px_grown
from core.words_up import TailsP
from core.z64_words import Z64, z_add, z_div, z_mul, z_of, z_size, z_sub, z_times
from orthopoly.families import (
    ORTH_BODY_CHEBYT, ORTH_BODY_CHEBYU, ORTH_BODY_GEGENBAUER, ORTH_BODY_HERMITE, ORTH_BODY_JACOBI, ORTH_BODY_LAGUERRE,
    ORTH_BODY_LEGENDRE, ORTH_DOWN, ORTH_PAST, ORTH_UNDER, ORTH_UP,
)

# the steps, and the numbers `p` of each
comptime OC_COEFFICIENT = 0  # n, q0 .. q4, the leading word, its count of 2^512
comptime OC_NODE = 1  # KIND the rule's; n, its three words, then u0 u1 e1 v0 v1 e2 z1 z2 of the weight function
comptime OC_VALUE = 2  # KIND the body; n, a, b, form, factor
comptime OC_VALUE_SLOPE = 3  # as OC_VALUE: c times the derivative
comptime OC_HORNER = 4  # the count of coefficients
comptime OC_HORNER_SLOPE = 5  # the same: c times the derivative
comptime OC_BLEND = 6  # the counts of a and b, their factors
comptime OC_PRODUCT = 7  # the counts of a and b; KIND 1, rows of polynomials: from one row of b to the next (0: one row for all)
comptime OC_DIVIDED = 8  # nothing: a over b's one number; KIND 1, rows: the count of a row of a, from one of b to the next
comptime OC_DERIVATIVE = 9  # the count of a, the order
comptime OC_INTEGRAL = 10  # the count of a, the order, the count of the constants b
comptime OC_QUOTIENT = 11  # the counts of a row of a, of b, of the quotient, of the remainder, from one row of b to the next
comptime OC_REMAINDER = 12  # the same; c the quotient
comptime OC_LEAF = 13  # the count of the roots a
comptime OC_JOIN = 14  # the degree of the polynomials a holds, two of which each of the answer's is the product of
comptime OC_MOMENT = 15  # the count of coefficients, of points, of runs of points
comptime OC_FOLD = 16  # the sums' width before and after
comptime OC_ROOT_STEP = 17  # the count of roots
comptime OC_ROOT_SETTLE = 18  # the same
comptime OC_WEIGHT = 19  # the eight numbers of the weight function; KIND 1: its derivative
comptime OC_PICK = 20  # the place read, -1 for none: 0
comptime OC_RISING = 21  # the count of a, which is read from its end; 0 past it
comptime OC_COMPOSE = 22  # the counts of a block of a, of b, of a block written, the leading ones of it left out
comptime OC_UNCOMPOSE = 23  # the counts of a block written, of b, the leading ones a lacks
comptime OC_ROOT_PULL = 24  # KIND 1: b and c are pairs (real, imaginary); the count of coefficients
comptime OC_ROOT_MOMENT = 25  # the count of coefficients, of roots, of runs of roots
comptime OC_ROOT_OPEN = 26  # the count of coefficients: one unit
comptime OC_ROOT_SAID = 27  # the count of roots: one unit, 1 where some root is not done, or (KIND 1) has an imaginary part
comptime OC_ROOT_PLACE = 28  # the count of roots a holds, of those at 0; KIND 1: the answer is pairs

#: the points of one run of OC_MOMENT, and the sums one unit of OC_FOLD adds, in order
comptime OC_RUN = 256

#: 2^-51 and 2^-47: a value this small beside the size of its evaluation is its rounding
comptime _TINY = UInt64(0x3CC0000000000000)
comptime _SMALL = UInt64(0x3D00000000000000)
#: 2^-40 of a root's size: how near its conjugate another root is taken for it
comptime _PAIRED = UInt64(0x3D70000000000000)
#: 2^-53 of the root's own size: a step that small moves nothing
comptime _STILL = UInt64(0x3CA0000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
comptime _NUDGE = UInt64(0x3FF199999999999A)  # 1.1
comptime _EXPONENT = UInt64(0x7FF0000000000000)  # all of it set: an infinity or a NaN
#: 2^-23 (THE GRADIENT OF THE ROOTS), and the words OC_ROOT_PULL makes of a root
comptime _MEETING = UInt64(0x3E80000000000000)
comptime OC_PULL_WORDS = 5


@always_inline
def _count(p: TailsP, k: Int) -> Int:
    return dto_int(p[unsafe_offset=k])


@always_inline
def orth_value[BODY: Int](n: D64, a: D64, b: D64, form: D64, x: D64) -> D64:
    """The polynomial of a whole degree n at x, in its family's own normalization but for the shifted Jacobi's: the eval_*
    functions' bodies."""
    comptime if BODY == ORTH_BODY_LEGENDRE:
        return sx_eval_legendre[True](n, x, form)
    elif BODY == ORTH_BODY_CHEBYT:
        return sx_eval_chebyt(n, x, form)
    elif BODY == ORTH_BODY_CHEBYU:
        return sx_eval_chebyu(n, x, form)
    elif BODY == ORTH_BODY_JACOBI:
        return sx_whole_jacobi(n, a, b, x, form)
    elif BODY == ORTH_BODY_GEGENBAUER:
        return sx_eval_gegenbauer[True](n, a, x)
    elif BODY == ORTH_BODY_LAGUERRE:
        return sx_eval_genlaguerre[True](n, a, x)
    else:
        comptime assert BODY == ORTH_BODY_HERMITE, "orthopoly/cells.mojo: unknown body"
        return sx_eval_hermite(n, x, form)


@always_inline
def orth_value_slope[BODY: Int](n: D64, a: D64, b: D64, form: D64, x: D64) -> D64:
    """The derivative in x of `orth_value`: another polynomial of the same kind, one degree lower."""
    if not dgt(n, D64_ZERO):
        return D64_ZERO
    var less = dsub(n, D64_ONE)
    comptime if BODY == ORTH_BODY_LEGENDRE:
        var scale = dadd(n, D64_ONE)
        if deq(form, D64_ZERO):
            scale = dmul(D64_HALF, scale)
        return dmul(scale, sx_whole_jacobi(less, D64_ONE, D64_ONE, x, form))
    elif BODY == ORTH_BODY_CHEBYT:
        var scale = dmul(D64_TWO, n) if deq(form, D64_TWO) else n
        return dmul(scale, sx_eval_chebyu(less, x, form))
    elif BODY == ORTH_BODY_CHEBYU:
        var scale = D64_TWO
        var at = x
        if deq(form, D64_ONE):
            scale = D64_ONE
            at = dmul(D64_HALF, x)
        elif deq(form, D64_TWO):
            scale = _FOUR
            at = dsub(dmul(D64_TWO, x), D64_ONE)
        return dmul(scale, sx_eval_gegenbauer[True](less, D64_TWO, at))
    elif BODY == ORTH_BODY_JACOBI:
        var scale = dadd(n, dadd(dadd(a, b), D64_ONE))
        if deq(form, D64_ZERO):
            scale = dmul(D64_HALF, scale)
        return dmul(scale, sx_whole_jacobi(less, dadd(a, D64_ONE), dadd(b, D64_ONE), x, form))
    elif BODY == ORTH_BODY_GEGENBAUER:
        return dmul(dmul(D64_TWO, a), sx_eval_gegenbauer[True](less, dadd(a, D64_ONE), x))
    elif BODY == ORTH_BODY_LAGUERRE:
        return dneg(sx_eval_genlaguerre[True](less, dadd(a, D64_ONE), x))
    else:
        comptime assert BODY == ORTH_BODY_HERMITE, "orthopoly/cells.mojo: unknown body"
        return dmul(dmul(form, n), sx_eval_hermite(less, x, form))


@always_inline
def _coefficient(p: TailsP, i: Int) -> D64:
    """Coefficient i, of x^(n - i)."""
    var n = _count(p, 0)
    var q0 = p[unsafe_offset=1]
    var q1 = p[unsafe_offset=2]
    var q2 = p[unsafe_offset=3]
    var q3 = p[unsafe_offset=4]
    var q4 = p[unsafe_offset=5]
    var above = D64_ZERO
    var here = D64_ONE
    var taken = _count(p, 7)
    for step in range(i):  # small-loop(the degrees between the leading coefficient and this one)
        var j = n - 1 - step
        var two = dmul(dmul(dmul(dfrom_int(j + 2), dfrom_int(j + 1)), q0), above)
        var one = dmul(dmul(dfrom_int(j + 1), dadd(q1, dmul(dfrom_int(j), q2))), here)
        var under = dmul(dfrom_int(n - j), dadd(q3, dmul(dfrom_int(n + j), q4)))
        above = here
        here = dsub(D64_ZERO, ddiv(dadd(two, one), under))
        # the two numbers carried stay within 2^-300 .. 2^300 (orthopoly/families.mojo `OrthScaled`)
        var size = dabs(here)
        if dlt(size, dabs(above)):
            size = dabs(above)
        if dgt(size, ORTH_PAST):
            here = dmul(here, ORTH_DOWN)
            above = dmul(above, ORTH_DOWN)
            taken += 1
        elif dlt(size, ORTH_UNDER) and dgt(size, D64_ZERO):
            here = dmul(here, ORTH_UP)
            above = dmul(above, ORTH_UP)
            taken -= 1
    return dadd(D64_ZERO, px_grown(dmul(here, p[unsafe_offset=6]), taken))


@always_inline
def _weight_at(p: TailsP, first: Int, x: D64) -> D64:
    """The weight function at x: eight numbers of `p` from `first` on."""
    var value = D64_ONE
    var e1 = p[unsafe_offset=first + 2]
    if not deq(e1, D64_ZERO):
        value = dpow(dadd(p[unsafe_offset=first], dmul(p[unsafe_offset=first + 1], x)), e1)
    var e2 = p[unsafe_offset=first + 5]
    if not deq(e2, D64_ZERO):
        value = dmul(value, dpow(dadd(p[unsafe_offset=first + 3], dmul(p[unsafe_offset=first + 4], x)), e2))
    var fall = _fall(p, first, x)
    if not deq(fall, D64_ZERO):
        value = dmul(value, dexp(dneg(fall)))
    return value


@always_inline
def _fall(p: TailsP, first: Int, x: D64) -> D64:
    """z1 x + z2 x^2, infinite at an infinite x."""
    var rate = p[unsafe_offset=first + 6]
    var second = p[unsafe_offset=first + 7]
    if not deq(second, D64_ZERO):
        rate = dadd(rate, dmul(second, x))
    elif deq(rate, D64_ZERO):
        return D64_ZERO
    return dmul(x, rate)


@always_inline
def _weight_slope(p: TailsP, x: D64) -> D64:
    """The derivative of the weight function at x, term by term (the rule of a product): no quotient by a factor that is 0 at an
    end of the interval."""
    var e1 = p[unsafe_offset=2]
    var e2 = p[unsafe_offset=5]
    var first = D64_ONE
    var second = D64_ONE
    var total = D64_ZERO
    if not deq(e1, D64_ZERO):
        var left = dadd(p[unsafe_offset=0], dmul(p[unsafe_offset=1], x))
        first = dpow(left, e1)
        total = dmul(dmul(e1, p[unsafe_offset=1]), dpow(left, dsub(e1, D64_ONE)))
    if not deq(e2, D64_ZERO):
        var right = dadd(p[unsafe_offset=3], dmul(p[unsafe_offset=4], x))
        second = dpow(right, e2)
        var turned = dmul(dmul(e2, p[unsafe_offset=4]), dpow(right, dsub(e2, D64_ONE)))
        # (a factor's slope of 0 is no slope: 0 times the infinity of the other factor at its end)
        total = dmul(turned, first) if deq(total, D64_ZERO) else dadd(dmul(total, second), dmul(turned, first))
    var z1 = p[unsafe_offset=6]
    var z2 = p[unsafe_offset=7]
    if deq(z1, D64_ZERO) and deq(z2, D64_ZERO):
        return total
    var fade = dexp(dneg(_fall(p, 0, x)))
    total = dmul(total, fade)
    var weight = dmul(dmul(first, second), fade)
    if not deq(weight, D64_ZERO):
        total = dsub(total, dmul(weight, dadd(z1, dmul(D64_TWO, dmul(z2, x)))))
    return total


@always_inline
def _power(x: D64, k: Int) -> D64:
    """x^k by its squares, k >= 0; 1 for k = 0."""
    var value = D64_ONE
    var square = x
    var left = k
    while left > 0:  # small-loop(the bits of a degree)
        if (left & 1) != 0:
            value = dmul(value, square)
        left >>= 1
        if left > 0:
            square = dmul(square, square)
    return value


@always_inline
def _convolved(i: Int, na: Int, nb: Int, a: TailsP, b: TailsP) -> D64:
    """Coefficient i of the product: a's index ascending."""
    var total = D64_ZERO
    for j in range(max(0, i - nb + 1), min(i, na - 1) + 1):  # small-loop(the shorter polynomial's coefficients)
        total = dadd(total, dmul(a[unsafe_offset=j], b[unsafe_offset=i - j]))
    return total


@fieldwise_init
struct RootLook(ImplicitlyCopyable, Movable):
    """What the polynomial is at a point: inside the unit circle its value and slope there; outside, those of the reversed
    polynomial at `at` = 1 / z. `size` bounds the evaluation's rounding, in units of it."""
    var value: Z64
    var slope: Z64
    var size: D64
    var at: Z64
    var inside: Bool


@always_inline
def _look(a: TailsP, m: Int, z: Z64) -> RootLook:
    var inside = dle(z_size(z), D64_ONE)
    var at = z
    if not inside:
        at = z_div(z_of(D64_ONE), z)
    var value = z_of(a[unsafe_offset=0 if inside else m])
    var slope = z_of(D64_ZERO)
    var reach = z_size(at)
    var size = z_size(value)
    for j in range(1, m + 1):  # small-loop(the polynomial's coefficients)
        var c = a[unsafe_offset=j if inside else m - j]
        slope = z_add(z_mul(slope, at), value)
        value = z_mul(value, at)
        value = Z64(dadd(value[0], c), value[1])
        size = dadd(dmul(size, reach), z_size(value))
    return RootLook(value, slope, size, at, inside)


@always_inline
def _root_open(n: Int, a: TailsP, dst: TailsP, work: TailsP):
    """The first and the last coefficient that is not 0 (one past it) and 1 where one between them is not finite, into dst; and into
    `work`, 5 n words, where the roots' search starts, three words a root (its parts, 0): D. A. Bini's circles (1996). The upper hull
    of the points (j, log |the coefficient of x^j|) has an edge for each group of roots of like size: as many as it is long, on the
    circle of its slope. The hull is a chain over one polynomial's coefficients: one unit's work."""
    var first = 0
    while first < n and deq(a[unsafe_offset=first], D64_ZERO):  # small-loop(the leading zeros)
        first += 1
    var last = n
    while last > first and deq(a[unsafe_offset=last - 1], D64_ZERO):  # small-loop(the roots at 0)
        last -= 1
    var bad = False
    for k in range(first, last):  # small-loop(one polynomial's coefficients)
        bad = bad or (a[unsafe_offset=k] & _EXPONENT) == _EXPONENT
    dst[unsafe_offset=0] = dfrom_int(first)
    dst[unsafe_offset=1] = dfrom_int(last)
    dst[unsafe_offset=2] = D64_ONE if bad else D64_ZERO
    var m = last - first - 1
    if bad or m < 1:
        return
    var logs = work.unsafe_offset(3 * n)
    var hull = logs.unsafe_offset(n)
    var held = 0
    for j in range(m + 1):  # small-loop(one polynomial's coefficients)
        var size = dabs(a[unsafe_offset=last - 1 - j])
        if deq(size, D64_ZERO):
            continue
        var high = dlog(size)
        logs[unsafe_offset=j] = high
        while held > 1:  # small-loop(the points this one hides: each leaves once)
            var u = dto_int(hull[unsafe_offset=held - 2])
            var v = dto_int(hull[unsafe_offset=held - 1])
            var low = logs[unsafe_offset=u]
            if dgt(dmul(dsub(logs[unsafe_offset=v], low), dfrom_int(j - u)), dmul(dsub(high, low), dfrom_int(v - u))):
                break
            held -= 1
        hull[unsafe_offset=held] = dfrom_int(j)
        held += 1
    var made = 0
    for e in range(1, held):  # small-loop(the hull's edges)
        var u = dto_int(hull[unsafe_offset=e - 1])
        var v = dto_int(hull[unsafe_offset=e])
        var count = dfrom_int(v - u)
        var radius = dexp(ddiv(dsub(logs[unsafe_offset=u], logs[unsafe_offset=v]), count))
        for t in range(v - u):  # small-loop(the roots of one edge)
            # turns of pi: spread around the circle, no two edges alike, none on the real axis (0.2227 past it)
            var turn = dadd(ddiv(dfrom_int(2 * t), count), ddiv(dfrom_int(2 * e), dfrom_int(m)))
            turn = dadd(turn, ddiv(dfrom_int(2227), dfrom_int(10000)))
            work[unsafe_offset=3 * made] = dmul(radius, dcospi(turn))
            work[unsafe_offset=3 * made + 1] = dmul(radius, dsinpi(turn))
            work[unsafe_offset=3 * made + 2] = D64_ZERO
            made += 1


@always_inline
def _root_placed[PAIRS: Bool](r: Int, m: Int, zeros: Int, a: TailsP, dst: TailsP):
    """Root r of all, those at 0 first and then the m of `a` (two words each), at its place in numpy's sort_complex order: by the real
    part, then the imaginary one, then r."""
    var x = D64_ZERO
    var y = D64_ZERO
    if r >= zeros:
        x = a[unsafe_offset=2 * (r - zeros)]
        y = a[unsafe_offset=2 * (r - zeros) + 1]
    var place = 0
    for j in range(m + zeros):  # small-loop(the other roots)
        var u = D64_ZERO
        var v = D64_ZERO
        if j >= zeros:
            u = a[unsafe_offset=2 * (j - zeros)]
            v = a[unsafe_offset=2 * (j - zeros) + 1]
        if dlt(u, x) or (deq(u, x) and (dlt(v, y) or (deq(v, y) and j < r))):
            place += 1
    comptime if PAIRS:
        dst[unsafe_offset=2 * place] = dcanon(x)
        dst[unsafe_offset=2 * place + 1] = dcanon(y)
    else:
        dst[unsafe_offset=place] = dcanon(x)


@always_inline
def _root_step(r: Int, m: Int, a: TailsP, roots: TailsP, dst: TailsP):
    """Root r after one step, three words: its parts and 1 where it is done."""
    var z = Z64(roots[unsafe_offset=3 * r], roots[unsafe_offset=3 * r + 1])
    var done = roots[unsafe_offset=3 * r + 2]
    if deq(done, D64_ZERO):
        var seen = _look(a, m, z)
        if dle(z_size(seen.value), dmul(_TINY, seen.size)):
            done = D64_ONE
        else:
            var pull = z_div(seen.slope, seen.value)  # p' / p
            if not seen.inside:
                pull = z_mul(seen.at, z_sub(z_of(dfrom_int(m)), z_mul(seen.at, pull)))
            for j in range(m):  # small-loop(the other roots)
                if j != r:
                    var gap = z_sub(z, Z64(roots[unsafe_offset=3 * j], roots[unsafe_offset=3 * j + 1]))
                    if not deq(z_size(gap), D64_ZERO):
                        pull = z_sub(pull, z_div(z_of(D64_ONE), gap))
            if deq(z_size(pull), D64_ZERO):  # (a stationary point: a step off it)
                z = z_times(z, _NUDGE)
            else:
                var move = z_div(z_of(D64_ONE), pull)
                z = z_sub(z, move)
                if dle(z_size(move), dmul(_STILL, z_size(z))):
                    done = D64_ONE
    dst[unsafe_offset=3 * r] = z[0]
    dst[unsafe_offset=3 * r + 1] = z[1]
    dst[unsafe_offset=3 * r + 2] = done


@always_inline
def _root_settled(r: Int, m: Int, a: TailsP, roots: TailsP, dst: TailsP):
    """Root r's parts; a root whose real part alone is one to the evaluation's rounding is real. Two roots that are conjugates to
    2^-40 of their size become exact ones, each the mean of itself and the other's conjugate (the coefficients are real), so
    that the last digit of the real parts does not choose their order."""
    var z = Z64(roots[unsafe_offset=3 * r], roots[unsafe_offset=3 * r + 1])
    var turned = Z64(z[0], dneg(z[1]))
    var near = dmul(_PAIRED, z_size(z))
    var other = turned
    for j in range(m):  # small-loop(the other roots)
        if j != r:
            var w = Z64(roots[unsafe_offset=3 * j], roots[unsafe_offset=3 * j + 1])
            var gap = z_size(z_sub(w, turned))
            if dle(gap, near):
                near = gap
                other = w
    z = Z64(dmul(D64_HALF, dadd(z[0], other[0])), dmul(D64_HALF, dsub(z[1], other[1])))
    if not deq(z[1], D64_ZERO):
        var seen = _look(a, m, z_of(z[0]))
        if dle(z_size(seen.value), dmul(_SMALL, seen.size)):
            z = z_of(z[0])
    dst[unsafe_offset=2 * r] = dadd(D64_ZERO, z[0])
    dst[unsafe_offset=2 * r + 1] = dadd(D64_ZERO, z[1])


@always_inline
def _divided(nb: Int, count: Int, a: TailsP, b: TailsP, q: TailsP):
    """The quotient's `count` coefficients, each less what the ones before it took."""
    for i in range(count):  # small-loop(the quotient's coefficients: a chain, module note)
        var left = a[unsafe_offset=i]
        for j in range(max(0, i - nb + 1), i):  # small-loop(the divisor's coefficients)
            left = dsub(left, dmul(q[unsafe_offset=j], b[unsafe_offset=i - j]))
        q[unsafe_offset=i] = dadd(D64_ZERO, ddiv(left, b[unsafe_offset=0]))


@always_inline
def _behind(a: TailsP, at: Int) -> D64:
    """a[at], 0 before its first place."""
    return a[unsafe_offset=at] if at >= 0 else D64_ZERO


@always_inline
def _root_pull[PAIRS: Bool](r: Int, n: Int, a: TailsP, roots: TailsP, grad: TailsP, dst: TailsP):
    """Root r's five words (module note), of a polynomial of degree n >= 1."""
    var z: Z64
    var g: Z64
    comptime if PAIRS:
        z = Z64(roots[unsafe_offset=2 * r], roots[unsafe_offset=2 * r + 1])
        g = Z64(grad[unsafe_offset=2 * r], dneg(grad[unsafe_offset=2 * r + 1]))
    else:
        z = z_of(roots[unsafe_offset=r])
        g = z_of(grad[unsafe_offset=r])
    var inside = dle(z_size(z), D64_ONE)
    var at = z
    if not inside:
        at = z_div(z_of(D64_ONE), z)
    var reach = z_size(at)
    var slope = z_of(D64_ZERO)
    var size = D64_ZERO
    for j in range(n):  # small-loop(the coefficients)
        var i = j if inside else n - 1 - j
        var term = dmul(dfrom_int(n - i), a[unsafe_offset=i])
        slope = z_mul(slope, at)
        slope = Z64(dadd(slope[0], term), slope[1])
        size = dadd(dmul(size, reach), dabs(term))
    var state = D64_ZERO if inside else D64_ONE
    var pull = z_of(D64_ZERO)
    if dle(z_size(slope), dmul(dmul(dfrom_int(n), _MEETING), size)):
        state = D64_TWO
    else:
        pull = z_div(g, slope)
    var first = OC_PULL_WORDS * r
    dst[unsafe_offset=first] = at[0]
    dst[unsafe_offset=first + 1] = at[1]
    dst[unsafe_offset=first + 2] = pull[0]
    dst[unsafe_offset=first + 3] = pull[1]
    dst[unsafe_offset=first + 4] = state


@always_inline
def _root_moment(row: Int, n: Int, w: TailsP) -> D64:
    """- Re(conj(G) z^(n - row) / p'(z)) of the root whose five words begin at w."""
    var at = Z64(w[unsafe_offset=0], w[unsafe_offset=1])
    var pull = Z64(w[unsafe_offset=2], w[unsafe_offset=3])
    var left = n - row
    if not deq(w[unsafe_offset=4], D64_ZERO):  # z^(n - row) / z^(n - 1) as a power of 1 / z
        left = row - 1
        if left < 0:
            return dneg(z_div(pull, at)[0])
    var value = pull
    var square = at
    while left > 0:  # small-loop(the bits of a degree)
        if (left & 1) != 0:
            value = z_mul(value, square)
        left >>= 1
        if left > 0:
            square = z_mul(square, square)
    return dneg(value[0])


@always_inline
def orth_cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of the step CELL (module note and the table of the steps)."""
    comptime if CELL == OC_COEFFICIENT:
        d0[unsafe_offset=i] = _coefficient(p, i)
    elif CELL == OC_NODE:
        var node = orth_rule_node[KIND](_count(p, 0), i, p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3])
        d0[unsafe_offset=i] = node[0]
        d1[unsafe_offset=3 * i] = node[0]
        d1[unsafe_offset=3 * i + 1] = node[1]
        d1[unsafe_offset=3 * i + 2] = dcanon(ddiv(node[1], _weight_at(p, 4, node[0])))
    elif CELL == OC_VALUE:
        var y = orth_value[KIND](p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=i])
        d0[unsafe_offset=i] = dcanon(dmul(y, p[unsafe_offset=4]))
    elif CELL == OC_VALUE_SLOPE:
        var y = orth_value_slope[KIND](
            p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2], p[unsafe_offset=3], a[unsafe_offset=i])
        d0[unsafe_offset=i] = dcanon(dmul(c[unsafe_offset=i], dmul(y, p[unsafe_offset=4])))
    elif CELL == OC_HORNER or CELL == OC_HORNER_SLOPE:
        var x = a[unsafe_offset=i]
        var value = b[unsafe_offset=0]
        var slope = D64_ZERO
        for j in range(1, _count(p, 0)):  # small-loop(the coefficients)
            comptime if CELL == OC_HORNER_SLOPE:
                slope = dadd(dmul(slope, x), value)
            value = dadd(dmul(value, x), b[unsafe_offset=j])
        comptime if CELL == OC_HORNER_SLOPE:
            d0[unsafe_offset=i] = dcanon(dmul(c[unsafe_offset=i], slope))
        else:
            d0[unsafe_offset=i] = dcanon(value)
    elif CELL == OC_BLEND:
        var na = _count(p, 0)
        var nb = _count(p, 1)
        var n = max(na, nb)
        var value = D64_ZERO
        if i >= n - na:
            value = dmul(p[unsafe_offset=2], a[unsafe_offset=i - (n - na)])
        if i >= n - nb:
            value = dadd(value, dmul(p[unsafe_offset=3], b[unsafe_offset=i - (n - nb)]))
        d0[unsafe_offset=i] = dcanon(dadd(D64_ZERO, value))
    elif CELL == OC_PRODUCT:
        comptime if KIND == 0:
            d0[unsafe_offset=i] = dcanon(_convolved(i, _count(p, 0), _count(p, 1), a, b))
        else:
            var na = _count(p, 0)
            var nb = _count(p, 1)
            var row = i // (na + nb - 1)
            d0[unsafe_offset=i] = dcanon(_convolved(i - row * (na + nb - 1), na, nb, a.unsafe_offset(row * na),
                                                    b.unsafe_offset(row * _count(p, 2))))
    elif CELL == OC_DIVIDED:
        var under = b[unsafe_offset=0]
        comptime if KIND != 0:
            under = b[unsafe_offset=(i // _count(p, 0)) * _count(p, 1)]
        d0[unsafe_offset=i] = dcanon(ddiv(a[unsafe_offset=i], under))
    elif CELL == OC_DERIVATIVE:
        var power = _count(p, 0) - 1 - i
        var value = a[unsafe_offset=i]
        for t in range(_count(p, 1)):  # small-loop(the order of the derivative)
            value = dmul(value, dfrom_int(power - t))
        d0[unsafe_offset=i] = dcanon(value)
    elif CELL == OC_INTEGRAL:
        var n = _count(p, 0)
        var order = _count(p, 1)
        var given = _count(p, 2)
        var value = D64_ZERO
        if i < n:
            value = a[unsafe_offset=i]
            for t in range(order):  # small-loop(the order of the integral)
                value = ddiv(value, dfrom_int(n - i + t))
        elif given > 0:
            value = b[unsafe_offset=i - n if given > 1 else 0]
            for t in range(1, order - (i - n)):  # small-loop(the integrals taken after this constant came in)
                value = ddiv(value, dfrom_int(t))
        d0[unsafe_offset=i] = dcanon(value)
    elif CELL == OC_QUOTIENT:
        var count = _count(p, 2)
        _divided(_count(p, 1), count, a.unsafe_offset(i * _count(p, 0)), b.unsafe_offset(i * _count(p, 4)),
                 d0.unsafe_offset(i * count))
    elif CELL == OC_REMAINDER:
        var nb = _count(p, 1)
        var count = _count(p, 2)
        var row = i // _count(p, 3)
        var at = count + i - row * _count(p, 3)
        var left = a[unsafe_offset=row * _count(p, 0) + at]
        var under = b.unsafe_offset(row * _count(p, 4))
        var whole = c.unsafe_offset(row * count)
        for j in range(max(0, at - nb + 1), count):  # small-loop(the divisor's coefficients)
            left = dsub(left, dmul(whole[unsafe_offset=j], under[unsafe_offset=at - j]))
        d0[unsafe_offset=i] = dcanon(dadd(D64_ZERO, left))
    elif CELL == OC_LEAF:  # x - root, or 1 as a polynomial of degree 1 past the last root
        var real = i < _count(p, 0)
        d0[unsafe_offset=2 * i] = D64_ONE if real else D64_ZERO
        d0[unsafe_offset=2 * i + 1] = dsub(D64_ZERO, a[unsafe_offset=i]) if real else D64_ONE
    elif CELL == OC_JOIN:
        var degree = _count(p, 0)
        var wide = 2 * degree + 1
        var pair = i // wide
        var first = a.unsafe_offset(2 * pair * (degree + 1))
        d0[unsafe_offset=i] = _convolved(i - pair * wide, degree + 1, degree + 1, first, first.unsafe_offset(degree + 1))
    elif CELL == OC_MOMENT:
        var runs = _count(p, 2)
        var row = i // runs
        var first = (i - row * runs) * OC_RUN
        var power = _count(p, 0) - 1 - row
        var total = D64_ZERO
        for t in range(first, min(first + OC_RUN, _count(p, 1))):  # small-loop(one run of the points)
            total = dadd(total, dmul(c[unsafe_offset=t], _power(a[unsafe_offset=t], power)))
        d0[unsafe_offset=i] = dcanon(total)
    elif CELL == OC_FOLD:
        var wide = _count(p, 0)
        var narrow = _count(p, 1)
        var row = i // narrow
        var first = (i - row * narrow) * OC_RUN
        var total = D64_ZERO
        for t in range(first, min(first + OC_RUN, wide)):  # small-loop(one run of the sums)
            total = dadd(total, a[unsafe_offset=row * wide + t])
        d0[unsafe_offset=i] = dcanon(total)
    elif CELL == OC_ROOT_STEP:
        _root_step(i, _count(p, 0), a, b, d0)
    elif CELL == OC_WEIGHT:
        comptime if KIND == 0:
            d0[unsafe_offset=i] = dcanon(_weight_at(p, 0, a[unsafe_offset=i]))
        else:
            d0[unsafe_offset=i] = dcanon(_weight_slope(p, a[unsafe_offset=i]))
    elif CELL == OC_PICK:
        d0[unsafe_offset=i] = dcanon(_behind(a, _count(p, 0)))
    elif CELL == OC_RISING:
        d0[unsafe_offset=i] = dcanon(_behind(a, _count(p, 0) - 1 - i))
    elif CELL == OC_COMPOSE:
        var narrow = _count(p, 0)
        var power = _count(p, 1)
        var wide = _count(p, 2)
        var pair = i // wide
        var t = i - pair * wide + _count(p, 3)
        var low = a.unsafe_offset(2 * pair * narrow)
        var value = _convolved(t, narrow, power, low.unsafe_offset(narrow), b)
        if t >= power - 1:
            value = dadd(value, low[unsafe_offset=t - (power - 1)])
        d0[unsafe_offset=i] = dcanon(value)
    elif CELL == OC_UNCOMPOSE:
        var narrow = _count(p, 0)
        var power = _count(p, 1)
        var pair = i // (2 * narrow)
        var t = i - pair * 2 * narrow
        var first = pair * (narrow + power - 1) - _count(p, 2)
        var value = D64_ZERO
        if t < narrow:
            value = _behind(a, first + power - 1 + t)
        else:
            for s in range(power):  # small-loop(the coefficients of a power of the inner polynomial)
                value = dadd(value, dmul(_behind(a, first + t - narrow + s), b[unsafe_offset=s]))
        d0[unsafe_offset=i] = dcanon(value)
    elif CELL == OC_ROOT_OPEN:
        _root_open(_count(p, 0), a, d0, d1)
    elif CELL == OC_ROOT_SAID:
        var found = D64_ZERO
        for r in range(_count(p, 0)):  # small-loop(the roots of one polynomial)
            comptime if KIND == 0:
                found = D64_ONE if deq(a[unsafe_offset=3 * r + 2], D64_ZERO) else found
            else:
                found = found if deq(a[unsafe_offset=2 * r + 1], D64_ZERO) else D64_ONE
        d0[unsafe_offset=0] = found
    elif CELL == OC_ROOT_PLACE:
        _root_placed[KIND != 0](i, _count(p, 0), _count(p, 1), a, d0)
    elif CELL == OC_ROOT_PULL:
        _root_pull[KIND != 0](i, _count(p, 0) - 1, a, b, c, d0)
    elif CELL == OC_ROOT_MOMENT:
        var runs = _count(p, 2)
        var row = i // runs
        var first = (i - row * runs) * OC_RUN
        var total = D64_ZERO
        for t in range(first, min(first + OC_RUN, _count(p, 1))):  # small-loop(one run of the roots)
            total = dadd(total, _root_moment(row, _count(p, 0) - 1, a.unsafe_offset(OC_PULL_WORDS * t)))
        d0[unsafe_offset=i] = dcanon(total)
    else:
        comptime assert CELL == OC_ROOT_SETTLE, "orthopoly/cells.mojo: unknown step"
        _root_settled(i, _count(p, 0), a, b, d0)


struct OrthCells(CellBody):
    """`orth_cell` as the body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        orth_cell[CELL, KIND](i, p, a, b, c, d0, d1)
