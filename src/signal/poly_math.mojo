# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Polynomials of a filter's coefficients on the host (lane w752, 2026-12-23): highest power first, as numpy's, complex
float64 (signal/sig_math.mojo C64: every product pinned, so every machine makes the same words). They serve the filter
representations and the partial fractions of signal/filter_forms.mojo; a polynomial here has a few dozen coefficients,
never a signal's samples. The product of a root table is signal/design_words.mojo `poly_build`, called here.

THE ROOTS (`poly_roots`). numpy takes the eigenvalues of the companion matrix; here Laguerre's method finds one root at a
time, from zero, of the polynomial divided by the roots before it, and then steps on the whole polynomial, so an earlier
root's error does not reach a later one. A real polynomial stays real: a complex root is taken with its conjugate, the
two exactly conjugate, and divided out as one real quadratic. The roots come in the order of numpy's `sort_complex`
(real part, then imaginary part); numpy's own order is its eigenvalue routine's. A root of multiplicity m is found to
about the m-th root of float64's precision, as numpy's.

No state."""
from signal.design_words import DW, poly_build
from signal.sig_math import (
    C64, c64_abs, c64_add, c64_conj, c64_div, c64_mul, c64_neg, c64_sqrt, c64_sub, m64,
)
from core.d64_words import dv, dw

comptime POLY_ZERO = C64(Float64(0), Float64(0))
comptime POLY_ONE = C64(Float64(1), Float64(0))
comptime _EPS = Float64(2.220446049250313e-16)


@always_inline
def c64_scale(a: C64, s: Float64) -> C64:
    return C64(m64(a.re, s), m64(a.im, s))


@always_inline
def c64_is_zero(a: C64) -> Bool:
    return a.re == 0.0 and a.im == 0.0


def poly_real(values: List[Float64]) -> List[C64]:
    """Real coefficients as complex ones."""
    var p = List[C64](capacity=len(values))
    for i in range(len(values)):  # small-loop(the coefficients)
        p.append(C64(values[i], Float64(0)))
    return p^


def poly_is_real(p: List[C64]) -> Bool:
    for i in range(len(p)):  # small-loop(the coefficients)
        if p[i].im != 0.0:
            return False
    return True


def poly_trim_front(p: List[C64]) -> List[C64]:
    """The coefficients without their leading zeros (none are left of a zero polynomial)."""
    var start = 0
    while start < len(p) and c64_is_zero(p[start]):  # small-loop(the coefficients)
        start += 1
    var kept = List[C64](capacity=len(p) - start)
    for i in range(start, len(p)):  # small-loop(the coefficients)
        kept.append(p[i])
    return kept^


def poly_reversed(p: List[C64]) -> List[C64]:
    var r = List[C64](capacity=len(p))
    for i in range(len(p)):  # small-loop(the coefficients)
        r.append(p[len(p) - 1 - i])
    return r^


def poly_eval(p: List[C64], x: C64) -> C64:
    """Horner's rule."""
    var v = POLY_ZERO
    for i in range(len(p)):  # small-loop(the coefficients)
        v = c64_add(c64_mul(v, x), p[i])
    return v


def poly_mul(a: List[C64], b: List[C64]) -> List[C64]:
    """a b; each coefficient summed with a's index ascending."""
    if len(a) == 0 or len(b) == 0:
        return List[C64]()
    var p = List[C64](length=len(a) + len(b) - 1, fill=POLY_ZERO)
    for i in range(len(a)):  # small-loop(a's coefficients)
        for j in range(len(b)):  # small-loop(b's coefficients)
            p[i + j] = c64_add(p[i + j], c64_mul(a[i], b[j]))
    return p^


def poly_add(a: List[C64], b: List[C64]) -> List[C64]:
    var n = max(len(a), len(b))
    var p = List[C64](length=n, fill=POLY_ZERO)
    for i in range(len(a)):  # small-loop(a's coefficients)
        p[n - len(a) + i] = a[i]
    for i in range(len(b)):  # small-loop(b's coefficients)
        p[n - len(b) + i] = c64_add(p[n - len(b) + i], b[i])
    return p^


def poly_divide(num: List[C64], den: List[C64], mut rest: List[C64]) -> List[C64]:
    """numpy.polydiv: the quotient, and `rest` of len(den) - 1 coefficients (or num's own, when it is shorter); den's
    first coefficient is not zero."""
    var d = len(den)
    if len(num) < d:
        rest = num.copy()
        var zero = List[C64]()
        zero.append(POLY_ZERO)
        return zero^
    var work = num.copy()
    var steps = len(num) - d + 1
    var q = List[C64](capacity=steps)
    for i in range(steps):  # small-loop(the quotient's coefficients)
        var c = c64_div(work[i], den[0])
        q.append(c)
        for j in range(1, d):  # small-loop(the divisor's coefficients)
            work[i + j] = c64_sub(work[i + j], c64_mul(c, den[j]))
    var left = List[C64](capacity=d - 1)
    for i in range(steps, len(num)):  # small-loop(the remainder's coefficients)
        left.append(work[i])
    rest = left^
    return q^


def poly_from_roots(roots: List[C64]) -> List[C64]:
    """The monic polynomial of the roots (`poly_build`)."""
    var n = len(roots)
    var words = List[UInt64](length=2 * max(n, 1), fill=0)
    for i in range(n):  # small-loop(the roots)
        words[2 * i] = dw(roots[i].re)
        words[2 * i + 1] = dw(roots[i].im)
    var made = List[UInt64](length=2 * (n + 1), fill=0)
    poly_build(DW(unsafe_from_address=Int(words.unsafe_ptr())), n, DW(unsafe_from_address=Int(made.unsafe_ptr())))
    _ = len(words)  # read through its pointer above
    var p = List[C64](capacity=n + 1)
    for i in range(n + 1):  # small-loop(the coefficients)
        p.append(C64(dv(made[2 * i]), dv(made[2 * i + 1])))
    return p^


def _laguerre(p: List[C64], start: C64, steps: Int) -> C64:
    """Laguerre's method on p (degree at least 1) from `start`, until a step or the value is below rounding."""
    var degree = len(p) - 1
    var n = Float64(degree)
    var x = start
    for step in range(steps):  # small-loop(at most `steps` corrections; a few in practice)
        var v = p[0]
        var d = POLY_ZERO
        var f = POLY_ZERO
        var bound = c64_abs(v)
        var size = c64_abs(x)
        for i in range(1, degree + 1):  # small-loop(the coefficients)
            f = c64_add(c64_mul(x, f), d)
            d = c64_add(c64_mul(x, d), v)
            v = c64_add(c64_mul(x, v), p[i])
            bound = m64(size, bound) + c64_abs(v)
        if c64_abs(v) <= m64(bound, _EPS):
            return x
        var g = c64_div(d, v)
        var g2 = c64_mul(g, g)
        var h = c64_sub(g2, c64_scale(c64_div(f, v), 2.0))
        var root = c64_sqrt(c64_scale(c64_sub(c64_scale(h, n), g2), n - 1.0))
        var up = c64_add(g, root)
        var down = c64_sub(g, root)
        var pick = up if c64_abs(up) >= c64_abs(down) else down
        var move: C64
        if c64_abs(pick) > 0.0:
            move = c64_div(C64(n, Float64(0)), pick)
        else:
            # a stationary point: a step off it, around the circle of the root's size
            move = C64(m64(1.0 + size, 0.5403023058681398), m64(1.0 + size, 0.8414709848078965))
        # every tenth step is cut, which breaks a cycle
        if step % 10 == 9:
            move = c64_scale(move, 0.38)
        var next = c64_sub(x, move)
        if next.re == x.re and next.im == x.im:
            return x
        x = next
    return x


def _before(a: C64, b: C64) -> Bool:
    return a.re < b.re or (a.re == b.re and a.im < b.im)


def poly_roots(given: List[C64]) raises -> List[C64]:
    """The roots of the polynomial (module note), leading zeros left out, as numpy.roots."""
    var p = poly_trim_front(given)
    var roots = List[C64]()
    while len(p) > 0 and c64_is_zero(p[len(p) - 1]):  # small-loop(the roots at zero)
        _ = p.pop()
        roots.append(POLY_ZERO)
    if len(p) == 0:
        return List[C64]()
    for i in range(len(p)):  # small-loop(the coefficients)
        var total = p[i].re + p[i].im
        if total - total != 0.0:
            raise Error("LinAlgError: Array must not contain infs or NaNs")
    var is_real = poly_is_real(p)
    var left = p.copy()
    while len(left) > 1:  # small-loop(the roots)
        var x: C64
        if len(left) == 2:
            x = c64_neg(c64_div(left[1], left[0]))
        else:
            x = _laguerre(left, POLY_ZERO, 200)
        x = _laguerre(p, x, 20)
        var linear = List[C64]()
        linear.append(POLY_ONE)
        var rest = List[C64]()
        if is_real and (len(left) == 2 or abs(x.im) <= m64(m64(8.0, _EPS), c64_abs(x))):
            x = C64(x.re, Float64(0))
            roots.append(x)
            linear.append(c64_neg(x))
            left = poly_divide(left, linear, rest)
        elif is_real:
            roots.append(x)
            roots.append(c64_conj(x))
            linear.append(C64(-2.0 * x.re, Float64(0)))
            linear.append(C64(m64(x.re, x.re) + m64(x.im, x.im), Float64(0)))
            left = poly_divide(left, linear, rest)
        else:
            roots.append(x)
            linear.append(c64_neg(x))
            left = poly_divide(left, linear, rest)
    # insertion sort: a filter has a few dozen roots
    for i in range(1, len(roots)):  # small-loop(the roots)
        var x = roots[i]
        var j = i - 1
        while j >= 0 and _before(x, roots[j]):  # small-loop(the roots before it)
            roots[j + 1] = roots[j]
            j -= 1
        roots[j + 1] = x
    return roots^
