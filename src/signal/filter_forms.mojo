# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The forms of a filter and the partial fractions of a transfer function, on the host (lane w752, 2026-12-23):
scipy.signal 1.18.1's normalize, tf2zpk, sos2zpk, tf2ss, ss2tf, unique_roots, residue, residuez, invres, invresz and
lfiltic. A few dozen float64 numbers of the filter, never a signal: host code under either device word, every product
pinned, the same words on every machine. The polynomials are signal/poly_math.mojo's.

A CHARACTERISTIC POLYNOMIAL (`char_poly`, ss2tf's det(s I - A)) is read off the matrix brought to Hessenberg form by
elimination with the largest pivot, by the recurrence of its leading blocks; numpy multiplies out the eigenvalues. A
controller canonical form, tf2ss's, is Hessenberg already, so its coefficients come back exactly.

No state."""
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_C128, FnArray, fn_numbers, fn_shape_text
from signal.poly_math import (
    POLY_ONE, POLY_ZERO, c64_is_zero, poly_add, poly_divide, poly_mul, poly_real, poly_reversed,
    poly_roots, poly_trim_front,
)
from signal.sig_math import C64, c64_abs, c64_add, c64_div, c64_mul, c64_neg, c64_sub, m64

#: what a group of equal roots is replaced by
comptime REDUCE_MIN = 0
comptime REDUCE_MAX = 1
comptime REDUCE_MEAN = 2


# ---------------------------------------------------------------- normalize


def real_parts(values: List[C64]) -> List[Float64]:
    """The real parts, of numbers whose imaginary parts are 0."""
    var v = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a filter's numbers)
        v.append(values[i].re)
    return v^


@always_inline
def _over(v: C64, lead: C64) -> C64:
    """v / lead, one division a part where lead is real: a real filter's words are those of real arithmetic."""
    if lead.im == 0.0:
        return C64(v.re / lead.re, v.im / lead.re)
    return c64_div(v, lead)


@always_inline
def _size(v: C64) -> Float64:
    return abs(v.re) if v.im == 0.0 else c64_abs(v)


struct ComplexNormal(Movable):
    """scipy's normalize: `rows` numerators of `cols` coefficients, one a row, over a denominator of leading one. The one body,
    for real coefficients and complex ones."""
    var num: List[C64]
    var rows: Int
    var cols: Int
    var den: List[C64]
    var bad: Bool

    def __init__(out self, b: List[C64], rows: Int, cols: Int, a: List[C64], own: Bool = False) raises:
        """own: a numerator that a change of form made, whose leading coefficients are 0 to 1e-14 of its largest where that is
        below 1 (lane w834): a fast sampling's lies below SciPy's 1e-14 whole, and all of it but its last number was dropped."""
        self.num = List[C64]()
        self.rows = rows
        self.cols = cols
        self.den = List[C64]()
        self.bad = False
        var start = 0
        while start < len(a) and c64_is_zero(a[start]):  # small-loop(the denominator's coefficients)
            start += 1
        if start == len(a):
            raise Error("ValueError: Denominator must have at least on nonzero element.")
        var lead = a[start]
        for i in range(start, len(a)):  # small-loop(the denominator's coefficients)
            self.den.append(_over(a[i], lead))
        # the numerator's leading columns that are zero to 1e-14, all but the last one
        var drop = 0
        var small = True
        var least = Float64(1e-14)
        if own:
            var most = Float64(0)
            for i in range(len(b)):  # small-loop(the numerator's coefficients)
                most = max(most, _size(_over(b[i], lead)))
            least = m64(least, min(most, Float64(1)))
        while drop < cols and small:  # small-loop(the numerator's columns)
            for r in range(rows):  # small-loop(the outputs)
                if not (_size(_over(b[r * cols + drop], lead)) <= least):
                    small = False
            if small:
                drop += 1
        self.bad = drop > 0
        if drop == cols and cols > 0:
            drop -= 1
        self.cols = cols - drop
        for r in range(rows):  # small-loop(the outputs)
            for j in range(drop, cols):  # small-loop(the numerator's coefficients)
                self.num.append(_over(b[r * cols + j], lead))


struct Normal(Movable):
    """`ComplexNormal` of real coefficients (own: as there)."""
    var num: List[Float64]
    var rows: Int
    var cols: Int
    var den: List[Float64]
    var bad: Bool

    def __init__(out self, b: List[Float64], rows: Int, cols: Int, a: List[Float64], own: Bool = False) raises:
        var n = ComplexNormal(poly_real(b), rows, cols, poly_real(a), own)
        self.num = real_parts(n.num)
        self.rows = rows
        self.cols = n.cols
        self.den = real_parts(n.den)
        self.bad = n.bad


comptime BAD_COEFFICIENTS = "Badly conditioned filter coefficients (numerator): the results may be meaningless"


# ---------------------------------------------------------------- zeros, poles and gain


struct RootForm(Movable):
    """A transfer function's zeros and poles, and its gain (k_im: its imaginary part, 0 for real coefficients)."""
    var z: List[C64]
    var p: List[C64]
    var k: Float64
    var k_im: Float64
    var bad: Bool

    def __init__(out self):
        self.z = List[C64]()
        self.p = List[C64]()
        self.k = Float64(1)
        self.k_im = Float64(0)
        self.bad = False


def complex_tf_roots(b: List[C64], a: List[C64], own: Bool = False) raises -> RootForm:
    """tf2zpk of one numerator, real or complex (own: `ComplexNormal`'s)."""
    var n = ComplexNormal(b, 1, len(b), a, own)
    var f = RootForm()
    f.bad = n.bad
    var gain = n.num[0] if len(n.num) > 0 else POLY_ZERO
    f.k = gain.re
    f.k_im = gain.im
    f.z = poly_roots(n.num)
    f.p = poly_roots(n.den)
    return f^


def tf_roots(b: List[Float64], a: List[Float64], own: Bool = False) raises -> RootForm:
    """`complex_tf_roots` of real coefficients."""
    return complex_tf_roots(poly_real(b), poly_real(a), own)


def sos_roots(sos: List[Float64], sections: Int) raises -> RootForm:
    """sos2zpk: two zeros and two poles a section, zeros where a section has fewer."""
    var f = RootForm()
    for s in range(sections):  # small-loop(the sections)
        var one = tf_roots([sos[6 * s], sos[6 * s + 1], sos[6 * s + 2]], [sos[6 * s + 3], sos[6 * s + 4], sos[6 * s + 5]])
        for i in range(2):  # small-loop(a section's two roots)
            f.z.append(one.z[i] if i < len(one.z) else POLY_ZERO)
            f.p.append(one.p[i] if i < len(one.p) else POLY_ZERO)
        f.k = m64(f.k, one.k)
        f.bad = f.bad or one.bad
    return f^


# ---------------------------------------------------------------- state space


struct StateForm(Movable):
    """A (n x n), B (n x inputs), C (outputs x n), D (outputs x inputs), row-major."""
    var a: List[Float64]
    var b: List[Float64]
    var c: List[Float64]
    var d: List[Float64]
    var n: Int
    var inputs: Int
    var outputs: Int
    var bad: Bool

    def __init__(out self, n: Int, inputs: Int, outputs: Int):
        self.a = List[Float64](length=n * n, fill=Float64(0))
        self.b = List[Float64](length=n * inputs, fill=Float64(0))
        self.c = List[Float64](length=outputs * n, fill=Float64(0))
        self.d = List[Float64](length=outputs * inputs, fill=Float64(0))
        self.n = n
        self.inputs = inputs
        self.outputs = outputs
        self.bad = False


def matrix_shaped(x: FnArray, what: String, mut rows: Int, mut cols: Int) raises:
    """The rows and columns of a real array of a request as np.atleast_2d takes it, wherever it lies."""
    if x.rank() > 2:
        raise Error("ValueError: mojolearn.signal: " + what + " must be 2-D, got shape " + fn_shape_text(x.dims))
    if (x.dtype & ~DEVICE_ARRAY_BIT) == FN_C128:
        raise Error("TypeError: mojolearn.signal: " + what + " must be real")
    rows = x.dims[0] if x.rank() == 2 else 1
    cols = x.dims[x.rank() - 1] if x.rank() > 0 else 1


def matrix_given(x: FnArray, what: String, mut rows: Int, mut cols: Int) raises -> List[Float64]:
    """`matrix_shaped`, and the array's numbers."""
    matrix_shaped(x, what, rows, cols)
    return fn_numbers(x.address, x.count())


def states_shaped(ax: FnArray, bx: FnArray, cx: FnArray, dx: FnArray, mut n: Int, mut inputs: Int, mut outputs: Int) raises:
    """The sizes of a system given by four matrices, by their shapes alone, and scipy's refusals of them."""
    var n2 = 0
    matrix_shaped(ax, String("A"), n, n2)
    var br = 0
    matrix_shaped(bx, String("B"), br, inputs)
    var cc = 0
    matrix_shaped(cx, String("C"), outputs, cc)
    var dr = 0
    var dc = 0
    matrix_shaped(dx, String("D"), dr, dc)
    if n != n2 or br != n or cc != n or dr != outputs or dc != inputs:
        raise Error("ValueError: mojolearn.signal: A, B, C and D must be (n, n), (n, p), (q, n) and (q, p), got ("
            + String(n) + ", " + String(n2) + "), (" + String(br) + ", " + String(inputs) + "), (" + String(outputs) + ", "
            + String(cc) + ") and (" + String(dr) + ", " + String(dc) + ")")


def states_given(ax: FnArray, bx: FnArray, cx: FnArray, dx: FnArray) raises -> StateForm:
    """scipy's abcd_normalize of four given matrices."""
    var n = 0
    var inputs = 0
    var outputs = 0
    states_shaped(ax, bx, cx, dx, n, inputs, outputs)
    var s = StateForm(n, inputs, outputs)
    s.a = fn_numbers(ax.address, ax.count())
    s.b = fn_numbers(bx.address, bx.count())
    s.c = fn_numbers(cx.address, cx.count())
    s.d = fn_numbers(dx.address, dx.count())
    return s^


struct ComplexStates(Movable):
    """`StateForm` of one input, its numbers complex."""
    var a: List[C64]
    var b: List[C64]
    var c: List[C64]
    var d: List[C64]
    var n: Int
    var outputs: Int
    var bad: Bool

    def __init__(out self, n: Int, outputs: Int, bad: Bool):
        self.a = List[C64](length=n * n, fill=POLY_ZERO)
        self.b = List[C64](length=n, fill=POLY_ZERO)
        self.c = List[C64](length=outputs * n, fill=POLY_ZERO)
        self.d = List[C64](length=outputs, fill=POLY_ZERO)
        self.n = n
        self.outputs = outputs
        self.bad = bad


def complex_tf_states(b: List[C64], rows: Int, cols: Int, a: List[C64]) raises -> ComplexStates:
    """tf2ss: the controller canonical form, of real coefficients or complex ones."""
    var f = ComplexNormal(b, rows, cols, a)
    var k = len(f.den)
    if f.cols > k:
        raise Error("ValueError: Improper transfer function. `num` is longer than `den`.")
    if k == 1:
        # no state: SciPy's one zero state
        var still = ComplexStates(1, rows, f.bad)
        for r in range(rows):  # small-loop(the outputs)
            still.d[r] = f.num[r * f.cols]
        return still^
    var s = ComplexStates(k - 1, rows, f.bad)
    for j in range(k - 1):  # small-loop(the states)
        s.a[j] = c64_neg(f.den[j + 1])
        if j < k - 2:
            s.a[(j + 1) * (k - 1) + j] = POLY_ONE
    s.b[0] = POLY_ONE
    var pad = k - f.cols
    for r in range(rows):  # small-loop(the outputs)
        var d = f.num[r * f.cols] if pad == 0 else POLY_ZERO
        s.d[r] = d
        for j in range(k - 1):  # small-loop(the states)
            var v = f.num[r * f.cols + j + 1 - pad] if j + 1 >= pad else POLY_ZERO
            s.c[r * (k - 1) + j] = c64_sub(v, c64_mul(d, f.den[j + 1]))
    return s^


def tf_states(b: List[Float64], rows: Int, cols: Int, a: List[Float64]) raises -> StateForm:
    """`complex_tf_states` of real coefficients."""
    var f = complex_tf_states(poly_real(b), rows, cols, poly_real(a))
    var s = StateForm(f.n, 1, rows)
    s.a = real_parts(f.a)
    s.b = real_parts(f.b)
    s.c = real_parts(f.c)
    s.d = real_parts(f.d)
    s.bad = f.bad
    return s^


def to_hessenberg[BESIDE: Bool = False](mut h: List[Float64], n: Int, mut b: List[Float64], mut c: List[Float64]):
    """h = P^-1 h P, zero below its first subdiagonal, by elimination with the largest pivot (the words there are what the
    rounding left of the zeros: no reader reads them). BESIDE: b (n) becomes P^-1 b and c (n) becomes c P, so
    C (s I - A)^-1 B is what it was; else neither is read."""
    for m in range(1, n - 1):  # small-loop(the states)
        var best = m
        for i in range(m, n):  # small-loop(the rows below)
            if abs(h[i * n + m - 1]) > abs(h[best * n + m - 1]):
                best = i
        var pivot = h[best * n + m - 1]
        if pivot == 0.0:
            continue
        if best != m:
            for j in range(n):  # small-loop(a row)
                var t = h[best * n + j]
                h[best * n + j] = h[m * n + j]
                h[m * n + j] = t
            for i in range(n):  # small-loop(a column)
                var t = h[i * n + best]
                h[i * n + best] = h[i * n + m]
                h[i * n + m] = t
            comptime if BESIDE:
                var t = b[best]
                b[best] = b[m]
                b[m] = t
                t = c[best]
                c[best] = c[m]
                c[m] = t
        for i in range(m + 1, n):  # small-loop(the rows below)
            var y = h[i * n + m - 1] / pivot
            if y == 0.0:
                continue
            for j in range(n):  # small-loop(a row)
                h[i * n + j] = h[i * n + j] - m64(y, h[m * n + j])
            for r in range(n):  # small-loop(a column)
                h[r * n + m] = h[r * n + m] + m64(y, h[r * n + i])
            comptime if BESIDE:
                b[i] = b[i] - m64(y, b[m])
                c[m] = c[m] + m64(y, c[i])


def char_poly(given: List[Float64], n: Int) -> List[Float64]:
    """The coefficients of det(s I - A), highest power first (module note)."""
    var h = given.copy()
    var none = List[Float64]()
    var no_row = List[Float64]()
    to_hessenberg(h, n, none, no_row)
    # polys[k]: the polynomial of the leading k x k block, highest power first
    var polys = List[List[Float64]]()
    var one: List[Float64] = [1.0]
    polys.append(one^)
    for k in range(1, n + 1):  # small-loop(the leading blocks)
        var p = List[Float64](length=k + 1, fill=Float64(0))
        var diag = h[(k - 1) * n + k - 1]
        for i in range(k):  # small-loop(the coefficients)
            p[i] += polys[k - 1][i]
            p[i + 1] -= m64(diag, polys[k - 1][i])
        var chain = Float64(1.0)
        for i in range(1, k):  # small-loop(the column above the diagonal)
            chain = m64(chain, h[(k - i) * n + k - i - 1])
            var c = m64(chain, h[(k - i - 1) * n + k - 1])
            for j in range(k - i):  # small-loop(the coefficients)
                p[i + 1 + j] -= m64(c, polys[k - i - 1][j])
        polys.append(p^)
    return polys[n].copy()


def states_tf(s: StateForm, which: Int, mut den: List[Float64]) raises -> List[Float64]:
    """ss2tf of input `which`: the numerators, n + 1 coefficients an output, and the denominator."""
    if which >= s.inputs or which < -s.inputs:
        raise Error("ValueError: System does not have the input specified.")
    var col = which + s.inputs if which < 0 else which
    var n = s.n
    den = char_poly(s.a, n)
    # c adj(s I - A) b has the coefficients c v_1, c v_2, .., v_1 = b and v_(j + 1) = A v_j + den_j b (Leverrier's). SciPy takes
    # det(s I - A + b c) less the denominator, which loses a small b c, as a fast sampling's, beside A (lane w831)
    var num = List[Float64](length=s.outputs * (n + 1), fill=Float64(0))
    for r in range(s.outputs):  # small-loop(the outputs)
        num[r * (n + 1)] = s.d[r * s.inputs + col]
    var v = List[Float64](capacity=n)
    for i in range(n):  # small-loop(the states)
        v.append(s.b[i * s.inputs + col])
    for j in range(1, n + 1):  # small-loop(the coefficients)
        for r in range(s.outputs):  # small-loop(the outputs)
            var sum = m64(s.d[r * s.inputs + col], den[j])
            for i in range(n):  # small-loop(the states)
                sum += m64(s.c[r * n + i], v[i])
            num[r * (n + 1) + j] = sum
        var after = List[Float64](capacity=n)
        for i in range(n):  # small-loop(the states)
            var sum = m64(den[j], s.b[i * s.inputs + col])
            for l in range(n):  # small-loop(the states)
                sum += m64(s.a[i * n + l], v[l])
            after.append(sum)
        v = after^
    return num^


#: the largest coefficient whose polynomial's values can be squared in float64, as the search for its roots does (2^450)
comptime _ROOTS_MOST = Float64(2.907354897182427e135)


def _within(values: List[Float64]) -> Bool:
    """No coefficient past _ROOTS_MOST, and none that is no number."""
    for i in range(len(values)):  # small-loop(the coefficients)
        if not (abs(values[i]) <= _ROOTS_MOST):
            return False
    return True


def _slowing(a: List[Float64], n: Int) -> Float64:
    """A power of two at most 1 that brings the matrix's largest row sum under 1."""
    var norm = Float64(0)
    for i in range(n):  # small-loop(the rows)
        var s = Float64(0)
        for j in range(n):  # small-loop(a row)
            s += abs(a[i * n + j])
        norm = max(norm, s)
    var by = Float64(1)
    while norm - norm == 0.0 and m64(norm, by) > 1.0:  # small-loop(the halvings: at most 1100)
        by *= 0.5
    return by


def _times_each(values: List[Float64], by: Float64) -> List[Float64]:
    var made = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a system's numbers)
        made.append(m64(values[i], by))
    return made^


def state_poles(a: List[Float64], n: Int) raises -> List[C64]:
    """The eigenvalues of A, as its characteristic polynomial's roots. A product of many large ones leaves the range the
    roots are found in: then they are those of A times a power of two, over it."""
    var den = char_poly(a, n)
    if _within(den):
        return poly_roots(poly_real(den))
    var by = _slowing(a, n)
    var roots = poly_roots(poly_real(char_poly(_times_each(a, by), n)))
    for i in range(len(roots)):  # small-loop(the poles)
        roots[i] = C64(roots[i].re / by, roots[i].im / by)
    return roots^


def state_roots(s: StateForm, which: Int, own: Bool = False) raises -> RootForm:
    """ss2zpk of one output: the zeros, the poles and the gain from input `which`, through the transfer function; with time
    scaled as `state_poles` where its coefficients are too large. own: `Normal`'s (a system's own change of form keeps a
    numerator below 1e-14, lane w834; ss2zpk the function has SciPy's threshold)."""
    var den = List[Float64]()
    var num = states_tf(s, which, den)
    if _within(num) and _within(den):
        return tf_roots(num, den, own)
    var by = _slowing(s.a, s.n)
    # H(s) = by (C (by s I - by A)^-1 B + D / by): B stays as it is, so the numerator keeps the size its leading zeros are told by
    var slow = StateForm(s.n, s.inputs, s.outputs)
    slow.a = _times_each(s.a, by)
    slow.b = s.b.copy()
    slow.c = s.c.copy()
    slow.d = _times_each(s.d, 1.0 / by)
    num = states_tf(slow, which, den)
    var f = tf_roots(num, den, own)
    f.k = m64(f.k, by)
    for i in range(len(f.p)):  # small-loop(the poles)
        f.p[i] = C64(f.p[i].re / by, f.p[i].im / by)
    for i in range(len(f.z)):  # small-loop(the zeros)
        f.z[i] = C64(f.z[i].re / by, f.z[i].im / by)
    for _ in range(len(f.p) - len(f.z)):  # small-loop(the poles past the zeros: each a factor of the gain)
        f.k = f.k / by
    return f^


# ---------------------------------------------------------------- the groups of equal roots


struct RootGroups(Movable):
    var roots: List[C64]
    var counts: List[Int]

    def __init__(out self):
        self.roots = List[C64]()
        self.counts = List[Int]()


def _above(a: C64, b: C64) -> Bool:
    """numpy's order of complex numbers."""
    return a.re > b.re or (a.re == b.re and a.im > b.im)


def _reduced(group: List[C64], how: Int) -> C64:
    var v = group[0]
    for i in range(1, len(group)):  # small-loop(a group's roots)
        if how == REDUCE_MEAN:
            v = c64_add(v, group[i])
        elif how == REDUCE_MAX:
            # (statements, not `v = x if .. else v`: round r32's library answered (2, not 0) for v = (1, 0) kept that way)
            if _above(group[i], v):
                v = group[i]
        elif _above(v, group[i]):
            v = group[i]
    if how == REDUCE_MEAN:
        return C64(v.re / Float64(len(group)), v.im / Float64(len(group)))
    return v


def unique_groups(p: List[C64], tol: Float64, how: Int) -> RootGroups:
    """unique_roots: each root not yet in a group takes every such root within tol of it."""
    var found = RootGroups()
    var used = List[Bool](length=len(p), fill=False)
    for i in range(len(p)):  # small-loop(the roots)
        if used[i]:
            continue
        var group = List[C64]()
        for j in range(i, len(p)):  # small-loop(the roots after it)
            if not used[j] and c64_abs(c64_sub(p[j], p[i])) <= tol:
                group.append(p[j])
                used[j] = True
        found.roots.append(_reduced(group, how))
        found.counts.append(len(group))
    return found^


def _neighbour_groups(p: List[C64], tol: Float64, how: Int) -> RootGroups:
    """scipy's _group_poles: neighbours in the list within tol of a group's first root, and `how` of them stands for the
    group. (SciPy 1.18.1 fills a group with copies of its first root, so its rtype changes nothing: a defect, not copied;
    lane w777.)"""
    var found = RootGroups()
    var group: List[C64] = [p[0]]
    for i in range(1, len(p)):  # small-loop(the poles)
        if c64_abs(c64_sub(p[i], group[0])) > tol:
            found.roots.append(_reduced(group, how))
            found.counts.append(len(group))
            group.clear()
        group.append(p[i])
    found.roots.append(_reduced(group, how))
    found.counts.append(len(group))
    return found^


def _by_size(g: RootGroups) -> RootGroups:
    """The groups by ascending |root|, ties in their order."""
    var order = List[Int]()
    for i in range(len(g.roots)):  # small-loop(the groups)
        var at = len(order)
        while at > 0 and c64_abs(g.roots[i]) < c64_abs(g.roots[order[at - 1]]):  # small-loop(the groups before it)
            at -= 1
        order.insert(at, i)
    var s = RootGroups()
    for i in range(len(order)):  # small-loop(the groups)
        s.roots.append(g.roots[order[i]])
        s.counts.append(g.counts[order[i]])
    return s^


# ---------------------------------------------------------------- partial fractions


def _monomial(root: C64) -> List[C64]:
    var m = List[C64]()
    m.append(POLY_ONE)
    m.append(c64_neg(root))
    return m^


def _factors(g: RootGroups, mut whole: List[C64]) -> List[List[C64]]:
    """scipy's _compute_factors: the product of all the poles' factors but the group's own with 0 .. m - 1 of its own, the
    fewest last, and `whole`, the product of them all."""
    var n = len(g.roots)
    var after = List[List[C64]](length=n, fill=List[C64]())
    var current = List[C64]()
    current.append(POLY_ONE)
    after[n - 1] = current.copy()
    for i in range(n - 1, 0, -1):  # small-loop(the groups)
        for _ in range(g.counts[i]):  # small-loop(a root's multiplicity)
            current = poly_mul(current, _monomial(g.roots[i]))
        after[i - 1] = current.copy()
    var factors = List[List[C64]]()
    var before = List[C64]()
    before.append(POLY_ONE)
    for i in range(n):  # small-loop(the groups)
        var block = List[List[C64]]()
        for _ in range(g.counts[i]):  # small-loop(a root's multiplicity)
            block.append(poly_mul(before, after[i]))
            before = poly_mul(before, _monomial(g.roots[i]))
        for j in range(len(block) - 1, -1, -1):  # small-loop(a root's multiplicity)
            factors.append(block[j].copy())
    whole = before^
    return factors^


def _residues(g: RootGroups, numerator: List[C64]) -> List[C64]:
    """scipy's _compute_residues: (s - p)^1 first in a group. With t = s - p, N(p + t) over the product of the other poles'
    (t + p - p_j) as a series in t: its first m terms are the residues, the one of (s - p)^m first. The product is made of the
    poles' differences; SciPy multiplies the factors out and evaluates that polynomial at the pole, where it cancels (lane
    w831)."""
    var found = List[C64]()
    for i in range(len(g.roots)):  # small-loop(the groups)
        var pole = g.roots[i]
        var m = g.counts[i]
        # the product's first m coefficients, the constant first
        var low = List[C64](length=m, fill=POLY_ZERO)
        low[0] = POLY_ONE
        for j in range(len(g.roots)):  # small-loop(the other groups)
            if j == i:
                continue
            var gap = c64_sub(pole, g.roots[j])
            for _ in range(g.counts[j]):  # small-loop(a root's multiplicity)
                for l in range(m - 1, 0, -1):  # small-loop(the coefficients)
                    low[l] = c64_add(c64_mul(low[l], gap), low[l - 1])
                low[0] = c64_mul(low[0], gap)
        # the numerator's: what repeated divisions by s - p leave
        var numer = numerator.copy()
        var block = List[C64]()
        for l in range(m):  # small-loop(a root's multiplicity)
            var held = POLY_ZERO
            for e in range(len(numer) - l):  # small-loop(the coefficients)
                held = c64_add(c64_mul(held, pole), numer[e])
                numer[e] = held
            var r = held
            for e in range(l):  # small-loop(the terms before it)
                r = c64_sub(r, c64_mul(low[l - e], block[e]))
            block.append(c64_div(r, low[0]))
        for j in range(m - 1, -1, -1):  # small-loop(a root's multiplicity)
            found.append(block[j])
    return found^


struct Fractions(Movable):
    var r: List[C64]
    var p: List[C64]
    var k: List[C64]

    def __init__(out self):
        self.r = List[C64]()
        self.p = List[C64]()
        self.k = List[C64]()


def partial_fractions(b_in: List[C64], a_in: List[C64], tol: Float64, how: Int, z_form: Bool) raises -> Fractions:
    """residue, or residuez (z_form: polynomials in z^-1)."""
    # residuez's polynomials are read backwards, so its trailing zeros are leading ones here
    var b = poly_trim_front(poly_reversed(b_in) if z_form else b_in.copy())
    var a = poly_trim_front(poly_reversed(a_in) if z_form else a_in.copy())
    if len(a) == 0:
        raise Error("ValueError: Denominator `a` is zero.")
    if z_form and c64_is_zero(a[len(a) - 1]):
        raise Error("ValueError: First coefficient of determinant `a` must be non-zero.")
    var poles = poly_roots(poly_reversed(a) if z_form else a.copy())
    var f = Fractions()
    if len(b) == 0:
        var each = RootGroups()
        for i in range(len(poles)):  # small-loop(the poles)
            each.roots.append(poles[i])
            each.counts.append(1)
            f.r.append(POLY_ZERO)
        f.p = _by_size(each).roots.copy()
        return f^
    if len(b) >= len(a):
        var rest = List[C64]()
        var k = poly_divide(b, a, rest)
        f.k = poly_reversed(k) if z_form else k.copy()
        b = rest.copy()
    if len(poles) == 0:
        return f^
    if len(b) == 0:
        b.append(POLY_ZERO)
    var groups = _by_size(unique_groups(poles, tol, how))
    var at = groups.roots.copy()
    if z_form:
        for i in range(len(at)):  # small-loop(the groups)
            at[i] = c64_div(POLY_ONE, at[i])
    var turned = RootGroups()
    turned.roots = at^
    turned.counts = groups.counts.copy()
    var residues = _residues(turned, b)
    var next = 0
    for i in range(len(groups.roots)):  # small-loop(the groups)
        var power = POLY_ONE
        for _ in range(groups.counts[i]):  # small-loop(a root's multiplicity)
            f.p.append(groups.roots[i])
            var r = residues[next]
            if z_form:
                power = c64_mul(power, c64_neg(groups.roots[i]))
                r = c64_mul(r, power)
            f.r.append(c64_div(r, a[0]))
            next += 1
    return f^


def fractions_whole(r: List[C64], p: List[C64], k_in: List[C64], tol: Float64, how: Int, z_form: Bool,
                    mut den: List[C64]) raises -> List[C64]:
    """invres, or invresz: the numerator and the denominator of the sum of the fractions; `how` as `_reduced`'s."""
    if len(p) == 0:
        raise Error("ValueError: mojolearn.signal: p holds no pole")
    var k = poly_trim_front(poly_reversed(k_in) if z_form else k_in.copy())
    var groups = _neighbour_groups(p, tol, how)
    var whole = List[C64]()
    var factors = _factors(groups, whole)
    var num = List[C64]()
    num.append(POLY_ZERO)
    if len(k) > 0:
        num = poly_mul(k, poly_reversed(whole) if z_form else whole.copy())
    for i in range(min(len(r), len(factors))):  # small-loop(the poles)
        var term = List[C64]()
        for j in range(len(factors[i])):  # small-loop(the coefficients)
            term.append(c64_mul(r[i], factors[i][j]))
        num = poly_add(num, poly_reversed(term) if z_form else term.copy())
    den = whole^
    return poly_reversed(num) if z_form else num.copy()


# ---------------------------------------------------------------- a filter's state


def initial_state(b: List[Float64], a: List[Float64], y: List[Float64], x: List[Float64]) raises -> List[Float64]:
    """lfiltic: the state that left the outputs y and the inputs x, the most recent first; zeros past their ends."""
    if len(a) < 1:
        raise Error("ValueError: There must be at least one `a` coefficient.")
    if a[0] == 0.0:
        raise Error("ValueError: First `a` filter coefficient must be non-zero.")
    var n = len(a) - 1
    var m = len(b) - 1
    var zi = List[Float64](length=max(max(m, n), 0), fill=Float64(0))
    for i in range(m):  # small-loop(the numerator's coefficients)
        var s = Float64(0.0)
        for j in range(m - i):  # small-loop(the inputs before)
            if j < len(x):
                s += m64(b[i + 1 + j], x[j])
        zi[i] = s
    for i in range(n):  # small-loop(the denominator's coefficients)
        var s = Float64(0.0)
        for j in range(n - i):  # small-loop(the outputs before)
            if j < len(y):
                s += m64(a[i + 1 + j], y[j])
        zi[i] -= s
    if a[0] != 1.0:
        for i in range(len(zi)):  # small-loop(the states)
            zi[i] = zi[i] / a[0]
    return zi^
