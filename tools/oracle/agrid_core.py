# SPDX-License-Identifier: Apache-2.0
"""The arithmetic under tools/oracle/fill_accuracy_grid.py (lane w832): how a reference value is formed in mpmath so that
it does not rest on this library, on SciPy, or on one working precision.

  F             a binary64 argument as the exact mp number
  stable        a closed form worked at rising precision until two workings agree to the digits asked (a difference of
                near numbers costs digits, never the answer); the rise is capped (six workings at most)
  auto_quad     the integral of a function over (part of) a law's support: each piece between the law's corners in its
                own variable u (a logarithm of the distance to each end, so mass a rounding from an end is kept), over
                the FINITE window of u outside which the integrand has fallen by e^-(2.31 (dps + 25)) from its peak,
                cut at the points the caller names and at the integrand's own peak and shoulders; each piece is
                integrated as the integrand over its own peak (mp.quad's convergence test is absolute: unscaled,
                a tail of 1e-300 was accepted at the coarsest rule)
  solve_up      the root of an increasing function by a bracket, Illinois' false position and bisection
  to_word       the binary64 nearest an mp number, or the request file's words: "inf", "-inf", "nan", 0.0

EVERY EVALUATION IS BOUNDED (the first version hung here: its peak search probed a fixed grid out to u = 2^43, where
x = e^u has an exponent of 1e13 bits and exp(-x) asks mpmath for that many bits of log 2). `window` never probes a
fixed grid: it walks out from where the integrand is known to be alive, in doubling steps, and stops at the first
probe that has fallen by the drop, so the farthest probe is at most twice as far in u as the integrand's own edge; the
walk is capped (WALK_CAP doublings a side) and so is every other loop here (the counts stand beside them). The laws'
own exp, erfc, Bessel functions and gammainc answer their limit at once at an argument past 2^BIG_MAG (agrid_laws).

Nothing here is run by a lane: the orchestrator runs the tool."""
import math
from fractions import Fraction

from mpmath import mp, mpf

INF = float("inf")
#: a side of a window walks out by at most this many doublings of 1/16: a distance of 2^26 in u
WALK_CAP = 30
#: an integrand that is 0 at every seed is looked for this far (doublings of 1) before the piece is taken as empty
BLIND_CAP = 12
#: an edge met at the first step of 1/16 is halved toward the peak at most this often: a width down to 2^-204
INWARD_CAP = 200
GOLDEN_STEPS = 60
#: the bisections of ONE shoulder (three a side)
BISECT_STEPS = 40
SHOULDERS = (2, 25, 150)


class NotReached(Exception):
    """A value this tool could not form to the digits asked; the text says why."""


#: The working the tool is in: "split" 1 or 2 (every integral's pieces, every fixed rule's step), "dps" the digits of
#: that working (50 or 80; absent outside the tool). agrid_laws re-exports it.
LEVEL = {"split": 1}


def level_digits():
    """The digits an asymptotic form must deliver: those of the tool's working (LEVEL["dps"]), not those of a
    precision `stable` has raised above it. An asymptotic series cannot follow a precision raised without end; it
    answers to the working's digits and ten more, and two of `stable`'s workings then agree."""
    return min(mp.dps, LEVEL.get("dps") or mp.dps)


def F(value):
    """A binary64 number (or the words "inf", "-inf", a list of them) as exact mp numbers."""
    if isinstance(value, str):
        return {"inf": mp.inf, "-inf": -mp.inf, "nan": mp.nan}[value]
    if isinstance(value, (list, tuple)):
        return [F(item) for item in value]
    if isinstance(value, bool):
        return value
    return mpf(value)


def to_fraction(value):
    """An mp number as the exact rational it is."""
    sign, man, exp, _ = mpf(value)._mpf_
    out = Fraction(int(man)) * Fraction(2) ** int(exp)
    return -out if sign else out


def to_word(value):
    """The binary64 nearest `value` (round to nearest even, through an exact rational), or the word for it."""
    if isinstance(value, str):
        return value
    if isinstance(value, Fraction):
        try:
            out = float(value)
        except OverflowError:
            return "inf" if value > 0 else "-inf"
        return out if out != 0 else 0.0
    value = mpf(value)
    if mp.isnan(value):
        return "nan"
    if mp.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == 0:
        return 0.0
    sign, man, exp, bc = value._mpf_
    top = int(exp) + int(bc)
    if top > 1030:
        return "-inf" if sign else "inf"
    if top < -1090:
        return 0.0
    out = to_word(to_fraction(value))
    if isinstance(out, float) and math.isinf(out):
        return "inf" if out > 0 else "-inf"
    return out


def agree(a, b, tol=1e-16, scale=None):
    """Two workings of one value agree: to `tol` of the value (or of `scale`, where the value passes through 0), or
    in the word both become."""
    a, b = mpf(a), mpf(b)
    if mp.isnan(a) or mp.isnan(b):
        return bool(mp.isnan(a) and mp.isnan(b))
    if a == b:
        return True
    if mp.isinf(a) or mp.isinf(b):
        return False
    wa, wb = to_word(a), to_word(b)
    if wa == wb and (isinstance(wa, str) or wa == 0.0):
        return True
    size = max(abs(a), abs(b))
    if scale is not None:
        size = max(size, mpf(scale))
    return abs(a - b) <= mpf(tol) * size


def stable(form, dps=None, tol_digits=None):
    """`form()` at rising working precision until two successive workings agree to the context's digits. The extra
    digits go 15, 60, 150, 330, 690, 1410: six workings at most. An exact 0 is believed only from 690 extra digits on
    (below that it may be a difference lost whole); a form that has not settled by 1410 is not reached."""
    dps = mp.dps if dps is None else dps
    want = mpf(10) ** -(tol_digits or dps - 2)
    extra = 15
    with mp.workdps(dps + extra):
        last = +form()
    while True:
        extra = 2 * extra + 30
        with mp.workdps(dps + extra):
            now = +form()
        same = agree(last, now, want)
        if same and now == 0 and extra < 690:
            same = False
        if same and (mp.isnan(now) or mp.im(now) == 0):
            return mpf(mp.re(now)) if not mp.isnan(now) else now
        if extra >= 1410:
            raise NotReached("a closed form did not settle by %d digits" % (dps + extra))
        last = now


# ---- variables of integration and of root finding -------------------------------------------------------------------

class Piece:
    """One open interval (lo, hi) in a variable u over the whole line, increasing with x:
    both infinite: x = sinh u;  lo finite: x = lo + e^u;  hi finite: x = hi - e^-u;
    both finite: x = lo + (hi - lo) / (1 + e^-u), and the distance to the nearer end is formed without a difference."""

    def __init__(self, lo, hi):
        self.lo, self.hi = mpf(lo), mpf(hi)
        self.kind = ("line" if mp.isinf(self.lo) and mp.isinf(self.hi) else "up" if mp.isinf(self.hi)
                     else "down" if mp.isinf(self.lo) else "box")

    def at(self, u):
        """(x, dx/du, side, distance): side 0 / 1 and the distance to the lower / upper end where one is near."""
        if self.kind == "line":
            return mp.sinh(u), mp.cosh(u), None, None
        if self.kind == "up":
            d = mp.exp(u)
            return self.lo + d, d, 0, d
        if self.kind == "down":
            d = mp.exp(-u)
            return self.hi - d, d, 1, d
        width = self.hi - self.lo
        e = mp.exp(-abs(u))
        d = width * e / (1 + e)
        jac = width * e / (1 + e) ** 2
        if u < 0:
            return self.lo + d, jac, 0, d
        return self.hi - d, jac, 1, d

    def u_of(self, x):
        x = mpf(x)
        if self.kind == "line":
            return mp.asinh(x)
        if self.kind == "up":
            return mp.log(x - self.lo)
        if self.kind == "down":
            return -mp.log(self.hi - x)
        return mp.log((x - self.lo) / (self.hi - x))


def _log_size(h, u):
    try:
        value = h(u)
    except ZeroDivisionError:
        return -mp.inf
    if not value or not mp.isfinite(value):
        return -mp.inf
    return mp.log(abs(value))


def window(h, ulo, uhi, seeds=()):
    """Where the integral of h over (ulo, uhi) lives: (cuts, left, right, top). The walk starts at the seeds (the
    caller's cut points, else the middle of a finite range, a unit inside a half range, 0 on the line) and at the
    range's own finite ends (a far tail's integrand has its peak at the tail's cut), goes out each side in doubling
    steps from the best point found, moves the best point when a probe is higher, and ends a side at the first probe
    below the peak by e^-(2.31 (dps + 25)) (the window's edge) or at the range's own finite end. An edge met at the
    very first step of 1/16 is brought in by halving (INWARD_CAP halvings at most), so an integrand a millionth of a
    unit wide has its edge at its own width. Then the peak by a golden section between its neighbours and, each
    side, the shoulders where |h| has fallen by e^2, e^25 and e^150, each by its own bisection between the peak and
    that side's edge (or the range's finite end, where the walk ended there: lane w832b; before, a side closed by the
    range's end had no shoulders and one piece carried a fall of e^-170). `top` is the logarithm of |h| at the peak:
    the caller integrates h / e^top (`auto_quad`). At most len(seeds) + 5 + 2 BLIND_CAP + 2 (WALK_CAP + INWARD_CAP) +
    GOLDEN_STEPS + 6 BISECT_STEPS evaluations of h. (None, None, None, None): h is 0 wherever it was looked at."""
    drop = mpf("2.31") * (mp.dps + 25)
    seen = {}

    def size(u):
        if u not in seen:
            seen[u] = _log_size(h, u)
        return seen[u]

    inside = lambda u: ulo < u < uhi  # noqa: E731
    if not mp.isinf(ulo) and not mp.isinf(uhi):
        home = (ulo + uhi) / 2
    else:
        home = ulo + 1 if not mp.isinf(ulo) else (uhi - 1 if not mp.isinf(uhi) else mpf(0))
    for seed in [mpf(s) for s in seeds if inside(s)] + [home]:
        size(seed)
    for end in (ulo, uhi):
        if not mp.isinf(end):
            size(end)
    best = max(seen, key=seen.get)
    if seen[best] == -mp.inf:
        step = mpf(1)
        for _ in range(BLIND_CAP):
            alive = [u for u in (home + step, home - step) if inside(u) and size(u) > -mp.inf]
            if alive:
                best = alive[0]
                break
            step *= 2
        else:
            return None, None, None, None
    edges = {}
    for sign in (1, -1):
        end = uhi if sign > 0 else ulo
        anchor, step, edges[sign] = best, mpf(1) / 16, None
        if anchor == end:
            continue  # the peak is at this end of the range: nothing lies beyond it
        for count in range(WALK_CAP):
            probe = anchor + sign * step
            if not inside(probe):
                if mp.isinf(end):
                    raise NotReached("an integrand that does not fall")
                break  # the range's own finite end closes this side
            if size(probe) > seen[best]:
                best = probe
            elif size(probe) < seen[best] - drop:
                edges[sign] = probe
                if count == 0:  # fallen within the first step: the edge is nearer, halve toward the peak
                    for _ in range(INWARD_CAP):
                        step /= 2
                        probe = anchor + sign * step
                        if size(probe) < seen[best] - drop:
                            edges[sign] = probe
                            continue
                        if size(probe) > seen[best]:
                            best = probe
                        break
                break
            step *= 2
        else:
            raise NotReached("an integrand that has not fallen by e^-%d within 2^26 of its peak in the logarithmic "
                             "variable" % int(drop))
    known = sorted(seen)
    at = known.index(best)
    a = known[at - 1] if at > 0 else best - mpf(1) / 16
    b = known[at + 1] if at + 1 < len(known) else best + mpf(1) / 16
    a, b = max(a, ulo if not mp.isinf(ulo) else a), min(b, uhi if not mp.isinf(uhi) else b)
    ratio = (mp.sqrt(5) - 1) / 2
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = _log_size(h, c), _log_size(h, d)
    for _ in range(GOLDEN_STEPS):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = _log_size(h, c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = _log_size(h, d)
    top_u = (a + b) / 2
    top = _log_size(h, top_u)
    if top < seen[best]:
        top_u, top = best, seen[best]
    cuts = [top_u]
    for sign in (1, -1):
        far = edges[sign]
        if far is None:
            far = uhi if sign > 0 else ulo  # the walk ended at the range's finite end: the shoulders lie before it
        if mp.isinf(far) or (far - top_u) * sign <= 0:
            continue
        far_size = size(far)
        near = top_u
        for level in SHOULDERS:  # nearest first; each is found to an eighth of its distance from the peak
            if far_size >= top - level:
                break  # the integrand does not fall this far before the side ends
            low, high = near, far
            for _ in range(BISECT_STEPS):
                mid = (low + high) / 2
                if _log_size(h, mid) < top - level:
                    high = mid
                else:
                    low = mid
                if abs(high - low) <= abs(high - top_u) / 8:
                    break
            cuts.append(high)
            near = high
    return cuts, edges[-1], edges[1], top


def auto_quad(h, lo, hi, corners=(), hints=(), split=1, scan=True, h_end=None, start=None, stop=None):
    """The integral of h(x) over (start, stop) inside the support (lo, hi) (the whole of it where they are left out).
    `corners`: points where h is not analytic (each piece between them has its own variable); `hints`: further cut
    points in x; `h_end(piece, side, d)`: h at the distance d from a piece's end, for a function that must not form
    that distance by a difference; `split` 2 halves every piece between cuts once more (the request's "split doubled").
    Each piece is integrated over a finite window of its variable: `window`'s with `scan`; without it (an integrand
    too dear to probe: the caller's hints are the cuts) 60 units of the variable beyond the outermost hint, where a
    bounded integrand's variable change alone has fallen by e^-60 an end."""
    lo, hi = mpf(lo), mpf(hi)
    start = lo if start is None else max(mpf(start), lo)
    stop = hi if stop is None else min(mpf(stop), hi)
    if not start < stop:
        return mpf(0)
    edges = [lo] + sorted(mpf(c) for c in set(corners) if lo < c < hi) + [hi]
    total = mpf(0)
    for left, right in zip(edges, edges[1:]):
        a, b = max(left, start), min(right, stop)
        if not a < b:
            continue
        piece = Piece(left, right)

        def hu(u, piece=piece):
            x, jac, side, d = piece.at(u)
            try:
                value = h_end(piece, side, d) if (h_end is not None and side is not None) else h(x)
            except ZeroDivisionError:
                return mpf(0)
            if not value or not mp.isfinite(value):  # 0 times an overflowed factor, far outside the law: nothing
                return mpf(0)
            return value * jac

        ulo = -mp.inf if a == left else piece.u_of(a)
        uhi = mp.inf if b == right else piece.u_of(b)
        cuts = set()
        for point in hints:
            point = mpf(point)
            if a < point < b:
                try:
                    cut = piece.u_of(point)
                except ZeroDivisionError:
                    continue
                if mp.isfinite(cut):
                    cuts.add(cut)
        top = None
        if scan:
            found, low, high, top = window(hu, ulo, uhi, seeds=sorted(cuts))
            if found is None:
                continue
            cuts |= set(found)
        else:
            inner = sorted(cuts) or [mpf(0) if mp.isinf(ulo) and mp.isinf(uhi) else
                                     (ulo + 1 if not mp.isinf(ulo) else uhi - 1)]
            low, high = inner[0] - 60, inner[-1] + 60
        low = ulo if low is None else max(low, ulo)
        high = uhi if high is None else min(high, uhi)
        cuts = sorted(u for u in cuts if low < u < high)
        points = [low] + cuts + [high]
        if top is None:  # not scanned: the largest value at the cut points stands for the integrand's size
            sizes = [_log_size(hu, p) for p in cuts]
            top = max(sizes) if sizes else None
        if split > 1:
            points = sorted(set(points) | {(p + q) / 2 for p, q in zip(points, points[1:])})
        # mp.quad ends a piece when two rules differ by less than eps ABSOLUTELY: a tail of 1e-300 passed that test
        # at the coarsest rule and came back with six digits (lane w832b: the far tails whose two workings
        # differed). The integrand is therefore divided by its own peak, and the integral multiplied back.
        if top is None or not mp.isfinite(top):
            total += mp.quad(hu, points)
        else:
            unit = mp.exp(-top)
            total += mp.quad(lambda u: hu(u) * unit, points) / unit
    return total


def solve_up(g, tol_digits=28, start=0, limit=None, step=1, atol=None, steps=900, strict=False):
    """The root u of an increasing function g on the line (g may be -inf / +inf away from it). The bracket goes out in
    doubling steps from `start` (the first of them `step`), 2^limit at most (26: the same reach as a window's walk);
    a root past it is answered by that far point (its image is the support's end or beyond float64's range). Then
    at most `steps` steps of Illinois' rule with a bisection every fourth, ended when the bracket is `tol_digits`
    digits of the root wide, or `atol` wide where one is given (a root beside 0). `strict`: a bracket that has not
    closed in `steps` is not answered (for a g whose every value is dear: the caller gives a start near the root)."""
    limit = limit or 26
    tol = mpf(10) ** -tol_digits
    u0 = mpf(start)
    g0 = g(u0)
    if g0 == 0:
        return u0
    sign = 1 if g0 < 0 else -1
    step = mpf(step)
    near, gnear = u0, g0
    while True:
        far = u0 + sign * step
        gfar = g(far)
        if gfar == 0:
            return far
        if (gfar > 0) == (sign > 0):
            break
        near, gnear = far, gfar
        step *= 2
        if step > mpf(2) ** limit:
            if strict:
                raise NotReached("a root was not bracketed within 2^%d of its start" % limit)
            return far
    lo, glo, hi, ghi = (near, gnear, far, gfar) if sign > 0 else (far, gfar, near, gnear)
    side = 0
    for count in range(steps):
        if hi - lo <= tol * max(abs(lo), abs(hi)) or (atol is not None and hi - lo <= atol):
            break
        if count % 4 == 3 or mp.isinf(glo) or mp.isinf(ghi):
            u = (lo + hi) / 2
        else:
            u = (lo * ghi - hi * glo) / (ghi - glo)
            if not lo < u < hi:
                u = (lo + hi) / 2
        if not lo < u < hi:
            break  # lo and hi are neighbours at the working precision: the bracket is as narrow as it can be
        gu = g(u)
        if gu == 0:
            return u
        if gu > 0:
            hi, ghi = u, gu
            if side > 0 and not mp.isinf(glo):
                glo /= 2
            side = 1
        else:
            lo, glo = u, gu
            if side < 0 and not mp.isinf(ghi):
                ghi /= 2
            side = -1
    else:
        if strict:
            raise NotReached("a root's bracket did not close in %d steps" % steps)
    return (lo + hi) / 2


def tail_sum(term, first, split=1, order_cap=60):
    """The sum of term(k), k = first, first + 1, .., of a term analytic in k whose derivatives fall with k: the first
    64 * split terms as they are, the rest by Euler and Maclaurin's formula (the integral by `auto_quad`, the odd
    derivatives by mp.diff, ended at the smallest correction, which must be below the context's precision)."""
    first = int(first)
    cut = first + 64 * split
    head = mp.fsum(term(mpf(k)) for k in range(first, cut))
    K = mpf(cut)
    integral = auto_quad(term, K, mp.inf, split=split)
    total = head + integral + term(K) / 2
    small = None
    for j in range(1, order_cap):
        piece = mp.bernoulli(2 * j) / mp.factorial(2 * j) * mp.diff(term, K, 2 * j - 1)
        if small is not None and abs(piece) > small:
            break
        total -= piece
        small = abs(piece)
        if small <= abs(total) * mpf(10) ** -(mp.dps + 5):
            return total
    if small is not None and small <= abs(total) * mpf(10) ** -(mp.dps - 12):
        return total
    raise NotReached("Euler and Maclaurin's corrections did not fall below the precision")


#: `span_sum` works its first and last SPAN_EDGE * split terms as they are; Euler and Maclaurin's formula closes the rest
SPAN_EDGE = 2048
#: the corrections of Euler and Maclaurin's formula at one end of `span_sum`: B_2j / (2j)! f^(2j-1), j below this
SPAN_ORDERS = 24


def span_sum(term, first, last, split=1):
    """The sum of term(k) over the whole k from `first` to `last`, of a term analytic in k between them (its
    singular points at or beyond the two ends). A short sum as it is. A long one (lane w832c: Birnbaum and Tingey's
    sum at n = 1e6 was a million powers in 80 digits a value): the first and the last SPAN_EDGE * split terms as they
    are, and between the cuts A and B Euler and Maclaurin's formula,
        sum_(A..B) f = int_A^B f + (f(A) + f(B)) / 2 + sum_j B_2j / (2j)! (f^(2j-1)(B) - f^(2j-1)(A)),
    the integral by `auto_quad`, the derivatives of each end by ONE difference table (mp.diffs: 2 SPAN_ORDERS values
    of the term at a precision that many times the context's). THE ERROR BOUND: the corrections fall like
    (2j / (2 pi e d))^(2j), d the distance of a cut from the term's nearest singular point (at least the edge:
    2048 gives 1e-98 at j = 16); each end's sum is ended at a correction below 10^-(dps + 5) of the total, what is
    left out is below the last one taken, and a sum whose corrections have not fallen that far by SPAN_ORDERS (or
    begin to rise first) is not answered. The two workings differ in the edge (split) and in the precision."""
    first, last = int(first), int(last)
    if last < first:
        return mpf(0)
    edge = SPAN_EDGE * split
    if last - first < 4 * edge:
        return mp.fsum(term(mpf(k)) for k in range(first, last + 1))
    lo, hi = first + edge, last - edge
    total = mp.fsum(term(mpf(k)) for k in range(first, lo)) + mp.fsum(term(mpf(k)) for k in range(hi + 1, last + 1))
    A, B = mpf(lo), mpf(hi)
    total += auto_quad(term, A, B, split=split) + (term(A) + term(B)) / 2
    floor_ = mpf(10) ** -(mp.dps + 5)
    # the orders the bound above asks for at this edge and precision, and three more (the table's cost is its order)
    orders = SPAN_ORDERS
    for j in range(1, SPAN_ORDERS + 1):
        if (mpf(2 * j) / (2 * mp.pi * mp.e * edge)) ** (2 * j) <= floor_:
            orders = min(SPAN_ORDERS, j + 3)
            break
    for end, sign in ((B, 1), (A, -1)):
        slopes = list(mp.diffs(term, end, 2 * orders - 1))
        small = None
        for j in range(1, orders + 1):
            piece = mp.bernoulli(2 * j) / mp.factorial(2 * j) * slopes[2 * j - 1]
            if small is not None and abs(piece) > small:
                raise NotReached("Euler and Maclaurin's corrections of a finite sum rise before they are small")
            total += sign * piece
            small = abs(piece)
            if small <= floor_ * abs(total):
                break
        else:
            raise NotReached("Euler and Maclaurin's corrections of a finite sum did not fall below the precision")
    return total
