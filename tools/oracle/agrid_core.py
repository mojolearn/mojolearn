# SPDX-License-Identifier: Apache-2.0
"""The arithmetic under tools/oracle/fill_accuracy_grid.py (lane w832): how a reference value is formed in mpmath so that
it does not rest on this library, on SciPy, or on one working precision.

  F             a binary64 argument as the exact mp number
  stable        a closed form worked at rising precision until two workings agree to the digits asked (a difference of
                near numbers costs digits, never the answer; an exact 0 is tried far higher before it is believed)
  auto_quad     the integral of a function over (part of) a law's support: each piece between the law's corners in its
                own variable (a logarithm of the distance to each end, so mass a rounding from an end is kept), cut at
                the points the caller names and where the integrand itself has its peak and its shoulders
  solve_up      the root of an increasing function by a bracket, Illinois' false position and bisection
  to_word       the binary64 nearest an mp number, or the request file's words: "inf", "-inf", "nan", 0.0

Nothing here is run by a lane: the orchestrator runs the tool."""
import math
from fractions import Fraction

from mpmath import mp, mpf

INF = float("inf")


class NotReached(Exception):
    """A value this tool could not form to the digits asked; the text says why."""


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
    """`form()` at rising working precision until two successive workings agree to the context's digits."""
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
        if same and now == 0 and extra < 1500:
            same = False  # an exact 0 may be a difference lost whole: look much higher before believing it
        if same and (mp.isnan(now) or mp.im(now) == 0):
            return mpf(mp.re(now)) if not mp.isnan(now) else now
        if extra > 6000:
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
    if not value or mp.isnan(value):
        return -mp.inf
    return mp.log(abs(value))


def peak_points(h, ulo, uhi):
    """Cut points for the integral of h over (ulo, uhi): the peak of |h| (a doubling grid about 0 and about each finite
    end, then a golden section) and, each side, where |h| has fallen by e^2, e^25 and e^150 from it."""
    grid = {mpf(0)}
    for k in range(-6, 44):
        step = mpf(2) ** k
        grid |= {step, -step}
        if not mp.isinf(ulo):
            grid.add(ulo + step)
        if not mp.isinf(uhi):
            grid.add(uhi - step)
    grid = sorted(u for u in grid if ulo < u < uhi)
    if not grid:
        return []
    sizes = [_log_size(h, u) for u in grid]
    best = max(range(len(grid)), key=lambda i: sizes[i])
    if sizes[best] == -mp.inf:
        return []
    left = grid[best - 1] if best > 0 else (ulo if not mp.isinf(ulo) else grid[best] - 1)
    right = grid[best + 1] if best + 1 < len(grid) else (uhi if not mp.isinf(uhi) else grid[best] + 1)
    ratio = (mp.sqrt(5) - 1) / 2
    a, b = left, right
    c, d = b - ratio * (b - a), a + ratio * (b - a)
    fc, fd = _log_size(h, c), _log_size(h, d)
    for _ in range(90):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - ratio * (b - a)
            fc = _log_size(h, c)
        else:
            a, c, fc = c, d, fd
            d = a + ratio * (b - a)
            fd = _log_size(h, d)
    top_u = (a + b) / 2
    top = max(_log_size(h, top_u), sizes[best])
    if top == sizes[best] and _log_size(h, top_u) < top:
        top_u = grid[best]
    cuts = [top_u]
    for sign in (-1, 1):
        end = ulo if sign < 0 else uhi
        for drop in (2, 25, 150):
            step = mpf(1) / 64
            near, far = top_u, None
            while True:
                probe = top_u + sign * step
                if (sign < 0 and probe <= end) or (sign > 0 and probe >= end):
                    break
                if _log_size(h, probe) < top - drop:
                    far = probe
                    break
                near = probe
                step *= 2
                if step > mpf(2) ** 60:
                    break
            if far is None:
                break
            for _ in range(24):
                mid = (near + far) / 2
                if _log_size(h, mid) < top - drop:
                    far = mid
                else:
                    near = mid
            cuts.append(far)
    return cuts


def auto_quad(h, lo, hi, corners=(), hints=(), split=1, scan=True, h_end=None, start=None, stop=None):
    """The integral of h(x) over (start, stop) inside the support (lo, hi) (the whole of it where they are left out).
    `corners`: points where h is not analytic (each piece between them has its own variable); `hints`: further cut
    points in x; `h_end(piece, side, d)`: h at the distance d from a piece's end, for a function that must not form
    that distance by a difference; `split` 2 halves every piece between cuts once more (the request's "split doubled");
    `scan` adds the integrand's own peak and shoulders."""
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
            if not value:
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
        if scan:
            cuts |= set(peak_points(hu, ulo, uhi))
        cuts = sorted(u for u in cuts if ulo < u < uhi)
        if not cuts:
            cuts = [mpf(0)] if ulo < 0 < uhi else []
        if split > 1 and cuts:
            more = [(p + q) / 2 for p, q in zip(cuts, cuts[1:])]
            if not mp.isinf(ulo):
                more.append((ulo + cuts[0]) / 2)
            if not mp.isinf(uhi):
                more.append((uhi + cuts[-1]) / 2)
            cuts = sorted(set(cuts) | set(more))
        total += mp.quad(hu, [ulo] + cuts + [uhi])
    return total


def solve_up(g, tol_digits=28, start=0, limit=None):
    """The root u of an increasing function g on the line (g may be -inf / +inf away from it). A root past
    +-2^limit steps is answered by that far point (its image is the support's end or beyond float64's range)."""
    limit = limit or 70
    tol = mpf(10) ** -tol_digits
    u0 = mpf(start)
    g0 = g(u0)
    if g0 == 0:
        return u0
    sign = 1 if g0 < 0 else -1
    step = mpf(1)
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
            return far
    lo, glo, hi, ghi = (near, gnear, far, gfar) if sign > 0 else (far, gfar, near, gnear)
    side = 0
    for count in range(900):
        if hi - lo <= tol * max(abs(lo), abs(hi)):
            break
        if count % 4 == 3 or mp.isinf(glo) or mp.isinf(ghi):
            u = (lo + hi) / 2
        else:
            u = (lo * ghi - hi * glo) / (ghi - glo)
            if not lo < u < hi:
                u = (lo + hi) / 2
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
