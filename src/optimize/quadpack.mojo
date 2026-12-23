# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QUADPACK's adaptive integrators as states that ask and are answered (lane w751; R. Piessens, E. de Doncker-Kapenga,
C. W. Ueberhuber, D. K. Kahaner, "QUADPACK", Springer 1983: qags, qagi and qagp in `QagState`, qawc and qaws in
`QawState`, their order of intervals `qpsrt` and the epsilon algorithm `qelg`). A state names the intervals it needs
(`asked`: a and b of each), its driver has them integrated on the column, all of a round at once, and hands back one
`QuadPart` each. What is here is the choice of the next interval, the extrapolation and the stopping tests: host
structure over intervals, no loop over the integrand's values.

THE NOISE OF THE VALUES. A program's values are float32, so QUADPACK's machine constants are float32's, as its single
precision routines take them: an interval's error is at least 50 eps times the integral of |f| over it. A tolerance
that no float32 integrand can meet is therefore taken as 100 eps (1.2e-5) times the integral of |f| over the range;
scipy's default tolerances, made for float64, are such ones. The error answered is the estimate itself.

float64, every product pinned (checks/numerics.mojo `identical_mul64`), so the decisions are the same on every host."""
from checks.numerics import identical_mul64
from core.d64_words import dsqrt64

comptime QP_EPS = Float64(1.1920928955078125e-07)  # float32's
comptime QP_TINY = Float64(1.1754943508222875e-38)
comptime QP_HUGE = Float64(1.7976931348623157e308)
comptime QP_FLOOR = Float64(1.1920928955078125e-05)  # 100 eps
#: qelg's table: its longest, and the two places past it
comptime _TABLE = 52


@always_inline
def qp_mul(a: Float64, b: Float64) -> Float64:
    return identical_mul64(a, b)


@fieldwise_init
struct QuadPart(ImplicitlyCopyable, Movable):
    """One interval's answer: the integral, its error, the integral of |f|, and of |f - its mean| (-1: not known)."""

    var area: Float64
    var error: Float64
    var size: Float64
    var spread: Float64


def qp_gk_part(high: Float64, low: Float64, size_in: Float64, spread_in: Float64, half: Float64) -> QuadPart:
    """qk21's and qk15's answer from the four sums of a Gauss-Kronrod rule on an interval of half width `half`."""
    var width = abs(half)
    var size = qp_mul(size_in, width)
    var spread = qp_mul(spread_in, width)
    var error = abs(qp_mul(high - low, half))
    if spread != 0.0 and error != 0.0:
        var r = qp_mul(200.0, error) / spread
        error = qp_mul(spread, min(1.0, qp_mul(r, dsqrt64(r))))
    if size > QP_TINY / (50.0 * QP_EPS):
        error = max(qp_mul(50.0 * QP_EPS, size), error)
    return QuadPart(qp_mul(high, half), error, size, spread)


def qp_difference_part(high: Float64, low: Float64, size: Float64) -> QuadPart:
    """The answer of a Clenshaw-Curtis rule of 25 nodes beside its 13: the difference is the error."""
    return QuadPart(high, max(abs(high - low), qp_mul(50.0 * QP_EPS, size)), size, -1.0)


struct QuadList(Copyable, Movable):
    """The intervals made so far, and qpsrt's order of them by error."""

    var a: List[Float64]
    var b: List[Float64]
    var r: List[Float64]
    var e: List[Float64]
    var s: List[Float64]
    var order: List[Int]
    var limit: Int
    var worst: Int   # the interval halved next, its error, and its rank (from 0)
    var error: Float64
    var rank: Int

    def __init__(out self, limit: Int):
        self.a = List[Float64]()
        self.b = List[Float64]()
        self.r = List[Float64]()
        self.e = List[Float64]()
        self.s = List[Float64]()
        self.order = List[Int]()
        self.limit = limit
        self.worst = 0
        self.error = 0.0
        self.rank = 0

    def add(mut self, a: Float64, b: Float64, p: QuadPart):
        self.a.append(a)
        self.b.append(b)
        self.r.append(p.area)
        self.e.append(p.error)
        self.s.append(p.size)
        self.order.append(len(self.order))

    def total(self) -> Float64:
        var v = Float64(0.0)
        for k in range(len(self.r)):  # driver-loop: over the intervals
            v += self.r[k]
        return v

    def split(mut self, middle: Float64, p: QuadPart, q: QuadPart):
        """The worst interval becomes its two halves, the one of the larger error in its place, and the order is kept."""
        var k = self.worst
        var left = self.a[k]
        var right = self.b[k]
        if q.error > p.error:
            self._set(k, middle, right, q)
            self.add(left, middle, p)
        else:
            self._set(k, left, middle, p)
            self.add(middle, right, q)
        self.sort()

    def _set(mut self, k: Int, a: Float64, b: Float64, p: QuadPart):
        self.a[k] = a
        self.b[k] = b
        self.r[k] = p.area
        self.e[k] = p.error
        self.s[k] = p.size

    def sort(mut self):
        """qpsrt: the places from the last interval's and the halved one's new errors, the others in their order."""
        var last = len(self.e)
        if last <= 2:
            self.order[0] = 0
            if last == 2:
                self.order[1] = 1
        else:
            var most = self.e[self.worst]
            while self.rank > 0 and most > self.e[self.order[self.rank - 1]]:  # driver-loop: over the order
                self.order[self.rank] = self.order[self.rank - 1]
                self.rank -= 1
            # beyond half of the limit only as many are kept in order as may still be halved
            var kept = last if last <= self.limit // 2 + 2 else self.limit + 3 - last
            var least = self.e[last - 1]
            var end = kept - 1  # the count of places before the last one
            var i = self.rank + 1
            while i < end and most < self.e[self.order[i]]:  # driver-loop: over the order
                self.order[i - 1] = self.order[i]
                i += 1
            if i >= end:
                self.order[end - 1] = self.worst
                self.order[kept - 1] = last - 1
            else:
                self.order[i - 1] = self.worst
                var k = end - 1
                while k >= i and least >= self.e[self.order[k]]:  # driver-loop: over the order, from its end
                    self.order[k + 1] = self.order[k]
                    k -= 1
                self.order[k + 1] = last - 1
        self.take(self.rank)

    def take(mut self, rank: Int):
        self.rank = rank
        self.worst = self.order[rank]
        self.error = self.e[self.worst]

    def width(self) -> Float64:
        return abs(self.b[self.worst] - self.a[self.worst])

    def too_small(self, middle: Float64) -> Bool:
        """The worst interval is as short as the integrand's float32 argument tells apart."""
        return max(abs(self.a[self.worst]), abs(self.b[self.worst])) <= qp_mul(
            1.0 + 100.0 * QP_EPS, abs(middle) + 1000.0 * QP_TINY)


struct QagState(Copyable, Movable):
    """qags on [a, b], qagi on (0, 1] (the driver changes the variable), or qagp on the intervals between points."""

    var list: QuadList
    var asked: List[Float64]
    var done: Bool
    var ier: Int
    var result: Float64
    var abserr: Float64
    var eps_abs: Float64
    var eps_rel: Float64
    var pointed: Bool
    var started: Bool
    var levels: List[Int]
    var raised: List[Int]  # qagp's ndin: 1 where a first interval's error was raised to have it halved early
    var area: Float64
    var errsum: Float64
    var size: Float64
    var table: List[Float64]
    var recent: List[Float64]
    var numrl2: Int
    var nres: Int
    var ktmin: Int
    var extrap: Bool
    var noext: Bool
    var iroff1: Int
    var iroff2: Int
    var iroff3: Int
    var ierro: Int
    var one_sign: Bool
    var small: Float64
    var erlarg: Float64
    var ertest: Float64
    var correc: Float64
    var levmax: Int

    def __init__(out self, var asked: List[Float64], pointed: Bool, eps_abs: Float64, eps_rel: Float64, limit: Int):
        """`asked`: the first interval, or with points the first ones in order."""
        self.list = QuadList(limit)
        self.asked = asked^
        self.done = False
        self.ier = 0
        self.result = 0.0
        self.abserr = 0.0
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.pointed = pointed
        self.started = False
        self.levels = List[Int]()
        self.raised = List[Int]()
        self.area = 0.0
        self.errsum = 0.0
        self.size = 0.0
        self.table = List[Float64](length=_TABLE, fill=0.0)
        self.recent = List[Float64](length=3, fill=0.0)
        self.numrl2 = 1 if pointed else 2
        self.nres = 0
        self.ktmin = 0
        self.extrap = False
        self.noext = False
        self.iroff1 = 0
        self.iroff2 = 0
        self.iroff3 = 0
        self.ierro = 0
        self.one_sign = False
        self.small = 0.0
        self.erlarg = 0.0
        self.ertest = 0.0
        self.correc = 0.0
        self.levmax = 1

    def bound(self, value: Float64) -> Float64:
        return max(max(self.eps_abs, qp_mul(self.eps_rel, abs(value))), qp_mul(QP_FLOOR, self.size))

    def take(mut self, parts: List[QuadPart], at: Int):
        """The answers of `asked`, from parts[at] on; `asked` then holds the next round's intervals, or `done`."""
        if not self.started:
            self._first(parts, at)
        else:
            self._next(parts[at], parts[at + 1])
        self.asked.clear()
        if not self.done:
            var k = self.list.worst
            var middle = qp_mul(0.5, self.list.a[k] + self.list.b[k])
            self.asked.append(self.list.a[k])
            self.asked.append(middle)
            self.asked.append(middle)
            self.asked.append(self.list.b[k])

    def _first(mut self, parts: List[QuadPart], at: Int):
        self.started = True
        var n = len(self.asked) // 2
        for i in range(n):  # driver-loop: over the first intervals
            var p = parts[at + i]
            self.result += p.area
            self.abserr += p.error
            self.size += p.size
            self.levels.append(0)
            self.list.add(self.asked[2 * i], self.asked[2 * i + 1], p)
        for i in range(n):  # driver-loop: over the first intervals
            var raised = self.pointed and self.list.e[i] == parts[at + i].spread and self.list.e[i] != 0.0
            self.raised.append(1 if raised else 0)
            if raised:
                self.list.e[i] = self.abserr
            self.errsum += self.list.e[i]
        var bound = self.bound(self.result)
        self.one_sign = abs(self.result) >= qp_mul(1.0 - 50.0 * QP_EPS, self.size)
        self.area = self.result
        self.ertest = bound
        self.erlarg = self.errsum
        self.table[0] = self.result
        if self.pointed:
            for i in range(n - 1):  # driver-loop: over the first intervals (their order by error, qagp's)
                var best = i
                for j in range(i + 1, n):  # driver-loop: over the first intervals
                    if self.list.e[self.list.order[best]] <= self.list.e[self.list.order[j]]:
                        best = j
                var held = self.list.order[i]
                self.list.order[i] = self.list.order[best]
                self.list.order[best] = held
            self.done = self.abserr <= bound
        else:
            self.small = qp_mul(0.375, abs(self.asked[1] - self.asked[0]))
            self.done = (self.abserr <= bound and self.abserr != parts[at].spread) or self.abserr == 0.0
        # (qags' test for a first error made of rounding alone cannot hold: the bound is above that error)
        self.list.take(0)
        if not (abs(self.result) <= QP_HUGE):  # a value that is not finite: no halving mends it
            self.done = True
            self.ier = 3
        elif not self.done and self.list.limit <= n:
            self.done = True
            self.ier = 1
        if not self.done:
            self.abserr = QP_HUGE

    def _next(mut self, p: QuadPart, q: QuadPart):
        """One pass of qags', qagi's or qagp's loop, from its two rules to its last line."""
        var k = self.list.worst
        var last = len(self.list.e) + 1
        var middle = self.asked[1]
        var small = self.list.too_small(middle)
        var width = abs(middle - self.asked[0])
        var area12 = p.area + q.area
        var error12 = p.error + q.error
        var before = self.list.error
        self.errsum += error12 - before
        self.area += area12 - self.list.r[k]
        self.size += p.size + q.size - self.list.s[k]
        if p.spread != p.error and q.spread != q.error:
            if (abs(self.list.r[k] - area12) <= qp_mul(1e-5, abs(area12)) and error12 >= qp_mul(0.99, before)):
                if self.extrap:
                    self.iroff2 += 1
                else:
                    self.iroff1 += 1
            if last > 10 and error12 > before:
                self.iroff3 += 1
        var level = self.levels[k] + 1
        self.levels[k] = level
        self.levels.append(level)
        var bound = self.bound(self.area)
        if self.iroff1 + self.iroff2 >= 10 or self.iroff3 >= 20:
            self.ier = 2
        if self.iroff2 >= 5:
            self.ierro = 3
        if last == self.list.limit:
            self.ier = 1
        if small:
            self.ier = 4
        self.list.split(middle, p, q)
        if not (abs(self.area) <= QP_HUGE):
            self.ier = 4  # `_finish` answers 3
        if self.errsum <= bound:
            if self.ier == 1:  # met with the last interval allowed
                self.ier = 0
            self._sum()
            return
        if self.ier != 0:
            self._end()
            return
        if not self.pointed and last == 2:
            self.erlarg = self.errsum
            self.ertest = bound
            self.table[1] = self.area
            return
        if self.noext:
            return
        self.erlarg -= before
        if (level + 1 <= self.levmax) if self.pointed else (width > self.small):
            self.erlarg += error12
        if not self.extrap:
            if self._large():  # the next interval is not among the smallest yet
                return
            self.extrap = True
            self.list.rank = 1
        if self.ierro != 3 and self.erlarg > self.ertest:
            # the smallest interval has the largest error: halve the larger ones first
            var end = last if last <= 2 + self.list.limit // 2 else self.list.limit + 3 - last
            for r in range(self.list.rank, end):  # driver-loop: over the intervals by error
                self.list.take(r)
                if self._large():
                    return
                self.list.rank = r + 1
        self.numrl2 += 1
        self.table[self.numrl2 - 1] = self.area
        if not (self.pointed and self.numrl2 <= 2):
            var found = self._extrapolate()
            var limit_value = found[0]
            var limit_error = found[1]
            self.ktmin += 1
            if self.ktmin > 5 and self.abserr < qp_mul(1e-3, self.errsum):
                self.ier = 5
            if limit_error < self.abserr:
                self.ktmin = 0
                self.abserr = limit_error
                self.result = limit_value
                self.correc = self.erlarg
                self.ertest = self.bound(limit_value)
                if self.abserr <= self.ertest:
                    self._end()
                    return
            if self.numrl2 == 1:
                self.noext = True
            if self.ier == 5:
                self._end()
                return
        self.list.take(0)
        self.extrap = False
        self.levmax += 1
        self.small = qp_mul(self.small, 0.5)
        self.erlarg = self.errsum

    def _large(self) -> Bool:
        if self.pointed:
            return self.levels[self.list.worst] + 1 <= self.levmax
        return self.list.width() > self.small

    def _sum(mut self):
        """The sum of the intervals is the answer."""
        self.result = self.list.total()
        self.abserr = self.errsum
        self._finish()

    def _finish(mut self):
        self.done = True
        if self.ier > 2:
            self.ier -= 1

    def _end(mut self):
        """qags' last test: the extrapolated answer, or the sum; and whether the integral diverges."""
        if self.abserr == QP_HUGE:
            self._sum()
            return
        if self.ier + self.ierro != 0:
            if self.ierro == 3:
                self.abserr += self.correc
            if self.ier == 0:
                self.ier = 3
            if self.result != 0.0 and self.area != 0.0:
                if self.abserr / abs(self.result) > self.errsum / abs(self.area):
                    self._sum()
                    return
            elif self.abserr > self.errsum:
                self._sum()
                return
            elif self.area == 0.0:
                self._finish()
                return
        if self.one_sign or max(abs(self.result), abs(self.area)) > qp_mul(0.01, self.size):
            var ratio = self.result / self.area
            if ratio < 0.01 or ratio > 100.0 or self.errsum > abs(self.area):
                self.ier = 6
        self._finish()

    def _extrapolate(mut self) -> Tuple[Float64, Float64]:
        """qelg: the epsilon algorithm on the table's numrl2 sums; its limit and its error."""
        var n = self.numrl2
        self.nres += 1
        var error = QP_HUGE
        var result = self.table[n - 1]
        if n < 3:
            return (result, max(error, qp_mul(5.0 * QP_EPS, abs(result))))
        self.table[n + 1] = self.table[n - 1]
        var fresh = (n - 1) // 2
        self.table[n - 1] = QP_HUGE
        var count = n
        var k1 = n - 1
        for i in range(fresh):  # small-loop(the table's diagonal, at most 25)
            var res = self.table[k1 + 2]
            var e0 = self.table[k1 - 2]
            var e1 = self.table[k1 - 1]
            var e2 = res
            var delta2 = e2 - e1
            var err2 = abs(delta2)
            var tol2 = qp_mul(max(abs(e2), abs(e1)), QP_EPS)
            var delta3 = e1 - e0
            var err3 = abs(delta3)
            var tol3 = qp_mul(max(abs(e1), abs(e0)), QP_EPS)
            if err2 <= tol2 and err3 <= tol3:  # e0, e1 and e2 agree: converged
                return (res, max(err2 + err3, qp_mul(5.0 * QP_EPS, abs(res))))
            var e3 = self.table[k1]
            self.table[k1] = e1
            var delta1 = e1 - e3
            var err1 = abs(delta1)
            var tol1 = qp_mul(max(abs(e1), abs(e3)), QP_EPS)
            if err1 <= tol1 or err2 <= tol2 or err3 <= tol3:
                n = 2 * i + 1
                break
            var ss = 1.0 / delta1 + 1.0 / delta2 - 1.0 / delta3
            if abs(qp_mul(ss, e1)) <= 1e-4:  # an irregular table: its later part is dropped
                n = 2 * i + 1
                break
            res = e1 + 1.0 / ss
            self.table[k1] = res
            k1 -= 2
            var own = err2 + abs(res - e2) + err3
            if own <= error:
                error = own
                result = res
        if n == 50:
            n = 49
        var ib = 1 if count % 2 == 0 else 0
        for _ in range(fresh + 1):  # small-loop(the table, shifted by one diagonal)
            self.table[ib] = self.table[ib + 2]
            ib += 2
        if count != n:
            for i in range(n):  # small-loop(the table)
                self.table[i] = self.table[count - n + i]
        self.numrl2 = n
        if self.nres < 4:
            self.recent[self.nres - 1] = result
            error = QP_HUGE
        else:
            error = (abs(result - self.recent[2]) + abs(result - self.recent[1]) + abs(result - self.recent[0]))
            self.recent[0] = self.recent[1]
            self.recent[1] = self.recent[2]
            self.recent[2] = result
        return (result, max(error, qp_mul(5.0 * QP_EPS, abs(result))))


struct QawState(Copyable, Movable):
    """qawc (a pole c inside the range) and qaws (algebraic and logarithmic factors at the ends): halving without
    extrapolation, the rule of an interval chosen by the driver (optimize/quad_weights.mojo)."""

    var list: QuadList
    var asked: List[Float64]
    var done: Bool
    var ier: Int
    var result: Float64
    var abserr: Float64
    var eps_abs: Float64
    var eps_rel: Float64
    var cauchy: Bool
    var c: Float64
    var low: Float64
    var high: Float64
    var started: Bool
    var area: Float64
    var errsum: Float64
    var size: Float64
    var iroff1: Int
    var iroff2: Int

    def __init__(out self, a: Float64, b: Float64, cauchy: Bool, c: Float64, eps_abs: Float64, eps_rel: Float64,
                 limit: Int):
        self.list = QuadList(limit)
        self.asked = [a, b]
        if not cauchy:
            var middle = qp_mul(0.5, a + b)
            self.asked = [a, middle, middle, b]
        self.done = False
        self.ier = 0
        self.result = 0.0
        self.abserr = 0.0
        self.eps_abs = eps_abs
        self.eps_rel = eps_rel
        self.cauchy = cauchy
        self.c = c
        self.low = a
        self.high = b
        self.started = False
        self.area = 0.0
        self.errsum = 0.0
        self.size = 0.0
        self.iroff1 = 0
        self.iroff2 = 0

    def bound(self, value: Float64) -> Float64:
        return max(max(self.eps_abs, qp_mul(self.eps_rel, abs(value))), qp_mul(QP_FLOOR, self.size))

    def take(mut self, parts: List[QuadPart], at: Int):
        if not self.started:
            self.started = True
            var n = len(self.asked) // 2
            for i in range(n):  # small-loop(the first interval, or two)
                self.list.add(self.asked[2 * i], self.asked[2 * i + 1], parts[at + i])
                self.area += parts[at + i].area
                self.errsum += parts[at + i].error
                self.size += parts[at + i].size
            if n == 2 and self.list.e[1] > self.list.e[0]:
                self.list.order[0] = 1
                self.list.order[1] = 0
            self.list.take(0)
            var bound = self.bound(self.area)
            if self.cauchy:
                self.done = self.errsum < min(qp_mul(0.01, abs(self.area)), bound)
            else:
                self.done = self.errsum <= bound
            if not self.done and self.list.limit <= n:
                self.done = True
                self.ier = 1
        else:
            self._next(parts[at], parts[at + 1])
        if not (abs(self.area) <= QP_HUGE):
            self.done = True
            self.ier = 3
        self.result = self.list.total()
        self.abserr = self.errsum
        self.asked.clear()
        if not self.done:
            var left = self.list.a[self.list.worst]
            var right = self.list.b[self.list.worst]
            var middle = qp_mul(0.5, left + right)
            if self.cauchy:  # the pole is never an end of an interval
                if self.c <= middle and self.c > left:
                    middle = qp_mul(0.5, self.c + right)
                elif self.c > middle and self.c < right:
                    middle = qp_mul(0.5, left + self.c)
            self.asked.append(left)
            self.asked.append(middle)
            self.asked.append(middle)
            self.asked.append(right)

    def _next(mut self, p: QuadPart, q: QuadPart):
        var k = self.list.worst
        var last = len(self.list.e) + 1
        var middle = self.asked[1]
        var small = self.list.too_small(middle)
        var area12 = p.area + q.area
        var error12 = p.error + q.error
        var before = self.list.error
        self.errsum += error12 - before
        self.area += area12 - self.list.r[k]
        self.size += p.size + q.size - self.list.s[k]
        # rounding is looked for on the intervals the plain rule integrates
        var plain = p.spread >= 0.0 and q.spread >= 0.0 and p.spread != p.error and q.spread != q.error
        if plain:
            if abs(self.list.r[k] - area12) < qp_mul(1e-5, abs(area12)) and error12 >= qp_mul(0.99, before):
                self.iroff1 += 1
            if last > 10 and error12 > before:
                self.iroff2 += 1
        var bound = self.bound(self.area)
        if self.errsum > bound:
            if last == self.list.limit:
                self.ier = 1
            if self.iroff1 >= 6 or self.iroff2 >= 20:
                self.ier = 2
            if small:
                self.ier = 3
        self.list.split(middle, p, q)
        self.done = self.ier != 0 or self.errsum <= bound
