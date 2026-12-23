# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""QUADPACK's adaptive integrators as states that ask and are answered (lane w751; R. Piessens, E. de Doncker-Kapenga,
C. W. Ueberhuber, D. K. Kahaner, "QUADPACK", Springer 1983: qags, qagi, qagp and qawo in `QagState`, qawc and qaws in
`QawState`, qawf in `QawfState`, their order of intervals `qpsrt` and the epsilon algorithm `qelg`; written from the
published definitions). A state names the intervals it needs
(`asked`: a and b of each), its driver has them integrated on the column, all of a round at once, and hands back one
`QuadPart` each. What is here is the choice of the next interval, the extrapolation and the stopping tests: host
structure over intervals, no loop over the integrand's values.

THE NOISE OF THE VALUES. A program's values are float32, so QUADPACK's machine constants are float32's, as its single
precision routines take them: an interval's error is at least 50 eps times the integral of |f| over it. No halving brings
the sum of those errors under 100 eps (1.2e-5) times the integral of |f| over the range, so an integration ends there,
whatever tolerance was asked for. Where the error is then still above the tolerance the code is 2, QUADPACK's word that
rounding prevents it (`code`): scipy's default tolerances, made for float64, end so. The error answered is the estimate
itself.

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


def qp_code(ier: Int, error: Float64, eps_abs: Float64, relative: Float64) -> Int:
    return 2 if ier == 0 and error > max(eps_abs, relative) else ier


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
    """qags on [a, b], qagi on (0, 1] (the driver changes the variable), qagp on the intervals between points, or qawo:
    f times cos(omega x) or sin(omega x) on [a, b], whose sums are extrapolated only once the intervals are so short that
    the plain rule serves them."""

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
    var sums: EpsilonTable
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
    var wave: Bool       # qawo, and its |omega|
    var omega: Float64
    var ready: Bool      # the extrapolation may start (qawo's extall)
    var measure: Float64  # the integral of |f| the test of divergence compares with

    def __init__(out self, var asked: List[Float64], pointed: Bool, eps_abs: Float64, eps_rel: Float64, limit: Int,
                 wave: Bool = False, omega: Float64 = 0.0):
        """`asked`: the first interval, or with points the first ones in order. With `wave` the driver sets `measure`
        before the first answers are taken: a sum of an oscillating rule's |weight f| is no measure of |f|."""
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
        self.sums = EpsilonTable()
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
        self.wave = wave
        self.omega = omega
        self.ready = True
        self.measure = 0.0

    def bound(self, value: Float64) -> Float64:
        return max(max(self.eps_abs, qp_mul(self.eps_rel, abs(value))), qp_mul(QP_FLOOR, self.size))

    def code(self) -> Int:
        """QUADPACK's ier: 2 too where the integration ended at the values' rounding, above the tolerance asked for."""
        return qp_code(self.ier, self.abserr, self.eps_abs, qp_mul(self.eps_rel, abs(self.result)))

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
        self.one_sign = abs(self.result) >= qp_mul(1.0 - 50.0 * QP_EPS, self.measure if self.wave else self.size)
        self.area = self.result
        self.ertest = bound
        self.erlarg = self.errsum
        var plain = True  # the first interval takes the plain rule: its sum is the table's first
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
            var width = abs(self.asked[1] - self.asked[0])
            self.small = qp_mul(0.75, width)
            if self.wave:  # an interval takes the plain rule where half its width times omega is at most 2
                self.ready = qp_mul(qp_mul(0.25, width), self.omega) <= 2.0
                plain = qp_mul(qp_mul(0.5, width), self.omega) <= 2.0
            self.done = (self.abserr <= bound and (self.wave or self.abserr != parts[at].spread)) or self.abserr == 0.0
        if plain:
            self.sums.add(self.result)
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
        """One pass of qags', qagi's, qagp's or qawo's loop, from its two rules to its last line."""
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
        if not self.pointed and last == 2 and self.ready:
            self.small = qp_mul(self.small, 0.5)
            self.erlarg = self.errsum
            self.ertest = bound
            self.sums.add(self.area)
            return
        if self.noext:
            return
        if not self.ready:  # qawo's wait for an interval that the plain rule serves
            var next = self.list.width()
            if next <= self.small:
                self.small = qp_mul(self.small, 0.5)
                if qp_mul(qp_mul(0.25, next), self.omega) <= 2.0:
                    self.ready = True
                    self.ertest = bound
                    self.erlarg = self.errsum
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
        self.sums.add(self.area)
        if self.sums.count > 2:
            var found = self.sums.limit()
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
            if self.sums.count == 1:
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
        var measure = self.measure if self.wave else self.size
        if self.one_sign or max(abs(self.result), abs(self.area)) > qp_mul(0.01, measure):
            var ratio = self.result / self.area
            if ratio < 0.01 or ratio > 100.0 or self.errsum > abs(self.area):
                self.ier = 6
        self._finish()


struct EpsilonTable(Copyable, Movable):
    """qelg: the epsilon algorithm on a sequence of sums. `count` of them are in the table (qelg keeps at most 50, and
    drops the part of an irregular one); `calls` limits were asked for, the last three kept for the error."""

    var table: List[Float64]
    var recent: List[Float64]
    var count: Int
    var calls: Int

    def __init__(out self):
        self.table = List[Float64](length=_TABLE, fill=0.0)
        self.recent = List[Float64](length=3, fill=0.0)
        self.count = 0
        self.calls = 0

    def add(mut self, value: Float64):
        self.table[self.count] = value
        self.count += 1

    def limit(mut self) -> Tuple[Float64, Float64]:
        """The sequence's limit and its error."""
        var n = self.count
        self.calls += 1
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
                self.table[n - 1] = self.table[n + 1]  # (qelg leaves its mark there; the next sum follows this one)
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
        self.count = n
        if self.calls < 4:
            self.recent[self.calls - 1] = result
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

    def code(self) -> Int:
        """QagState's `code`."""
        return qp_code(self.ier, self.abserr, self.eps_abs, qp_mul(self.eps_rel, abs(self.result)))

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


#: qawf: a cycle's share of the tolerance is the one before it times 0.9
comptime _SHARE = Float64(0.9)


struct QawfState(Copyable, Movable):
    """qawf: f times cos(omega x) or sin(omega x) from a to infinity, as the sum of qawo's integrals over cycles of an odd
    number of half periods, whose partial sums the epsilon algorithm extrapolates. The driver integrates the cycles,
    several side by side; `take` reads them in their order."""

    var eps_abs: Float64
    var limlst: Int
    var eps: Float64      # the next cycle's tolerance is eps times share
    var share: Float64
    var sums: EpsilonTable
    var total: Float64
    var errsum: Float64
    var size: Float64
    var correc: Float64
    var ktmin: Int
    var done: Bool
    var ier: Int
    var result: Float64
    var abserr: Float64
    var values: List[Float64]  # one a cycle: its integral, its error, its code
    var errors: List[Float64]
    var codes: List[Int]

    def __init__(out self, eps_abs: Float64, limlst: Int):
        self.eps_abs = eps_abs
        self.limlst = limlst
        self.eps = qp_mul(eps_abs, 1.0 - _SHARE)
        self.share = 1.0
        self.sums = EpsilonTable()
        self.total = 0.0
        self.errsum = 0.0
        self.size = 0.0
        self.correc = 0.0
        self.ktmin = 0
        self.done = False
        self.ier = 0
        self.result = 0.0
        self.abserr = 0.0
        self.values = List[Float64]()
        self.errors = List[Float64]()
        self.codes = List[Int]()

    def code(self) -> Int:
        """QagState's `code`; the tolerance is absolute."""
        return qp_code(self.ier, self.abserr, self.eps_abs, 0.0)

    def tolerance(self, ahead: Int) -> Float64:
        """That of the cycle `ahead` of the next one."""
        var v = qp_mul(self.eps, self.share)
        for _ in range(ahead):  # small-loop(the cycles of a round)
            v = qp_mul(v, _SHARE)
        return v

    def take(mut self, cycle: QagState):
        self.values.append(cycle.result)
        self.errors.append(cycle.abserr)
        self.codes.append(cycle.code())
        var count = len(self.values)
        self.errsum += cycle.abserr
        self.size += cycle.size
        self.total += cycle.result
        self.share = qp_mul(self.share, _SHARE)
        var bound = max(self.eps_abs, qp_mul(QP_FLOOR, self.size))
        var direct = self.errsum + qp_mul(50.0, abs(cycle.result))  # the error of the plain sum
        if not (abs(self.total) <= QP_HUGE):  # a value that is not finite: no later cycle mends it
            self.ier = 7
            self._plain(direct)
            return
        if direct <= bound and count >= 6:
            self._plain(direct)
            return
        self.correc = max(self.correc, cycle.abserr)
        if cycle.ier != 0:
            self.eps = max(qp_mul(self.eps_abs, 1.0 - _SHARE), qp_mul(0.1, self.correc))
            self.ier = 7
        if self.ier == 7 and direct <= qp_mul(10.0, self.correc) and count > 5:
            self._plain(direct)
            return
        self.sums.add(self.total)
        if count < 3:
            return
        if count == self.limlst:
            self.ier = 1
        var found = self.sums.limit()
        self.ktmin += 1
        if self.ktmin >= 15 and self.abserr <= qp_mul(1e-3, direct):
            self.ier = 4
        if found[1] <= self.abserr or count == 3:
            self.result = found[0]
            self.abserr = found[1]
            self.ktmin = 0
            var ends = qp_mul(10.0, self.correc)
            if self.abserr + ends <= bound or (self.abserr <= bound and ends >= bound):
                self._extrapolated(direct)
                return
        if self.ier != 0 and self.ier != 7:
            self._extrapolated(direct)

    def _plain(mut self, direct: Float64):
        """The sum of the cycles is the answer."""
        self.done = True
        self.result = self.total
        self.abserr = direct

    def _extrapolated(mut self, direct: Float64):
        """The extrapolated sum, unless a code was met and the plain one looks better."""
        self.done = True
        self.abserr += qp_mul(10.0, self.correc)
        if self.ier == 0:
            return
        if self.result != 0.0 and self.total != 0.0:
            if self.abserr / abs(self.result) > direct / abs(self.total):
                self._plain(direct)
                return
        elif self.abserr > self.errsum:
            self._plain(direct)
            return
        elif self.total == 0.0:
            return
        if self.ier != 7:
            self.abserr += direct - self.errsum
