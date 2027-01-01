# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""optimize.minimize_robust OVER MORE SCENARIOS THAN A QUADRATIC PROGRAM TAKES (lane w1432): which of them its rows are written for, and the sums over all
of them that its rows are not.

THE SET. A scenario is a row of the problem (optimize/robust_program.mojo) where f_s - t <= 0, f_s - t <= e_s or c + g_s + w_s >= 0 has to hold. A problem
with some of the rows left out, and with them their own e_s or w_s, which are then 0, allows every point the whole one does and has no larger value there:
where its solution breaks no row that was left out it is the whole problem's. So the rows are written for a SET of at most ROBUST_MOST scenarios of f and as
many of g; after each solve every scenario is evaluated at the solution, the ones it breaks the most join, and the problem is solved again, from there, until
none is broken by more than a share tol of the value (`grow`). Where a set is full, the scenarios that are clear of their rows leave it.

THE SUM (`answer`). A mean, and a tail of more scenarios than a set holds, have no rows: the solve asks their value and slopes at its points
(optimize/robust_rounds.mojo), and each is one weighted sum over every scenario. Of a tail (the conditional value at risk of the losses, f or -g) the weights
at x are 1 / mass for a loss above the value at risk, the mass-th largest one, and for those at it what is left of 1, shared equally: that sum is the tail's
mean itself, and its slopes are the mean's.

THE TAIL IN TWO PARTS (`parted`, `crossed`). That mean has a corner wherever a scenario passes the value at risk, and a solution may lie on several. Near it
the ROBUST_NEAR scenarios nearest to the value at risk t are rows, with their excess e_s as in a small tail, and of the others those above t count f_s - t with
the weight 1 / mass and those below nothing. Neither is more than the larger of f_s - t and 0, so again the problem has no larger value than the whole one, and a
solution at which every one of them lies on its side of t is the whole problem's.

THE EVALUATIONS are launches over all scenarios of ROBUST_UNITS units (optimize/robust_body.mojo): a few words a unit come home, and no scenario's value does. The
scenarios lie on the device in one block, or in as many as core/device_room.mojo leaves room for, sent one after another; a unit goes on over the blocks with the
numbers it had, so no answer depends on them (checks/native_tests/device_room_batches_suite.mojo).

State: none. Unsafe memory operations: none but the run's own words."""
from std.math import ceil
from std.memory import bitcast, unsafe_memcpy
from checks.numerics import _nd_inf
from core.device_room import device_room
from optimize.device import _opt_ctx
from optimize.robust_body import (
    RN_ABOVE, RN_AT, RN_COUNT, RN_FIRST, RN_LEN, RN_LEVEL, RN_PREFIX, RN_SHIFT, RQ_BINS, RQ_COUNT, RQ_F, RQ_G, RQ_LEN, RQ_LINE, RQ_LINES, RQ_MEMBERS,
    RQ_MOST, RQ_N, RQ_NOW, RQ_P, RQ_PARTS, RQ_POINT, RQ_SCENARIOS, RQ_UNITS, RQ_VALUES, RQ_WEIGHTS, RS_WORDS,
)
from optimize.robust_program import ROBUST_MOST
from optimize.search_cells import (
    SU_ROBUST_BIN, SU_ROBUST_BIN_SUM, SU_ROBUST_CROSS, SU_ROBUST_FOLD, SU_ROBUST_MEMBER, SU_ROBUST_NEAR, SU_ROBUST_PART, SU_ROBUST_SCAN,
    SU_ROBUST_VALUE, SU_ROBUST_WEIGH,
)
from optimize.search_request import plan_slots
from optimize.search_run import SearchRun

#: the most units of a launch over the scenarios
comptime ROBUST_UNITS = 1024
#: the scenarios that join a set in one round, and the ones a set begins with beside its tail
comptime ROBUST_JOIN = 64
#: the solves of one call
comptime ROBUST_ROUNDS = 64
#: the scenarios about the value at risk that are rows where a tail is in two parts: three quarters of a set
comptime ROBUST_NEAR = 192
comptime _EPS = Float32(4.7683716e-07)  # four units in the last place of 1


def robust_place(mass: Float64) -> Int:
    """Which loss, counted from the largest, is the value at risk of a tail of `mass` scenarios, not always a whole number."""
    return max(Int(ceil(mass - 1e-9)), 1)


struct RobustSets[DEVICE: Bool](Movable):
    """The two sets of a call and the run that evaluates the scenarios. Function 0 is f, 1 is g."""
    var f: List[Int]
    var g: List[Int]
    var run: SearchRun[Self.DEVICE]
    var n: Int
    var p: Int
    var count: Int
    var units: Int
    var block: Int      # the scenarios that lie in the run at once
    var laid: Int       # the first one that lies there now (-1: none yet)
    var q: List[Int32]
    var now: List[Float32]
    #: which functions have a set that grows (the others have no rows, or their sum)
    var rows_f: Bool
    var rows_g: Bool
    #: of a function that is a tail: its mass; 0: its weights stand (a mean's, or a tail's in two parts)
    var mass: List[Float64]
    var wide: Int       # the words of a line
    var scenarios: List[Float32]

    def __init__(out self, n: Int, p: Int, f_plan: List[Float32], g_plan: List[Float32], scenarios: List[Float32], rows_f: Bool, rows_g: Bool) raises:
        """The plans of f and g as programs of (x, u), args bound; an empty one: that function is not evaluated. `rows_f`, `rows_g`: its set grows; a
        function without one is summed."""
        var count = len(scenarios) // p
        self.n = n
        self.p = p
        self.count = count
        self.units = min(count, ROBUST_UNITS)
        self.rows_f = rows_f
        self.rows_g = rows_g
        self.mass = [0.0, 0.0]
        self.f = List[Int]()
        self.g = List[Int]()
        self.scenarios = scenarios.copy()
        self.wide = n + 2 * ROBUST_MOST + 4  # (z: x, t, c, a slack and an excess a row of each set; and one more)
        self.laid = -1
        var block = count
        comptime if Self.DEVICE:
            # (the answer does not depend on the blocks: module note THE EVALUATIONS)
            var left = device_room(_opt_ctx(), count, 4 * p)
            if left < count:
                block = max(left // self.units, 1) * self.units
        self.block = block
        var sums = (len(f_plan) > 0 and not rows_f) or (len(g_plan) > 0 and not rows_g)
        var q = List[Int32](length=RQ_LEN, fill=Int32(-1))
        q[RQ_N] = Int32(n)
        q[RQ_P] = Int32(p)
        q[RQ_COUNT] = Int32(count)
        q[RQ_UNITS] = Int32(self.units)
        q[RQ_MOST] = Int32(ROBUST_MOST)
        q[RQ_LINE] = Int32(self.wide)
        var at = self.units * RS_WORDS
        q[RQ_POINT] = Int32(at)
        at += n + 2
        q[RQ_MEMBERS] = Int32(at)
        at += 4 * ROBUST_MOST
        q[RQ_NOW] = Int32(at)
        at += RN_LEN
        if sums:
            q[RQ_LINES] = Int32(at)
            at += 4 * self.wide
            q[RQ_BINS] = Int32(at)
            at += 256 * (self.units + 1)
            q[RQ_PARTS] = Int32(at)
            at += 2 * self.units * (n + 1)
            q[RQ_VALUES] = Int32(at)
            at += count
            q[RQ_WEIGHTS] = Int32(at)
            at += 2 * count
        q[RQ_SCENARIOS] = Int32(at)
        if at + block * p > 2147483647:
            raise Error("ValueError: mojolearn.optimize.minimize_robust: the scenarios hold " + String(count * p) + " numbers, and a call's words are "
                        + "counted by 32-bit whole numbers: give fewer scenarios, or fewer numbers in each")
        var a = List[Float32](capacity=len(f_plan) + len(g_plan))
        var slots = 1
        if len(f_plan) > 0:
            q[RQ_F] = Int32(0)
            a.extend(f_plan.copy())
            slots = plan_slots(f_plan)
        if len(g_plan) > 0:
            q[RQ_G] = Int32(len(a))
            a.extend(g_plan.copy())
            slots = max(slots, plan_slots(g_plan))
        self.q = q.copy()
        self.now = List[Float32](length=RN_LEN, fill=Float32(0))
        var work = (len(f_plan) + len(g_plan)) * max(count // self.units, 1)
        # (a unit's scratch: the values and the adjoints of a program, and its slopes in every number it is given)
        self.run = SearchRun[Self.DEVICE](a^, q^, at + block * p, 2 * slots + n + p, max(self.units, 2 * ROBUST_MOST), work)

    # ------------------------------------------------------------ launches

    def _over[OP: Int](mut self, units: Int, base: Int = 0) raises:
        """Units base .. base + units - 1 of OP over every block of scenarios. One that lies there already is not sent again."""
        var first = 0
        while first < self.count:  # driver-loop: over the blocks (one unless the device has no room)
            var many = min(self.block, self.count - first)
            if self.laid != first:
                var words = List[Float32](length=many * self.p, fill=Float32(0))
                unsafe_memcpy(dest=words.unsafe_ptr(), src=self.scenarios.unsafe_ptr().unsafe_offset(first * self.p), count=many * self.p)
                self.run.write(Int(self.q[RQ_SCENARIOS]), words)
                self.now[RN_FIRST] = Float32(first)
                self.now[RN_COUNT] = Float32(many)
                self.run.write(Int(self.q[RQ_NOW]), self.now)
                self.laid = first
            self.run.run[OP](units, 0, base)
            first += many

    def _ask(mut self, level: Float32, above: Float32, same: Float32) raises:
        self.now[RN_LEVEL] = level
        self.now[RN_ABOVE] = above
        self.now[RN_AT] = same
        self.run.write(Int(self.q[RQ_NOW]), self.now)

    # ------------------------------------------------------------ the sets

    def rows(self, of_g: Bool) -> List[Float32]:
        """The scenarios of a set, by rows."""
        var made = List[Float32]()
        for k in range(len(self.g) if of_g else len(self.f)):  # small-loop(a set: at most ROBUST_MOST)
            var i = self.g[k] if of_g else self.f[k]
            for j in range(self.p):  # small-loop(a scenario's numbers)
                made.append(self.scenarios[i * self.p + j])
        return made^

    def begin(mut self, x: List[Float32], tail_f: Int, tail_g: Int) raises:
        """The first sets: the scenarios found worst at x, as many as a tail needs and ROBUST_JOIN more, or ROBUST_JOIN."""
        if not (self.rows_f or self.rows_g):
            return
        var found = self._scan(x, Float32(0), Float32(0))
        if self.rows_f:
            self.f = _worst(found, 0, self.units, self.f, -_nd_inf(), min(tail_f + ROBUST_JOIN, ROBUST_MOST))
        if self.rows_g:
            self.g = _worst(found, 2, self.units, self.g, -_nd_inf(), min(tail_g + ROBUST_JOIN, ROBUST_MOST))

    def grow(mut self, x: List[Float32], t: Float32, c: Float32, tol: Float32, where: String) raises -> Bool:
        """Whether the solution x, with the values t and c, breaks no scenario beyond the sets that grow; where it does, they have joined."""
        if not (self.rows_f or self.rows_g):
            return True
        var found = self._scan(x, t, c)
        var near_f = robust_near(tol, t)
        var near_g = robust_near(tol, c)
        var more_f = List[Int]()
        var more_g = List[Int]()
        if self.rows_f:
            more_f = _worst(found, 0, self.units, self.f, near_f, ROBUST_JOIN)
        if self.rows_g:
            more_g = _worst(found, 2, self.units, self.g, near_g, ROBUST_JOIN)
        if len(more_f) == 0 and len(more_g) == 0:
            return True
        if len(self.f) + len(more_f) > ROBUST_MOST or len(self.g) + len(more_g) > ROBUST_MOST:
            # (the solve's words are still at its point: `_scan` wrote them)
            var words = List[Float32](length=2 * ROBUST_MOST, fill=Float32(-1))
            for k in range(len(self.f) if self.rows_f else 0):  # small-loop(a set)
                words[k] = Float32(self.f[k])
            for k in range(len(self.g) if self.rows_g else 0):  # small-loop(a set)
                words[ROBUST_MOST + k] = Float32(self.g[k])
            var at = Int(self.q[RQ_MEMBERS])
            self.run.write(at, words)
            self._over[SU_ROBUST_MEMBER](2 * ROBUST_MOST)
            var held = self.run.words(at + 2 * ROBUST_MOST, 2 * ROBUST_MOST)
            if len(self.f) + len(more_f) > ROBUST_MOST:
                self.f = _pressed(self.f, held, 0, near_f)
            if len(self.g) + len(more_g) > ROBUST_MOST:
                self.g = _pressed(self.g, held, ROBUST_MOST, near_g)
        if (len(more_f) > 0 and len(self.f) >= ROBUST_MOST) or (len(more_g) > 0 and len(self.g) >= ROBUST_MOST):
            raise Error("ValueError: " + where + ": more than " + String(ROBUST_MOST) + " scenarios bear on the solution at once, and a solve holds no "
                        + "more: give fewer scenarios, or a measure of a smaller tail")
        for k in range(min(len(more_f), ROBUST_MOST - len(self.f))):  # small-loop(the ones that join)
            self.f.append(more_f[k])
        for k in range(min(len(more_g), ROBUST_MOST - len(self.g))):  # small-loop(as above)
            self.g.append(more_g[k])
        return False

    def _scan(mut self, x: List[Float32], t: Float32, c: Float32) raises -> List[Float32]:
        self._stand(x, t, c)
        self._over[SU_ROBUST_SCAN](self.units)
        return self.run.words(0, self.units * RS_WORDS)

    def _stand(mut self, x: List[Float32], t: Float32, c: Float32) raises:
        var words = x.copy()
        words.append(t)
        words.append(c)
        self.run.write(Int(self.q[RQ_POINT]), words)

    # ------------------------------------------------------------ the sums

    def meant(mut self) raises:
        """f's weights are a mean's: 1 over the count each."""
        self.mass[0] = 0.0
        var share = Float32(1.0 / Float64(self.count))
        self._ask(-_nd_inf(), share, share)
        self.run.run[SU_ROBUST_WEIGH](self.units)  # (before any loss is written: every word there is 0)

    def lined(mut self, line_f: List[Float32], line_g: List[Float32]) raises:
        """What the answers of f and of g have beside their sums, a coefficient a variable of z (empty: nothing), for the solve that begins."""
        var words = List[Float32](length=3 * self.wide, fill=Float32(0))  # (z's words too: a longer one stood there)
        for k in range(len(line_f)):  # small-loop(the problem's variables)
            words[k] = line_f[k]
        for k in range(len(line_g)):  # small-loop(as above)
            words[self.wide + k] = line_g[k]
        self.run.write(Int(self.q[RQ_LINES]), words)

    def answer(mut self, which: Int, mut solve: SearchRun[Self.DEVICE], row: Int, size: Int) raises:
        """The value of function `which`'s sum at the point z of `size` words that the solve's words hold from `row` + 1 on, and its slopes, where a row of a
        tape has them (usermodel/asked.mojo). Nothing of them comes home."""
        var lines = Int(self.q[RQ_LINES])
        _copied(solve, row + 1, self.run, lines + 2 * self.wide, size)
        _copied(solve, row + 1, self.run, Int(self.q[RQ_POINT]), self.n)
        if self.mass[which] > 0.0:
            self._over[SU_ROBUST_VALUE](self.units, which * self.units)
            var above = 0
            var same = 0
            var level = self._ranked(robust_place(self.mass[which]), above, same)
            var share = (1.0 - Float64(above) / self.mass[which]) / Float64(max(same, 1))
            self._ask(level, Float32(1.0 / self.mass[which]), Float32(share))
            self.run.run[SU_ROBUST_WEIGH](self.units, 0, which * self.units)
        self._over[SU_ROBUST_PART](self.units, which * self.units)
        self.run.run[SU_ROBUST_FOLD](size + 1, 0, which * self.wide)
        _copied(self.run, lines + 3 * self.wide, solve, row + 1 + 2 * size, size + 1)

    def _ranked(mut self, place: Int, mut above: Int, mut same: Int) raises -> Float32:
        """The place-th largest of the losses, how many are larger, and how many are it: eight bits a round, the upper ones first."""
        var prefix = UInt32(0)
        above = 0
        same = 0
        for turn in range(4):  # driver-loop: over the four bytes of a float32
            self.now[RN_SHIFT] = Float32(24 - 8 * turn)
            self.now[RN_PREFIX] = bitcast[DType.float32](prefix)
            self.run.write(Int(self.q[RQ_NOW]), self.now)
            self.run.run[SU_ROBUST_BIN](self.units)
            self.run.run[SU_ROBUST_BIN_SUM](256)
            var counts = self.run.words(Int(self.q[RQ_BINS]) + 256 * self.units, 256)
            var b = 255
            while b > 0 and above + Int(counts[b]) < place:  # small-loop(the counts)
                above += Int(counts[b])
                b -= 1
            same = Int(counts[b])
            prefix = (prefix << 8) | UInt32(b)
        # (the whole number back to the bits it was made of: robust_body.mojo `_ordered`)
        var bits = prefix & UInt32(0x7FFFFFFF) if (prefix >> 31) != 0 else ~prefix
        return bitcast[DType.float32](bits)

    # ------------------------------------------------------------ a tail in two parts

    def parted(mut self, which: Int, x: List[Float32], mass: Float64, mut level: Float32, mut apart: Int) raises -> Bool:
        """The tail of function `which` at x in two parts (module note): its set is the scenarios nearest to the value at risk, `level`; `apart` of the
        others lie above it, and are its weights. False: so many losses equal that one that a set does not hold them."""
        self.mass[which] = 0.0
        self._stand(x, Float32(0), Float32(0))
        self._over[SU_ROBUST_VALUE](self.units, which * self.units)
        var above = 0
        var same = 0
        level = self._ranked(robust_place(mass), above, same)
        self._ask(level, Float32(1.0 / mass), Float32(0))
        self.run.run[SU_ROBUST_WEIGH](self.units, 0, which * self.units)
        self.run.run[SU_ROBUST_NEAR](self.units)
        var found = self.run.words(0, self.units * RS_WORDS)
        var chosen = _worst(found, 0, self.units, List[Int](), -_nd_inf(), ROBUST_NEAR)
        var here = 0
        apart = above
        for t in range(self.units):  # small-loop(the units: at most ROBUST_UNITS)
            if Int(found[t * RS_WORDS + 1]) in chosen:
                if found[t * RS_WORDS] == Float32(0):
                    here += 1
                elif found[t * RS_WORDS + 2] != Float32(0):
                    apart -= 1
        if above + here < robust_place(mass):
            return False  # (the value at risk would have no bound below)
        var places = List[Int](capacity=len(chosen))
        for k in range(len(chosen)):  # small-loop(a set)
            places.append(Int(self.q[RQ_WEIGHTS]) + which * self.count + chosen[k])
        self.run.write_each(places, List[Float32](length=len(places), fill=Float32(-1)), 1)  # (a row: no part of the sum)
        if which == 0:
            self.f = chosen^
        else:
            self.g = chosen^
        return True

    def crossed(mut self, which: Int, x: List[Float32], level: Float32) raises -> Float32:
        """How far, at most, a scenario that is no row of the tail in two parts lies on the other side of `level` at x than its weight says."""
        self._stand(x, Float32(0), Float32(0))
        self._over[SU_ROBUST_VALUE](self.units, which * self.units)
        self._ask(level, Float32(0), Float32(0))
        self.run.run[SU_ROBUST_CROSS](self.units, 0, which * self.units)
        var found = self.run.words(0, self.units * RS_WORDS)
        var most = -_nd_inf()
        for t in range(self.units):  # small-loop(the units)
            most = max(most, found[t * RS_WORDS])
        return most


def robust_near(tol: Float32, level: Float32) -> Float32:
    """By how much a scenario may break a row whose value is `level` and count as holding it."""
    return (tol + _EPS) * (Float32(1) + abs(level))


def _copied[DEVICE: Bool](source: SearchRun[DEVICE], at: Int, mut into: SearchRun[DEVICE], to: Int, count: Int) raises:
    """`count` words of one run's from word `at` on into another's from `to` on, where both lie. On the GPU: queued."""
    comptime if DEVICE:
        var out_of = source.s.held[0].create_sub_buffer[DType.float32](at, count)
        var place = into.s.held[0].create_sub_buffer[DType.float32](to, count)
        into.ctx[0].enqueue_copy(dst_buf=place, src_buf=out_of)
        _ = place^  # views: both runs' words outlive the queue
        _ = out_of^
    else:
        unsafe_memcpy(dest=into.s.at().unsafe_offset(to), src=source.s.at().unsafe_offset(at), count=count)


def _pressed(members: List[Int], held: List[Float32], at: Int, near: Float32) -> List[Int]:
    """The members of a set that are not clear of their rows."""
    var kept = List[Int]()
    for k in range(len(members)):  # small-loop(a set)
        if held[at + k] >= -near:
            kept.append(members[k])
    return kept^


def _worst(found: List[Float32], word: Int, units: Int, members: List[Int], least: Float32, most: Int) -> List[Int]:
    """The scenarios the units found with more than `least`, the worst first, the lower number first among equals: at most `most` that are not
    members already."""
    var made = List[Int]()
    var taken = List[Bool](length=units, fill=False)
    for t in range(units):  # small-loop(the units: at most ROBUST_UNITS)
        var place = Int(found[t * RS_WORDS + word + 1])
        taken[t] = not (found[t * RS_WORDS + word] > least) or place in members
    while len(made) < most:  # small-loop(the scenarios that join: at most ROBUST_MOST)
        var best = -1
        for t in range(units):  # small-loop(as above)
            if not taken[t] and (best < 0 or found[t * RS_WORDS + word] > found[best * RS_WORDS + word]):
                best = t
        if best < 0:
            break
        taken[best] = True
        made.append(Int(found[best * RS_WORDS + word + 1]))
    return made^
