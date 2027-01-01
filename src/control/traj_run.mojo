# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE TRAJECTORY CALL ON THIS LIBRARY'S COLUMN (lane w1296): `TrajectoryAsk`, what an admission says of a call, and `TrajectoryRun`, its arrays
in one run (core/step_run.mojo) and the driver over the steps of control/traj_body.mojo: the optimization, the closed loop, and the gradient
back through either.

WHAT CROSSES. The description, the plans and the caller's arrays go up once; an array lent on the device is copied there. An iteration brings
home one int a problem, whether it goes on. The answers are written where the call keeps them: device words for a call that was lent an array.

A LAUNCH takes as many units as its workspace holds (optimize/words.mojo `opt_range`); a longer one runs in ranges, which change no word.

LIFETIMES. The run owns every buffer a launch reads; a view made for a copy is named after the wait that ends it. No state outside the call.
UNSAFE MEMORY OPERATIONS: the addresses of the caller's arrays and of the answers, as the entry hands them."""
from std.memory import unsafe_memcpy
from control.traj_body import TrajectoryBody
from control.traj_cells import sweep_slots
from control.words import (
    CH_LOWER, CH_UPPER, CI_GIVEN, CT_BOUNDS, CT_PICK_GAPS, CT_PRICED, CT_ROLL_GAPS, CT_SWEEP_GAPS, CT_TAKE_GAPS, CW_GAP, CW_HIBAR, CW_LOBAR, CW_PRICE,
    CW_PUSH, CW_TOLL,
    CI_B, CI_BOUNDED, CI_FAILED, CI_HELD, CI_K, CI_M, CI_N, CI_ROWS, CI_STATE, CI_STEPS, CI_T, CI_TRIES, CI_TURNS, CI_WORDS, CK_COST, CK_DYNAMICS,
    CK_END, CM_EPS, CM_WORDS, CS_LIMIT, CS_RUNNING, CT_ADJOINT, CT_AIM, CT_CARRY, CT_COPY, CT_COSTATE, CT_CURVE_ASK, CT_CURVE_TAKE, CT_FILL, CT_FORWARD,
    CT_JACOBIAN, CT_KEEP, CT_NARROW, CT_PARTS, CT_PICK, CT_POINT_ASK, CT_POINT_TAKE, CT_REACH, CT_RECALL, CT_ROLL, CT_SECOND, CT_SHARE_ASK,
    CT_SHARE_TAKE, CT_SLOPE_ASK, CT_SLOPE_TAKE, CT_SUBTOTAL, CT_SWEEP, CT_TOTAL, CT_VALUES, CT_WEAVE, CT_WIDEN, CW_ALPHA, CW_ARGS, CW_ASK, CW_BAR, CW_CARRY,
    CW_CU, CW_CUBAR, CW_CX, CW_CXBAR, CW_DL, CW_DZ, CW_E, CW_F, CW_FZ, CW_G, CW_GAIN, CW_H, CW_HI, CW_J, CW_JA, CW_L, CW_LAM, CW_LO, CW_MOOD,
    CW_PART, CW_PU, CW_PX, CW_SCRATCH, CW_SUB, CW_U, CW_UA, CW_VALUE, CW_W, CW_X, CW_X0, CW_XA,
)
from core.d64_words import dw
from core.device_lent import answer_land, answer_words, lent_words
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from core.step_run import StepInts, StepRun
from max.gpu.host import DeviceBuffer, DeviceContext
from optimize.points_asked_plan import PointsPlace, points_places
from optimize.points_asked_run import PointsDevice, PointsHost, points_span
from optimize.words import opt_range

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime _MOST = 2147483646
#: the largest state and control a call takes: a sweep holds (n + m)^2 words a stage
comptime CONTROL_MOST_SIZE = 4096
comptime _FP = MutPointer[Float32, MutUntrackedOrigin]


struct TrajectoryAsk(Movable):
    """What an admission says of a call (control/words.mojo THE LAYOUT)."""

    var problems: Int
    var horizon: Int
    var n: Int
    var m: Int
    var count: Int       # args' numbers of a row
    var rows: Int
    var steps: Int       # the closed loop's; 0: one plan
    var bounded: Bool
    var second: Bool     # DDP: the dynamics' second derivatives shape the steps too
    var gaps: Bool       # multiple shooting: a plan's stages need not join until the end
    var given: Bool      # and the states it starts from are given
    var turns: Int       # the most iterations of a plan
    var eps: Float64
    var decay: Float64
    var tries: Int
    var gradient: Bool   # room for the way back
    var priced: Bool     # a gradient is given in the plan's cost
    var lows: Int        # the numbers u_lower and u_upper were given as; 0: not given
    var highs: Int
    #: the programs' plans in 64-bit words, by CK_*, and the dynamics' slopes weighed (an asked call's alone); an empty one: none
    var plans: List[List[UInt64]]
    var slots: List[Int]  # the numbers an evaluation of each holds
    var work: List[Int]   # and its scalar operations
    var asked: Bool      # every program is replayed: one of them calls the library

    def __init__(out self):
        self.problems = 1
        self.horizon = 0
        self.n = 0
        self.m = 0
        self.count = 0
        self.rows = 1
        self.steps = 0
        self.bounded = False
        self.second = False
        self.gaps = False
        self.given = False
        self.turns = 0
        self.eps = 0.0
        self.decay = 0.5
        self.tries = 1
        self.gradient = False
        self.priced = False
        self.lows = 0
        self.highs = 0
        self.plans = List[List[UInt64]]()
        self.slots = List[Int]()
        self.work = List[Int]()
        self.asked = False


struct _Plot(Movable):
    """A layout being made: the next free word of an arena, whose places go into the description."""

    var at: Int

    def __init__(out self, at: Int):
        self.at = at

    def take(mut self, count: Int) raises -> Int:
        var here = self.at
        self.at += count
        if self.at > _MOST:
            raise Error("ValueError: mojolearn.control: a call of this horizon, state and batch holds more numbers than one call's 32-bit places "
                        + "name; solve it in parts")
        return here


struct TrajectoryRun(Movable):
    var run: StepRun[TrajectoryBody, _DEVICE]
    var spec: List[Int]
    var ask: TrajectoryAsk
    var stage_at: Int     # where the int32 words that carry float32 bits in and out begin
    var devices: List[PointsDevice]
    var hosts: List[PointsHost]
    #: the units' own words as one view, held for the call, so that a replayed step has nothing to wait for (none on the host)
    var scratch: List[DeviceBuffer[DType.uint64]]

    def __init__(out self, var ask: TrajectoryAsk, where: String) raises:
        var B = ask.problems
        var T = ask.horizon
        var n = ask.n
        var m = ask.m
        var z = n + m
        var k = ask.count
        var spec = List[Int](length=CI_WORDS, fill=-1)
        spec[CI_B] = B
        spec[CI_T] = T
        spec[CI_N] = n
        spec[CI_M] = m
        spec[CI_K] = k
        spec[CI_ROWS] = ask.rows
        spec[CI_TRIES] = ask.tries
        spec[CI_BOUNDED] = 1 if ask.bounded else 0
        spec[CI_STEPS] = ask.steps
        # the words the host makes: the plans, the step lengths, the moods
        var words = List[UInt64]()
        var heads: List[Int] = [CW_L, CW_E, CW_F, CW_W]
        for p in range(len(ask.plans)):  # small-loop(the call's programs)
            if len(ask.plans[p]) > 0:
                spec[heads[p]] = len(words)
                words.extend(Span(ask.plans[p]))
        var places = List[PointsPlace]()
        if ask.asked:
            places = points_places(words)
        spec[CW_ALPHA] = len(words)
        var alpha = 1.0
        for _ in range(ask.tries):  # small-loop(the step lengths)
            words.append(dw(alpha))
            alpha *= ask.decay
        spec[CW_MOOD] = len(words)
        for b in range(B):  # admission: a problem's four numbers
            for e in range(CM_WORDS):  # small-loop(them)
                words.append(dw(ask.eps) if e == CM_EPS else dw(0.0))
        # (a cost of float64 values hides changes of about 2^-46 of its size, one of float32 values of 2^-20)
        words.append(dw(9.5367431640625e-07 if ask.asked else 1.4210854715202004e-14))
        var plot = _Plot(len(words))
        var stages = B * (T + 1)
        spec[CW_ARGS] = plot.take(ask.rows * k)
        spec[CW_X0] = plot.take(B * n)
        spec[CW_LO] = plot.take(T * m if ask.bounded else 0)
        spec[CW_HI] = plot.take(T * m if ask.bounded else 0)
        spec[CW_X] = plot.take(stages * n)
        spec[CW_U] = plot.take(B * T * m)
        spec[CW_J] = plot.take(B)
        spec[CW_FZ] = plot.take(B * T * n * z)
        spec[CW_G] = plot.take(stages * z)
        spec[CW_H] = plot.take(stages * z * z)
        spec[CW_GAIN] = plot.take(B * T * m * (1 + n))
        spec[CW_VALUE] = plot.take(B * (n * n + n))
        spec[CW_XA] = plot.take(ask.tries * stages * n)
        spec[CW_UA] = plot.take(ask.tries * B * T * m)
        spec[CW_JA] = plot.take(ask.tries * B)
        spec[CW_LAM] = plot.take(stages * n)
        if ask.gaps:
            spec[CW_GAP] = plot.take(B * T * n)
            spec[CW_TOLL] = plot.take(2 * B)
            spec[CI_GIVEN] = 1 if ask.given else 0
        if ask.gradient:
            spec[CW_ASK] = plot.take(stages * z)
            spec[CW_DZ] = plot.take(stages * z)
            spec[CW_DL] = plot.take(stages * n)
            spec[CW_PART] = plot.take(stages * k)
            spec[CW_SUB] = plot.take(B * ask.rows * k)
            spec[CW_BAR] = plot.take(ask.rows * k)
            spec[CW_CARRY] = plot.take(2 * B * n)
            if ask.priced:
                spec[CW_PRICE] = plot.take(B)
            if ask.bounded:
                spec[CW_PUSH] = plot.take(B * T * m)
                spec[CW_LOBAR] = plot.take(T * m)
                spec[CW_HIBAR] = plot.take(T * m)
        if ask.steps > 0:
            spec[CW_CX] = plot.take(B * (ask.steps + 1) * n)
            spec[CW_CU] = plot.take(B * ask.steps * m)
            if ask.gradient:
                spec[CW_PX] = plot.take(ask.steps * stages * n)
                spec[CW_PU] = plot.take(ask.steps * B * T * m)
                spec[CW_CXBAR] = plot.take(B * (ask.steps + 1) * n)
                spec[CW_CUBAR] = plot.take(B * ask.steps * m)
        self.ask = ask^
        self.devices = List[PointsDevice]()
        self.hosts = List[PointsHost]()
        self.scratch = List[DeviceBuffer[DType.uint64]]()
        spec[CW_SCRATCH] = plot.at
        # the most words a launch's units hold together
        var most = 1
        var kinds: List[Int] = [B * max(self.ask.tries, 1), stages * max(z, 1)]
        var sizes: List[Int] = [0, 0]
        for p in range(len(self.ask.plans)):  # small-loop(the call's programs)
            if len(self.ask.plans[p]) > 0:
                sizes[0] = max(sizes[0], self.ask.slots[p])
                sizes[1] = max(sizes[1], self.ask.slots[p] if self.ask.asked else 4 * self.ask.slots[p] + 2 * (z + k) + n)
        for u in range(2):  # small-loop(a launch over the tries, one over the stages)
            # (and one unit more: a launch of smaller units may end up to that much later)
            most = max(most, (opt_range(2 * sizes[u], kinds[u]) + 1) * sizes[u])
        var sweep = sweep_slots(n, m)
        most = max(most, opt_range(2 * sweep, B) * sweep)
        _ = plot.take(most)
        var ints = _Plot(CI_WORDS)
        spec[CI_STATE] = ints.take(B)
        spec[CI_TURNS] = ints.take(B)
        spec[CI_FAILED] = ints.take(B)
        spec[CI_HELD] = ints.take(B * T * m)
        var widest = max(stages * z, max(self.ask.rows * k, B))
        if self.ask.steps > 0:
            widest = max(widest, B * (self.ask.steps + 1) * z)
        self.stage_at = ints.take(widest)
        var given = List[Int32](capacity=CI_WORDS)
        for e in range(CI_WORDS):  # small-loop(the description)
            given.append(Int32(spec[e]))
        self.spec = spec^
        var ctx = List[DeviceContext]()
        comptime if _DEVICE:
            ctx.append(sequence_ctx())
        self.run = StepRun[TrajectoryBody, _DEVICE](ctx^, given^, ints.at, words^, plot.at)
        comptime if _DEVICE:
            self.scratch.append(self.run.on_u[0].create_sub_buffer[DType.uint64](self.spec[CW_SCRATCH], most))
        for p in range(len(places)):  # small-loop(the programs that are replayed)
            comptime if _DEVICE:
                self.devices.append(PointsDevice(places[p].copy(), where, self.run.ctx[0]))
            else:
                self.hosts.append(PointsHost(places[p].copy(), where))

    # ---- the caller's arrays

    def load(mut self, address: Int, count: Int, there: Bool, to: Int) raises:
        """`count` float32 numbers at `address` (there: on the device) as the words from place `to` of the description on. Waits."""
        if count < 1:
            return
        comptime if _DEVICE:
            var given = lent_words[DType.int32](self.run.ctx[0], address, count, there)
            var own = self.run.on_i[0].create_sub_buffer[DType.int32](self.stage_at, count)
            self.run.ctx[0].enqueue_copy(dst_buf=own, src_buf=given)
            self.run.ctx[0].synchronize()
            _ = given^  # read by the copy the wait ended, as the caller's host words
            _ = own^
        else:
            unsafe_memcpy(dest=_FP(unsafe_from_address=Int(self.run.i.unsafe_ptr()) + 4 * self.stage_at), src=_FP(unsafe_from_address=address),
                          count=count)
        self.run.run[CT_WIDEN](count, count, StepInts(0, self.spec[to], self.stage_at))

    def spread(mut self, address: Int, count: Int, there: Bool, to: Int, total: Int) raises:
        """`load` of `count` numbers that repeat over the `total` words from place `to` on. (They pass through the words of the trajectories
        tried, their costs and the costates, which lie one behind the other and which nothing holds before the first one: room for a plan's
        states as for its controls.)"""
        if count == total:
            self.load(address, count, there, to)
            return
        self.load(address, count, there, CW_UA)
        self.run.run[CT_COPY](total, total, StepInts(0, self.spec[CW_UA], self.spec[to], count))

    def give(mut self, place: Int, count: Int, address: Int, there: Bool) raises:
        """`count` words from place `place` on as the float32 answer at `address` (there: its own device words, published). Waits."""
        if count < 1 or address == 0:
            return
        self.run.run[CT_NARROW](count, count, StepInts(0, self.spec[place], self.stage_at))
        comptime if _DEVICE:
            var own = self.run.on_i[0].create_sub_buffer[DType.float32](self.stage_at, count)
            if there:
                var dst = answer_words[DType.float32](self.run.ctx[0], address, count, True)
                self.run.ctx[0].enqueue_copy(dst_buf=dst, src_buf=own)
                answer_land[DType.float32](self.run.ctx[0], dst, address, count, True, MEMBER_F32)
                self.run.ctx[0].synchronize()
                _ = dst^
            else:
                answer_land[DType.float32](self.run.ctx[0], own, address, count, False, MEMBER_F32)
                self.run.ctx[0].synchronize()
            _ = own^
        else:
            unsafe_memcpy(dest=_FP(unsafe_from_address=address), src=_FP(unsafe_from_address=Int(self.run.i.unsafe_ptr()) + 4 * self.stage_at),
                          count=count)

    def fill(mut self, place: Int, count: Int) raises:
        self.run.run[CT_FILL](count, count, StepInts(0, self.spec[place]))

    def ints(mut self, place: Int) raises -> List[Int32]:
        """One int a problem from place `place` on. Waits."""
        return self.run.ints(self.spec[place], self.ask.problems)

    # ---- the launches

    def _each[STEP: Int](mut self, units: Int, slots: Int, work: Int, a1: Int, a2: Int = 0, a3: Int = 0, a4: Int = 0, a5: Int = 0,
                         a6: Int = 0) raises:
        """The step's units, in ranges whose own words fit; `work` one unit's scalar operations."""
        var span = opt_range(2 * slots, units)
        var first = 0
        while first < units:  # driver-loop: over the launch ranges (one unless there are very many units)
            var count = min(span, units - first)
            self.run.run[STEP](count, count * work, StepInts(first, a1, a2, a3, a4, a5, a6, slots))
            first += count

    def _problems[STEP: Int](mut self, work: Int, a1: Int = 0, a2: Int = 0, a4: Int = 0) raises:
        self.run.run[STEP](self.ask.problems, self.ask.problems * work, StepInts(0, a1, a2, 0, a4))

    def _replayed[ASKS: Int, TAKES: Int](mut self, which: Int, units: Int, asks: Int, graded: Bool, a1: Int, a2: Int = 0, a3: Int = 0,
                                         a4: Int = 0, a5: Int = 0, a6: Int = 0) raises:
        """A step whose units each make `asks` evaluations of program `which` (a place in `plans`): asked, replayed and taken."""
        var slots = self.ask.slots[which]
        var place = 0
        for p in range(which):  # small-loop(the call's programs)
            if len(self.ask.plans[p]) > 0:
                place += 1
        var span = points_span(units, asks, opt_range(2 * slots, units))
        var first = 0
        while first < units:  # driver-loop: over the launch ranges
            var count = min(span, units - first)
            var q = StepInts(first, a1, a2, a3, a4, a5, a6, slots)
            self.run.run[ASKS](count, count * slots, q)
            comptime if _DEVICE:
                self.devices[place].answer[DType.uint64](self.scratch[0], count, slots, graded, asks)
                self.run.run[TAKES](count, count * slots, q)
            else:
                self.hosts[place].answer[DType.uint64](Int(self.run.u.unsafe_ptr()) + 8 * self.spec[CW_SCRATCH], count, slots, graded, asks)
                self.run.run[TAKES](count, count * slots, q)
            first += count

    def _has_end(self) -> Bool:
        return len(self.ask.plans[CK_END]) > 0

    def _program_work(self) -> Int:
        """The scalar operations of one evaluation of each program together."""
        var total = 0
        for p in range(len(self.ask.work)):  # small-loop(the call's programs)
            total += self.ask.work[p]
        return total

    def _roll(mut self, step: Int, first: Bool) raises:
        """Every trajectory tried, from its first state to its cost."""
        var T = self.ask.horizon
        var units = self.ask.problems * (1 if first else self.ask.tries)
        var a4 = 1 if first else 0
        var control = self.ask.m * (2 * self.ask.n + 4)
        if not self.ask.asked:
            var slots = max(self.ask.slots[CK_COST], max(self.ask.slots[CK_END], self.ask.slots[CK_DYNAMICS]))
            if self.ask.gaps:
                self._each[CT_ROLL_GAPS](units, slots, T * (self._program_work() + control), step, 0, T - 1, a4)
            else:
                self._each[CT_ROLL](units, slots, T * (self._program_work() + control), step, 0, T - 1, a4)
            return
        for stage in range(T):  # driver-loop: over the stages, each from the one before
            self.run.run[CT_AIM](units, units * control, StepInts(0, step, stage, 0, a4))
            self._replayed[CT_POINT_ASK, CT_POINT_TAKE](CK_COST, units, 1, False, step, stage, 0, a4, CK_COST)
            if self.ask.gaps:
                self._replayed[CT_POINT_ASK, CT_TAKE_GAPS](CK_DYNAMICS, units, 1, False, step, stage, 0, a4, CK_DYNAMICS)
            else:
                self._replayed[CT_POINT_ASK, CT_POINT_TAKE](CK_DYNAMICS, units, 1, False, step, stage, 0, a4, CK_DYNAMICS)
        if self._has_end():
            self._replayed[CT_POINT_ASK, CT_POINT_TAKE](CK_END, units, 1, False, step, T, 0, a4, CK_END)

    def _second(mut self, kind: Int, step: Int, stage: Int, every: Int) raises:
        """The second derivatives of a kind (CK_*): at every stage, or (`stage` at least 0) at one."""
        var B = self.ask.problems
        var z = self.ask.n + self.ask.m
        var units = B if kind == CK_END or stage >= 0 else B * self.ask.horizon
        var columns = self.ask.n if kind == CK_END else z
        if not self.ask.asked:
            var slots = 4 * self.ask.slots[kind] + 2 * (z + self.ask.count)
            self._each[CT_SECOND](units, slots, 8 * (columns + 1) * max(self.ask.work[kind], 1), step, kind, stage, 0, 0, every)
            return
        if kind == CK_DYNAMICS:
            self._replayed[CT_CURVE_ASK, CT_CURVE_TAKE](3, units * columns, 2, False, step, kind, stage, 0, 0, every)
            return
        if kind == CK_END and not self._has_end():
            # (no terminal cost: its gradient and second derivative are zeros, which no other step of the call writes)
            self._each[CT_SECOND](units, 1, z * z, step, kind, stage, 0, 0, every)
            return
        self._replayed[CT_SLOPE_ASK, CT_SLOPE_TAKE](kind, units, 1, True, step, 0, 0, 0, kind, every)
        self._replayed[CT_CURVE_ASK, CT_CURVE_TAKE](kind, units * columns, 2, True, step, kind, stage, 0, 0, every)

    def _derived(mut self, step: Int, every: Int) raises:
        """The dynamics' derivative and the cost's two at every stage of every plan (`every` 1: of one that has ended too)."""
        var units = self.ask.problems * self.ask.horizon
        var z = self.ask.n + self.ask.m
        if self.ask.asked:
            self._replayed[CT_SLOPE_ASK, CT_SLOPE_TAKE](CK_DYNAMICS, units, 1, True, step, 0, 0, 0, CK_DYNAMICS, every)
        else:
            self._each[CT_JACOBIAN](units, 2 * self.ask.slots[CK_DYNAMICS] + self.ask.n, 2 * (z + 1) * self.ask.work[CK_DYNAMICS], step, 0, 0, 0, 0,
                                    every)
        self._second(CK_COST, step, -1, every)
        self._second(CK_END, step, -1, every)

    def _sweep[STEP: Int](mut self, last: Int, first: Int) raises:
        var z = self.ask.n + self.ask.m
        var work = (last - first + 1) * 4 * (z * z * z + 8)
        self._each[STEP](self.ask.problems, sweep_slots(self.ask.n, self.ask.m), work, 0, last, first)

    def _going(mut self) raises -> Bool:
        """Whether some problem's optimization goes on."""
        var states = self.ints(CI_STATE)
        for b in range(len(states)):  # driver-loop: over the problems' states
            if Int(states[b]) == CS_RUNNING:
                return True
        return False

    def solve(mut self, step: Int) raises:
        """Every problem's plan from its first state and the controls it stands at (control/traj_cells.mojo AN ITERATION)."""
        var T = self.ask.horizon
        var copied = (T + 1) * (self.ask.n + self.ask.m)
        self._roll(step, True)
        if self.ask.gaps:
            self._problems[CT_PICK_GAPS](copied, 0, 0, 1)
        else:
            self._problems[CT_PICK](copied, 0, 0, 1)
        for _ in range(self.ask.turns):  # driver-loop: over the iterations
            if not self._going():
                return
            self._derived(step, 0)
            if self.ask.second:
                for back in range(T):  # driver-loop: over the stages, the last first
                    var stage = T - 1 - back
                    self._problems[CT_VALUES](self.ask.n, 0, stage)
                    self._second(CK_DYNAMICS, step, stage, 0)
                    self._sweep[CT_SWEEP](stage, stage)
            elif self.ask.gaps:
                self._sweep[CT_SWEEP_GAPS](T - 1, 0)
                self._roll(step, False)
                self._problems[CT_PICK_GAPS](copied, 1)
                continue
            else:
                self._sweep[CT_SWEEP](T - 1, 0)
            self._roll(step, False)
            # (DDP's sweep adds to the second derivatives, so they are made again for a plan that did not move; iLQR's are not)
            self._problems[CT_PICK](copied, 0 if self.ask.second else 1)

    def ended(mut self) raises -> List[Int32]:
        """Each problem's state after `solve`: one that still ran has met the limit of its iterations."""
        var states = self.ints(CI_STATE)
        for b in range(len(states)):  # PACK: the problems
            if Int(states[b]) == CS_RUNNING:
                states[b] = Int32(CS_LIMIT)
        return states^

    # ---- the way back

    def _stationary(mut self, step: Int) raises:
        """The Lagrangian's second derivative at the plan, its costates and the controls its bounds hold."""
        self._derived(step, 1)
        self._problems[CT_COSTATE](self.ask.horizon * self.ask.n * (self.ask.n + self.ask.m))
        self._second(CK_DYNAMICS, step, -1, 1)

    def _back(mut self, step: Int, closed: Int, where: String) raises:
        """The adjoint of the gradient at CW_ASK, and its share of the gradient in args added (module note of control/traj_cells.mojo)."""
        var T = self.ask.horizon
        var B = self.ask.problems
        var z = self.ask.n + self.ask.m
        self._sweep[CT_ADJOINT](T - 1, 0)
        var failed = self.ints(CI_FAILED)
        for b in range(len(failed)):  # driver-loop: over the problems' flags
            if failed[b] != Int32(0):
                raise Error("ValueError: " + where + ": the plan of problem " + String(b) + " is not a strict minimum in its controls, so it has "
                            + "no derivative there: a control the cost does not weigh needs a cost of its own")
        self._problems[CT_FORWARD](4 * T * z * z)
        # (a number of a bound sums over the problems and the stages that take it)
        var held = B * T * self.ask.m
        self.run.run[CT_BOUNDS](self.ask.lows, held, StepInts(0, self.spec[CW_LOBAR], max(self.ask.lows, 1), CH_LOWER))
        self.run.run[CT_BOUNDS](self.ask.highs, held, StepInts(0, self.spec[CW_HIBAR], max(self.ask.highs, 1), CH_UPPER))
        var k = self.ask.count
        if k > 0:
            var stages = B * (T + 1)
            if self.ask.asked:
                self.fill(CW_PART, stages * k)
                for product in range(0, 4 if self.ask.priced else 1, 3):  # small-loop(the cost's mixed derivative, then its own)
                    self._replayed[CT_SHARE_ASK, CT_SHARE_TAKE](CK_COST, stages, 2, True, step, closed, product, 0, CK_COST)
                    if self._has_end():
                        self._replayed[CT_SHARE_ASK, CT_SHARE_TAKE](CK_END, stages, 2, True, step, closed, product, 0, CK_END)
                self._replayed[CT_SHARE_ASK, CT_SHARE_TAKE](3, stages, 2, False, step, closed, 1, 0, CK_DYNAMICS)
                self._replayed[CT_SHARE_ASK, CT_SHARE_TAKE](3, stages, 2, False, step, closed, 2, 0, CK_DYNAMICS)
            else:
                var most = max(self.ask.slots[CK_COST], max(self.ask.slots[CK_END], self.ask.slots[CK_DYNAMICS]))
                self._each[CT_PARTS](stages, 4 * most + 2 * (z + k), 24 * self._program_work(), step, closed)
            self.run.run[CT_SUBTOTAL](B * self.ask.rows * k, B * k * (self.ask.rows + T + 1), StepInts(0, step))  # (a stage is in one row)
            self.run.run[CT_TOTAL](self.ask.rows * k, B * self.ask.rows * k, StepInts())
        self._problems[CT_CARRY](self.ask.n)

    def asked_of_plan(mut self, states: Int, states_there: Bool, controls: Int, controls_there: Bool) raises:
        """The gradients given in the plan's states, (T + 1, n) a problem, and in its controls, (T, m), for `pull`."""
        var B = self.ask.problems
        var T = self.ask.horizon
        self.load(states, B * (T + 1) * self.ask.n, states_there, CW_DL)
        self.load(controls, B * T * self.ask.m, controls_there, CW_DZ)
        var stages = B * (T + 1)
        self.run.run[CT_WEAVE](stages, stages * (self.ask.n + self.ask.m), StepInts())

    def _cleared(mut self) raises:
        """The sums of a gradient at 0."""
        self.fill(CW_BAR, self.ask.rows * self.ask.count)
        self.fill(CW_LOBAR, self.ask.lows)
        self.fill(CW_HIBAR, self.ask.highs)

    def pull(mut self, where: String) raises:
        """The gradient given at CW_ASK, and in the cost at CW_PRICE, back through one plan: in its first state (the first half of CW_CARRY), in
        args (CW_BAR) and in the bounds (CW_LOBAR, CW_HIBAR)."""
        self._cleared()
        self.fill(CW_CARRY, 2 * self.ask.problems * self.ask.n)
        self._stationary(0)
        if self.ask.priced:
            var stages = self.ask.problems * (self.ask.horizon + 1)
            self.run.run[CT_PRICED](stages, stages * (self.ask.n + self.ask.m), StepInts())
        self._back(0, 0, where)

    # ---- the closed loop

    def loop(mut self) raises -> Tuple[List[Int32], List[Int32]]:
        """The closed loop: a plan a step from the plan before it, its first control applied. (each problem's worst state, its iterations)."""
        var B = self.ask.problems
        var worst = List[Int32](length=B, fill=Int32(0))
        var turns = List[Int32](length=B, fill=Int32(0))
        for step in range(self.ask.steps):  # driver-loop: over the closed loop's steps, each from the one before
            self.solve(step)
            var states = self.ended()
            var made = self.ints(CI_TURNS)
            for b in range(B):  # PACK: the problems
                worst[b] = max(worst[b], states[b])
                turns[b] += made[b]
            self._problems[CT_KEEP]((self.ask.horizon + 1) * (self.ask.n + self.ask.m), step, 1 if self.ask.gradient else 0)
        return (worst^, turns^)

    def pull_loop(mut self, where: String) raises:
        """The gradient given in the closed loop's states and controls back through it, after `loop`: in the first state, in args and in the bounds."""
        self._cleared()
        for back in range(self.ask.steps):  # driver-loop: over the closed loop's steps, the last first
            var step = self.ask.steps - 1 - back
            self._problems[CT_RECALL]((self.ask.horizon + 1) * (self.ask.n + self.ask.m), step)
            self._stationary(step)
            self._problems[CT_REACH]((self.ask.horizon + 1) * (self.ask.n + self.ask.m) * 2, step)
            self._back(step, 1, where)
