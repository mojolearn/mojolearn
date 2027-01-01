# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LINEAR MODEL PREDICTIVE CONTROL, CONDENSED (lane w1296): x_(t+1) = A x_t + B u_t over a horizon of T stages, a quadratic cost and bounds, as
one quadratic program in the controls, which optimize.solve_qp solves (control/linear_run.mojo `LibraryCall`), a plan a step of the closed loop.

  the states   (x_1 .. x_T) = Phi x_0 + Gamma u              Phi and Gamma: the response to a unit in each number of x_0 and of u
  minimize     1/2 u' H u + q' u,    H = Gamma' Q_ Gamma + R_,    q = Gamma' Q_ (Phi x_0 - x_ref) - R_ u_ref
  subject to   u_lower <= u <= u_upper,    x_lower - Phi x_0 <= Gamma u <= x_upper - Phi x_0
Q_ holds Q for the stages 1 .. T - 1 and P for the last. H and the rows of the constraints are the same at every step of the loop and for
every state of a batch, so they are made once and only q and the sides change.

HOW EXACT A PLAN IS. solve_qp's iteration stops at its tolerance eps, about 1e-5 of the controls. Where bounds are active its polish solves their
equations; where none is it does nothing (OSQP's own rule), so the plan is made exact here: one step u <- u - H^-1 (H u + q), the slope H u + q
in float64 from the plan's own states, H^-1 by the one Cholesky factor of H (linalg.cho_factor), made at the first plan that asks for it and
kept for the loop. A program without a bound asks solve_qp nothing: two such steps from u = 0.

SERIAL BY NATURE: a state follows from the one before it, a step of the loop from the step before. The states of a batch are one launch.

`HorizonBody` is the arithmetic, float64 in 64-bit words, a thread an entry or a column; `HorizonRun` runs it on this library's column and hands
the program over in float32, in device memory on a GPU. No state outside the call. UNSAFE MEMORY OPERATIONS: offsets inside the call's two
arrays; the addresses of the caller's arrays, of the program's and of the answers."""
from std.memory import bitcast, unsafe_memcpy
from control.linear_run import LibraryCall, library_field
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, dfma, dfrom_f32, dgt, dlt, dneg, dsub, dto_f32
from core.device_lent import LentAnswers, answer_land, answer_words, device_view, lent_words
from core.fn_f5_shared import f5_words32
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SchemaValue
from core.result_store import result_at
from core.session_context import sequence_ctx
from core.step_run import StepBody, StepInts, StepRun
from core.verify_c import verify_c_result_free
from max.gpu.host import DeviceBuffer, DeviceContext

comptime _DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime _MOST = 2147483646
comptime _FP = MutPointer[Float32, MutUntrackedOrigin]

# ---- the description: extents, then where each array stands among the 64-bit words
comptime HI_B = 0
comptime HI_T = 1
comptime HI_N = 2
comptime HI_M = 3
comptime HI_ROWS = 4         # the constraints
comptime HI_BY_U = 5         # 1: the controls are bounded (T m rows, the first)
comptime HI_XR_ROWS = 6      # x_ref's rows: 1, or one a time, the last held
comptime HI_UR_ROWS = 7
comptime HI_STEPS = 8
comptime HW_A = 9
comptime HW_B = 10
comptime HW_Q = 11
comptime HW_R = 12
comptime HW_P = 13
comptime HW_X0 = 14          # B x n
comptime HW_ULO = 15         # T x m, and T x n
comptime HW_UHI = 16
comptime HW_XLO = 17
comptime HW_XHI = 18
comptime HW_XR = 19          # rows x n
comptime HW_UR = 20
comptime HW_G = 21           # (T n) x (n + T m): Phi, then Gamma
comptime HW_WG = 22          # Q_ times it
comptime HW_FREE = 23        # B x (T n): Phi x_0
comptime HW_PLAN = 24        # B x (T m): the controls
comptime HW_X = 25           # B x (T + 1) x n
comptime HW_CX = 26          # B x (steps + 1) x n: the closed loop
comptime HW_CU = 27
comptime HI_WORDS = 28

# ---- the steps; a1 .. a3 what each says
comptime HZ_WIDEN = 0        # word a1 + t from the float32 bits at int a2 + t % a3
comptime HZ_NARROW = 1       # the float32 bits at int a2 + t from word a1 + t
comptime HZ_RESPONSE = 2     # (column): of Phi and Gamma
comptime HZ_WEIGH = 3        # (row, column)
comptime HZ_HESSIAN = 4      # (control, control) of H, to int a1
comptime HZ_ROWS = 5         # (row, control) of the constraints' matrix, to int a1
comptime HZ_FREE = 6         # (problem, row)
comptime HZ_LINEAR = 7       # (problem, control) of q, to int a1; a2 the loop's step
comptime HZ_SIDES = 8        # (problem, row): the lower side to int a1, the upper to int a2
comptime HZ_CLIP = 9         # (problem, control): the plan from the float32 bits at int a1, inside its bounds
comptime HZ_STATES = 10      # (problem, number of the T + 1 states)
comptime HZ_KEEP = 11        # (problem): step a1 of the loop taken
comptime HZ_REST = 12        # (problem, control): the plan at 0
comptime HZ_SLOPE = 13       # (control, problem) of -(H u + q) at the plan, to int a1; a2 the loop's step
comptime HZ_MOVE = 14        # (problem, control): the step at int a1, laid as HZ_SLOPE's, taken where int a2 + problem is not 0


@always_inline
def _row_of(step: Int, stage: Int, rows: Int) -> Int:
    var row = step + stage
    return row if row < rows else rows - 1


@always_inline
def _inside(v: D64, row: Int, i: MutPointer[Int32, MutAnyOrigin], u: MutPointer[UInt64, MutAnyOrigin]) -> D64:
    """Control `row` of a plan inside its bounds."""
    if Int(i[unsafe_offset=HI_BY_U]) == 0:
        return v
    var low = u[unsafe_offset=Int(i[unsafe_offset=HW_ULO]) + row]
    var high = u[unsafe_offset=Int(i[unsafe_offset=HW_UHI]) + row]
    if dlt(v, low):
        return low
    return high if dgt(v, high) else v


struct HorizonBody(StepBody):
    @staticmethod
    def item[oi: MutOrigin, ou: MutOrigin, //, STEP: Int](
        t: Int, q: StepInts, i: MutPointer[Int32, oi], u: MutPointer[UInt64, ou]
    ):
        """Item t of a step (module note)."""
        comptime if STEP == HZ_WIDEN:
            u[unsafe_offset=q.a1 + t] = dfrom_f32(bitcast[DType.float32](i[unsafe_offset=q.a2 + t % q.a3]))
            return
        elif STEP == HZ_NARROW:
            i[unsafe_offset=q.a2 + t] = bitcast[DType.int32](dto_f32(dcanon(u[unsafe_offset=q.a1 + t])))
            return
        var T = Int(i[unsafe_offset=HI_T])
        var n = Int(i[unsafe_offset=HI_N])
        var m = Int(i[unsafe_offset=HI_M])
        var width = n + T * m
        var response = Int(i[unsafe_offset=HW_G])
        var weighed = Int(i[unsafe_offset=HW_WG])
        comptime if STEP == HZ_RESPONSE:
            # column t: the states after a unit in one number of x_0, or in one control of one stage
            var enters = (t - n) // m if t >= n else -1
            for stage in range(T):  # the states x_(stage + 1), each from the one before
                for r in range(n):
                    var total = D64_ZERO
                    if t < n and stage == 0:
                        total = u[unsafe_offset=Int(i[unsafe_offset=HW_A]) + r * n + t]
                    if t >= n and stage == enters:
                        total = u[unsafe_offset=Int(i[unsafe_offset=HW_B]) + r * m + (t - n) - enters * m]
                    if stage > 0:
                        for c in range(n):
                            total = dfma(u[unsafe_offset=Int(i[unsafe_offset=HW_A]) + r * n + c],
                                         u[unsafe_offset=response + ((stage - 1) * n + c) * width + t], total)
                    u[unsafe_offset=response + (stage * n + r) * width + t] = total
        elif STEP == HZ_WEIGH:
            var row = t // width
            var stage = row // n
            var by = Int(i[unsafe_offset=HW_P if stage == T - 1 else HW_Q]) + (row - stage * n) * n
            var total = D64_ZERO
            for c in range(n):
                total = dfma(u[unsafe_offset=by + c], u[unsafe_offset=response + (stage * n + c) * width + t - row * width], total)
            u[unsafe_offset=weighed + t] = total
        elif STEP == HZ_HESSIAN:
            var row = t // (T * m)
            var column = t - row * T * m
            var stage = row // m
            var total = D64_ZERO
            # (the lower triangle's sum on both sides of the diagonal: H is symmetric word for word)
            var most = max(row, column)
            var least = min(row, column)
            if column // m == stage:
                total = u[unsafe_offset=Int(i[unsafe_offset=HW_R]) + (most - stage * m) * m + least - stage * m]
            for k in range((most // m) * n, T * n):  # (a control moves no state before its own stage)
                total = dfma(u[unsafe_offset=response + k * width + n + most], u[unsafe_offset=weighed + k * width + n + least], total)
            i[unsafe_offset=q.a1 + t] = bitcast[DType.int32](dto_f32(total))
        elif STEP == HZ_ROWS:
            var row = t // (T * m)
            var column = t - row * T * m
            var first = T * m if Int(i[unsafe_offset=HI_BY_U]) != 0 else 0
            var element = D64_ONE if row == column else D64_ZERO
            if row >= first:
                element = u[unsafe_offset=response + (row - first) * width + n + column]
            i[unsafe_offset=q.a1 + t] = bitcast[DType.int32](dto_f32(element))
        elif STEP == HZ_FREE:
            var problem = t // (T * n)
            var row = t - problem * T * n
            var total = D64_ZERO
            for c in range(n):
                total = dfma(u[unsafe_offset=response + row * width + c], u[unsafe_offset=Int(i[unsafe_offset=HW_X0]) + problem * n + c], total)
            u[unsafe_offset=Int(i[unsafe_offset=HW_FREE]) + t] = total
        elif STEP == HZ_LINEAR:
            var problem = t // (T * m)
            var column = t - problem * T * m
            var stage = column // m
            var total = D64_ZERO
            for k in range(stage * n, T * n):  # the states behind the control
                var time = _row_of(q.a2, k // n + 1, Int(i[unsafe_offset=HI_XR_ROWS]))
                var off = dsub(u[unsafe_offset=Int(i[unsafe_offset=HW_FREE]) + problem * T * n + k],
                               u[unsafe_offset=Int(i[unsafe_offset=HW_XR]) + time * n + k % n])
                total = dfma(u[unsafe_offset=weighed + k * width + n + column], off, total)
            var wanted = Int(i[unsafe_offset=HW_UR]) + _row_of(q.a2, stage, Int(i[unsafe_offset=HI_UR_ROWS])) * m
            var pull = D64_ZERO
            for a in range(m):  # small-loop(the controls)
                pull = dfma(u[unsafe_offset=Int(i[unsafe_offset=HW_R]) + (column - stage * m) * m + a], u[unsafe_offset=wanted + a], pull)
            i[unsafe_offset=q.a1 + t] = bitcast[DType.int32](dto_f32(dcanon(dsub(total, pull))))
        elif STEP == HZ_SIDES:
            var rows = Int(i[unsafe_offset=HI_ROWS])
            var problem = t // rows
            var row = t - problem * rows
            var first = T * m if Int(i[unsafe_offset=HI_BY_U]) != 0 else 0
            var low: D64
            var high: D64
            if row < first:
                low = u[unsafe_offset=Int(i[unsafe_offset=HW_ULO]) + row]
                high = u[unsafe_offset=Int(i[unsafe_offset=HW_UHI]) + row]
            else:
                var free = u[unsafe_offset=Int(i[unsafe_offset=HW_FREE]) + problem * T * n + row - first]
                low = dsub(u[unsafe_offset=Int(i[unsafe_offset=HW_XLO]) + row - first], free)
                high = dsub(u[unsafe_offset=Int(i[unsafe_offset=HW_XHI]) + row - first], free)
            i[unsafe_offset=q.a1 + t] = bitcast[DType.int32](dto_f32(low))
            i[unsafe_offset=q.a2 + t] = bitcast[DType.int32](dto_f32(high))
        elif STEP == HZ_CLIP:
            var v = dfrom_f32(bitcast[DType.float32](i[unsafe_offset=q.a1 + t]))
            u[unsafe_offset=Int(i[unsafe_offset=HW_PLAN]) + t] = _inside(
                v, t % (T * m), i.unsafe_origin_cast[MutAnyOrigin](), u.unsafe_origin_cast[MutAnyOrigin]())
        elif STEP == HZ_REST:
            u[unsafe_offset=Int(i[unsafe_offset=HW_PLAN]) + t] = D64_ZERO
        elif STEP == HZ_SLOPE:
            var B = Int(i[unsafe_offset=HI_B])
            var column = t // B
            var problem = t - column * B
            var stage = column // m
            var plan = Int(i[unsafe_offset=HW_PLAN]) + (problem * T + stage) * m
            var states = Int(i[unsafe_offset=HW_X]) + (problem * (T + 1) + 1) * n
            var total = D64_ZERO
            for k in range(stage * n, T * n):  # the states behind the control
                var time = _row_of(q.a2, k // n + 1, Int(i[unsafe_offset=HI_XR_ROWS]))
                var off = dsub(u[unsafe_offset=states + k], u[unsafe_offset=Int(i[unsafe_offset=HW_XR]) + time * n + k % n])
                total = dfma(u[unsafe_offset=weighed + k * width + n + column], off, total)
            var wanted = Int(i[unsafe_offset=HW_UR]) + _row_of(q.a2, stage, Int(i[unsafe_offset=HI_UR_ROWS])) * m
            for a in range(m):  # small-loop(the controls)
                total = dfma(u[unsafe_offset=Int(i[unsafe_offset=HW_R]) + (column - stage * m) * m + a],
                             dsub(u[unsafe_offset=plan + a], u[unsafe_offset=wanted + a]), total)
            i[unsafe_offset=q.a1 + t] = bitcast[DType.int32](dto_f32(dcanon(dneg(total))))
        elif STEP == HZ_MOVE:
            var problem = t // (T * m)
            var row = t - problem * T * m
            if i[unsafe_offset=q.a2 + problem] != Int32(0):
                var at = Int(i[unsafe_offset=HW_PLAN]) + t
                var step = dfrom_f32(bitcast[DType.float32](i[unsafe_offset=q.a1 + row * Int(i[unsafe_offset=HI_B]) + problem]))
                u[unsafe_offset=at] = _inside(dadd(u[unsafe_offset=at], step), row, i.unsafe_origin_cast[MutAnyOrigin](),
                                              u.unsafe_origin_cast[MutAnyOrigin]())
        elif STEP == HZ_STATES:
            var problem = t // ((T + 1) * n)
            var row = t - problem * (T + 1) * n - n
            var total = D64_ZERO
            if row < 0:
                total = u[unsafe_offset=Int(i[unsafe_offset=HW_X0]) + problem * n + row + n]
            else:
                total = u[unsafe_offset=Int(i[unsafe_offset=HW_FREE]) + problem * T * n + row]
                for c in range((row // n + 1) * m):  # the controls before the state
                    total = dfma(u[unsafe_offset=response + row * width + n + c], u[unsafe_offset=Int(i[unsafe_offset=HW_PLAN]) + problem * T * m + c],
                                 total)
            u[unsafe_offset=Int(i[unsafe_offset=HW_X]) + t] = total
        else:  # HZ_KEEP
            var steps = Int(i[unsafe_offset=HI_STEPS])
            for a in range(m):  # small-loop(the controls)
                u[unsafe_offset=Int(i[unsafe_offset=HW_CU]) + (t * steps + q.a1) * m + a] = u[unsafe_offset=Int(i[unsafe_offset=HW_PLAN]) + t * T * m + a]
            for c in range(n):
                var next = u[unsafe_offset=Int(i[unsafe_offset=HW_X]) + (t * (T + 1) + 1) * n + c]
                if q.a1 == 0:
                    u[unsafe_offset=Int(i[unsafe_offset=HW_CX]) + t * (steps + 1) * n + c] = u[unsafe_offset=Int(i[unsafe_offset=HW_X0]) + t * n + c]
                u[unsafe_offset=Int(i[unsafe_offset=HW_CX]) + (t * (steps + 1) + q.a1 + 1) * n + c] = next
                u[unsafe_offset=Int(i[unsafe_offset=HW_X0]) + t * n + c] = next


struct HorizonAsk(ImplicitlyCopyable, Movable):
    """The extents of a call."""

    var problems: Int
    var horizon: Int
    var n: Int
    var m: Int
    var by_u: Bool
    var by_x: Bool
    var x_rows: Int   # the references' rows
    var u_rows: Int
    var steps: Int

    def __init__(out self):
        self.problems = 1
        self.horizon = 0
        self.n = 0
        self.m = 0
        self.by_u = False
        self.by_x = False
        self.x_rows = 1
        self.u_rows = 1
        self.steps = 1

    def rows(self) -> Int:
        """The constraints of one program."""
        return (self.horizon * self.m if self.by_u else 0) + (self.horizon * self.n if self.by_x else 0)


struct HorizonRun(Movable):
    var run: StepRun[HorizonBody, _DEVICE]
    var spec: List[Int]
    var ask: HorizonAsk
    #: the int32 words that hold float32 bits: what goes in and out, then the program's P, A, q, l, u
    var gate: Int
    var p_at: Int
    var rows_at: Int
    var q_at: Int
    var low_at: Int
    var high_at: Int
    #: B words: 1 where a problem's plan is to be made exact, no bound of it being active
    var idle_at: Int
    #: the factor of H, a RESULT the entry frees: 0 not asked for yet, -1 there is none (H is not positive definite in float32)
    var factor: Int
    var rooms: LentAnswers
    #: where the solver reads them; 0: not made yet
    var p_there: Int
    var rows_there: Int
    var q_there: Int
    var low_there: Int
    var high_there: Int
    #: what the copies since the last wait read and write (`_settled`); none on the host
    var views: List[DeviceBuffer[DType.int32]]
    #: optimize.solve_qp and linalg.cho_solve, each found at the first step that calls it (-1: not yet)
    var solver: Int
    var back_solver: Int

    def __init__(out self, ask: HorizonAsk) raises:
        var B = ask.problems
        var T = ask.horizon
        var n = ask.n
        var m = ask.m
        var controls = T * m
        var width = n + controls
        var rows = ask.rows()
        var spec: List[Int] = [B, T, n, m, rows, 1 if ask.by_u else 0, ask.x_rows, ask.u_rows, ask.steps]
        var sizes: List[Int] = [
            n * n, n * m, n * n, m * m, n * n, B * n, controls, controls, T * n, T * n, ask.x_rows * n, ask.u_rows * m, T * n * width, T * n * width,
            B * T * n, B * controls, B * (T + 1) * n, B * (ask.steps + 1) * n, B * ask.steps * m,
        ]
        var words = 0
        for k in range(len(sizes)):  # small-loop(the call's arrays)
            spec.append(words)
            words += sizes[k]
        self.gate = HI_WORDS
        var widest = max(max(B * (T + 1) * (n + m), B * (ask.steps + 1) * (n + m)), max(max(n * n, n * m), max(ask.x_rows * n, max(ask.u_rows * m, m * m))))
        self.p_at = self.gate + widest
        self.rows_at = self.p_at + controls * controls
        self.q_at = self.rows_at + rows * controls
        self.low_at = self.q_at + B * controls
        self.high_at = self.low_at + B * rows
        self.idle_at = self.high_at + B * rows
        self.factor = 0
        var ints = self.idle_at + B
        if words > _MOST or ints > _MOST or words < 0 or ints < 0:
            raise Error("ValueError: mojolearn.control.linear_mpc: a horizon of " + String(T) + " stages of " + String(n) + " states and " + String(m)
                        + " controls holds more numbers than one call's 32-bit places name; take a shorter horizon")
        var given = List[Int32](capacity=HI_WORDS)
        for k in range(len(spec)):  # small-loop(the description)
            given.append(Int32(spec[k]))
        self.spec = spec^
        self.ask = ask
        self.rooms = LentAnswers(True)
        self.p_there = 0
        self.rows_there = 0
        self.q_there = 0
        self.low_there = 0
        self.high_there = 0
        self.views = List[DeviceBuffer[DType.int32]]()
        self.solver = -1
        self.back_solver = -1
        var ctx = List[DeviceContext]()
        comptime if _DEVICE:
            ctx.append(sequence_ctx())
        self.run = StepRun[HorizonBody, _DEVICE](ctx^, given^, ints, List[UInt64](), words)

    # ---- the caller's arrays

    def load(mut self, address: Int, count: Int, there: Bool, to: Int, total: Int) raises:
        """`count` float32 numbers, repeated over the `total` words from place `to` on. Waits."""
        comptime if _DEVICE:
            var given = lent_words[DType.int32](self.run.ctx[0], address, count, there)
            var own = self.run.on_i[0].create_sub_buffer[DType.int32](self.gate, count)
            self.run.ctx[0].enqueue_copy(dst_buf=own, src_buf=given)
            self.run.ctx[0].synchronize()
            _ = given^  # read by the copy the wait ended, as the caller's host words
            _ = own^
        else:
            unsafe_memcpy(dest=_FP(unsafe_from_address=Int(self.run.i.unsafe_ptr()) + 4 * self.gate), src=_FP(unsafe_from_address=address), count=count)
        self.run.run[HZ_WIDEN](total, total, StepInts(0, self.spec[to], self.gate, count))

    def load_number(mut self, value: Float32, to: Int, total: Int) raises:
        """One number of the host's over the `total` words from place `to` on."""
        var one: List[Float32] = [value]
        self.load(Int(one.unsafe_ptr()), 1, False, to, total)
        _ = len(one)  # read through its address above

    def give(mut self, place: Int, count: Int, address: Int, there: Bool) raises:
        """`count` words from place `place` on as the float32 answer at `address`. Waits."""
        if count < 1 or address == 0:
            return
        self.run.run[HZ_NARROW](count, count, StepInts(0, self.spec[place], self.gate))
        comptime if _DEVICE:
            var own = self.run.on_i[0].create_sub_buffer[DType.float32](self.gate, count)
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
            unsafe_memcpy(dest=_FP(unsafe_from_address=address), src=_FP(unsafe_from_address=Int(self.run.i.unsafe_ptr()) + 4 * self.gate), count=count)

    # ---- the program

    def _lent(mut self, at: Int, count: Int, before: Int) raises -> Int:
        """`count` float32 words at int `at` where a function of the library reads them: device words of the call's own (one copy), those at
        `before` where an earlier step made them, or the host's place. The caller asks `_settled` before the function is called."""
        comptime if _DEVICE:
            var room = before if before != 0 else self.rooms.room(count)
            var dst = device_view[DType.int32](self.run.ctx[0], room, count)
            var own = self.run.on_i[0].create_sub_buffer[DType.int32](at, count)
            self.run.ctx[0].enqueue_copy(dst_buf=dst, src_buf=own)
            self.views.append(dst^)
            self.views.append(own^)
            return room
        else:
            return Int(self.run.i.unsafe_ptr()) + 4 * at

    def _settled(mut self) raises:
        """The one wait for what was copied since the last one: a function of the library may read on a queue of its own, and a RESULT is freed."""
        comptime if _DEVICE:
            self.run.ctx[0].synchronize()
            self.views.clear()  # views, read by the copies the wait ended

    def open(mut self) raises:
        """Phi, Gamma, H and the constraints' matrix."""
        var T = self.ask.horizon
        var n = self.ask.n
        var controls = T * self.ask.m
        var width = n + controls
        var rows = self.ask.rows()
        self.run.run[HZ_RESPONSE](width, width * T * n * n, StepInts())
        self.run.run[HZ_WEIGH](T * n * width, T * n * width * n, StepInts())
        self.run.run[HZ_HESSIAN](controls * controls, controls * controls * T * n, StepInts(0, self.p_at))
        self.p_there = self._lent(self.p_at, controls * controls, 0)
        if rows > 0:
            self.run.run[HZ_ROWS](rows * controls, rows * controls, StepInts(0, self.rows_at))
            self.rows_there = self._lent(self.rows_at, rows * controls, 0)
        self._settled()

    def plan(mut self, step: Int, eps: Float64, turns: Int, duals: Int, duals_there: Bool, mut states: List[Int32],
             mut polish: List[Int32], mut results: List[Int]) raises:
        """The plan of every problem from the state it stands at: the program made, solved (polished, so its active rows are the solver's own
        record) and its controls and states; the multipliers of the constraints to `duals`, `states` and `polish` the solver's words. `results`:
        the call's RESULTS, which the entry frees."""
        var B = self.ask.problems
        var T = self.ask.horizon
        var n = self.ask.n
        var controls = T * self.ask.m
        var rows = self.ask.rows()
        self.run.run[HZ_FREE](B * T * n, B * T * n * n, StepInts())
        if rows == 0 and self._factored(results):
            self.run.run[HZ_REST](B * controls, B * controls, StepInts())
            self._reached()
            self._flagged(List[Int32](length=B, fill=Int32(1)))
            for _ in range(2):  # small-loop(the step from 0, and what its rounding left)
                self._exact(step)
            for _ in range(B):  # PACK: the solver's words for a program it need not iterate on
                states.append(Int32(1))
                polish.append(Int32(2))
            return
        self.run.run[HZ_LINEAR](B * controls, B * controls * T * n, StepInts(0, self.q_at, step))
        if rows > 0:
            self.run.run[HZ_SIDES](B * rows, B * rows, StepInts(0, self.low_at, self.high_at))
        # (OSQP's method and not cvxlayers.quadratic_program's: a side may be infinite, or a lower and an upper one equal, as the caller's bounds are
        # on the device, and that program's form, G x <= h with an inside, would need a count of rows read off those numbers on the host)
        var call = LibraryCall(String("optimize.solve_qp"))
        call.setting("eps_abs", SchemaValue(SCHEMA_VALUE_FLOAT, eps, String("")))
        call.setting("eps_rel", SchemaValue(SCHEMA_VALUE_FLOAT, eps, String("")))
        call.setting("max_iter", SchemaValue(SCHEMA_VALUE_INT, Float64(turns), Int64(turns), String("")))
        call.setting("polish", SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String("")))
        call.array("P", self.p_there, _DEVICE, [controls, controls])
        self.q_there = self._lent(self.q_at, B * controls, self.q_there)
        call.array("q", self.q_there, _DEVICE, [B, controls])
        if rows > 0:
            self.low_there = self._lent(self.low_at, B * rows, self.low_there)
            self.high_there = self._lent(self.high_at, B * rows, self.high_there)
            call.array("A", self.rows_there, _DEVICE, [rows, controls])
            call.array("l", self.low_there, _DEVICE, [B, rows])
            call.array("u", self.high_there, _DEVICE, [B, rows])
        self._settled()
        var idle = List[Int32](capacity=B)
        var some = False
        if self.solver < 0:
            self.solver = call.found()
        var handle = call.run_of(self.solver)
        try:
            var made = result_at(handle)
            var x = library_field(handle, String("x"))
            self._taken(made[].arrays[x].on_device(), made[].arrays[x].device_word(0) if made[].arrays[x].on_device()
                        else Int(made[].arrays[x].data.unsafe_ptr()), B * controls)
            if rows > 0:
                var y = library_field(handle, String("y"))
                self._duals(made[].arrays[y].on_device(), made[].arrays[y].device_word(0) if made[].arrays[y].on_device()
                            else Int(made[].arrays[y].data.unsafe_ptr()), B * rows, duals, duals_there)
            self._settled()  # (the RESULT the two copies read goes below)
            var codes = f5_words32(Int(made[].arrays[library_field(handle, String("status_val"))].data.unsafe_ptr()))
            var words = f5_words32(Int(made[].arrays[library_field(handle, String("status_polish"))].data.unsafe_ptr()))
            for b in range(B):  # PACK: the solver's words
                states.append(codes[unsafe_offset=b])
                polish.append(words[unsafe_offset=b])
                var unbounded = codes[unsafe_offset=b] == Int32(1) and words[unsafe_offset=b] == Int32(2)
                idle.append(Int32(1) if unbounded else Int32(0))
                some = some or unbounded
        finally:
            verify_c_result_free(handle)
        self.run.run[HZ_CLIP](B * controls, B * controls, StepInts(0, self.gate))
        self._reached()
        if some and self._factored(results):
            self._flagged(idle)
            self._exact(step)

    def _reached(mut self) raises:
        """The states of the plan."""
        var numbers = self.ask.problems * (self.ask.horizon + 1) * self.ask.n
        self.run.run[HZ_STATES](numbers, numbers * self.ask.horizon * self.ask.m, StepInts())

    def _factored(mut self, mut results: List[Int]) raises -> Bool:
        """Whether H has its Cholesky factor: made at the first question, kept for the loop (module note)."""
        if self.factor == 0:
            var controls = self.ask.horizon * self.ask.m
            var call = LibraryCall(String("linalg.cho_factor"))
            call.array("a", self.p_there, _DEVICE, [controls, controls])
            try:
                self.factor = call.run()
                results.append(self.factor)
            except:  # (H is not positive definite in float32: the solver's own plan stands)
                self.factor = -1
        return self.factor != -1

    def _flagged(mut self, idle: List[Int32]) raises:
        """Which problems' plans `_exact` moves, one int a problem."""
        var count = len(idle)
        comptime if _DEVICE:
            var given = lent_words[DType.int32](self.run.ctx[0], Int(idle.unsafe_ptr()), count, False)
            var own = self.run.on_i[0].create_sub_buffer[DType.int32](self.idle_at, count)
            self.run.ctx[0].enqueue_copy(dst_buf=own, src_buf=given)
            self.run.ctx[0].synchronize()
            _ = given^  # read by the copy the wait ended, as the host's list
            _ = own^
        else:
            unsafe_memcpy(dest=self.run.i.unsafe_ptr().unsafe_offset(self.idle_at), src=idle.unsafe_ptr(), count=count)
        _ = len(idle)  # read through its address above

    def _exact(mut self, step: Int) raises:
        """One step of each flagged plan by the factor of H, and the states again (module note HOW EXACT A PLAN IS)."""
        var B = self.ask.problems
        var controls = self.ask.horizon * self.ask.m
        self.run.run[HZ_SLOPE](B * controls, B * controls * self.ask.horizon * self.ask.n, StepInts(0, self.q_at, step))
        self.q_there = self._lent(self.q_at, B * controls, self.q_there)
        self._settled()
        var held = result_at(self.factor)
        var c = library_field(self.factor, String("c"))
        var call = LibraryCall(String("linalg.cho_solve"))
        call.setting("check_finite", SchemaValue(SCHEMA_VALUE_BOOL, 0.0, String("")))  # (a state that is no number stays one)
        call.array("c", held[].arrays[c].device_word(0) if held[].arrays[c].on_device() else Int(held[].arrays[c].data.unsafe_ptr()),
                   held[].arrays[c].on_device(), [controls, controls])
        call.array("b", self.q_there, _DEVICE, [controls, B])
        if self.back_solver < 0:
            self.back_solver = call.found()
        var handle = call.run_of(self.back_solver)
        try:
            var made = result_at(handle)
            var x = library_field(handle, String("x"))
            self._taken(made[].arrays[x].on_device(), made[].arrays[x].device_word(0) if made[].arrays[x].on_device()
                        else Int(made[].arrays[x].data.unsafe_ptr()), B * controls)
            self._settled()
        finally:
            verify_c_result_free(handle)
        self.run.run[HZ_MOVE](B * controls, B * controls, StepInts(0, self.gate, self.idle_at))
        self._reached()

    def _taken(mut self, there: Bool, address: Int, count: Int) raises:
        """The solution's float32 words to the gate, where HZ_CLIP reads them; `_settled` before they may go."""
        comptime if _DEVICE:
            var given = lent_words[DType.int32](self.run.ctx[0], address, count, there)
            var own = self.run.on_i[0].create_sub_buffer[DType.int32](self.gate, count)
            self.run.ctx[0].enqueue_copy(dst_buf=own, src_buf=given)
            self.views.append(given^)
            self.views.append(own^)
        else:
            unsafe_memcpy(dest=_FP(unsafe_from_address=Int(self.run.i.unsafe_ptr()) + 4 * self.gate), src=_FP(unsafe_from_address=address), count=count)

    def _duals(mut self, there: Bool, address: Int, count: Int, to: Int, to_there: Bool) raises:
        """The multipliers' float32 words to their answer; `_settled` before they may go."""
        comptime if _DEVICE:
            # (as int32 words, bit for bit: a copy, and a host answer holds no number that the solver did not publish)
            var given = lent_words[DType.int32](self.run.ctx[0], address, count, there)
            if to_there:
                var dst = answer_words[DType.int32](self.run.ctx[0], to, count, True)
                self.run.ctx[0].enqueue_copy(dst_buf=dst, src_buf=given)
                self.views.append(dst^)
            else:
                answer_land[DType.int32](self.run.ctx[0], given, to, count, False, MEMBER_F32)
            self.views.append(given^)
        else:
            unsafe_memcpy(dest=_FP(unsafe_from_address=to), src=_FP(unsafe_from_address=address), count=count)

    def keep(mut self, step: Int) raises:
        self.run.run[HZ_KEEP](self.ask.problems, self.ask.problems * (self.ask.n + self.ask.m), StepInts(0, step))
