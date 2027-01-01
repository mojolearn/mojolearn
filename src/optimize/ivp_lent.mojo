# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE WORDS OF AN INTEGRATION (lane w922a, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what
integrate's entries (optimize/ivp_fn_entry.mojo, ode_solver_entry.mojo, dense_fn_run.mojo) keep on the device around the family
table's operation 6, and the launches that turn its rows into an answer's.

HELD FOR THE CALL (`IvpHeld`, every call of a GPU library): the states' workspace, their ints and their rows at t_eval. A call
whose record fills goes on from them, where the workspace came home and went up again at every full record. STAYING (a call
that was lent an array): the full records too, and the answers made of them.

  states_answer       (of `IvpHeld`) the states at t_eval, a row a time, as y: (n, m) a state, NaN where the state did not come
  ivp_turn_launch     rows [.., y, ..] of a record as the columns of y, (n, m), from column `at` on
  ivp_order_launch    a state a row, in the order `order` gives the columns
  ivp_gather_launch   odeint's y, (times, n): each time the held row `row` names, y0 itself at the first
  ivp_times_launch    float64 times as the solver keeps them, in its word since t0 along the integration
  ivp_pack_kernel     (of `batch_taken`) what each state of a batch wrote into its record, one state's rows behind another's
  ivp_place_kernel    (of `batch_home`) those rows to their state's place in y, (n, steps) a state, and in the times
  ivp_begin_kernel    and each state's start, its step 0

Every launch writes one word a thread and is only queued. The callers hold what it reads to their wait. CARE: once per call or
per full record, never per step. No state. A CPU library compiles none of the launches.

THE WORD W of what a launch moves is the integration's (lane S10): float32, or a float64 as its 64 bits (pkpd/width_steps.mojo).
odeint's launch is float32's alone."""
from std.math import ceildiv
from std.memory import bitcast
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import _nd_nan
from core.width_words import unan
from core.cast_in import f64_to_f32_bits
from core.d64_words import dsub, dw
from core.device_lent import LentAnswers, device_view, lent_words, publish_words
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.fn_f5_shared import f5_floats, f5_singles
from core.host_parallel import host_parallelize
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from optimize.device import OPT_TPB, _down_words, _gid, _grid, _opt_ctx, _up_i32, opt_recast
from optimize.linalg_body import PF, PI
from optimize.row_answers import opt_rows_launch
from optimize.simplex_body import PW
from optimize.stepper_call import stepper_dtype, stepper_words
from optimize.words import IN_HITS, IN_STEPS, IN_TIMES
from pkpd.width_steps import WPtr, oword


def ivp_states_kernel[W: DType](src: WPtr[W], iw: PI, dst: WPtr[W], n: Int64, nt: Int64, m: Int64, wide: Int64, own: Int64, words: Int64):
    """Thread t: component i at time k of state b, t = (b n + i) m + k: row b nt + k of `src`, `wide` words a row, where the
    state reached the time (its ints, `own` a state), else NaN."""
    var t = _gid()
    if t >= Int(words):
        return
    var b = t // (Int(n) * Int(m))
    var left = t - b * Int(n) * Int(m)
    var i = left // Int(m)
    var k = left - i * Int(m)
    dst[unsafe_offset=t] = src[unsafe_offset=(b * Int(nt) + k) * Int(wide) + i] if k < Int(iw[unsafe_offset=b * Int(own) + IN_TIMES]) else unan[W]()


def ivp_turn_kernel[W: DType](src: WPtr[W], dst: WPtr[W], first: Int64, stride: Int64, n: Int64, at: Int64, m: Int64, words: Int64):
    """Thread t = k n + i: component i of row k (from word `first` of its `stride`) at [i, at + k] of an (n, m) answer."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    var i = t - k * Int(n)
    dst[unsafe_offset=i * Int(m) + Int(at) + k] = src[unsafe_offset=Int(first) + k * Int(stride) + i]


def ivp_order_kernel[W: DType](src: WPtr[W], order: PI, dst: WPtr[W], n: Int64, m: Int64, words: Int64):
    """Thread t = k n + i: component i of row k at [i, order[k]] of an (n, m) answer."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    dst[unsafe_offset=(t - k * Int(n)) * Int(m) + Int(order[unsafe_offset=k])] = src[unsafe_offset=t]


def ivp_gather_kernel(src: PF, row: PI, y0: PF, dst: PF, n: Int64, wide: Int64, reached: Int64, words: Int64):
    """Thread t = k n + i: component i at time k, in row row[k] (of `wide` words) of `src`; y0 itself in row 0, NaN in the rows
    from `reached` on."""
    var t = _gid()
    if t >= Int(words):
        return
    var k = t // Int(n)
    var i = t - k * Int(n)
    var at = Int(row[unsafe_offset=k])
    if at == 0:
        dst[unsafe_offset=t] = y0[unsafe_offset=i]
    else:
        dst[unsafe_offset=t] = src[unsafe_offset=at * Int(wide) + i] if at < Int(reached) else _nd_nan()


@always_inline
def _ivp_state_of(off: PI, count: Int, r: Int) -> Int:
    """The state whose rows hold row r, `off` each state's first row: the last one whose first row is not above r."""
    var low = 0
    var high = count - 1
    while low < high:  # small-loop(halvings of the states)
        var middle = (low + high + 1) // 2
        if Int(off[unsafe_offset=middle]) <= r:
            low = middle
        else:
            high = middle - 1
    return low


def ivp_pack_kernel[W: DType](src: WPtr[W], off: PI, dst: WPtr[W], count: Int64, row: Int64, first: Int64, width: Int64, words: Int64):
    """Thread t: word t of the rows (of `width` words, from word `first` of a state's record of `row`) that the `count`
    states wrote, one state's behind another's: `off` each state's first row among them."""
    var t = _gid()
    if t >= Int(words):
        return
    var r = t // Int(width)
    var b = _ivp_state_of(off, Int(count), r)
    dst[unsafe_offset=t] = src[unsafe_offset=b * Int(row) + Int(first) + t - Int(off[unsafe_offset=b]) * Int(width)]


def ivp_place_kernel[W: DType](src: WPtr[W], table: PI, y: WPtr[W], times: WPtr[W], count: Int64, n: Int64, words: Int64):
    """Thread t: word t of the packed rows [time, y] to its state's place: `table`, four blocks of `count` words, each
    state's first row here, the steps it took before this record, its first step among every state's and its steps
    in all; y is (n, steps) a state, the states one behind another."""
    var t = _gid()
    if t >= Int(words):
        return
    var states = Int(count)
    var width = 1 + Int(n)
    var r = t // width
    var e = t - r * width
    var b = _ivp_state_of(table, states, r)
    var k = Int(table[unsafe_offset=states + b]) + r - Int(table[unsafe_offset=b])
    var base = Int(table[unsafe_offset=2 * states + b])
    if e == 0:
        times[unsafe_offset=base + k] = src[unsafe_offset=t]
    else:
        y[unsafe_offset=Int(n) * base + (e - 1) * Int(table[unsafe_offset=3 * states + b]) + k] = src[unsafe_offset=t]


def ivp_begin_kernel[W: DType](y0: WPtr[W], table: PI, y: WPtr[W], count: Int64, n: Int64, words: Int64):
    """Thread t = b n + i: component i of state b's start, its step 0; `table`: each state's first step, then its steps."""
    var t = _gid()
    if t >= Int(words):
        return
    var b = t // Int(n)
    y[unsafe_offset=Int(n) * Int(table[unsafe_offset=b]) + (t - b * Int(n)) * Int(table[unsafe_offset=Int(count) + b])] = y0[unsafe_offset=t]


def ivp_times_kernel[W: DType](src: PW, dst: WPtr[W], start: UInt64, down: Int32, words: Int64):
    """Thread t: time t less `start` (`down` not 0: `start` less it), subtracted in float64 and then rounded to the word, as the
    host does (optimize/dense_fn_run.mojo)."""
    var t = _gid()
    if t >= Int(words):
        return
    var since = dsub(start, src[unsafe_offset=t]) if down != 0 else dsub(src[unsafe_offset=t], start)
    comptime if W == DType.uint64:
        dst[unsafe_offset=t] = rebind[Scalar[W]](since)
    else:
        dst[unsafe_offset=t] = rebind[Scalar[W]](bitcast[DType.float32](f64_to_f32_bits(since)))


def ivp_times_launch[W: DType](ctx: DeviceContext, address: Int, mut dst: DeviceBuffer[W], start: Float64, down: Bool,
                               count: Int) raises:
    """`ivp_times_kernel` over the `count` float64 times lent at device `address`."""
    var source = device_view[DType.uint64](ctx, address, count)
    ctx.enqueue_function[ivp_times_kernel[W]](source.unsafe_ptr(), dst.unsafe_ptr(), dw(start), Int32(1 if down else 0),
                                              Int64(count), grid_dim=(_grid(count), 1, 1), block_dim=(OPT_TPB, 1, 1))
    _ = source^  # a view: the lender's words outlive the call


def ivp_order_launch[W: DType](ctx: DeviceContext, mut src: DeviceBuffer[W], mut order: DeviceBuffer[DType.int32],
                               mut dst: DeviceBuffer[W], n: Int, m: Int) raises:
    ctx.enqueue_function[ivp_order_kernel[W]](
        src.unsafe_ptr(), order.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(m), Int64(n * m),
        grid_dim=(_grid(n * m), 1, 1), block_dim=(OPT_TPB, 1, 1))


def ivp_gather_launch(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], mut row: DeviceBuffer[DType.int32],
                      mut y0: DeviceBuffer[DType.float32], mut dst: DeviceBuffer[DType.float32], n: Int, wide: Int,
                      reached: Int, times: Int) raises:
    ctx.enqueue_function[ivp_gather_kernel](
        src.unsafe_ptr(), row.unsafe_ptr(), y0.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(wide), Int64(reached),
        Int64(times * n), grid_dim=(_grid(times * n), 1, 1), block_dim=(OPT_TPB, 1, 1))


def ivp_turn_launch[W: DType](ctx: DeviceContext, mut src: DeviceBuffer[W], mut dst: DeviceBuffer[W],
                              first: Int, stride: Int, n: Int, at: Int, m: Int, rows: Int) raises:
    if rows < 1:
        return
    ctx.enqueue_function[ivp_turn_kernel[W]](
        src.unsafe_ptr(), dst.unsafe_ptr(), Int64(first), Int64(stride), Int64(n), Int64(at), Int64(m), Int64(rows * n),
        grid_dim=(_grid(rows * n), 1, 1), block_dim=(OPT_TPB, 1, 1))


struct StepperGiven[W: DType](Movable):
    """An array of the call, float32 or float64, in the integration's word: itself where it is of that width, else a copy made once
    where it lies (the host's over its workers, the device's by one launch). `address`: what the run reads; the value owns a
    copy, so it is named again after the run."""

    var address: Int
    var home: List[Scalar[Self.W]]
    var there: List[DeviceBuffer[Self.W]]

    def __init__(out self, address: Int, count: Int, dtype_word: Int) raises:
        """`dtype_word`: the array's in the request, its MEMBER dtype with the device bit."""
        comptime OTHER = DType.float32 if Self.W == DType.uint64 else DType.uint64
        self.address = address
        self.home = List[Scalar[Self.W]]()
        self.there = List[DeviceBuffer[Self.W]]()
        if address == 0 or count < 1 or (dtype_word & ~DEVICE_ARRAY_BIT) == stepper_dtype[Self.W]():
            return
        if on_device(dtype_word):
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
            else:
                self.there.append(opt_recast[OTHER, Self.W](address, count))
                self.address = Int(self.there[0].unsafe_ptr())
            return
        self.home = List[Scalar[Self.W]](unsafe_uninit_length=count)
        var dst = Int(self.home.unsafe_ptr())
        comptime BLOCK = 4096

        def cast(b: Int) {imm address, imm dst, imm count}:
            for k in range(b * BLOCK, min(count, (b + 1) * BLOCK)):  # UNPACK: one block of the array's numbers
                comptime if Self.W == DType.uint64:
                    stepper_words[Self.W](dst)[unsafe_offset=k] = oword[Self.W](Float64(f5_singles(address)[unsafe_offset=k]))
                else:
                    stepper_words[Self.W](dst)[unsafe_offset=k] = oword[Self.W](f5_floats(address)[unsafe_offset=k])

        host_parallelize(cast, ceildiv(count, BLOCK), count)
        self.address = dst


#: of a float32 integration
comptime IvpHeld = StepperHeld[DType.float32]


struct StepperHeld[W: DType](Movable):
    """The device words of one call (module note), by their addresses; `made` owns them. `stays`: the call was lent an
    array. `reached`: of odeint's, the times of the held rows that the integration came to."""

    comptime EACH = size_of[Scalar[Self.W]]()  # the bytes of a word
    comptime SINGLES = Self.EACH // 4  # the 32-bit words of a word, which `made.room` counts

    var stays: Bool
    var reached: Int
    var made: LentAnswers
    var ws: Int
    var iw: Int
    var states: Int
    #: of a call whose records stay: each one's address and its step rows
    var records: List[Int]
    var steps: List[Int]
    #: of a batch at the solver's own steps (`open_batch`): the words the integrations record into; for each record taken
    #: from it its first state and its states, and the step rows of each of those states, one record behind another
    var raw: Int
    var began: List[Int]
    var states_of: List[Int]
    var taken: List[Int]

    def __init__(out self, stays: Bool):
        self.stays = stays
        self.reached = 0
        self.made = LentAnswers(stays)
        self.ws = 0
        self.iw = 0
        self.states = 0
        self.records = List[Int]()
        self.steps = List[Int]()
        self.raw = 0
        self.began = List[Int]()
        self.states_of = List[Int]()
        self.taken = List[Int]()

    def open_batch(mut self, words: Int) raises:
        """The words of one record of a batch at the solver's own steps, written again by every call: what a record holds is
        packed out of it before the next (`batch_taken`)."""
        self.raw = self.made.room(words * Self.SINGLES)

    def batch_taken(mut self, first: Int, count: Int, row: Int, n: Int, events_at: Int, iw: List[Int32], own: Int) raises -> List[Scalar[Self.W]]:
        """What the `count` states from `first` on wrote into the record: their step rows packed on the device, kept there
        for `batch_home`; their few event rows packed and brought home, the states' in order. `iw`: the states' ints, `own`
        a state. Waits: the next call writes the record again."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var step_at = List[Int32](capacity=count)
            var hit_at = List[Int32](capacity=count)
            var steps = 0
            var hits = 0
            for t in range(count):  # driver-loop: over the states' counts
                step_at.append(Int32(steps))
                hit_at.append(Int32(hits))
                self.taken.append(Int(iw[t * own + IN_STEPS]))
                steps += Int(iw[t * own + IN_STEPS])
                hits += Int(iw[t * own + IN_HITS])
            self.began.append(first)
            self.states_of.append(count)
            self.steps.append(steps)
            var ctx = _opt_ctx()
            var source = device_view[Self.W](ctx, self.raw, count * row)
            var step_off = _up_i32(ctx, step_at)
            var address = self.made.room(max(steps, 1) * (1 + n) * Self.SINGLES)
            self.records.append(address)
            var rows = device_view[Self.W](ctx, address, max(steps, 1) * (1 + n))
            if steps > 0:
                ctx.enqueue_function[ivp_pack_kernel[Self.W]](
                    source.unsafe_ptr(), step_off.unsafe_ptr(), rows.unsafe_ptr(), Int64(count), Int64(row), Int64(0),
                    Int64(1 + n), Int64(steps * (1 + n)), grid_dim=(_grid(steps * (1 + n)), 1, 1), block_dim=(OPT_TPB, 1, 1))
            var words = hits * (2 + n)
            var got = List[Scalar[Self.W]](length=max(words, 1), fill=Scalar[Self.W](0))
            var hit_off = _up_i32(ctx, hit_at)
            var packed = ctx.enqueue_create_buffer[Self.W](max(words, 1))
            if hits > 0:
                ctx.enqueue_function[ivp_pack_kernel[Self.W]](
                    source.unsafe_ptr(), hit_off.unsafe_ptr(), packed.unsafe_ptr(), Int64(count), Int64(row),
                    Int64(events_at), Int64(2 + n), Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
                ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=packed)
            ctx.synchronize()
            _ = source^  # named past the wait: views, and the buffers the launches read
            _ = rows^
            _ = step_off^
            _ = hit_off^
            _ = packed^
            _ = len(step_at) + len(hit_at)
            return got^

    def batch_counts(self, B: Int) -> List[Int]:
        """Each state's steps in all, its start counted."""
        var counts = List[Int](length=B, fill=1)
        var at = 0
        for k in range(len(self.began)):  # driver-loop: over the records taken
            for t in range(self.states_of[k]):  # driver-loop: over its states' counts
                counts[self.began[k] + t] += self.taken[at + t]
            at += self.states_of[k]
        return counts^

    def batch_home(self, y0: Int, y0_there: Bool, B: Int, n: Int, first: List[Int], mut y: List[Scalar[Self.W]],
                   mut times: List[Scalar[Self.W]]) raises:
        """The packed step rows put in the states' order on the device, then home once: `y` (n, steps) a state, `times` a
        state's (its step 0 is the caller's to write), the states one behind another; `first`: each state's first step
        among every state's, and their count. (The rows came home as they were recorded, and the CPU sorted them by
        state and turned them.) Waits."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var rows = first[B]
            var sorted_y = ctx.enqueue_create_buffer[Self.W](max(rows * n, 1))
            var sorted_t = ctx.enqueue_create_buffer[Self.W](max(rows, 1))
            var held = List[DeviceBuffer[DType.int32]]()  # the launches' tables, to the wait
            var lists = List[List[Int32]]()  # and the lists their uploads read
            var begin = List[Int32](capacity=2 * B)
            for b in range(B):  # driver-loop: over the states' counts
                begin.append(Int32(first[b]))
            for b in range(B):  # driver-loop: over the states' counts
                begin.append(Int32(first[b + 1] - first[b]))
            var begin_there = _up_i32(ctx, begin)
            var start = lent_words[Self.W](ctx, y0, B * n, y0_there)
            ctx.enqueue_function[ivp_begin_kernel[Self.W]](
                start.unsafe_ptr(), begin_there.unsafe_ptr(), sorted_y.unsafe_ptr(), Int64(B), Int64(n), Int64(B * n),
                grid_dim=(_grid(B * n), 1, 1), block_dim=(OPT_TPB, 1, 1))
            held.append(begin_there^)
            lists.append(begin^)
            var before = List[Int](length=B, fill=1)
            var at = 0
            for k in range(len(self.records)):  # driver-loop: over the records taken
                var count = self.states_of[k]
                if self.steps[k] > 0:
                    var table = List[Int32](length=4 * count, fill=Int32(0))
                    var off = 0
                    for t in range(count):  # driver-loop: over its states' counts
                        var b = self.began[k] + t
                        table[t] = Int32(off)
                        table[count + t] = Int32(before[b])
                        table[2 * count + t] = Int32(first[b])
                        table[3 * count + t] = Int32(first[b + 1] - first[b])
                        off += self.taken[at + t]
                        before[b] += self.taken[at + t]
                    var table_there = _up_i32(ctx, table)
                    var words = self.steps[k] * (1 + n)
                    var source = device_view[Self.W](ctx, self.records[k], words)
                    ctx.enqueue_function[ivp_place_kernel[Self.W]](
                        source.unsafe_ptr(), table_there.unsafe_ptr(), sorted_y.unsafe_ptr(), sorted_t.unsafe_ptr(),
                        Int64(count), Int64(n), Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
                    held.append(table_there^)
                    lists.append(table^)
                    _ = source^  # a view: `made` holds the words
                at += count
            ctx.enqueue_copy(dst_ptr=y.unsafe_ptr(), src_buf=sorted_y)
            ctx.enqueue_copy(dst_ptr=times.unsafe_ptr(), src_buf=sorted_t)
            ctx.synchronize()
            _ = start^  # named past the wait
            _ = sorted_y^
            _ = sorted_t^
            _ = held^
            _ = lists^

    def open(mut self, words: Int, ints: Int, states: Int) raises:
        """The words the integrations write before they read them: no fill."""
        self.ws = self.made.room(words * Self.SINGLES)
        self.iw = self.made.room(ints)  # (int32 words in a buffer of 32-bit ones)
        self.states = self.made.room(states * Self.SINGLES)

    def record(mut self, words: Int) raises -> Int:
        """The words of one more record that stays; its address."""
        var address = self.made.room(words * Self.SINGLES)
        self.records.append(address)
        return address

    def rows_home(self, address: Int, first: Int, width: Int, stride: Int, count: Int) raises -> List[Scalar[Self.W]]:
        """Words first .. first + width - 1 of each of `count` rows at device `address`, one row behind another; waits."""
        var words = width * count
        var got = List[Scalar[Self.W]](length=max(words, 1), fill=Scalar[Self.W](0))
        if words < 1:
            return got^
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var source = device_view[Self.W](ctx, address, first + stride * (count - 1) + width)
            var packed = ctx.enqueue_create_buffer[Self.W](words)
            opt_rows_launch[Self.W](ctx, source, packed, first, width, stride, count)
            ctx.enqueue_copy(dst_ptr=got.unsafe_ptr(), src_buf=packed)
            ctx.synchronize()
            _ = packed^
            _ = source^
        return got^

    def states_answer(self, dst_at: Int, count: Int, n: Int, nt: Int, m: Int, wide: Int, own: Int) raises:
        """`ivp_states_kernel` over `count` states into the answer's words at `dst_at`, queued: the next range of a batch
        writes the held words after it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var words = count * n * m
            var src = device_view[Self.W](ctx, self.states, count * nt * wide)
            var iw = device_view[DType.int32](ctx, self.iw, count * own)
            var dst = device_view[Self.W](ctx, dst_at, words)
            ctx.enqueue_function[ivp_states_kernel[Self.W]](
                src.unsafe_ptr(), iw.unsafe_ptr(), dst.unsafe_ptr(), Int64(n), Int64(nt), Int64(m), Int64(wide), Int64(own),
                Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _ = src^  # views: `made` holds the words to the wait
            _ = iw^
            _ = dst^

    def states_home(self, dst: Int, count: Int, n: Int, nt: Int, m: Int, wide: Int, own: Int) raises:
        """`ivp_states_kernel` over `count` states, then their count n m words, already scipy's (n, m) a state, into host
        memory at `dst`: a call that was lent nothing (lane w996: the rows at t_eval came home as the integration wrote
        them, a row a time, and the CPU turned them, `_state_field`; now one launch turns them beside the one
        transfer). Waits: the next range of a batch writes the held words after it."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var words = count * n * m
            if words < 1:
                return
            var ctx = _opt_ctx()
            var src = device_view[Self.W](ctx, self.states, count * nt * wide)
            var iw = device_view[DType.int32](ctx, self.iw, count * own)
            var turned = ctx.enqueue_create_buffer[Self.W](words)
            ctx.enqueue_function[ivp_states_kernel[Self.W]](
                src.unsafe_ptr(), iw.unsafe_ptr(), turned.unsafe_ptr(), Int64(n), Int64(nt), Int64(m), Int64(wide), Int64(own),
                Int64(words), grid_dim=(_grid(words), 1, 1), block_dim=(OPT_TPB, 1, 1))
            _down_words[Self.W](ctx, turned, words, dst)
            _ = src^  # views: `made` holds the words; `turned` is named past the download's wait
            _ = iw^
            _ = turned^

    def step_states_home(mut self, dst: Int, y0: Int, y0_there: Bool, n: Int, m: Int, stride: Int) raises:
        """`step_states` for a call that was lent nothing (lane w996): y, (n, m), of one state at the solver's own steps
        is turned on the device from y0 and the records' rows [time, y, ..], and its n m words come home once, into
        host memory at `dst` (the records came home a row a step, and the CPU turned them: `_state_field`). Waits."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var turned = ctx.enqueue_create_buffer[Self.W](max(n * m, 1))
            var start = ctx.enqueue_create_buffer[Self.W](max(n, 1))
            if y0_there:
                var given = device_view[Self.W](ctx, y0, n)
                ctx.enqueue_copy(dst_buf=start, src_buf=given)
                _ = given^
            else:
                ctx.enqueue_copy(dst_buf=start, src_ptr=stepper_words[Self.W](y0))
            ivp_turn_launch[Self.W](ctx, start, turned, 0, n, n, 0, m, 1)
            var at = 1
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                var source = device_view[Self.W](ctx, self.records[k], max(rows, 1) * stride)
                ivp_turn_launch[Self.W](ctx, source, turned, 1, stride, n, at, m, rows)
                at += rows
                _ = source^
            _down_words[Self.W](ctx, turned, n * m, dst)
            _ = start^  # named past the download's wait
            _ = turned^

    def interpolants_home(self, n: Int, kept: Int, steps: Int) raises -> List[Scalar[Self.W]]:
        """`interpolants` for a call that was lent nothing (lane w996): the records' rows behind [time, y], (steps,
        kept), cut on the device and brought home a record at a time."""
        var got = List[Scalar[Self.W]](capacity=max(steps * kept, 1))
        var stride = 1 + n + kept
        for k in range(len(self.records)):  # driver-loop: over the full records
            var rows = self.steps[k]
            if rows < 1:
                continue
            var part = self.rows_home(self.records[k], 1 + n, kept, stride, rows)
            got.extend(Span(part)[0 : rows * kept])
        return got^

    def step_states(mut self, fields: List[ResultArray], shape: List[Int], y0: Int, y0_there: Bool, n: Int, m: Int,
                    stride: Int) raises:
        """The field y, (n, m), of one state at the solver's own steps: y0, then the records' rows [time, y, ..]; queued.
        `y0`: the caller's n words, which outlive `give`."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var address = self.made.make(String("y"), stepper_dtype[Self.W](), shape, Self.EACH * n * m, len(fields))
            var dst = device_view[Self.W](ctx, address, n * m)
            var first = self.made.room(n * Self.SINGLES)
            var start = device_view[Self.W](ctx, first, n)
            if y0_there:
                var given = device_view[Self.W](ctx, y0, n)
                ctx.enqueue_copy(dst_buf=start, src_buf=given)
                _ = given^
            else:
                ctx.enqueue_copy(dst_buf=start, src_ptr=stepper_words[Self.W](y0))
            ivp_turn_launch[Self.W](ctx, start, dst, 0, n, n, 0, m, 1)
            var at = 1
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                var source = device_view[Self.W](ctx, self.records[k], max(rows, 1) * stride)
                ivp_turn_launch[Self.W](ctx, source, dst, 1, stride, n, at, m, rows)
                at += rows
                _ = source^
            publish_words(ctx, address, n * m, stepper_dtype[Self.W]())
            _ = start^  # views, as above
            _ = dst^

    def interpolants(mut self, fields: List[ResultArray], n: Int, kept: Int, steps: Int) raises:
        """The field "interpolants", (steps, kept): the records' rows behind [time, y]; queued."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: device words in the CPU library")
        else:
            var ctx = _opt_ctx()
            var address = self.made.make(String("interpolants"), stepper_dtype[Self.W](), [steps, kept], Self.EACH * steps * kept, len(fields))
            var stride = 1 + n + kept
            var at = 0
            for k in range(len(self.records)):  # driver-loop: over the full records
                var rows = self.steps[k]
                if rows < 1:
                    continue
                var source = device_view[Self.W](ctx, self.records[k], rows * stride)
                var dst = device_view[Self.W](ctx, address + Self.EACH * at * kept, rows * kept)
                opt_rows_launch[Self.W](ctx, source, dst, 1 + n, kept, stride, rows)
                at += rows
                _ = source^
                _ = dst^
            publish_words(ctx, address, steps * kept, stepper_dtype[Self.W]())

    def give(mut self, mut fields: List[ResultArray]) raises:
        """The queue's one wait, then the answers handed over and the call's words freed. A call lent nothing made no
        answer, and every launch of it was waited for: its words are freed."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.stays:
                _opt_ctx().synchronize()
        self.made.give_into(fields)
