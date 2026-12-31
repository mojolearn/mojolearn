# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PLACES OF A CALL WHERE THEY LIE (lane w1281): the data sites, breakpoints, nodes and knots that the interpolation
functions check before they run, on the host or lent on the device (core/device_lent.mojo).

  Places    one line of them. Of a host array: the list the checks read, as before. Of a lent one nothing comes home but how
            they stand (`ip_order`'s word) and the two that bound them, by one launch and one wait
            (interpolate/lent_checks.mojo `lent_order`); the run reads the rest where they lie, and an answer that repeats
            them is a copy on the device.
  Widened   a call's float32 arrays that lie on the device (a session's tensors) as the float64 ones every function here
            reads: one launch an array, exactly the host's cast (core/lent_operand.mojo `words_up`). Made once at the entry,
            before any function looks at its request; it keeps the words to the call's end.

An ordinary call pays one test an array and makes no list. No state."""
from max.gpu.host import DeviceBuffer

from core.d64_words import D64_NAN, dv, dw
from core.device_lent import LentAnswers, device_view
from core.device_write import DEVICE_ARRAY_BIT
from core.fn_entry_kit import FN_F32, FN_F64, FnIntPtr, FnResult
from core.lent_operand import LENT_RECAST, words_up
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT
from decomposition.structured_cells import StPtr
from decomposition.structured_run import st_wait
from interpolate.admit import (
    INTERPOLATE_FN_ADDRESSES, IP_DTYPES, IP_LIST, InterpArray, ORDER_BROKEN, ORDER_FALLS, ORDER_REPEATS, ORDER_RISES,
    ip_needed, ip_one, ip_order, ip_write,
)
from interpolate.knot_cells import knot_count, knot_word
from interpolate.lent_checks import lent_order
from interpolate.run import InterpRun
from interpolate.words import IC_KNOTS, InterpArgs, KNOTS_ENDS, KNOTS_RING


struct Widened(Movable):
    """The float64 words made of a call's lent float32 arrays, and the tables of its lists that name them (module note)."""
    var words: List[DeviceBuffer[DType.uint64]]
    var tables: List[List[Int]]

    def __init__(out self):
        self.words = List[DeviceBuffer[DType.uint64]]()
        self.tables = List[List[Int]]()

    def _wide(mut self, address: Int, count: Int) raises -> Int:
        """The device address of the `count` float32 numbers at device `address` as float64."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            if count <= 0:
                return address
            self.words.append(words_up[DType.uint64](process_ctx[STRUCTURED_CTX_SLOT](), address, count,
                                                     1 | (1 << LENT_RECAST), 0))
            return Int(self.words[len(self.words) - 1].unsafe_ptr())

    def _table(mut self, table: Int) raises -> Int:
        """The list's table (core/fn_array_list.mojo), or one like it whose lent float32 items are float64."""
        var given = FnIntPtr(unsafe_from_address=table)
        var items = given[unsafe_offset=0]
        var narrow = False
        for k in range(items):  # small-loop(the list's arrays)
            narrow = narrow or given[unsafe_offset=4 * k + 3] == FN_F32 | DEVICE_ARRAY_BIT
        if not narrow:
            return table
        var made = List[Int](capacity=4 * items + 1)
        for j in range(4 * items + 1):  # small-loop(the table's words)
            made.append(given[unsafe_offset=j])
        for k in range(items):  # small-loop(the list's arrays)
            if made[4 * k + 3] != FN_F32 | DEVICE_ARRAY_BIT:
                continue
            var block = FnIntPtr(unsafe_from_address=made[4 * k + 4])
            var count = 1
            for e in range(block[unsafe_offset=0]):  # small-loop(the axes: at most 8)
                count *= block[unsafe_offset=1 + e]
            made[4 * k + 1] = self._wide(made[4 * k + 1], count)
            made[4 * k + 3] = FN_F64 | DEVICE_ARRAY_BIT
        self.tables.append(made^)  # (its words do not move with the list that holds it)
        return Int(self.tables[len(self.tables) - 1].unsafe_ptr())

    def request(mut self, a: FnIntPtr, second_list: Int, mut q: List[Int], mut addresses: List[Int]) raises:
        """The request with every lent float32 array as a float64 one: its dtype words in q, its addresses in `addresses`,
        which stays empty where the request stands as it is. second_list: the address word of a list beside IP_LIST, or -1."""
        var narrow = False
        for k in range(IP_LIST):  # small-loop(the request's arrays)
            narrow = narrow or q[IP_DTYPES + k] == FN_F32 | DEVICE_ARRAY_BIT
        var first = self._table(a[unsafe_offset=IP_LIST]) if a[unsafe_offset=IP_LIST] != 0 else 0
        var second = 0
        if second_list >= 0 and a[unsafe_offset=second_list] != 0:
            second = self._table(a[unsafe_offset=second_list])
        if not narrow and len(self.tables) == 0:
            return
        for s in range(INTERPOLATE_FN_ADDRESSES):  # small-loop(the request's addresses)
            addresses.append(a[unsafe_offset=s])
        addresses[IP_LIST] = first
        if second_list >= 0:
            addresses[second_list] = second
        for k in range(IP_LIST):  # small-loop(the request's arrays)
            if q[IP_DTYPES + k] != FN_F32 | DEVICE_ARRAY_BIT:
                continue
            var count = 1
            for d in range(q[9 * k]):  # small-loop(the axes: at most 8)
                count *= q[9 * k + 1 + d]
            addresses[k] = self._wide(addresses[k], count)
            q[IP_DTYPES + k] = FN_F64 | DEVICE_ARRAY_BIT

    def keep(self):
        """Named after the call: its runs have waited."""
        pass


def ip_second_list(operation: Int) -> Int:
    """The address word of the points asked for where a function takes them as a list (interpolate/admit.mojo `Asked`), -1 for
    the others (interpolate/fn_entry.mojo INTERPOLATE_FN_OPERATIONS)."""
    if operation == 35:  # interpn
        return 1
    if (operation == 36 or operation == 37 or operation == 44 or operation == 45 or operation == 62 or operation == 83
            or operation == 87 or operation == 100):
        return 2
    return -1


def knots_of(x: List[Float64], k: Int, kind: Int, low: Float64, high: Float64) -> List[Float64]:
    """The knots of a spline through host places (interpolate/knot_cells.mojo)."""
    var n = len(x)
    var words = StPtr(unsafe_from_address=Int(x.unsafe_ptr()))
    var count = knot_count(n, k, kind)
    var t = List[Float64](capacity=count)
    for i in range(count):  # admission: the knots
        t.append(dv(knot_word(words, dw(low), dw(high), n, k, kind, i)))
    _ = len(x)  # read through its address above
    return t^


def knots_laid[DEVICE: Bool](run: InterpRun[DEVICE], at: Int, n: Int, knots_at: Int, k: Int, kind: Int) raises:
    """The knots of the spline of degree k through the n places at the run's words `at`, from the first to the last, to the
    words from knots_at on: one launch."""
    run.run[IC_KNOTS](knot_count(n, k, kind), 4 + 4 * k, InterpArgs(at, knots_at, at, at + n - 1, n, k, kind))


struct Places(Copyable, Movable):
    """One line of places (module note)."""
    #: a host array's numbers; empty for a lent one
    var words: List[Float64]
    #: a lent array's device address
    var address: Int
    var n: Int
    var lent: Bool
    #: how they stand (ORDER_*); ORDER_RISES for none
    var state: Int
    #: the place number `inside` and the one as far from the end: the first and the last, or a spline's interval
    var low: Float64
    var high: Float64

    def __init__(out self, array: InterpArray, where: String, name: String, inside: Int = 0) raises:
        """The numbers of a 1-D array."""
        ip_needed(array, where, name)
        if len(array.dims) != 1:
            raise Error("ValueError: " + where + ": " + name + " must be 1-dimensional")
        self.words = List[Float64]()
        self.address = array.address
        self.n = array.dims[0]
        self.lent = array.lent and self.n > 0
        self.state = ORDER_RISES
        self.low = 0.0
        self.high = 0.0
        if self.n == 0:
            return
        var first = inside if inside > 0 and 2 * inside < self.n else 0
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.lent:
                var found = lent_order(self.address, self.n, first, self.n - 1 - first, self.low, self.high)
                if (found & 1) != 0:
                    self.state = ORDER_BROKEN
                elif (found & 4) != 0:
                    self.state = ORDER_FALLS
                elif (found & 2) != 0:
                    self.state = ORDER_REPEATS
                return
        self.words = array.numbers()
        self.state = ip_order(self.words)
        self.low = self.words[first]
        self.high = self.words[self.n - 1 - first]

    def __init__(out self, var words: List[Float64], inside: Int = 0):
        """Numbers of the host's own."""
        self.address = 0
        self.n = len(words)
        self.lent = False
        self.state = ip_order(words)
        var first = inside if inside > 0 and 2 * inside < len(words) else 0
        self.low = words[first] if len(words) > 0 else 0.0
        self.high = words[len(words) - 1 - first] if len(words) > 0 else 0.0
        self.words = words^

    def inner(self, cut: Int) -> Places:
        """They without the first and the last `cut` of them (`low` and `high` stay as they were)."""
        var made = Places(List[Float64]())
        made.n = self.n - 2 * cut
        made.lent = self.lent
        made.state = self.state
        made.low = self.low
        made.high = self.high
        if self.lent:
            made.address = self.address + 8 * cut
            return made^
        for i in range(cut, self.n - cut):  # PACK: the places
            made.words.append(self.words[i])
        return made^

    def part(self, first: Int, count: Int) -> Places:
        """The `count` of them from number `first` on (`low` and `high` stay as they were, and `state`, for places that rise)."""
        var made = Places(List[Float64]())
        made.n = count
        made.lent = self.lent and count > 0
        made.state = self.state
        made.low = self.low
        made.high = self.high
        if self.lent:
            made.address = self.address + 8 * first
            return made^
        for i in range(first, first + count):  # PACK: the places
            made.words.append(self.words[i])
        return made^

    def array(self) raises -> InterpArray:
        """They as an array of the call, a lent one's where it lies; this value is named after the last read of it."""
        if self.lent:
            return InterpArray(self.address, ip_one(self.n), True)
        return InterpArray(self.words, ip_one(self.n))

    def keep(self):
        """Named after the wait of the last copy that reads them."""
        pass

    def home(self) raises -> List[Float64]:
        """Their numbers on the host; a lent array's come home, counted."""
        return self.array().numbers() if self.lent else self.words.copy()

    def lay[DEVICE: Bool](mut self, mut run: InterpRun[DEVICE], at: Int) raises:
        """The places to the words of the run from `at` on: their last use here (a host list is handed over)."""
        if self.lent:
            run.load(at, self.address, self.n, True)
            return
        var words = List[Float64]()
        swap(words, self.words)
        run.put(at, words^)

    def lay_with_knots[DEVICE: Bool](mut self, mut run: InterpRun[DEVICE], at: Int, knots_at: Int, k: Int, kind: Int) raises:
        """`lay`, and the knots of the spline of degree k through the places, from the first to the last, to the words from
        knots_at on (`knot_count` of them): made where the places lie."""
        if self.lent:
            run.load(at, self.address, self.n, True)
            knots_laid(run, at, self.n, knots_at, k, kind)
            return
        run.put(knots_at, knots_of(self.words, k, kind, self.low, self.high))
        self.lay(run, at)

    def lay_widened[DEVICE: Bool](mut self, mut run: InterpRun[DEVICE], at: Int, more: Int, room_at: Int) raises:
        """The places, the first and the last `more` times more at their ends, to the words from `at` on; lent ones by way of
        the n words from room_at on."""
        if self.lent:
            run.load(room_at, self.address, self.n, True)
            knots_laid(run, room_at, self.n, at, more, KNOTS_ENDS)
            return
        run.put(at, knots_of(self.words, more, KNOTS_ENDS, self.low, self.high))

    def write(self, mut kept: LentAnswers, mut fields: FnResult, which: Int) raises:
        """Field `which`: the places again. Of a lent array a copy on the device, enqueued: the run's wait, or `ip_ended`'s, is
        behind it."""
        if self.lent and kept.there:
            ip_line_there(kept.alloc(fields, which, ip_one(self.n)), 0, self)
        else:
            ip_write(fields, which, self.words, ip_one(self.n))


struct FitKnots(Copyable, Movable):
    """The knots of a least-squares fit (lane w1281): the caller's, all of them, or those inside with the ends `around` times around
    them, or (ring) those of a period, `around` - 1 more a side a period away; on the host, or, where the caller's lie on the
    device, there."""
    var given: Places
    #: how often each end stands around the caller's (0: they hold the ends)
    var around: Int
    var low: Float64
    var high: Float64
    var ring: Bool
    var n: Int

    def __init__(out self, var given: Places, around: Int, low: Float64, high: Float64, ring: Bool = False):
        self.n = given.n + 2 * around
        self.given = given^
        self.around = around
        self.low = low
        self.high = high
        self.ring = ring

    def line(self) -> List[Float64]:
        """The ends once around the caller's, of a host array."""
        var t = List[Float64](length=1, fill=self.low)
        t.extend(self.given.words.copy())
        t.append(self.high)
        return t^

    def numbers(self) -> List[Float64]:
        """The knots of a host array."""
        if self.ring:
            return knots_of(self.line(), self.around - 1, KNOTS_RING, self.low, self.high)
        var t = List[Float64](length=self.around, fill=self.low)
        t.extend(self.given.words.copy())
        t.extend(List[Float64](length=self.around, fill=self.high))
        return t^

    def lay_line[DEVICE: Bool](self, mut run: InterpRun[DEVICE], at: Int) raises:
        """`line` to the given.n + 2 words of the run from `at` on."""
        if not self.given.lent:
            run.put(at, self.line())
            return
        run.fill(at, 1, self.low)
        run.load(at + 1, self.given.address, self.given.n, True)
        run.fill(at + 1 + self.given.n, 1, self.high)

    def lay[DEVICE: Bool](self, mut run: InterpRun[DEVICE], at: Int, room_at: Int = 0) raises:
        """The knots to the words of the run from `at` on; room_at: a lent ring's `line`, given.n + 2 words of its own."""
        if not self.given.lent:
            run.put(at, self.numbers())
            return
        if self.ring:
            self.lay_line(run, room_at)
            knots_laid(run, room_at, self.given.n + 2, at, self.around - 1, KNOTS_RING)
            return
        run.fill(at, self.around, self.low)
        run.load(at + self.around, self.given.address, self.given.n, True)
        run.fill(at + self.around + self.given.n, self.around, self.high)

    def write[DEVICE: Bool](self, mut kept: LentAnswers, mut fields: FnResult, which: Int) raises:
        """Field `which`: the knots, a lent array's on the device. Waits there."""
        if not (self.given.lent and kept.there):
            ip_write(fields, which, self.numbers(), ip_one(self.n))
            return
        var run = InterpRun[DEVICE](self.n + self.given.n + 2)
        self.lay(run, 0, self.n)
        run.take(0, self.n, kept.alloc(fields, which, ip_one(self.n)), True)
        run.finish()


def axes_lent(axes: List[Places]) -> Bool:
    """Whether one of the axes' places lie on the device."""
    for d in range(len(axes)):  # small-loop(the axes)
        if axes[d].lent:
            return True
    return False


def axes_words(axes: List[Places]) -> Int:
    """How many places the axes have together."""
    var total = 0
    for d in range(len(axes)):  # small-loop(the axes)
        total += axes[d].n
    return total


def lay_axes[DEVICE: Bool](mut run: InterpRun[DEVICE], at: Int, axes: List[Places]) raises:
    """The axes' places, one axis behind the other, to the words from `at` on."""
    if not axes_lent(axes):
        var all = List[Float64](capacity=axes_words(axes))
        for d in range(len(axes)):  # small-loop(the axes)
            all.extend(axes[d].words.copy())
        run.put(at, all^)
        return
    var next_at = at
    for d in range(len(axes)):  # driver-loop: over the axes
        if axes[d].lent:
            run.load(next_at, axes[d].address, axes[d].n, True)
        else:
            run.put(next_at, axes[d].words.copy())
        next_at += axes[d].n


def write_axes(mut kept: LentAnswers, mut fields: FnResult, which: Int, axes: List[Places]) raises:
    """Field `which`: the axes' places as one array, a row an axis, the shorter ones filled up with NaN. On the device where
    one of them lies there: enqueued, and `axes` is named after the wait."""
    var wide = 0
    for d in range(len(axes)):  # small-loop(the axes)
        wide = max(wide, axes[d].n)
    var shape: List[Int] = [len(axes), wide]
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kept.there and axes_lent(axes):
            var dst = kept.alloc(fields, which, shape)
            var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
            var whole = device_view[DType.uint64](ctx, dst, wide * len(axes))
            ctx.enqueue_memset(whole, D64_NAN)
            for d in range(len(axes)):  # driver-loop: over the axes
                ip_line_there(dst, d * wide, axes[d])
            _ = whole^  # a view: the answer keeps the words
            return
    var rows = List[Float64](length=wide * len(axes), fill=dv(D64_NAN))
    for d in range(len(axes)):  # PACK: the axes' places
        for i in range(axes[d].n):
            rows[d * wide + i] = axes[d].words[i]
    ip_write(fields, which, rows, shape)


def ip_line_there(dst: Int, first: Int, places: Places) raises:
    """The places to the float64 words of an answer at device `dst`, from the `first` on, enqueued; `places` is named after the
    wait where it holds host numbers."""
    ip_words_there(dst + 8 * first, places.address if places.lent else Int(places.words.unsafe_ptr()), places.n, places.lent)


def ip_words_there(dst: Int, address: Int, count: Int, lent: Bool) raises:
    """`count` float64 words at `address` (lent: on the device) to those of an answer at device `dst`, enqueued."""
    if count == 0:
        return
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")
    else:
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        var there = device_view[DType.uint64](ctx, dst, count)
        if lent:
            var source = device_view[DType.uint64](ctx, address, count)
            ctx.enqueue_copy(dst_buf=there, src_buf=source)
            _ = source^  # views: their owners keep the words past the wait
        else:
            ctx.enqueue_copy(dst_buf=there, src_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=address))
        _ = there^


def ip_ended[DEVICE: Bool](mut kept: LentAnswers, mut fields: FnResult) raises:
    """The end of a call that launches nothing more, its values being none: what it has on the device is handed over."""
    if len(kept.made) > 0:
        st_wait[DEVICE]()
        kept.give(fields)
