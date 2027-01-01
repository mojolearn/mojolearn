# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC OF optimize/quasi_newton_entry.mojo ON BOTH COLUMNS (lane w809, 2026-12-23): the products and updates of a
caller's BFGS or SR1 matrix, and L-BFGS's two passes over its pairs.

ONE BODY. `qn_cell[STEP]` is a row of the matrix, a number of a vector or a part of a sum. The CPU column runs a step's units
over its cores, a GPU column one thread each, over one block of float64 words (core/d64_words.mojo: Apple's GPU has no
float64) that goes up once and whose answer comes back once. A sum over the variables is made of parts of QN_CHUNK terms,
each in the order of its index, and then of the parts in theirs, so every column adds the same numbers in the same order.

CARE: once per call; no allocation, call or copy inside a unit. No state; the device context is the optimize family's."""
from std.math import ceildiv
from core.d64_words import D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dmul, dsub, dv, dw
from core.device_lent import LentAnswers, lent_marks
from core.host_column import host_items
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import ResultArray
from optimize.device import OPT_TPB, _gid, _grid, _opt_ctx
from optimize.row_answers import opt_wide_row
from optimize.search_run import SearchWords

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
#: the terms of one part of a sum
comptime QN_CHUNK = 512
#: the most products `QuasiRun.dots` takes at once: the words an update keeps after a sum's parts
comptime QN_DOTS = 3

comptime QN_TIMES = 0  # row t of a matrix (i0, i3 a row) times the vector at i1, to i2 + t
comptime QN_PAIR = 1  # row t of the matrix at i0 plus d0 (u v^T + v u^T) / 2, u at i1, v at i2, i3 numbers
comptime QN_PART = 2  # part t of the sum of the products of the i3 numbers at i0 and i1, to i2 + t
comptime QN_FOLD = 3  # the i1 parts at i0, to i2
comptime QN_LESS = 4  # number t of the vector at i0 less the one at i1
comptime QN_BLEND = 5  # d0 times number t of the vector at i0 plus d1 times the one at i1
comptime QN_CURVE = 6  # pair t: 1 over the product of its rows of i3 numbers at i0 and i1, to i2 + t
comptime QN_SPREAD = 7  # part t // i4 of the product of the row at i0 (i3 numbers) with column t % i4 of the block at i1, to i2 + t
comptime QN_TAKE = 8  # column t: the i1 parts at i0 times the number at i3, to i2 + t
comptime QN_REST = 9  # the same taken from what i2 + t holds
comptime QN_DOWN = 10  # number t of the block at i1 (i4 columns) less the row at i0 times its column's number at i2
comptime QN_UP = 11  # the same, plus
comptime QN_UNIT = 12  # row t of d0 times the identity (i3 a row) at i0


struct QnArgs(Copyable, Movable):
    """What a step's unit reads: places in the block, counts, and two numbers."""
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var i4: Int
    var d0: UInt64
    var d1: UInt64

    @always_inline
    def __init__(out self, i0: Int, i1: Int, i2: Int, i3: Int, i4: Int = 1, d0: UInt64 = 0, d1: UInt64 = 0):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.i3 = i3
        self.i4 = i4
        self.d0 = d0
        self.d1 = d1


@always_inline
def qn_cell[STEP: Int](t: Int, g: QnArgs, w: _U64P):
    """Unit t of a step (the QN_* words above)."""
    comptime if STEP == QN_TIMES:
        var total = D64_ZERO
        for j in range(g.i3):  # the row
            total = dadd(total, dmul(w.unsafe_load(g.i0 + t * g.i3 + j), w.unsafe_load(g.i1 + j)))
        w.unsafe_store(g.i2 + t, total)
    elif STEP == QN_PAIR:
        var u = w.unsafe_load(g.i1 + t)
        var v = w.unsafe_load(g.i2 + t)
        for j in range(g.i3):  # the row: symmetric to the bit
            var both = dadd(dmul(u, w.unsafe_load(g.i2 + j)), dmul(v, w.unsafe_load(g.i1 + j)))
            var at = g.i0 + t * g.i3 + j
            w.unsafe_store(at, dadd(w.unsafe_load(at), dmul(g.d0, dmul(D64_HALF, both))))
    elif STEP == QN_PART:
        var total = D64_ZERO
        for j in range(t * QN_CHUNK, min((t + 1) * QN_CHUNK, g.i3)):  # the part's terms
            total = dadd(total, dmul(w.unsafe_load(g.i0 + j), w.unsafe_load(g.i1 + j)))
        w.unsafe_store(g.i2 + t, total)
    elif STEP == QN_FOLD:
        var total = D64_ZERO
        for b in range(g.i1):  # the parts
            total = dadd(total, w.unsafe_load(g.i0 + b))
        w.unsafe_store(g.i2, total)
    elif STEP == QN_LESS:
        w.unsafe_store(g.i0 + t, dsub(w.unsafe_load(g.i0 + t), w.unsafe_load(g.i1 + t)))
    elif STEP == QN_BLEND:
        w.unsafe_store(g.i0 + t, dadd(dmul(g.d0, w.unsafe_load(g.i0 + t)), dmul(g.d1, w.unsafe_load(g.i1 + t))))
    elif STEP == QN_CURVE:
        var total = D64_ZERO
        for j in range(g.i3):  # the pair's numbers
            total = dadd(total, dmul(w.unsafe_load(g.i0 + t * g.i3 + j), w.unsafe_load(g.i1 + t * g.i3 + j)))
        w.unsafe_store(g.i2 + t, ddiv(D64_ONE, total))
    elif STEP == QN_SPREAD:
        var b = t // g.i4
        var c = t - b * g.i4
        var total = D64_ZERO
        for j in range(b * QN_CHUNK, min((b + 1) * QN_CHUNK, g.i3)):  # the part's terms
            total = dadd(total, dmul(w.unsafe_load(g.i0 + j), w.unsafe_load(g.i1 + j * g.i4 + c)))
        w.unsafe_store(g.i2 + t, total)
    elif STEP == QN_TAKE or STEP == QN_REST:
        var total = D64_ZERO
        for b in range(g.i1):  # the column's parts
            total = dadd(total, w.unsafe_load(g.i0 + b * g.i4 + t))
        var share = dmul(w.unsafe_load(g.i3), total)
        comptime if STEP == QN_REST:
            share = dsub(w.unsafe_load(g.i2 + t), share)
        w.unsafe_store(g.i2 + t, share)
    elif STEP == QN_UNIT:
        for j in range(g.i3):  # the row
            w.unsafe_store(g.i0 + t * g.i3 + j, g.d0 if j == t else D64_ZERO)
    else:
        comptime assert STEP == QN_DOWN or STEP == QN_UP
        var j = t // g.i4
        var by = dmul(w.unsafe_load(g.i2 + t - j * g.i4), w.unsafe_load(g.i0 + j))
        comptime if STEP == QN_UP:
            w.unsafe_store(g.i1 + t, dadd(w.unsafe_load(g.i1 + t), by))
        else:
            w.unsafe_store(g.i1 + t, dsub(w.unsafe_load(g.i1 + t), by))


def qn_kernel[STEP: Int](w: _U64P, units: Int64, i0: Int64, i1: Int64, i2: Int64, i3: Int64, i4: Int64, d0: UInt64, d1: UInt64):
    """Unit t of the step on thread t."""
    var t = _gid()
    if t < Int(units):
        qn_cell[STEP](t, QnArgs(Int(i0), Int(i1), Int(i2), Int(i3), Int(i4), d0, d1), w)


struct QnGiven(Movable):
    """One float64 array of a call: the host's numbers, or the device address it lies at (lane w922; 0: the host's)."""
    var host: List[Float64]
    var address: Int
    var count: Int

    def __init__(out self, var host: List[Float64], address: Int, count: Int):
        self.host = host^
        self.address = address
        self.count = count

    def zero(self) raises -> Bool:
        """Whether every number is 0 (a NaN is not): one launch and one word back for an array on the device."""
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if self.address != 0:
                return lent_marks[DType.uint64](_opt_ctx(), self.address, self.count) == 0
        for i in range(len(self.host)):  # admission: a step of zeros
            if self.host[i] != 0.0:
                return False
        return True


struct QuasiRun[DEVICE: Bool](Movable):
    """One call's block of words on its column."""
    var w: SearchWords[DType.uint64, Self.DEVICE]

    def __init__(out self, var words: List[UInt64], room: Int = 0) raises:
        """`room`: words after the given ones, which `place` or a step fills (a call that was lent an array: none is made on
        the host)."""
        self.w = SearchWords[DType.uint64, Self.DEVICE](words^, room)

    def place(mut self, at: Int, given: QnGiven) raises:
        """One array of a call into the block's words from `at` on: copied where it lies, or a host one uploaded."""
        if given.address != 0:
            self.w.lend(at, given.address, given.count)
            return
        var words = List[UInt64](capacity=given.count)
        qn_words(given.host, words)
        self.w.put(at, words)

    def row(mut self, mut made: LentAnswers, fields: List[ResultArray], var name: String, at: Int, count: Int,
            shape: List[Int]) raises:
        """The next field of the RESULT: `count` numbers from `at`, float64, on the device; waits."""
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            opt_wide_row[DType.uint64](made, ctx, self.w.held[0], fields, name^, at, count, count, 1, shape)
            ctx.synchronize()
        else:
            raise Error("RuntimeError: mojolearn core: an answer on a device in the CPU library")

    def run[STEP: Int](self, units: Int, each: Int, g: QnArgs) raises:
        """The step's units, each of about `each` operations."""
        if units < 1:
            return
        var w = self.w.at()
        comptime if Self.DEVICE:
            _opt_ctx().enqueue_function[qn_kernel[STEP]](w, Int64(units), Int64(g.i0), Int64(g.i1), Int64(g.i2), Int64(g.i3),
                                                         Int64(g.i4), g.d0, g.d1, grid_dim=(_grid(units), 1, 1),
                                                         block_dim=(OPT_TPB, 1, 1))
        else:

            def one(t: Int) {imm g, imm w}:
                qn_cell[STEP](t, g, w)

            host_items(one, units, units * each)

    def take(self, at: Int, count: Int) raises -> List[Float64]:
        """`count` numbers from `at`; waits."""
        var got = List[Float64](capacity=count)
        if count < 1:
            return got^
        comptime if Self.DEVICE:
            var ctx = _opt_ctx()
            var words = List[UInt64](length=count, fill=UInt64(0))
            var part = self.w.held[0].create_sub_buffer[DType.uint64](at, count)
            ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=part)
            ctx.synchronize()
            _ = part^
            for k in range(count):  # small-loop(the answer's words)
                got.append(dv(words[k]))
        else:
            for k in range(count):  # small-loop(the answer's words)
                got.append(dv(self.w.host[at + k]))
        return got^

    def dot(self, a: Int, b: Int, n: Int, parts: Int) raises -> Float64:
        """The product of the n numbers at `a` and at `b`; its parts, and then it, from `parts` on."""
        return self.dots([a], [b], n, parts)[0]

    def dots(self, a: List[Int], b: List[Int], n: Int, parts: Int) raises -> List[Float64]:
        """`dot` of each pair a[k], b[k] (at most QN_DOTS), behind one wait: the parts' words serve one sum after another, and
        the sums stand side by side after them."""
        var count = ceildiv(n, QN_CHUNK)
        for k in range(len(a)):  # driver-loop: over an update's products (at most QN_DOTS)
            self.run[QN_PART](count, 2 * min(n, QN_CHUNK), QnArgs(a[k], b[k], parts, n))
            self.run[QN_FOLD](1, count, QnArgs(parts, count, parts + count + k, 0))
        return self.take(parts + count, len(a))


def qn_words(values: List[Float64], mut into: List[UInt64]):
    """The numbers' words after those `into` holds."""
    for k in range(len(values)):  # small-loop(one word each, once per call)
        into.append(dw(values[k]))
