# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT OF upfirdn IN ITS TAPS (lane w992, 2026-12-28): with y_m = sum_k h_k x_{(m down - k) / up} and G the gradient
of y,

    dh_k = sum over the lines and m of G_m x_{(m down - k) / up},   the m where the quotient is whole and in 0 .. n - 1.

Neither signal is laid on the fine grid of up n places: the m of a tap are every (up / g)-th from its first one, g the
greatest common divisor of up and down, and their samples every (down / g)-th.

THE ORDER OF THE SUM, the same on every column: a tap's terms stand in one row, line after line and m ascending in each. They
are summed in runs of TREND_CHUNK terms, each ascending from +0 (`taps_run`); then the runs' sums in runs of as many
(`taps_meet`), until one is left. The arithmetic is upfirdn's own (signal/sig_body.mojo `sig_mul`, float32). A run is one
thread, or one of the host's items, so a long signal under a short filter is split as a short one under a long.

CARE: once per call; one launch for the runs, one a level of a thousand, one wait. No state (the context is the family's)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from checks.numerics import ftz
from core.device_lent import LentAnswers, answer_land, answer_words, lent_words, on_device_array
from core.fn_entry_kit import FN_F32, FnIntPtr, FnResult, fn_shape_text
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.signal_lengths import sig_gcd, sig_output_len
from signal.device.sig_device import SIG_TPB, _SIG_DEVCTX_SLOT
from signal.more_request import mo_array, mo_axis, mo_one, mo_word
from signal.sig_body import SigPtr, TREND_CHUNK, sig_mul


struct TapsShape(ImplicitlyCopyable, Movable):
    """The lines of both signals and the rates: outer x (n or n_out) x inner words; `inverse`: of down / g modulo up / g."""
    var lines: Int
    var inner: Int
    var n: Int
    var n_out: Int
    var up: Int
    var down: Int
    var g: Int
    var inverse: Int

    @always_inline
    def __init__(out self, lines: Int, inner: Int, n: Int, n_out: Int, up: Int, down: Int, g: Int, inverse: Int):
        self.lines = lines
        self.inner = inner
        self.n = n
        self.n_out = n_out
        self.up = up
        self.down = down
        self.g = g
        self.inverse = inverse


@always_inline
def _terms(k: Int, s: TapsShape, mut first: Int) -> Int:
    """How many m of a line tap k meets; `first`: the least of them."""
    if k % s.g != 0:
        return 0
    var stride = s.up // s.g
    var m = ((k // s.g) % stride) * s.inverse % stride
    var low = (k + s.down - 1) // s.down
    if m < low:
        m += (low - m + stride - 1) // stride * stride
    var high = min((k + (s.n - 1) * s.up) // s.down, s.n_out - 1)
    first = m
    return 0 if m > high else (high - m) // stride + 1


@always_inline
def taps_run(e: Int, runs: Int, grad: SigPtr, x: SigPtr, s: TapsShape) -> Float32:
    """Run e % runs of tap e // runs."""
    var k = e // runs
    var first = 0
    var each = _terms(k, s, first)
    var start = (e - k * runs) * TREND_CHUNK
    var left = min(each * s.lines - start, TREND_CHUNK)
    var acc = Float32(0)
    if left <= 0:
        return acc
    var line = start // each
    var t = start - line * each
    var step_m = s.up // s.g * s.inner
    var step_j = s.down // s.g * s.inner
    while left > 0:  # the lines this run reaches
        var o = line // s.inner
        var q = line - o * s.inner
        var at_m = (o * s.n_out + first) * s.inner + q + t * step_m
        var at_j = (o * s.n + (first * s.down - k) // s.up) * s.inner + q + t * step_j
        var here = min(each - t, left)
        for i in range(here):  # this line's terms, m ascending
            acc = ftz(sig_mul(grad.unsafe_load(at_m + i * step_m), x.unsafe_load(at_j + i * step_j)) + acc)
        left -= here
        line += 1
        t = 0
    return acc


@always_inline
def taps_meet(e: Int, before: Int, runs: Int, src: SigPtr) -> Float32:
    """Run e % runs of tap e // runs over the `before` sums of the level below."""
    var k = e // runs
    var start = (e - k * runs) * TREND_CHUNK
    var acc = Float32(0)
    for i in range(start, min(start + TREND_CHUNK, before)):  # the sums, ascending
        acc = ftz(src.unsafe_load(k * before + i) + acc)
    return acc


def taps_run_kernel(grad: SigPtr, x: SigPtr, dst: SigPtr, units: Int64, runs: Int64, lines: Int64, inner: Int64, n: Int64,
                    n_out: Int64, up: Int64, down: Int64, g: Int64, inverse: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(units):
        var s = TapsShape(Int(lines), Int(inner), Int(n), Int(n_out), Int(up), Int(down), Int(g), Int(inverse))
        dst.unsafe_store(e, taps_run(e, Int(runs), grad, x, s))


def taps_meet_kernel(src: SigPtr, dst: SigPtr, units: Int64, before: Int64, runs: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e < Int(units):
        dst.unsafe_store(e, taps_meet(e, Int(before), Int(runs), src))


def _inverse(a: Int, m: Int) -> Int:
    """The i of 0 .. m - 1 with a i = 1 modulo m, a and m without a common divisor; 0 for m = 1."""
    var r = m
    var next = a % m
    var i = 0
    var next_i = 1
    while next != 0:  # driver-loop: over Euclid's steps
        var times = r // next
        var rest = r - times * next
        r = next
        next = rest
        var kept = i - times * next_i
        i = next_i
        next_i = kept
    return i % m if m > 1 else 0


def _split(terms: Int) -> Int:
    """The runs that `terms` numbers make, at least one."""
    return max((terms + TREND_CHUNK - 1) // TREND_CHUNK, 1)


def upfirdn_backward[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """upfirdn_backward: arrays 0 dy, 1 x; words 0 len_h, 1 up, 2 down, 3 axis."""
    var dy = mo_array(a, q, 0)
    var x = mo_array(a, q, 1)
    var dy_there = on_device_array(dy)
    var x_there = on_device_array(x)
    var count = mo_word(q, 0)
    var up = mo_word(q, 1)
    var down = mo_word(q, 2)
    if count < 1:
        raise Error("ValueError: mojolearn.signal.upfirdn_backward: len_h must be at least 1, got " + String(count))
    if up < 1 or down < 1:
        raise Error("ValueError: Both up and down must be >= 1")
    if x.rank() < 1 or x.count() == 0:
        raise Error("ValueError: mojolearn.signal.upfirdn_backward: x must have at least one sample, got shape "
                    + fn_shape_text(x.dims))
    var axis = mo_axis(mo_word(q, 3), x.rank())
    var n = x.dims[axis]
    var n_out = sig_output_len(count, n, up, down)
    var shape = x.dims.copy()
    shape[axis] = n_out
    var same = dy.rank() == x.rank()
    var inner = 1
    for d in range(x.rank()):  # small-loop(the axes, at most 8)
        same = same and dy.dims[d] == shape[d]
        if d > axis:
            inner *= shape[d]
    if not same:
        raise Error("ValueError: mojolearn.signal.upfirdn_backward: dy must have the shape of upfirdn's answer, "
                    + fn_shape_text(shape) + ", got " + fn_shape_text(dy.dims))
    var g = sig_gcd(up, down)
    var stride = up // g
    var s = TapsShape(x.count() // n, inner, n, n_out, up, down, g, _inverse(down // g, stride))
    # no tap meets more terms than the answer has places of its class, nor than there are samples
    var runs = _split(s.lines * min((n_out - 1) // stride + 1, n))
    var made = mo_one(String("dh"), FN_F32)
    var stay = LentAnswers(dy_there or x_there)
    var dst = stay.alloc(made, 0, [count])
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        var gb = lent_words[DType.float32](ctx, dy.address, dy.count(), dy_there)
        var xb = lent_words[DType.float32](ctx, x.address, x.count(), x_there)
        # every level's words, the last one the answer's: all made before an address of one is taken, held until the wait
        var levels = List[DeviceBuffer[DType.float32]]()
        var wide = runs
        while wide > 1:  # driver-loop: over the levels of the sum
            levels.append(ctx.enqueue_create_buffer[DType.float32](count * wide))
            wide = _split(wide)
        levels.append(answer_words[DType.float32](ctx, dst, count, stay.there))
        var lowest: SigPtr = levels[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[taps_run_kernel](
            gb.unsafe_ptr(), xb.unsafe_ptr(), lowest, Int64(count * runs), Int64(runs), Int64(s.lines), Int64(inner),
            Int64(n), Int64(n_out), Int64(up), Int64(down), Int64(g), Int64(s.inverse),
            grid_dim=((count * runs + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
        )
        for level in range(1, len(levels)):  # driver-loop: over the levels of the sum
            var before = runs
            runs = _split(before)
            var below: SigPtr = levels[level - 1].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var above: SigPtr = levels[level].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ctx.enqueue_function[taps_meet_kernel](
                below, above, Int64(count * runs), Int64(before), Int64(runs),
                grid_dim=((count * runs + SIG_TPB - 1) // SIG_TPB, 1, 1), block_dim=(SIG_TPB, 1, 1),
            )
        answer_land[DType.float32](ctx, levels[len(levels) - 1], dst, count, stay.there, FN_F32)
        ctx.synchronize()
        _ = gb^  # read by the launches above, which are done
        _ = xb^
        _ = levels^
    else:
        var gp = SigPtr(unsafe_from_address=dy.address)
        var xp = SigPtr(unsafe_from_address=x.address)
        var now = List[Float32](length=count * runs, fill=Float32(0))

        def first_runs(e: Int) {mut now, imm gp, imm xp, imm s, imm runs}:
            now[e] = taps_run(e, runs, gp, xp, s)

        host_parallelize(first_runs, count * runs, 4 * s.lines * min(n_out, n) * count // stride)
        while runs > 1:  # driver-loop: over the levels of the sum
            var before = runs
            var after = _split(before)
            var sums = List[Float32](length=count * after, fill=Float32(0))
            var src: SigPtr = now.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()

            def next_runs(e: Int) {mut sums, imm src, imm before, imm after}:
                sums[e] = taps_meet(e, before, after, src)

            host_parallelize(next_runs, count * after, count * before)
            _ = len(now)  # read through its address above
            swap(now, sums)
            runs = after
        var to = SigPtr(unsafe_from_address=dst)
        for k in range(count):  # small-loop(the taps)
            to.unsafe_store(k, now[k])
    stay.give(made)
    return made^
