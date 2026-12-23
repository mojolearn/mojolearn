# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FIRWIN2'S TAPS AND THE OVERLAP CHECKS ON THE CALL'S COLUMN (lane w783, 2026-12-23): one unit an element, called by the
host's tasks and by the kernels, so both columns make the same words. They were loops of the host whatever the device.

FIRWIN2 (`sampled_taps`): the response at every mesh frequency (`mesh_unit`: the line between the two given points beside
it, found by halving), one turn's cosines (or minus sines) made once (`wave_unit`), then every tap the sum over the mesh,
ascending (`tap_unit`). A direct sum and not the device FFT: that one is float32, and the taps are float64.
CHECK_COLA, CHECK_NOLA (`overlap_holds`): the sum of the window's points a whole number of steps apart, ascending
(`overlap_sum_unit`). NOLA asks whether every sum is above tol. COLA asks whether every sum is within tol of their median:
the sums are sorted by merges of runs in pairs, each key placed by its rank (`merge_unit`), then one thread reads the
median and the two ends.

ON THE GPU: the call's numbers go up once, the launches run in stream order, the answer comes down once. ON THE HOST in both: the
given points' admission (signal/fir_design.mojo; a caller's few breakpoints). CARE: once per call. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, dcanon, ddiv, dfrom_int, dge, dgt, dlt, dmul, dneg, dsub, dv, dw,
)
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list
from signal.design import words_dw
from signal.design_words import DW, dcos_sin
from signal.device.sig_device import _SIG_DEVCTX_SLOT

comptime _TPB = 256
comptime _SIGN = UInt64(0x8000000000000000)


# ---------------------------------------------------------------- firwin2's units


@always_inline
def mesh_unit(i: Int, points: Int, nyq: D64, n: Int, freq: DW, gain: DW) -> D64:
    """The response at mesh frequency i of points, twice it but at the two ends (a frequency and its negative)."""
    var x = dmul(nyq, ddiv(dfrom_int(i), dfrom_int(points)))
    var v = gain[n - 1]
    if dlt(x, freq[n - 1]):
        var lo = 0
        var hi = n - 2
        while lo < hi:  # the last given point that is not past x
            var at = (lo + hi + 1) // 2
            if dge(x, freq[at]):
                lo = at
            else:
                hi = at - 1
        var slope = ddiv(dsub(gain[lo + 1], gain[lo]), dsub(freq[lo + 1], freq[lo]))
        v = dadd(gain[lo], dmul(slope, dsub(x, freq[lo])))
    return dmul(D64_TWO, v) if i > 0 and i < points else v


@always_inline
def wave_unit(i: Int, turns: Int, sine: Bool) -> D64:
    """cos(2 pi i / turns), or for `sine` its minus sine."""
    var cs = dcos_sin(i, turns)
    return dneg(cs.im) if sine else cs.re


@always_inline
def tap_unit(t: Int, numtaps: Int, points: Int, response: DW, wave: DW, window: DW, windowed: Bool, odd: Bool) -> D64:
    """Tap t: the inverse transform, of length 2 points, of the response turned by the delay (numtaps - 1) / 2; term k is
    response cos(2 pi k (2 t - numtaps + 1) / (4 points)), or minus the sine. `odd`: an odd symmetry's middle tap is 0."""
    if odd and t == numtaps // 2:
        return D64_ZERO
    var turns = 4 * points
    var step = (2 * t - numtaps + 1) % turns
    if step < 0:
        step += turns
    var sum = D64_ZERO
    var at = 0
    for k in range(points + 1):  # the mesh, ascending
        sum = dadd(sum, dmul(response[k], wave[at]))
        at += step
        if at >= turns:
            at -= turns
    var v = ddiv(sum, dfrom_int(2 * points))
    return dmul(v, window[t]) if windowed else v


# ---------------------------------------------------------------- the overlap checks' units


@always_inline
def overlap_sum_unit(j: Int, nperseg: Int, step: Int, squares: Bool, win: DW) -> D64:
    """The sum of the window's points (or their squares) at j, j + step, .., ascending."""
    var sum = D64_ZERO
    for i in range(j, nperseg, step):  # the segments that cover position j
        sum = dadd(sum, dmul(win[i], win[i]) if squares else win[i])
    return sum


@always_inline
def order_word(w: D64) -> UInt64:
    """A word whose unsigned order is the float64's (a NaN last)."""
    var c = dcanon(w)
    return ~c if (c & _SIGN) != 0 else c | _SIGN


@always_inline
def _of_order(k: UInt64) -> D64:
    return k ^ _SIGN if (k & _SIGN) != 0 else ~k


@always_inline
def merge_unit(t: Int, n: Int, w: Int, src: DW, dst: DW):
    """One key of a merge of sorted runs of w keys in pairs: its place is its own rank in its run and the number of the other
    run's keys before it (an equal key of the left run comes first)."""
    var base = t // (2 * w) * (2 * w)
    var middle = min(base + w, n)
    var left = t < middle
    var key = src[t]
    var first = middle if left else base
    var lo = first
    var hi = min(base + 2 * w, n) if left else middle
    while lo < hi:  # the first key of the other run that comes after this one
        var at = (lo + hi) // 2
        if src[at] < key or (src[at] == key and not left):
            lo = at + 1
        else:
            hi = at
    dst[base + (t - base if left else t - middle) + lo - first] = key


@always_inline
def cola_unit(n: Int, sorted: DW, tol: D64) -> Bool:
    """Whether the greatest distance of the n sorted sums from their median is below tol (no for a NaN)."""
    var median = _of_order(sorted[n // 2])
    if n % 2 == 0:
        median = dmul(D64_HALF, dadd(_of_order(sorted[n // 2 - 1]), median))
    return dlt(dsub(_of_order(sorted[n - 1]), median), tol) and dlt(dsub(median, _of_order(sorted[0])), tol)


# ---------------------------------------------------------------- the kernels


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def mesh_kernel(points: Int32, nyq: UInt64, n: Int32, given: DW, dst: DW):
    var i = _tid()
    if i <= Int(points):
        dst[i] = mesh_unit(i, Int(points), nyq, Int(n), given, given + Int(n))


def wave_kernel(turns: Int32, sine: Int32, dst: DW):
    var i = _tid()
    if i < Int(turns):
        dst[i] = wave_unit(i, Int(turns), sine != 0)


def tap_kernel(numtaps: Int32, points: Int32, response: DW, wave: DW, window: DW, windowed: Int32, odd: Int32, dst: DW):
    var t = _tid()
    if t < Int(numtaps):
        dst[t] = tap_unit(t, Int(numtaps), Int(points), response, wave, window, windowed != 0, odd != 0)


def overlap_order_kernel(nperseg: Int32, step: Int32, win: DW, dst: DW):
    var j = _tid()
    if j < Int(step):
        dst[j] = order_word(overlap_sum_unit(j, Int(nperseg), Int(step), False, win))


def overlap_merge_kernel(n: Int32, w: Int32, src: DW, dst: DW):
    var t = _tid()
    if t < Int(n):
        merge_unit(t, Int(n), Int(w), src, dst)


def cola_kernel(n: Int32, tol: UInt64, sorted: DW, failed: DW):
    """One thread."""
    if _tid() == 0:
        failed[0] = 0 if cola_unit(Int(n), sorted, tol) else 1


def nola_kernel(nperseg: Int32, step: Int32, tol: UInt64, win: DW, failed: DW):
    """Every position whose sum is not above tol stores the same word, 1."""
    var j = _tid()
    if j < Int(step) and not dgt(overlap_sum_unit(j, Int(nperseg), Int(step), True, win), tol):
        failed[0] = 1


# ---------------------------------------------------------------- the runs


def _append_words(mut words: List[UInt64], values: List[Float64]):
    for i in range(len(values)):  # small-loop(a filter's given points, or a copy of a window's)
        words.append(dw(values[i]))


def sampled_taps[DEVICE: Bool](numtaps: Int, freq: List[Float64], gain: List[Float64], nyq: Float64, points: Int,
                               window: List[Float64], antisymmetric: Bool) raises -> List[Float64]:
    """firwin2's taps from its admitted points (freq rising, no two alike); `window` numtaps values, or none."""
    var n = len(freq)
    var turns = 4 * points
    var windowed = len(window) > 0
    var odd = antisymmetric and numtaps % 2 == 1
    var given = List[UInt64](capacity=2 * n)
    _append_words(given, freq)
    _append_words(given, gain)
    var shade = _words_or_one(window)
    var made = List[UInt64](length=numtaps, fill=0)
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        var gb = transfer_upload_list[DType.uint64](ctx, given, len(given), len(given))
        var sb = transfer_upload_list[DType.uint64](ctx, shade, len(shade), len(shade))
        var rb = ctx.enqueue_create_buffer[DType.uint64](points + 1)
        var wb = ctx.enqueue_create_buffer[DType.uint64](turns)
        var tb = ctx.enqueue_create_buffer[DType.uint64](numtaps)
        ctx.enqueue_function[mesh_kernel](
            Int32(points), dw(nyq), Int32(n), gb.unsafe_ptr(), rb.unsafe_ptr(), grid_dim=_grid(points + 1), block_dim=_TPB,
        )
        ctx.enqueue_function[wave_kernel](
            Int32(turns), Int32(1 if antisymmetric else 0), wb.unsafe_ptr(), grid_dim=_grid(turns), block_dim=_TPB,
        )
        ctx.enqueue_function[tap_kernel](
            Int32(numtaps), Int32(points), rb.unsafe_ptr(), wb.unsafe_ptr(), sb.unsafe_ptr(), Int32(1 if windowed else 0),
            Int32(1 if odd else 0), tb.unsafe_ptr(), grid_dim=_grid(numtaps), block_dim=_TPB,
        )
        ctx.enqueue_copy(dst_ptr=made.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), src_buf=tb)
        ctx.synchronize()
        _ = gb^  # read by the launches and the copy above: named past the wait
        _ = sb^
        _ = rb^
        _ = wb^
        _ = tb^
    else:
        var response = List[UInt64](length=points + 1, fill=0)
        var wave = List[UInt64](length=turns, fill=0)
        var gp = words_dw(given)
        var sp = words_dw(shade)
        var rp = words_dw(response)
        var wp = words_dw(wave)
        var mp = words_dw(made)
        var top = dw(nyq)

        def mesh(i: Int) {imm points, imm top, imm n, imm gp, imm rp}:
            rp[i] = mesh_unit(i, points, top, n, gp, gp + n)

        host_parallelize(mesh, points + 1, (points + 1) * 40)

        def angle(i: Int) {imm turns, imm antisymmetric, imm wp}:
            wp[i] = wave_unit(i, turns, antisymmetric)

        host_parallelize(angle, turns, turns * 40)

        def tap(t: Int) {imm numtaps, imm points, imm rp, imm wp, imm sp, imm windowed, imm odd, imm mp}:
            mp[t] = tap_unit(t, numtaps, points, rp, wp, sp, windowed, odd)

        host_parallelize(tap, numtaps, numtaps * points * 4)
        _ = len(response)  # read through their pointers by the tasks above
        _ = len(wave)
        _ = len(given)
        _ = len(shade)
    var taps = List[Float64](capacity=numtaps)
    for t in range(numtaps):  # small-loop(a copy of the taps)
        taps.append(dv(made[t]))
    return taps^


def _words_or_one(values: List[Float64]) -> List[UInt64]:
    """The values' words; one word for none, so that the operand has an address."""
    var words = List[UInt64](capacity=len(values) + 1)
    _append_words(words, values)
    if len(words) == 0:
        words.append(D64_ONE)
    return words^


def overlap_holds[DEVICE: Bool](cola: Bool, window: List[Float64], step: Int, tol: Float64) raises -> Bool:
    """scipy.signal.check_COLA (`cola`) or check_NOLA of the window's values, its segments `step` samples apart."""
    var nperseg = len(window)
    var win = _words_or_one(window)
    var failed = List[UInt64](length=1, fill=0)
    comptime if DEVICE:
        var ctx = process_ctx[_SIG_DEVCTX_SLOT]()
        var vb = transfer_upload_list[DType.uint64](ctx, win, nperseg, nperseg)
        var fb = transfer_upload_list[DType.uint64](ctx, failed, 1, 1)
        var one = ctx.enqueue_create_buffer[DType.uint64](step if cola else 1)
        var two = ctx.enqueue_create_buffer[DType.uint64](step if cola else 1)
        if cola:
            ctx.enqueue_function[overlap_order_kernel](
                Int32(nperseg), Int32(step), vb.unsafe_ptr(), one.unsafe_ptr(), grid_dim=_grid(step), block_dim=_TPB,
            )
            var keys: DW = one.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var other: DW = two.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            var w = 1
            while w < step:  # driver-loop: over the merges
                ctx.enqueue_function[overlap_merge_kernel](
                    Int32(step), Int32(w), keys, other, grid_dim=_grid(step), block_dim=_TPB,
                )
                swap(keys, other)
                w *= 2
            ctx.enqueue_function[cola_kernel](Int32(step), dw(tol), keys, fb.unsafe_ptr(), grid_dim=1, block_dim=1)
        else:
            ctx.enqueue_function[nola_kernel](
                Int32(nperseg), Int32(step), dw(tol), vb.unsafe_ptr(), fb.unsafe_ptr(), grid_dim=_grid(step), block_dim=_TPB,
            )
        ctx.enqueue_copy(dst_ptr=failed.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), src_buf=fb)
        ctx.synchronize()
        _ = vb^  # read by the launches and the copy above: named past the wait
        _ = fb^
        _ = one^
        _ = two^
        return failed[0] == 0
    else:
        var one = List[UInt64](length=step, fill=0)
        var two = List[UInt64](length=step if cola else 1, fill=0)
        var vp = words_dw(win)
        var keys = words_dw(one)
        var other = words_dw(two)

        def sums(j: Int) {imm nperseg, imm step, imm cola, imm vp, imm keys}:
            var sum = overlap_sum_unit(j, nperseg, step, not cola, vp)
            keys[j] = order_word(sum) if cola else sum

        host_parallelize(sums, step, 2 * nperseg)
        var holds = True
        if cola:
            var w = 1
            while w < step:  # driver-loop: over the merges

                def place(t: Int) {imm step, imm w, imm keys, imm other}:
                    merge_unit(t, step, w, keys, other)

                host_parallelize(place, step, 20 * step)
                swap(keys, other)
                w *= 2
            holds = cola_unit(step, keys, dw(tol))
        else:
            for j in range(step):  # small-loop(ends at the first sum that is not above tol)
                if not dgt(keys[j], dw(tol)):
                    holds = False
                    break
        _ = len(one)  # read through their pointers above
        _ = len(two)
        _ = len(win)
        _ = len(failed)
        return holds
