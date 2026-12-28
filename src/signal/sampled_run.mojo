# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OVERLAP CHECKS ON THE CALL'S COLUMN (lane w783, 2026-12-23): one unit an element, called by the host's tasks and by
the kernels, so both columns make the same words. They were loops of the host whatever the device.

CHECK_COLA, CHECK_NOLA (`overlap_holds`): the sum of the window's points a whole number of steps apart, ascending
(`overlap_sum_unit`). NOLA asks whether every sum is above tol. COLA asks whether every sum is within tol of their median:
the sums are sorted by merges of runs in pairs, each key placed by its rank (`merge_unit`), then one thread reads the
median and the two ends.

ON THE GPU: the call's numbers go up once, the launches run in stream order, the answer comes down once. CARE: once per
call. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, dcanon, dgt, dlt, dmul, dsub, dw
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from core.transfer import transfer_upload_list
from signal.design import words_dw
from signal.design_words import DW
from signal.device.sig_device import _SIG_DEVCTX_SLOT

comptime _TPB = 256
comptime _SIGN = UInt64(0x8000000000000000)


# ---------------------------------------------------------------- the units


@always_inline
def overlap_sum_unit(j: Int, nperseg: Int, step: Int, squares: Bool, win: DW) -> D64:
    """The sum of the window's points (or their squares) at j, j + step, .., ascending."""
    var sum = D64_ZERO
    for i in range(j, nperseg, step):  # the segments that cover position j
        sum = dadd(sum, dmul(win[unsafe_offset=i], win[unsafe_offset=i]) if squares else win[unsafe_offset=i])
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
    var key = src[unsafe_offset=t]
    var first = middle if left else base
    var lo = first
    var hi = min(base + 2 * w, n) if left else middle
    while lo < hi:  # the first key of the other run that comes after this one
        var at = (lo + hi) // 2
        if src[unsafe_offset=at] < key or (src[unsafe_offset=at] == key and not left):
            lo = at + 1
        else:
            hi = at
    dst[unsafe_offset=base + (t - base if left else t - middle) + lo - first] = key


@always_inline
def cola_unit(n: Int, sorted: DW, tol: D64) -> Bool:
    """Whether the greatest distance of the n sorted sums from their median is below tol (no for a NaN)."""
    var median = _of_order(sorted[unsafe_offset=n // 2])
    if n % 2 == 0:
        median = dmul(D64_HALF, dadd(_of_order(sorted[unsafe_offset=n // 2 - 1]), median))
    return dlt(dsub(_of_order(sorted[unsafe_offset=n - 1]), median), tol) and dlt(dsub(median, _of_order(sorted[unsafe_offset=0])), tol)


# ---------------------------------------------------------------- the kernels


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return max((total + _TPB - 1) // _TPB, 1)


def overlap_order_kernel(nperseg: Int32, step: Int32, win: DW, dst: DW):
    var j = _tid()
    if j < Int(step):
        dst[unsafe_offset=j] = order_word(overlap_sum_unit(j, Int(nperseg), Int(step), False, win))


def overlap_merge_kernel(n: Int32, w: Int32, src: DW, dst: DW):
    var t = _tid()
    if t < Int(n):
        merge_unit(t, Int(n), Int(w), src, dst)


def cola_kernel(n: Int32, tol: UInt64, sorted: DW, failed: DW):
    """One thread."""
    if _tid() == 0:
        failed[unsafe_offset=0] = 0 if cola_unit(Int(n), sorted, tol) else 1


def nola_kernel(nperseg: Int32, step: Int32, tol: UInt64, win: DW, failed: DW):
    """Every position whose sum is not above tol stores the same word, 1."""
    var j = _tid()
    if j < Int(step) and not dgt(overlap_sum_unit(j, Int(nperseg), Int(step), True, win), tol):
        failed[unsafe_offset=0] = 1


# ---------------------------------------------------------------- the runs


def _words_or_one(values: List[Float64]) -> List[UInt64]:
    """The values' words; one word for none, so that the operand has an address."""
    var words = List[UInt64](capacity=len(values) + 1)
    for i in range(len(values)):  # small-loop(a copy of a window's points)
        words.append(dw(values[i]))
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
            keys[unsafe_offset=j] = order_word(sum) if cola else sum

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
                if not dgt(keys[unsafe_offset=j], dw(tol)):
                    holds = False
                    break
        _ = len(one)  # read through their pointers above
        _ = len(two)
        _ = len(win)
        _ = len(failed)
        return holds
