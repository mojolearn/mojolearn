# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A FIT BY NAMES READS OF ITS OBSERVATIONS, WHERE THEY LIE: the host's memory, or the device's, where a session or a caller lent them. The rows of y
are an entry of `observed` each, the columns the times (equations/estimate.mojo `Trial`).

  nearest_observations  of each segment's start and each row the observation there, on the line between the nearest two that were made: the body of
                        integrate.multiple_shooting's own first guess (optimize/shooting_guess.mojo `shoot_guess`), here over the rows, a NaN for one that
                        was never observed. segments x rows numbers come home, and no observation does.
  observed_count        how many there are: a number a run of `_RUN` of them comes home.
  with_start            the rows behind a column of one number, for the time of the start that lies before the first observation: device to device.

Once a fit each. The host's loop and the device's launch run one cell in the same float32 operations, so a guess is the same words wherever y lies. No
state. Unsafe memory operations: the addresses of lists and of lent words, each owner named after the last read (AGENTS.md part 6)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.device_lent import device_view
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.session_context import sequence_ctx
from equations.expr import no_number
from optimize.shooting_guess import PF, PI, SH_M, SH_N, SH_Q, SH_S, SH_WORDS, shoot_guess

comptime _TPB = 256
#: the least observations a thread of `_count_kernel` counts, and the most counts that come home
comptime _RUN = 64
comptime _MOST_COUNTS = 1024


def _guess_kernel(h: PI, none: PF, seen: PF, since: PF, dst: PF, words: Int64):
    """Thread t: row t % q at the start of segment t // q."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < Int(words):
        var q = Int(h[unsafe_offset=SH_Q])
        dst[unsafe_offset=t] = shoot_guess(h, none, seen, since, t // q, t % q)


def _count_kernel(seen: PF, counts: PI, each: Int64, words: Int64):
    """Thread t: how many of the words from t `each` on, `each` of them, are numbers."""
    var lo = (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * Int(each)
    var n = Int(words)
    if lo >= n:
        return
    var some = 0
    for k in range(lo, min(lo + Int(each), n)):  # over a run of the observations
        if seen[unsafe_offset=k] == seen[unsafe_offset=k]:
            some += 1
    counts[unsafe_offset=lo // Int(each)] = Int32(some)


def nearest_observations(seen: Int, there: Bool, rows: Int, times: List[Float64], segments: Int) raises -> List[Float32]:
    """(segments, rows) (module note); segment k begins at time (k (m - 1)) // segments of the m, as integrate.multiple_shooting cuts them. `seen`: the
    address of the (rows, m) observations, `there` the device's. The first segment's are NaN: its state is known."""
    var m = len(times)
    var h = List[Int32](length=SH_WORDS + 2 * m + 3 * segments + 1, fill=Int32(0))
    h[SH_N] = Int32(rows)
    h[SH_M] = Int32(m)
    h[SH_Q] = Int32(rows)
    h[SH_S] = Int32(segments)
    var since = List[Float32](capacity=m + segments)
    for j in range(m):  # admission: the times
        since.append(Float32(times[j] - times[0]))
    for k in range(segments):  # admission: the segments
        var at = (k * (m - 1)) // segments
        since.append(Float32(times[at] - times[0]))
        h[SH_WORDS + 2 * m + 2 * segments + 1 + k] = Int32(at + 1)
    var none = List[Float32](length=rows, fill=Float32(no_number()))
    var count = segments * rows
    var made = List[Float32](length=count, fill=Float32(0))
    if there:
        comptime if MEMBER_ROUTE_COLUMN_HOST:  # (no launch is compiled in a CPU library)
            raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
        else:
            var ctx = sequence_ctx()
            var h_up = ctx.enqueue_create_buffer[DType.int32](len(h))
            var since_up = ctx.enqueue_create_buffer[DType.float32](len(since))
            var none_up = ctx.enqueue_create_buffer[DType.float32](rows)
            var dst = ctx.enqueue_create_buffer[DType.float32](count)
            ctx.enqueue_copy(dst_buf=h_up, src_ptr=h.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=since_up, src_ptr=since.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=none_up, src_ptr=none.unsafe_ptr())
            ctx.enqueue_function[_guess_kernel](
                h_up.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), none_up.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), PF(unsafe_from_address=seen),
                since_up.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dst.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int64(count),
                grid_dim=((count + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
            ctx.enqueue_copy(dst_ptr=made.unsafe_ptr(), src_buf=dst)
            ctx.synchronize()
            _ = h_up^  # read and written by the copies and the launch that the wait ended
            _ = since_up^
            _ = none_up^
            _ = dst^
    else:
        var h_at = Int(h.unsafe_ptr())
        var since_at = Int(since.unsafe_ptr())
        var none_at = Int(none.unsafe_ptr())
        for t in range(count):  # admission: a handful of segments and rows
            made[t] = shoot_guess(PI(unsafe_from_address=h_at), PF(unsafe_from_address=none_at), PF(unsafe_from_address=seen),
                                  PF(unsafe_from_address=since_at), t // rows, t % rows)
    _ = len(h)  # read through their addresses above
    _ = len(since)
    _ = len(none)
    return made^


def observed_count(seen: Int, words: Int) raises -> Int:
    """How many of the `words` observations lent at device address `seen` are numbers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var each = max(_RUN, (words + _MOST_COUNTS - 1) // _MOST_COUNTS)
        var runs = (words + each - 1) // each
        var ctx = sequence_ctx()
        var counts = ctx.enqueue_create_buffer[DType.int32](runs)
        ctx.enqueue_function[_count_kernel](
            PF(unsafe_from_address=seen), counts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int64(each), Int64(words),
            grid_dim=((runs + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1))
        var home = List[Int32](length=runs, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=counts)
        ctx.synchronize()
        _ = counts^  # written by the launch the wait ended
        var some = 0
        for k in range(runs):  # small-loop(at most _MOST_COUNTS counts)
            some += Int(home[k])
        return some


def with_start(address: Int, rows: Int, count: Int, front: Float32, mut held: List[DeviceBuffer[DType.float32]]) raises -> Int:
    """The device address of the (rows, count) numbers lent at `address` behind a column of `front`, (rows, count + 1), which `held` owns."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = sequence_ctx()
        var made = ctx.enqueue_create_buffer[DType.float32](rows * (count + 1))
        ctx.enqueue_memset(made, front)
        var at = Int(made.unsafe_ptr())
        for i in range(rows):  # driver-loop: over what is observed (a copy a row)
            var dst = device_view[DType.float32](ctx, at + 4 * (i * (count + 1) + 1), count)
            var source = device_view[DType.float32](ctx, address + 4 * i * count, count)
            ctx.enqueue_copy(dst_buf=dst, src_buf=source)
            _ = dst^  # views: their owners stay past the call
            _ = source^
        ctx.synchronize()
        held.append(made^)
        return at
