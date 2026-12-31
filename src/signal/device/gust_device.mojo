# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""filtfilt(method='gust')'s tables on the device (lane w705b): signal/gust.mojo's units, one per thread, in the host
column's order (signal/host/gust_host.mojo). The filter's float64 words go up once; nothing comes back: the tables stay
on the device for the lines' launch. Four launches make O, S, M and W; a reflector is five launches going down and three
going back (at most twice the filter's order of them), each over the rows' chunks or the rows; no wait. State: none.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view
from core.transfer import transfer_upload_ptr
from signal.gust import (
    GustPtr, gust_chunks, gust_column_unit, gust_dot_unit, gust_fill_unit, gust_head_unit, gust_response_unit,
    gust_round_unit, gust_rows, gust_scale_unit, gust_small_unit, gust_small_words, gust_square_unit,
    gust_update_unit,
)

comptime _TPB = 256
comptime _F32P = MutPointer[Float32, MutAnyOrigin]


from core.launch_words import launch_tid as _gid


def _grid(units: Int) -> Int:
    return max((units + _TPB - 1) // _TPB, 1)


def gust_response_kernel(coef: GustPtr, nc: Int32, m: Int32, obs: GustPtr, z: GustPtr):
    if _gid() == 0:
        gust_response_unit(coef, Int(nc), Int(m), obs, z)


def gust_column_kernel(coef: GustPtr, nc: Int32, m: Int32, obs: GustPtr, s: GustPtr, states: GustPtr):
    var k = _gid()
    if k < Int(nc) - 1:
        gust_column_unit(k, coef, Int(nc), Int(m), obs, s, states)


def gust_fill_kernel(obs: GustPtr, s: GustPtr, o: Int32, m: Int32, whole: Int32, mm: GustPtr, w: GustPtr, p: GustPtr):
    var r = _gid()
    if r < Int(m):
        gust_fill_unit(r, obs, s, Int(o), Int(m), whole != 0, mm, w, p)


def gust_square_kernel(mm: GustPtr, rows: Int32, c: Int32, j: Int32, part: GustPtr):
    var t = _gid()
    if t < gust_chunks(Int(rows)):
        gust_square_unit(t, mm, Int(rows), Int(c), Int(j), part)


def gust_head_kernel(mm: GustPtr, rows: Int32, c: Int32, j: Int32, part: GustPtr, small: GustPtr):
    if _gid() == 0:
        gust_head_unit(mm, Int(rows), Int(c), Int(j), part, small, small.unsafe_offset(Int(c)))


def gust_dot_kernel[BACK: Bool](mm: GustPtr, p: GustPtr, c: Int32, j: Int32, rows: Int32, lo: Int32, width: Int32,
                                part: GustPtr):
    """The dots of reflector j with M's columns right of it, or (BACK) with the columns of P^T."""
    var u = _gid()
    if u >= gust_chunks(Int(rows)) * Int(width):
        return
    comptime if BACK:
        gust_dot_unit(u, mm, Int(c), Int(j), Int(rows), p, 1, Int(rows), Int(lo), Int(width), part)
    else:
        gust_dot_unit(u, mm, Int(c), Int(j), Int(rows), mm, Int(c), 1, Int(lo), Int(width), part)


def gust_scale_kernel(rows: Int32, width: Int32, c: Int32, j: Int32, part: GustPtr, small: GustPtr):
    var k = _gid()
    if k < Int(width):
        gust_scale_unit(k, Int(rows), Int(width), small.unsafe_offset(Int(c)).unsafe_offset(Int(j)), part, small.unsafe_offset(2 * Int(c)))


def gust_update_kernel[BACK: Bool](mm: GustPtr, p: GustPtr, c: Int32, j: Int32, rows: Int32, lo: Int32, width: Int32,
                                   small: GustPtr):
    var r = _gid()
    if r < Int(j) or r >= Int(rows):
        return
    comptime if BACK:
        gust_update_unit(r, mm, Int(c), Int(j), p, 1, Int(rows), Int(lo), Int(width), small.unsafe_offset(2 * Int(c)))
    else:
        gust_update_unit(r, mm, Int(c), Int(j), mm, Int(c), 1, Int(lo), Int(width), small.unsafe_offset(2 * Int(c)))


def gust_small_kernel(mm: GustPtr, rows: Int32, c: Int32, small: GustPtr, p: GustPtr):
    if _gid() == 0:
        gust_small_unit(mm, Int(rows), Int(c), small, small.unsafe_offset(3 * Int(c)), p)


def gust_round_kernel(src: GustPtr, dst: _F32P, count: Int32):
    var i = _gid()
    if i < Int(count):
        gust_round_unit(i, src, dst)


def _reflect[BACK: Bool](ctx: DeviceContext, mut mm: DeviceBuffer[DType.uint64], mut p: DeviceBuffer[DType.uint64],
                         mut part: DeviceBuffer[DType.uint64], mut small: DeviceBuffer[DType.uint64], rows: Int, c: Int,
                         j: Int, lo: Int, width: Int) raises:
    """The host driver's `_reflect`: M's columns lo .. (BACK: P^T's) times reflector j, three launches."""
    if width <= 0:
        return
    ctx.enqueue_function[gust_dot_kernel[BACK]](
        mm.unsafe_ptr(), p.unsafe_ptr(), Int32(c), Int32(j), Int32(rows), Int32(lo), Int32(width), part.unsafe_ptr(),
        grid_dim=(_grid(gust_chunks(rows) * width), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[gust_scale_kernel](
        Int32(rows), Int32(width), Int32(c), Int32(j), part.unsafe_ptr(), small.unsafe_ptr(),
        grid_dim=(_grid(width), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[gust_update_kernel[BACK]](
        mm.unsafe_ptr(), p.unsafe_ptr(), Int32(c), Int32(j), Int32(rows), Int32(lo), Int32(width), small.unsafe_ptr(),
        grid_dim=(_grid(rows), 1, 1), block_dim=(_TPB, 1, 1),
    )


def gust_tables_device(ctx: DeviceContext, coef_at: Int, there: Bool, nc: Int, n: Int, m: Int,
                       mut p32: DeviceBuffer[DType.float32], mut w32: DeviceBuffer[DType.float32],
                       mut hold: List[DeviceBuffer[DType.uint64]]) raises:
    """`gust_tables_host`'s tables into p32 and w32 (rows 2 order words each) on the device; order 1 or more. `there`: the
    filter's words are in device memory already. The buffers its launches read are left in `hold`: the caller drops them
    after its own wait."""
    var o = nc - 1
    var rows = gust_rows(n, m)
    var c = 2 * o
    var kmax = min(rows, c)
    var words = rows * c
    var coef: DeviceBuffer[DType.uint64]
    if there:
        coef = device_view[DType.uint64](ctx, coef_at, 2 * nc)
    else:
        coef = transfer_upload_ptr[DType.uint64](
            ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=coef_at), 2 * nc, 2 * nc,
        )
    var obs = ctx.enqueue_create_buffer[DType.uint64](m)
    var s = ctx.enqueue_create_buffer[DType.uint64](m * o)
    var states = ctx.enqueue_create_buffer[DType.uint64](o * o)
    var mm = ctx.enqueue_create_buffer[DType.uint64](words)
    var w = ctx.enqueue_create_buffer[DType.uint64](words)
    var p = ctx.enqueue_create_buffer[DType.uint64](words)
    var part = ctx.enqueue_create_buffer[DType.uint64](gust_chunks(rows) * c)
    # R's diagonal, the betas, the columns' factors (c words each), then gust_small_unit's workspace
    var small = ctx.enqueue_create_buffer[DType.uint64](3 * c + gust_small_words(c))
    ctx.enqueue_function[gust_response_kernel](
        coef.unsafe_ptr(), Int32(nc), Int32(m), obs.unsafe_ptr(), states.unsafe_ptr(),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    ctx.enqueue_function[gust_column_kernel](
        coef.unsafe_ptr(), Int32(nc), Int32(m), obs.unsafe_ptr(), s.unsafe_ptr(), states.unsafe_ptr(),
        grid_dim=(_grid(o), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[gust_fill_kernel](
        obs.unsafe_ptr(), s.unsafe_ptr(), Int32(o), Int32(m), Int32(1 if m == n else 0), mm.unsafe_ptr(),
        w.unsafe_ptr(), p.unsafe_ptr(), grid_dim=(_grid(m), 1, 1), block_dim=(_TPB, 1, 1),
    )
    for j in range(kmax):  # driver-loop: the reflectors (each reads the columns the earlier ones left)
        ctx.enqueue_function[gust_square_kernel](
            mm.unsafe_ptr(), Int32(rows), Int32(c), Int32(j), part.unsafe_ptr(),
            grid_dim=(_grid(gust_chunks(rows)), 1, 1), block_dim=(_TPB, 1, 1),
        )
        ctx.enqueue_function[gust_head_kernel](
            mm.unsafe_ptr(), Int32(rows), Int32(c), Int32(j), part.unsafe_ptr(), small.unsafe_ptr(),
            grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
        )
        _reflect[False](ctx, mm, p, part, small, rows, c, j, j + 1, c - j - 1)
    ctx.enqueue_function[gust_small_kernel](
        mm.unsafe_ptr(), Int32(rows), Int32(c), small.unsafe_ptr(), p.unsafe_ptr(),
        grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    for j in range(kmax - 1, -1, -1):  # driver-loop: P^T = Q [pinv(R)^T; 0], the reflectors last first
        _reflect[True](ctx, mm, p, part, small, rows, c, j, 0, c)
    ctx.enqueue_function[gust_round_kernel](
        p.unsafe_ptr(), p32.unsafe_ptr(), Int32(words), grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[gust_round_kernel](
        w.unsafe_ptr(), w32.unsafe_ptr(), Int32(words), grid_dim=(_grid(words), 1, 1), block_dim=(_TPB, 1, 1),
    )
    hold.append(coef^)
    hold.append(obs^)
    hold.append(s^)
    hold.append(states^)
    hold.append(mm^)
    hold.append(w^)
    hold.append(p^)
    hold.append(part^)
    hold.append(small^)
