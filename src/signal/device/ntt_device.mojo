# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The exact integer convolution by transform on the device (lane w705b; signal/ntt_body.mojo holds every unit, the host
column's own): the inputs and the geometry up once, one thread a unit, no wait before the one download. A transform of
2^k words is ceil(k / NTT_PASS) launches; a prime is three transforms and four launches more; the primes follow one
another in the same buffers. State: none.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.transfer import transfer_upload_ptr
from signal.ntt_body import (
    NTT_CONST_WORDS, NTT_PASS, NttPtr, NttWPtr, ntt_constants, ntt_crt_table, ntt_crt_words, ntt_load_unit,
    ntt_pass_unit, ntt_prime_count, ntt_product_unit, ntt_rebuild_unit, ntt_take_unit, ntt_twiddle_unit,
    ntt_length_log,
)
from signal.sig_body import CONV_OUT_I32, CONV_OUT_I64
from signal.sig_plan import SigProgram

comptime NTT_TPB = 256
comptime _IP = MutPointer[Int64, MutAnyOrigin]


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return max((total + NTT_TPB - 1) // NTT_TPB, 1)


def ntt_twiddle_kernel(c: NttPtr, tw: NttPtr, units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_twiddle_unit(u, c, tw)


def ntt_load_kernel(src: _IP, dst: NttPtr, g: _IP, c: NttPtr, which: Int32, flip: Int32, units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_load_unit(u, src, dst, g, Int(which), flip != 0, c)


def ntt_pass_kernel[INVERSE: Bool](a: NttPtr, tw: NttPtr, c: NttPtr, log_half: Int32, stages: Int32, log_len: Int32,
                                   units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_pass_unit[INVERSE](u, a, tw, c, Int(log_half), Int(stages), Int(log_len))


def ntt_product_kernel(a: NttPtr, b: NttPtr, c: NttPtr, units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_product_unit(u, a, b, c)


def ntt_take_kernel(a: NttPtr, res: NttPtr, g: _IP, c: NttPtr, first: Int32, units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_take_unit(u, a, res.unsafe_offset(Int(first)), g, c)


def ntt_rebuild_kernel(res: NttPtr, t: NttWPtr, y: MutPointer[UInt8, MutAnyOrigin], count: Int32, kind: Int32,
                       units: Int32):
    var u = _gid()
    if u >= Int(units):
        return
    ntt_rebuild_unit(u, res, Int(units), Int(count), t, y, Int(kind))


def _passes[INVERSE: Bool](ctx: DeviceContext, mut a: DeviceBuffer[DType.uint32], mut tw: DeviceBuffer[DType.uint32],
                           mut c: DeviceBuffer[DType.uint32], log_len: Int) raises:
    """One transform of 2^log_len words in place."""
    var done = 0
    while done < log_len:  # driver-loop: over the transform's passes, one launch each
        var stages = min(NTT_PASS, log_len - done)
        var log_half = done + stages - 1 if INVERSE else log_len - 1 - done
        var units = 1 << (log_len - stages)
        ctx.enqueue_function[ntt_pass_kernel[INVERSE]](
            a.unsafe_ptr(), tw.unsafe_ptr(), c.unsafe_ptr(), Int32(log_half), Int32(stages), Int32(log_len),
            Int32(units), grid_dim=(_grid(units), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        done += stages


def _up_words(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.int64]:
    return transfer_upload_ptr[DType.int64](
        ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), count, count,
    )


def ntt_conv_device(ctx: DeviceContext, p: SigProgram) raises:
    """convolve / correlate of two integer or bool inputs by transform (CONV's program words, p2 = 1), on the
    device."""
    var log_len = ntt_length_log(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=p.b))
    if log_len < 0:
        raise Error("RuntimeError: x_signal: the integer transform holds at most 2^26 words")
    var length = 1 << log_len
    var roots = max(length >> 1, 1)
    var total = p.n_out
    var kind = p.p3
    var count = ntt_prime_count(kind)
    var in1 = _up_words(ctx, p.x, p.n)
    var in2 = _up_words(ctx, p.w22, p.p1)
    var g = _up_words(ctx, p.b, 1 + 5 * p.nc)
    # every prime's constants and the reconstruction table made first, on the host, and uploaded together
    var constants = List[UInt32](capacity=count * NTT_CONST_WORDS)
    for i in range(count):  # small-loop(at most five primes)
        constants.extend(ntt_constants(i, log_len))
    var table = ntt_crt_table(count)
    var all_c = transfer_upload_ptr[DType.uint32](
        ctx, MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(constants.unsafe_ptr())), len(constants),
        len(constants),
    )
    var crt = transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(table.unsafe_ptr())), ntt_crt_words(count),
        ntt_crt_words(count),
    )
    var a = ctx.enqueue_create_buffer[DType.uint32](length)
    var b = ctx.enqueue_create_buffer[DType.uint32](length)
    var tw = ctx.enqueue_create_buffer[DType.uint32](roots)
    var res = ctx.enqueue_create_buffer[DType.uint32](count * total)
    for i in range(count):  # driver-loop: over the primes (at most five)
        var c = all_c.create_sub_buffer[DType.uint32](i * NTT_CONST_WORDS, NTT_CONST_WORDS)
        ctx.enqueue_function[ntt_twiddle_kernel](
            c.unsafe_ptr(), tw.unsafe_ptr(), Int32(roots), grid_dim=(_grid(roots), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        ctx.enqueue_function[ntt_load_kernel](
            in1.unsafe_ptr(), a.unsafe_ptr(), g.unsafe_ptr(), c.unsafe_ptr(), Int32(0), Int32(0), Int32(length),
            grid_dim=(_grid(length), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        ctx.enqueue_function[ntt_load_kernel](
            in2.unsafe_ptr(), b.unsafe_ptr(), g.unsafe_ptr(), c.unsafe_ptr(), Int32(1), Int32(p.p0), Int32(length),
            grid_dim=(_grid(length), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        _passes[False](ctx, a, tw, c, log_len)
        _passes[False](ctx, b, tw, c, log_len)
        ctx.enqueue_function[ntt_product_kernel](
            a.unsafe_ptr(), b.unsafe_ptr(), c.unsafe_ptr(), Int32(length),
            grid_dim=(_grid(length), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        _passes[True](ctx, a, tw, c, log_len)
        ctx.enqueue_function[ntt_take_kernel](
            a.unsafe_ptr(), res.unsafe_ptr(), g.unsafe_ptr(), c.unsafe_ptr(), Int32(i * total), Int32(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(NTT_TPB, 1, 1),
        )
        _ = c
    var item = 8 if kind == CONV_OUT_I64 else (4 if kind == CONV_OUT_I32 else 1)
    var y = ctx.enqueue_create_buffer[DType.uint8](total * item)
    ctx.enqueue_function[ntt_rebuild_kernel](
        res.unsafe_ptr(), crt.unsafe_ptr(), y.unsafe_ptr(), Int32(count), Int32(kind), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(NTT_TPB, 1, 1),
    )
    var view = y.create_sub_buffer[DType.uint8](0, total * item)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p.y), src_buf=view)
    ctx.synchronize()
    _ = len(constants)
    _ = len(table)
    _ = view^
    _ = in1^
    _ = in2^
    _ = g^
    _ = all_c^
    _ = crt^
    _ = a^
    _ = b^
    _ = tw^
    _ = res^
    _ = y^
