# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Device twins of the shared input helpers (lane cpu2-l1-input, 2026-10-04;
cpu re-audit section 2 "Shared input, validation and layout").

The GPU base binding (`bindings/_mojolearn.mojo`, through
`bindings/hotpath_device.mojo`) runs these instead of the host loops it used
to run on every fit, transform and predict entry:

  device_all_finite        `all_finite_f32` / `all_finite_f64`
  device_strided_copy      `strided_copy_bytes`
  device_check_lengths     `check_lengths_i64`
  device_ragged_rows       `ragged_rows_bytes`

Each takes the SAME host addresses its host helper takes, uploads them, does
the per-element work in kernels and downloads the result (one status word for
the predicates). Bit moves, integer compares and the float64 narrowing by
`core/soft_f64.mojo` words only, so the bytes are the host helper's on
NVIDIA, AMD and Apple. The host helpers stay: they are the host column (core
host binding, CPU inference bindings) and the refusal path (an input a twin
does not cover, or would read out of bounds, reruns the host helper, which
raises or answers in its own words).

The predicates test BITS, never a float compare (contract section 8: Metal
flushes compare operands): non-finite is `|bits| >= 0x7F800000` (float32) or
`|bits| >= 0x7FF0000000000000` (float64), which is `not isfinite(x)` for every
value, subnormals included.

No shared memory (no page to gate); flags are plain stores of one value or
Int32 atomics (the Apple GPU has no 64-bit atomic), so every count here is
below 2^31 (`IND_MAX_N`).
"""

from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from std.sys.info import size_of
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_zero import enqueue_fill

comptime IND_TPB = 256
comptime IND_MAX_N = 2147483000
comptime IND_REDUCE_BLOCKS = 1024
#: The "no hit" word of `device_check_lengths`'s first-index minimum.
comptime IND_NONE: Int32 = 2147483647

comptime _U8 = MutPointer[UInt8, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]
comptime _U64 = MutPointer[UInt64, MutAnyOrigin]
comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _I64 = MutPointer[Int64, MutAnyOrigin]


from core.launch_words import launch_tid as _tid


@always_inline
def _blocks(count: Int) -> Int:
    return (count + IND_TPB - 1) // IND_TPB if count > 0 else 1


@always_inline
def _stride_grid(n: Int) -> Int:
    return max(1, min(IND_REDUCE_BLOCKS, (n + IND_TPB - 1) // IND_TPB))


def _read_word(ctx: DeviceContext, mut d_status: DeviceBuffer[DType.int32]) raises -> Int:
    """Synchronizes and returns word 0 of the status buffer."""
    var h = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_status)
    ctx.synchronize()
    var v = Int(h.unsafe_ptr()[unsafe_offset=0])
    _ = h^
    return v


# ===========================================================================
# all_finite_f32 / all_finite_f64
# ===========================================================================


def _nonfinite_u32_kernel(src: _U32, n_: Int32, status: _I32):
    """status[0] = 1 when any float32 word of src[0:n] is NaN or infinite."""
    var i = _tid()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var hit = False
    while i < n:
        if (src.unsafe_load(i) & UInt32(0x7FFFFFFF)) >= UInt32(0x7F800000):
            hit = True
            break
        i += stride
    if hit:
        status.unsafe_store(0, Int32(1))


def _nonfinite_u64_kernel(src: _U64, n_: Int32, status: _I32):
    """status[0] = 1 when any float64 word of src[0:n] is NaN or infinite."""
    var i = _tid()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var hit = False
    while i < n:
        if (src.unsafe_load(i) & UInt64(0x7FFFFFFFFFFFFFFF)) >= UInt64(0x7FF0000000000000):
            hit = True
            break
        i += stride
    if hit:
        status.unsafe_store(0, Int32(1))


def device_all_finite(ctx: DeviceContext, addr: Int, n: Int, is_f64: Bool) raises -> Bool:
    """`all_finite_f32` / `all_finite_f64` (`1 <= n <= IND_MAX_N`): True
    when every value is finite. One status word comes back."""
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, d_status, Int32(0))
    if is_f64:
        var d = ctx.enqueue_create_buffer[DType.uint64](n)
        ctx.enqueue_copy(dst_buf=d, src_ptr=_U64(unsafe_from_address=addr))
        ctx.enqueue_function[_nonfinite_u64_kernel](
            d.unsafe_ptr(), Int32(n), d_status.unsafe_ptr(),
            grid_dim=_stride_grid(n), block_dim=IND_TPB,
        )
        var bad = _read_word(ctx, d_status)
        _ = d^
        _ = d_status^
        return bad == 0
    var d = ctx.enqueue_create_buffer[DType.uint32](n)
    ctx.enqueue_copy(dst_buf=d, src_ptr=_U32(unsafe_from_address=addr))
    ctx.enqueue_function[_nonfinite_u32_kernel](
        d.unsafe_ptr(), Int32(n), d_status.unsafe_ptr(),
        grid_dim=_stride_grid(n), block_dim=IND_TPB,
    )
    var bad = _read_word(ctx, d_status)
    _ = d^
    _ = d_status^
    return bad == 0


def device_buffer_all_finite(ctx: DeviceContext, d: DeviceBuffer[DType.float32], n: Int) raises -> Bool:
    """`device_all_finite` over `n` float32 words ALREADY ON THE DEVICE (lane
    vdf-scope-linear3: a model-selection fold slot copied into the entry's
    buffer, core/fold_x_device.mojo): the same kernel and verdict, no upload.
    The caller keeps `d` alive past this call (it synchronizes)."""
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, d_status, Int32(0))
    var base = Int(d.unsafe_ptr())
    var off = 0
    while off < n:  # driver-loop: over IND_MAX_N chunks of one buffer (one launch each)
        var m = min(IND_MAX_N, n - off)
        ctx.enqueue_function[_nonfinite_u32_kernel](
            _U32(unsafe_from_address=base + off * 4), Int32(m), d_status.unsafe_ptr(),
            grid_dim=_stride_grid(m), block_dim=IND_TPB,
        )
        off += m
    var bad = _read_word(ctx, d_status)
    _ = d_status^
    return bad == 0


def _negative_u32_kernel(src: _U32, n_: Int32, status: _I32):
    """status[0] = 1 when any float32 word of src[0:n] is below zero (the
    sign bit with a nonzero magnitude: -0.0 is not, as `x < 0` says)."""
    var i = _tid()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var hit = False
    while i < n:
        var bits = src.unsafe_load(i)
        if (bits & UInt32(0x80000000)) != UInt32(0) and (bits & UInt32(0x7FFFFFFF)) != UInt32(0):
            hit = True
            break
        i += stride
    if hit:
        status.unsafe_store(0, Int32(1))


def device_buffer_any_negative(ctx: DeviceContext, d: DeviceBuffer[DType.float32], n: Int) raises -> Bool:
    """True when any of the `n` float32 words already on the device is
    below zero (lane vdf-scope-linear3: the chi2 kernels' x >= 0 test of a
    model-selection fold slot where it is, no host walk). Call it on words
    already tested finite (a NaN with the sign bit counts as negative). The
    caller keeps `d` alive past this call (it synchronizes)."""
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, d_status, Int32(0))
    var base = Int(d.unsafe_ptr())
    var off = 0
    while off < n:  # driver-loop: over IND_MAX_N chunks of one buffer (one launch each)
        var m = min(IND_MAX_N, n - off)
        ctx.enqueue_function[_negative_u32_kernel](
            _U32(unsafe_from_address=base + off * 4), Int32(m), d_status.unsafe_ptr(),
            grid_dim=_stride_grid(m), block_dim=IND_TPB,
        )
        off += m
    var bad = _read_word(ctx, d_status)
    _ = d_status^
    return bad != 0


def _infinite_u32_kernel(src: _U32, n_: Int32, status: _I32):
    """status[0] = 1 when any float32 word of src[0:n] is an infinity (a NaN is not one)."""
    var i = _tid()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var hit = False
    while i < n:
        if (src.unsafe_load(i) & UInt32(0x7FFFFFFF)) == UInt32(0x7F800000):
            hit = True
            break
        i += stride
    if hit:
        status.unsafe_store(0, Int32(1))


def device_buffer_any_infinite(ctx: DeviceContext, d: DeviceBuffer[DType.float32], n: Int) raises -> Bool:
    """True when any of the `n` float32 words already on the device is an infinity (audit w1107a: asked only of words
    that `device_buffer_all_finite` found not finite, to tell a missing value, a NaN, from a refused infinity). The
    caller keeps `d` alive past this call (it synchronizes)."""
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, d_status, Int32(0))
    var base = Int(d.unsafe_ptr())
    var off = 0
    while off < n:  # driver-loop: over IND_MAX_N chunks of one buffer (one launch each)
        var m = min(IND_MAX_N, n - off)
        ctx.enqueue_function[_infinite_u32_kernel](
            _U32(unsafe_from_address=base + off * 4), Int32(m), d_status.unsafe_ptr(),
            grid_dim=_stride_grid(m), block_dim=IND_TPB,
        )
        off += m
    var held = _read_word(ctx, d_status)
    _ = d_status^
    return held != 0


#: `device_buffer_marks`' bits
comptime DEVICE_MARK_NEGATIVE = 1
comptime DEVICE_MARK_NONFINITE = 2


def _marks_u32_kernel(src: _U32, n_: Int32, status: _I32):
    """status[0] = 1 when a float32 word of src[0:n] is a NaN or an infinity, status[1] = 1 when a finite one is below
    zero (as `_negative_u32_kernel`); every racing store writes the same word."""
    var i = _tid()
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var n = Int(n_)
    var nonfinite = False
    var negative = False
    while i < n:
        var bits = src.unsafe_load(i)
        var size = bits & UInt32(0x7FFFFFFF)
        if size >= UInt32(0x7F800000):
            nonfinite = True
        elif size != bits and size != UInt32(0):
            negative = True
        i += stride
    if nonfinite:
        status.unsafe_store(0, Int32(1))
    if negative:
        status.unsafe_store(1, Int32(1))


def device_buffer_marks(ctx: DeviceContext, d: DeviceBuffer[DType.float32], n: Int) raises -> Int:
    """What the `n` float32 words already on the device hold, in one pass over them (`device_buffer_all_finite` and
    `device_buffer_any_negative` are two): DEVICE_MARK_NONFINITE for a NaN or an infinity, DEVICE_MARK_NEGATIVE for a
    finite word below zero, both, or 0. The caller keeps `d` alive past this call (it synchronizes)."""
    var d_status = ctx.enqueue_create_buffer[DType.int32](2)
    enqueue_fill(ctx, d_status, Int32(0))
    var base = Int(d.unsafe_ptr())
    var off = 0
    while off < n:  # driver-loop: over IND_MAX_N chunks of one buffer (one launch each)
        var m = min(IND_MAX_N, n - off)
        ctx.enqueue_function[_marks_u32_kernel](
            _U32(unsafe_from_address=base + off * 4), Int32(m), d_status.unsafe_ptr(),
            grid_dim=_stride_grid(m), block_dim=IND_TPB,
        )
        off += m
    var h = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=d_status)
    ctx.synchronize()
    var marks = 0
    if h.unsafe_ptr()[unsafe_offset=0] != 0:
        marks |= DEVICE_MARK_NONFINITE
    if h.unsafe_ptr()[unsafe_offset=1] != 0:
        marks |= DEVICE_MARK_NEGATIVE
    _ = h^
    _ = d_status^
    return marks


# TOMBSTONE: the device transpose_f32 / cast_colmajor_f64_to_f32 twin (_narrow_word, _transpose_u32_kernel, _transpose_narrow_kernel, device_transpose_to_f32) deleted 2026-11-23 on lane/sab-host-missed-cls (no product caller); code recoverable at 4519097d38.


# ===========================================================================
# strided_copy_bytes
# ===========================================================================


def _strided_kernel[dt: DType](
    src: MutPointer[Scalar[dt], MutAnyOrigin],
    dst: MutPointer[Scalar[dt], MutAnyOrigin],
    dims: _I64,
    nd_: Int32,
    total_: Int32,
    sbase: Int64,
    dbase: Int64,
):
    """Element t of the C-order index space of `shape` (dims[0:nd]) moves from
    src[sbase + sum i_j * s_j] to dst[dbase + sum i_j * d_j] (source strides
    dims[nd:2nd], destination strides dims[2nd:3nd]; bases relative to the
    uploaded spans). One thread per element; bits unchanged."""
    var t = _tid()
    if t >= Int(total_):
        return
    var nd = Int(nd_)
    var rem = t
    var so = Int(sbase)
    var do_ = Int(dbase)
    var k = nd - 1
    while k >= 0:
        var ext = Int(dims.unsafe_load(k))
        var ik = rem % ext
        rem = rem // ext
        so += ik * Int(dims.unsafe_load(nd + k))
        do_ += ik * Int(dims.unsafe_load(2 * nd + k))
        k -= 1
    dst.unsafe_store(do_, src.unsafe_load(so))


def _launch_strided[dt: DType](
    ctx: DeviceContext, src_addr: Int, dst_addr: Int, dims_addr: Int, nd: Int,
    total: Int, smin: Int, slen: Int, dmin: Int, dlen: Int, sbase: Int, dbase: Int,
) raises:
    comptime P = MutPointer[Scalar[dt], MutAnyOrigin]
    comptime W = size_of[Scalar[dt]]()
    var d_s = ctx.enqueue_create_buffer[dt](slen)
    var d_d = ctx.enqueue_create_buffer[dt](dlen)
    var d_dims = ctx.enqueue_create_buffer[DType.int64](3 * nd)
    ctx.enqueue_copy(dst_buf=d_s, src_ptr=P(unsafe_from_address=src_addr + smin * W))
    # The destination span goes up too: a strided destination keeps the bytes
    # between the elements this copy writes.
    ctx.enqueue_copy(dst_buf=d_d, src_ptr=P(unsafe_from_address=dst_addr + dmin * W))
    ctx.enqueue_copy(dst_buf=d_dims, src_ptr=_I64(unsafe_from_address=dims_addr))
    ctx.enqueue_function[_strided_kernel[dt]](
        d_s.unsafe_ptr(), d_d.unsafe_ptr(), d_dims.unsafe_ptr(), Int32(nd), Int32(total),
        Int64(sbase - smin), Int64(dbase - dmin),
        grid_dim=_blocks(total), block_dim=IND_TPB,
    )
    ctx.enqueue_copy(dst_ptr=P(unsafe_from_address=dst_addr + dmin * W), src_buf=d_d)
    ctx.synchronize()
    _ = d_s^
    _ = d_d^
    _ = d_dims^


def device_strided_copy(
    ctx: DeviceContext, src_addr: Int, dst_addr: Int, dims_addr: Int, nd: Int,
    itemsize: Int, total: Int,
) raises -> Bool:
    """`strided_copy_bytes` on the device. True when it wrote `dst`; False
    (nothing touched) when the source and destination spans overlap or a span
    is larger than `IND_MAX_N` elements, and the caller runs its host loop.
    The span bounds are O(ndim) scalar metadata read from `dims`."""
    var dp = _I64(unsafe_from_address=dims_addr)
    var smin = Int(dp[3 * nd])
    var smax = smin
    var dmin = Int(dp[3 * nd + 1])
    var dmax = dmin
    for k in range(nd):  # small-loop(nd: array dimensions): extents of one strided copy descriptor, a few axes
        var ext = Int(dp[k]) - 1
        var s = Int(dp[nd + k]) * ext
        var d = Int(dp[2 * nd + k]) * ext
        if s < 0:
            smin += s
        else:
            smax += s
        if d < 0:
            dmin += d
        else:
            dmax += d
    if smin < 0 or dmin < 0:
        return False
    var slen = smax - smin + 1
    var dlen = dmax - dmin + 1
    if slen > IND_MAX_N or dlen > IND_MAX_N or total > IND_MAX_N:
        return False
    var s_lo = src_addr + smin * itemsize
    var s_hi = src_addr + (smax + 1) * itemsize
    var d_lo = dst_addr + dmin * itemsize
    var d_hi = dst_addr + (dmax + 1) * itemsize
    if s_lo < d_hi and d_lo < s_hi:
        return False
    var sbase = Int(dp[3 * nd])
    var dbase = Int(dp[3 * nd + 1])
    if itemsize == 1:
        _launch_strided[DType.uint8](ctx, src_addr, dst_addr, dims_addr, nd, total, smin, slen, dmin, dlen, sbase, dbase)
    elif itemsize == 2:
        _launch_strided[DType.uint16](ctx, src_addr, dst_addr, dims_addr, nd, total, smin, slen, dmin, dlen, sbase, dbase)
    elif itemsize == 4:
        _launch_strided[DType.uint32](ctx, src_addr, dst_addr, dims_addr, nd, total, smin, slen, dmin, dlen, sbase, dbase)
    elif itemsize == 8:
        _launch_strided[DType.uint64](ctx, src_addr, dst_addr, dims_addr, nd, total, smin, slen, dmin, dlen, sbase, dbase)
    else:
        return False
    return True


# ===========================================================================
# check_lengths_i64
# ===========================================================================


def _lengths_kernel(lens: _I64, n_: Int32, hi: Int64, status: _I32):
    """status[0] = min(status[0], i) for every i with lens[i] outside [1, hi]."""
    var i = _tid()
    if i >= Int(n_):
        return
    var v = lens.unsafe_load(i)
    if v < Int64(1) or v > hi:
        _ = Atomic[Int32].min(status, Int32(i))


def device_check_lengths(ctx: DeviceContext, addr: Int, n: Int, hi: Int) raises -> Int:
    """`check_lengths_i64` (`1 <= n <= IND_MAX_N`): the first i whose length
    is outside [1, hi], or -1. An integer minimum: order-free."""
    var d = ctx.enqueue_create_buffer[DType.int64](n)
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, d_status, IND_NONE)
    ctx.enqueue_copy(dst_buf=d, src_ptr=_I64(unsafe_from_address=addr))
    ctx.enqueue_function[_lengths_kernel](
        d.unsafe_ptr(), Int32(n), Int64(hi), d_status.unsafe_ptr(),
        grid_dim=_blocks(n), block_dim=IND_TPB,
    )
    var first = _read_word(ctx, d_status)
    _ = d^
    _ = d_status^
    if first == Int(IND_NONE):
        return -1
    return first


# ===========================================================================
# ragged_rows_bytes
# ===========================================================================


def _ragged_check_kernel(lens: _I64, n_: Int32, row: Int64, pos: Int64, mode: Int32, status: _I32):
    """status[0] = 1 when a length would make the host loop read or write
    outside its row (the twin then declines and the host helper runs)."""
    var i = _tid()
    if i >= Int(n_):
        return
    var v = lens.unsafe_load(i)
    var bad: Bool
    if mode == Int32(2):
        bad = v < Int64(1) or v * row > pos
    else:
        bad = v < Int64(0) or v * pos > row
    if bad:
        status.unsafe_store(0, Int32(1))


def _ragged_kernel(src: _U8, dst: _U8, lens: _I64, n_: Int32, row_: Int32, pos_: Int32, mode: Int32):
    """One thread per destination byte j = i * row + k:
      mode 0: dst[j] = src[j] if k < lens[i] * pos else 0;
      mode 1: dst[j] = 0 if k >= lens[i] * pos (else unchanged);
      mode 2: dst[j] = src[i * pos + (lens[i] - 1) * row + k]."""
    var j = _tid()
    var row = Int(row_)
    if j >= Int(n_) * row:
        return
    var i = j // row
    var k = j - i * row
    var pos = Int(pos_)
    var len_i = Int(lens.unsafe_load(i))
    if mode == Int32(0):
        if k < len_i * pos:
            dst.unsafe_store(j, src.unsafe_load(j))
        else:
            dst.unsafe_store(j, UInt8(0))
    elif mode == Int32(1):
        if k >= len_i * pos:
            dst.unsafe_store(j, UInt8(0))
    elif len_i >= 1 and len_i * row <= pos:
        # (a length out of range is flagged by `_ragged_check_kernel` and the
        # result discarded; the guard only keeps the read inside `src`)
        dst.unsafe_store(j, src.unsafe_load(i * pos + (len_i - 1) * row + k))


def device_ragged_rows(
    ctx: DeviceContext, src_addr: Int, dst_addr: Int, lens_addr: Int,
    n: Int, row: Int, pos: Int, mode: Int,
) raises -> Bool:
    """`ragged_rows_bytes` on the device (`n >= 1`, `row >= 1`). True when
    it wrote `dst`; False (nothing touched) when a size is out of range or a
    length would take the host loop outside its row, and the caller runs its
    host loop. Mode 1 is in place (`src` unused), so its row bytes go up."""
    if mode < 0 or mode > 2 or pos < 1:
        return False
    var dlen = n * row
    var slen = n * pos if mode == 2 else dlen
    if dlen > IND_MAX_N or slen > IND_MAX_N:
        return False
    var d_l = ctx.enqueue_create_buffer[DType.int64](n)
    var d_status = ctx.enqueue_create_buffer[DType.int32](1)
    var d_d = ctx.enqueue_create_buffer[DType.uint8](dlen)
    var d_s = ctx.enqueue_create_buffer[DType.uint8](slen if mode != 1 else 1)
    enqueue_fill(ctx, d_status, Int32(0))
    ctx.enqueue_copy(dst_buf=d_l, src_ptr=_I64(unsafe_from_address=lens_addr))
    if mode == 1:
        ctx.enqueue_copy(dst_buf=d_d, src_ptr=_U8(unsafe_from_address=dst_addr))
    else:
        ctx.enqueue_copy(dst_buf=d_s, src_ptr=_U8(unsafe_from_address=src_addr))
    ctx.enqueue_function[_ragged_check_kernel](
        d_l.unsafe_ptr(), Int32(n), Int64(row), Int64(pos), Int32(mode), d_status.unsafe_ptr(),
        grid_dim=_blocks(n), block_dim=IND_TPB,
    )
    ctx.enqueue_function[_ragged_kernel](
        d_s.unsafe_ptr(), d_d.unsafe_ptr(), d_l.unsafe_ptr(), Int32(n), Int32(row), Int32(pos), Int32(mode),
        grid_dim=_blocks(dlen), block_dim=IND_TPB,
    )
    var bad = _read_word(ctx, d_status)
    if bad != 0:
        _ = d_l^
        _ = d_d^
        _ = d_s^
        _ = d_status^
        return False
    ctx.enqueue_copy(dst_ptr=_U8(unsafe_from_address=dst_addr), src_buf=d_d)
    ctx.synchronize()
    _ = d_l^
    _ = d_d^
    _ = d_s^
    _ = d_status^
    return True
