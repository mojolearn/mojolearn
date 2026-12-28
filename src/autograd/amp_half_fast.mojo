# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The kernels and launches of the half-precision Linear (autograd/amp_half.mojo, module note): a GPU executor of a
`fast` build with the matrix-units route. amp_half.mojo imports them inside its AMP_HALF_KERNELS branches."""
from layout import TileTensor
from layout.tile_layout import row_major
from linalg.matmul import matmul
from max.gpu import block_dim, block_idx, thread_idx

from sequence.exec_device import DeviceExec
from sequence.ops import FP
from autograd.amp_ops import AMP_BFLOAT16
from autograd.amp_half_words import (
    AMP_HALF_BF16, AMP_HALF_BIAS, AMP_HALF_RELU, AMP_HALF_OUT, _TPB, _F32P, _U16P, amp_half_bits, amp_half_value,
)


# ---------------------------------------------------------------- the kernels (one element a thread)
def _amp_narrow_kernel(dst: _U16P, src: _F32P, count: Int64, kind: Int64):
    """dst[i] = the 16-bit encoding of src[i] rounded to the dtype."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    dst.unsafe_store(i, amp_half_bits(src.unsafe_load(i), Int(kind)))


def _amp_epilogue_kernel(dst16: _U16P, dst32: _F32P, c: _F32P, bias: _F32P, n: Int64, count: Int64, kind: Int64,
                         flags: Int64):
    """The product's follower: v = c[i] (+ the bias rounded to the dtype), ReLU, rounded once to the dtype, stored as
    a 16-bit image (AMP_HALF_OUT) or as its float32 value. c may be dst32 (read before the store)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var k = Int(kind)
    var f = Int(flags)
    var v = c.unsafe_load(i)
    if (f & AMP_HALF_BIAS) != 0:
        v = v + amp_half_value(amp_half_bits(bias.unsafe_load(i % Int(n)), k), k)
    if (f & AMP_HALF_RELU) != 0 and v < Float32(0.0):
        v = Float32(0.0)
    var b = amp_half_bits(v, k)
    if (f & AMP_HALF_OUT) != 0:
        dst16.unsafe_store(i, b)
    else:
        dst32.unsafe_store(i, amp_half_value(b, k))


def _amp_dz_kernel(dz: _U16P, up: _F32P, y16: _U16P, y32: _F32P, count: Int64, kind: Int64, flags: Int64):
    """dz[i] = the upstream gradient, zero where the fused ReLU's output is not positive (torch's threshold_backward),
    rounded to the dtype (a half tensor's gradient), as a 16-bit image."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    var k = Int(kind)
    var f = Int(flags)
    var g = up.unsafe_load(i)
    if (f & AMP_HALF_RELU) != 0:
        var y = amp_half_value(y16.unsafe_load(i), k) if (f & AMP_HALF_OUT) != 0 else y32.unsafe_load(i)
        if not (y > Float32(0.0)):
            g = Float32(0.0)
    dz.unsafe_store(i, amp_half_bits(g, k))


def _amp_colsum_kernel(db: _F32P, dz: _U16P, rows: Int64, n: Int64, kind: Int64):
    """db[j] = the float32 sum of dZ's column j (rows ascending), rounded to the dtype: the bias gradient. One thread
    a column (adjacent threads read adjacent words)."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(n):
        return
    var k = Int(kind)
    var s = Float32(0.0)
    for r in range(Int(rows)):  # the column's fold, one thread a column
        s = s + amp_half_value(dz.unsafe_load(r * Int(n) + j), k)
    db.unsafe_store(j, amp_half_value(amp_half_bits(s, k), k))


def _amp_transpose_kernel(dst: _U16P, src: _U16P, rows: Int64, cols: Int64):
    """dst (cols x rows) = src (rows x cols) transposed, 16-bit words, one destination word a thread (data movement:
    `linalg.matmul` has no transpose_a)."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var r_n = Int(rows)
    if t >= r_n * Int(cols):
        return
    var c = t // r_n
    var r = t - c * r_n
    dst.unsafe_store(t, src.unsafe_load(r * Int(cols) + c))


# ---------------------------------------------------------------- the launches (a GPU executor only)
@always_inline
def _u16(p: FP) -> _U16P:
    return _U16P(unsafe_from_address=Int(p))


@always_inline
def _f32(p: FP) -> _F32P:
    return _F32P(unsafe_from_address=Int(p))


@always_inline
def _blocks(count: Int) -> Int:
    return max((count + _TPB - 1) // _TPB, 1)


def _amp_narrow(ex: DeviceExec, dst: FP, src: FP, count: Int, kind: Int) raises:
    ex.ctx.enqueue_function[_amp_narrow_kernel](
        _u16(dst), _f32(src), Int64(count), Int64(kind),
        grid_dim=(_blocks(count), 1, 1), block_dim=(_TPB, 1, 1),
    )


def _amp_half_product_t[D: DType](ex: DeviceExec, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
                                  b_transposed: Bool) raises:
    """C (m x n, float32, dense, overwritten) = A (m x k, 16-bit row-major) . B (k x n row-major, or n x k when
    `b_transposed`), float32 accumulation on the matrix unit: one asynchronous launch (fast_bf16_resident's call)."""
    var pc = _f32(c)
    var pa = _u16(a).unsafe_bitcast[Scalar[D]]()
    var pb = _u16(b).unsafe_bitcast[Scalar[D]]()
    var tc = TileTensor(ptr=pc, layout=row_major(m, n))
    var ta = TileTensor(ptr=pa, layout=row_major(m, k))
    if b_transposed:
        var tbt = TileTensor(ptr=pb, layout=row_major(n, k))
        matmul[transpose_b=True, target="gpu"](tc, ta, tbt, ex.ctx)
    else:
        var tb = TileTensor(ptr=pb, layout=row_major(k, n))
        matmul[transpose_b=False, target="gpu"](tc, ta, tb, ex.ctx)


def _amp_half_product(ex: DeviceExec, kind: Int, c: FP, a: FP, b: FP, m: Int, n: Int, k: Int,
                      b_transposed: Bool) raises:
    comptime if AMP_HALF_BF16:
        if kind == AMP_BFLOAT16:
            _amp_half_product_t[DType.bfloat16](ex, c, a, b, m, n, k, b_transposed)
            return
    else:
        if kind == AMP_BFLOAT16:
            raise Error("autocast='bfloat16' has no half-precision product on this GPU column")
    _amp_half_product_t[DType.float16](ex, c, a, b, m, n, k, b_transposed)
