# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The class-weight kernels behind the label-weights descriptor
(core/label_weights_native.mojo), family-neutral.

WHY HERE (lane untangle-loads-2, 2026-12-02). The class_weight row expansion
(per-class counts, per-row class weight, the float32 product) is used by the
linear family (LogisticRegression, LinearSVC: their class-weight programs) and
by the tree family (forests, AdaBoost). The bodies lived in xtrees/glue_device.mojo
(`code_counts_*`, `class_rows_*`), xtrees/ops.mojo (`mul_f32`) and
xtrees/ops_device_elem.mojo (`mul_f32_kernel`, `mul_f32_device`), and the
descriptor was registered only by `_mojolearn_x_trees`, so every linear lane
with class weights loaded the tree family's binding. They moved here
unchanged (same statements, same launch shapes, same device context), so the
linear binding `_mojolearn_estimators` registers the same descriptor from its
own closure and the tree modules import them from here.

BITS. Unchanged: integer atomics (order-free counts), 32-bit word copies, and
the float32 product as the exact binary64 product of the widened operands
rounded once (`sf64_to_f32`) on the device, one IEEE float32 product on the
host column (a product of two float32 values is exact in binary64).
"""
from std.atomic import Atomic
from std.math import ceildiv
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.soft_f64 import sf64_from_f32, sf64_mul, sf64_to_f32
from core.device_plan import DevicePlan
from core.neural_context import process_ctx

#: The launch shape of xtrees/ops_device.mojo (`OPS_TPB`, `OPS_MAX_BLOCKS`), which these kernels used there.
comptime LW_TPB = 256
comptime LW_MAX_BLOCKS = 65535
#: The x_trees ops device context, by its process-wide name (xtrees/ops_device.mojo `_CTX_NAME`): the same
#: context the kernels ran on before the move, shared with the tree family's element-wise kernels, never a
#: second context per process. Keep the two names equal.
comptime _LW_CTX_NAME = "MojolearnXTreesOpsContextIdenticalV4" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL else "MojolearnXTreesOpsContextFastV4"


def _lw_ctx() raises -> DeviceContext:
    # xtrees/ops_device.mojo `_ctx`, statement for statement: the shared context owner's locked first
    # construction, the explicit root-zero plan, no per-call context.
    var plan = DevicePlan("", 1, 0, List[Int](), False)
    return process_ctx[_LW_CTX_NAME](plan)


def _lw_blocks(units: Int) -> Int:
    return max(1, min(ceildiv(units, LW_TPB), LW_MAX_BLOCKS))


# ---------------------------------------------------------------------------
# cpu2-l5-trees (2026-10-04): the forests' class_weight row expansion
# (bindings/mojolearn/randomforest.py `_class_weight_rows`) left the host
# helpers `bincount_i64` and `gather_rows_bytes`: the per-class counts are
# integer atomics over int32 codes, the per-row weight is the class's
# float32 word copied (as a 32-bit word, so no device flushes a subnormal).
# The host column runs `code_counts_host` / `class_rows_host`, the same
# integers and the same words.
# ---------------------------------------------------------------------------
def code_counts_kernel(codes: MutPointer[Int32, MutAnyOrigin], n: Int64, k: Int64,
                       counts: MutPointer[Int32, MutAnyOrigin], bad: MutPointer[Int32, MutAnyOrigin]):
    """counts[codes[r]] += 1 (integer atomics: order-free); a code outside
    [0, k) sets bad[0]."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(n):
        var c = Int(codes.unsafe_load(r))
        if c < 0 or c >= Int(k):
            bad.unsafe_store(0, Int32(1))
        else:
            _ = Atomic.fetch_add(counts.unsafe_offset(c), Int32(1))
        r += stride


def class_rows_kernel(codes: MutPointer[Int32, MutAnyOrigin], n: Int64, k: Int64,
                      values: MutPointer[UInt32, MutAnyOrigin], dst: MutPointer[UInt32, MutAnyOrigin],
                      bad: MutPointer[Int32, MutAnyOrigin]):
    """dst[r] = values[codes[r]] (a word copy); a code outside [0, k) sets
    bad[0] and writes nothing for that row."""
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while r < Int(n):
        var c = Int(codes.unsafe_load(r))
        if c < 0 or c >= Int(k):
            bad.unsafe_store(0, Int32(1))
        else:
            dst.unsafe_store(r, values.unsafe_load(c))
        r += stride


def code_counts_device(codes: MutPointer[Int32, MutUntrackedOrigin], n: Int, k: Int,
                       counts: MutPointer[Int32, MutUntrackedOrigin]) raises:
    """counts (int32, k) = the rows of each int32 class code, on the device."""
    var ctx = _lw_ctx()
    var d_y = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    if n > 0:
        ctx.enqueue_copy(dst_buf=d_y, src_ptr=codes)
    var d_c = ctx.enqueue_create_buffer[DType.int32](k)
    d_c.enqueue_fill(Int32(0))
    var d_bad = ctx.enqueue_create_buffer[DType.int32](1)
    d_bad.enqueue_fill(Int32(0))
    ctx.enqueue_function[code_counts_kernel](
        d_y.unsafe_ptr(), Int64(n), Int64(k), d_c.unsafe_ptr(), d_bad.unsafe_ptr(),
        grid_dim=_lw_blocks(n), block_dim=LW_TPB,
    )
    var h_bad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=h_bad, src_buf=d_bad)
    ctx.enqueue_copy(dst_ptr=counts, src_buf=d_c)
    ctx.synchronize()
    var is_bad = h_bad.unsafe_ptr().unsafe_load(0) != Int32(0)
    _ = d_y^
    _ = d_c^
    _ = d_bad^
    _ = h_bad^
    if is_bad:
        raise Error("x_trees code_counts: a class code outside [0, n_classes)")


def class_rows_device(codes: MutPointer[Int32, MutUntrackedOrigin], n: Int, k: Int,
                      values: MutPointer[Float32, MutUntrackedOrigin], dst: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """dst (float32, n) = values (float32, k) at each row's int32 code, on
    the device; nothing written to `dst` on a refusal."""
    if n <= 0:
        return
    var ctx = _lw_ctx()
    var d_y = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_copy(dst_buf=d_y, src_ptr=codes)
    var d_v = ctx.enqueue_create_buffer[DType.uint32](k)
    ctx.enqueue_copy(dst_buf=d_v, src_ptr=values.unsafe_bitcast[UInt32]())
    var d_d = ctx.enqueue_create_buffer[DType.uint32](n)
    var d_bad = ctx.enqueue_create_buffer[DType.int32](1)
    d_bad.enqueue_fill(Int32(0))
    ctx.enqueue_function[class_rows_kernel](
        d_y.unsafe_ptr(), Int64(n), Int64(k), d_v.unsafe_ptr(), d_d.unsafe_ptr(), d_bad.unsafe_ptr(),
        grid_dim=_lw_blocks(n), block_dim=LW_TPB,
    )
    var h_bad = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=h_bad, src_buf=d_bad)
    ctx.synchronize()
    var is_bad = h_bad.unsafe_ptr().unsafe_load(0) != Int32(0)
    if not is_bad:
        ctx.enqueue_copy(dst_ptr=dst.unsafe_bitcast[UInt32](), src_buf=d_d)
        ctx.synchronize()
    _ = d_y^
    _ = d_v^
    _ = d_d^
    _ = d_bad^
    _ = h_bad^
    if is_bad:
        raise Error("x_trees class_rows: a class code outside [0, n_classes)")


def code_counts_host(codes: MutPointer[Int32, MutUntrackedOrigin], n: Int, k: Int,
                     counts: MutPointer[Int32, MutUntrackedOrigin]) raises:
    """The host column's `code_counts_device`: the same integers."""
    for c in range(k):
        counts[unsafe_offset=c] = Int32(0)
    for r in range(n):
        var c = Int(codes[unsafe_offset=r])
        if c < 0 or c >= k:
            raise Error("x_trees code_counts: a class code outside [0, n_classes)")
        counts[unsafe_offset=c] = counts[unsafe_offset=c] + Int32(1)


def class_rows_host(codes: MutPointer[Int32, MutUntrackedOrigin], n: Int, k: Int,
                    values: MutPointer[Float32, MutUntrackedOrigin], dst: MutPointer[Float32, MutUntrackedOrigin]) raises:
    """The host column's `class_rows_device`: the same words, the same
    refusal (checked before any row is written)."""
    for r in range(n):
        var c = Int(codes[unsafe_offset=r])
        if c < 0 or c >= k:
            raise Error("x_trees class_rows: a class code outside [0, n_classes)")
    var vw = values.unsafe_bitcast[UInt32]()
    var dw = dst.unsafe_bitcast[UInt32]()
    for r in range(n):
        dw[unsafe_offset=r] = vw[unsafe_offset=Int(codes[unsafe_offset=r])]


def mul_f32(
    a: MutPointer[Float32, MutUntrackedOrigin], b: MutPointer[Float32, MutUntrackedOrigin], n: Int,
    dst: MutPointer[Float32, MutUntrackedOrigin],
):
    """dst[i] = a[i] * b[i] in float32: ONE correctly rounded product, the
    same bits as the exact binary64 product rounded once to float32 (a
    product of two float32 values is exact in binary64). No add meets it, so
    nothing can contract it into an FMA."""
    for i in range(n):
        dst[unsafe_offset=i] = a[unsafe_offset=i] * b[unsafe_offset=i]


def mul_f32_kernel(
    a: MutPointer[Float32, MutAnyOrigin], b: MutPointer[Float32, MutAnyOrigin], n: Int64,
    res: MutPointer[Float32, MutAnyOrigin],
):
    """res[i] = a[i] * b[i] in float32: the exact binary64 product of the
    widened operands (24 x 24 bits fit 53) rounded once to binary32."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    while i < Int(n):
        res.unsafe_store(i, sf64_to_f32(sf64_mul(sf64_from_f32(a.unsafe_load(i)), sf64_from_f32(b.unsafe_load(i)))))
        i += stride


def mul_f32_device(
    a: MutPointer[Float32, MutUntrackedOrigin], b: MutPointer[Float32, MutUntrackedOrigin], n: Int,
    res: MutPointer[Float32, MutUntrackedOrigin],
) raises:
    """`mul_f32` on the device."""
    if n <= 0:
        return
    var ctx = _lw_ctx()
    # xtrees/ops_device_elem.mojo `_up_f32`, inlined: one buffer of max(1, n) words, copied up.
    var d_a = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    ctx.enqueue_copy(dst_buf=d_a, src_ptr=a)
    var d_b = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    ctx.enqueue_copy(dst_buf=d_b, src_ptr=b)
    var d_res = ctx.enqueue_create_buffer[DType.float32](n)
    ctx.enqueue_function[mul_f32_kernel](
        d_a.unsafe_ptr(), d_b.unsafe_ptr(), Int64(n), d_res.unsafe_ptr(), grid_dim=_lw_blocks(n), block_dim=LW_TPB,
    )
    ctx.enqueue_copy(dst_ptr=res, src_buf=d_res)
    ctx.synchronize()
    _ = d_a^
    _ = d_b^
    _ = d_res^
