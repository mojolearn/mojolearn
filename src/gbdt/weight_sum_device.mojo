# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XG_WEIGHT_SUM (audit w1090da): the sum of a fit's float32 row weights that lie in a hand-off slot, exact and rounded once
to float64: the integer limbs of xtrees/exact_oob_sum.mojo, a thread a stripe of the rows. The host column's twin is
gbdt/trees_gbdt_fit_run.mojo `gbdt_weights_check`, the same integers in any order, so the same word. One double comes home,
no weight does. Once a fit whose class weights were made on the device. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from core.fold_x_device import fold_x_fill
from core.neural_context import process_ctx
from core.soft_f64 import sf64_from_f32
from gbdt.start_link_device import _DEVCTX_SLOT
from xtrees.exact_oob_sum import E64_FLAGS, E64_LIMBS, E64_MAX_ROWS, e64_add
from xtrees.oob import E64_THREADS, limb_reduce_kernel, round_kernel

comptime _TPB = 256


def weight_limbs_kernel(w: MutPointer[Float32, MutAnyOrigin], n: Int64, part: MutPointer[Int64, MutAnyOrigin],
                        flags: MutPointer[Int32, MutAnyOrigin]):
    """Thread t's limb row: the exact sum of the weights of rows t, t + E64_THREADS, ..."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= E64_THREADS:
        return
    var row = part.unsafe_offset(t * E64_LIMBS)
    for k in range(E64_LIMBS):
        row.unsafe_store(k, Int64(0))
    var i = t
    while i < Int(n):
        e64_add(row, sf64_from_f32(w.unsafe_load(i)), flags)
        i += E64_THREADS


def gb_weight_sum_device(weights: Int, dst: Int, n: Int) raises -> Int:
    """The sum of the `n` float32 weights at `weights` (a slot's negative word, or a host address) into the float64 word at
    `dst`; 1. A weight that is not finite is refused (the caller tested them). Waits for its own work."""
    if n < 1 or n > E64_MAX_ROWS:
        raise Error("gbdt weight sum: needs 1 to 2^30 weights")
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var d_w = ctx.enqueue_create_buffer[DType.float32](n)
    fold_x_fill(ctx, d_w, weights, n)
    var part = ctx.enqueue_create_buffer[DType.int64](E64_THREADS * E64_LIMBS)
    var total = ctx.enqueue_create_buffer[DType.int64](E64_LIMBS)
    var flags = ctx.enqueue_create_buffer[DType.int32](E64_FLAGS)
    var word = ctx.enqueue_create_buffer[DType.uint64](1)
    flags.enqueue_fill(Int32(0))
    ctx.enqueue_function[weight_limbs_kernel](d_w.unsafe_ptr(), Int64(n), part.unsafe_ptr(), flags.unsafe_ptr(),
                                              grid_dim=E64_THREADS // _TPB, block_dim=_TPB)
    ctx.enqueue_function[limb_reduce_kernel](part.unsafe_ptr(), total.unsafe_ptr(), grid_dim=1, block_dim=E64_LIMBS)
    ctx.enqueue_function[round_kernel](total.unsafe_ptr(), word.unsafe_ptr(), Int64(0), flags.unsafe_ptr(), grid_dim=1,
                                       block_dim=1)
    var said = List[Int32](length=E64_FLAGS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=word)
    ctx.enqueue_copy(dst_ptr=said.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=flags)
    ctx.synchronize()
    _ = d_w^
    _ = part^
    _ = total^
    _ = word^
    _ = flags^
    if said[0] != 0 or said[1] != 0:
        raise Error("gbdt weight sum: the weights are not finite")
    return 1
