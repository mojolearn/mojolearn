# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""NN54/NN57 source-only neural reduction profiles, default OFF.

Profile nn-reduce-v2(L,S): ascending leaves of L values starting at +0,
ftz operands then (optionally) an explicitly rounded square then an FTZ add;
adjacent leaf pairs combine with FTZ operands/add, odd leaves carry unchanged.
L and S are arithmetic parameters shared by host and every GPU. Physical block
size never enters the profile. Old-version equality is deliberately not a gate.

These are explicit component APIs. Public loss/clip wiring, all-vendor identity,
task quality and full-model timing remain pending. Nothing has been compiled or
verified. Caller owns both scratch planes and every input until its own drain.
"""
from max.gpu import block_dim, block_idx, thread_idx
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, ftz, identical_mul

from training.neural_ab_profile_contract import NN57_NORM_PROFILE, nn_reduce_leaf, nn_reduce_pair
comptime _FP = MutPointer[Float32, MutAnyOrigin]


def nn_reduce_leaves_kernel[LEAF: Int, SQUARE: Bool](dst: _FP, x: _FP, n_in: Int32):
    var leaf = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var n = Int(n_in)
    if leaf < (n + LEAF - 1) // LEAF:
        dst[unsafe_offset=leaf] = nn_reduce_leaf[LEAF, SQUARE](x, n, leaf)


def nn_reduce_level_kernel(dst: _FP, src: _FP, width_in: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var width = Int(width_in)
    if 2 * i < width:
        var v = src[unsafe_offset=2 * i]
        if 2 * i + 1 < width:
            v = nn_reduce_pair(v, src[unsafe_offset=2 * i + 1])
        dst[unsafe_offset=i] = v


def nn_reduce_result_kernel(dst: _FP, src: _FP, empty: Int32):
    dst[unsafe_offset=0] = Float32(0.0) if empty != 0 else src[unsafe_offset=0]


def nn_reduce_scratch_floats[LEAF: Int](n: Int) -> Int:
    return max(1, (n + LEAF - 1) // LEAF)


def nn_reduce_pointer_into[LEAF: Int, SQUARE: Bool](
    ctx: DeviceContext, dst: _FP, x: _FP, scratch: _FP, n: Int,
) raises:
    """Use two planes in caller-owned workspace on its ordered queue.

    Workspace has 2*nn_reduce_scratch_floats(n) cells. It is retained by the
    model through completion, so no temporary view or allocator lifetime enters
    the enqueue path. Shape/refusal admission remains in the public operation.
    """
    var capacity = nn_reduce_scratch_floats[LEAF](n)
    var left = scratch
    var right = scratch.unsafe_offset(capacity)
    var width = (n + LEAF - 1) // LEAF
    if width > 0:
        ctx.enqueue_function[nn_reduce_leaves_kernel[LEAF, SQUARE]](left, x, Int32(n), grid_dim=((width + 127) // 128, 1, 1), block_dim=(128, 1, 1))
    var in_left = True
    while width > 1:
        var count = (width + 1) // 2
        if in_left:
            ctx.enqueue_function[nn_reduce_level_kernel](right, left, Int32(width), grid_dim=((count + 127) // 128, 1, 1), block_dim=(128, 1, 1))
        else:
            ctx.enqueue_function[nn_reduce_level_kernel](left, right, Int32(width), grid_dim=((count + 127) // 128, 1, 1), block_dim=(128, 1, 1))
        in_left = not in_left
        width = count
    if in_left:
        ctx.enqueue_function[nn_reduce_result_kernel](dst, left, Int32(n == 0), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
    else:
        ctx.enqueue_function[nn_reduce_result_kernel](dst, right, Int32(n == 0), grid_dim=(1, 1, 1), block_dim=(1, 1, 1))
