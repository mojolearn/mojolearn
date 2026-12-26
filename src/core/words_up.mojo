# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A REQUEST'S HOST BYTES ON THE DEVICE, AND THE POINTER OF ITS 64-BIT WORDS (lane w930, 2026-12-26): a leaf.

Moved here unchanged from core/tails_request.mojo (`_bytes_up`) and core/special_tails_eval.mojo (`TailsP`), which
import them back, so that core/lent_operand.mojo, the shared operand helper that core/lent_call.mojo and six families
reach, no longer imports the distributions' evaluation for one type name and one upload: every library that lends an
operand compiled core/special_tails_eval.mojo and all it reaches (the static check of what a library reaches, on the
wave's whole tree). One body of each, as before. No state; imports the device host alone."""
from max.gpu.host import DeviceBuffer, DeviceContext

#: one 64-bit word of a compute request, a plan or an operand (the tail table's and the summaries' pointer)
comptime TailsP = MutPointer[UInt64, MutAnyOrigin]


def _bytes_up(ctx: DeviceContext, address: Int, nbytes: Int) raises -> DeviceBuffer[DType.uint8]:
    """`nbytes` host bytes at `address` in a new device buffer of a whole number of 64-bit words."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](max(((nbytes + 7) // 8) * 8, 8))
    if nbytes > 0:
        var view = buf.create_sub_buffer[DType.uint8](0, nbytes)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=address))
        _ = view^
    return buf^
