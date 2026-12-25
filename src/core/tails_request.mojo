# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COMPUTE REQUEST OF THE TAIL TABLE AND OF THE SUMMARIES, READ (lane w822, 2026-12-24: moved unchanged out of
core/special_tails_host.mojo and core/special_tails_device.mojo, so the library that holds the summaries does not compile the
tail table's loops' files for them): the words a slot names, and on a GPU column the upload of an operand as lent. The
request: core/special_tails_host.mojo. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.special_tails_eval import TailsP, TM_ABSENT, TD_F32, TP_COUNT, TP_DTYPE, TP_MODE, TP_OP_WORDS, TP_OPS


#: the compute entries' operation beside the table's codes: core/ufunc_where.mojo's landing (core/special_tails_host.mojo)
comptime TAILS_WHERE_OPERATION = -1


@always_inline
def request_words(aa: Int, k: Int) -> TailsP:
    """The words that slot k of a compute request names (the plan, an operand as lent, the result): the one place where this
    table and the summaries' (core/stats_dist_host.mojo) make a pointer of a request's address."""
    return TailsP(unsafe_from_address=MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)[k])


def _bytes_up(ctx: DeviceContext, address: Int, nbytes: Int) raises -> DeviceBuffer[DType.uint8]:
    """`nbytes` host bytes at `address` in a new device buffer of a whole number of 64-bit words."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](max(((nbytes + 7) // 8) * 8, 8))
    if nbytes > 0:
        var view = buf.create_sub_buffer[DType.uint8](0, nbytes)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=address))
        _ = view^
    return buf^


@always_inline
def _operand_bytes(plan_host: TailsP, aa: MutPointer[Int, MutUntrackedOrigin], k: Int) -> Int:
    """Operand k's lent bytes (0 when absent)."""
    var base = TP_OPS + k * TP_OP_WORDS
    if Int(plan_host[base + TP_MODE]) == TM_ABSENT or aa[1 + k] == 0:
        return 0
    var item = 4 if Int(plan_host[base + TP_DTYPE]) == TD_F32 else 8
    return Int(plan_host[base + TP_COUNT]) * item
