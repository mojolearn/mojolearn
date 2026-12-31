# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""affine_transform's MATRIX LENT ON THE DEVICE (medimg/fn_entry.mojo `_affine_transform`): the words the operation reads, the
rank x rank matrix row-major and then the offset, made there by one thread from the form the caller gave. What the host's
statements make of a host matrix, in the same order. The one word that comes home says whether a homogeneous matrix' last row
is 0, .., 0, 1, which decides a refusal. Once per call; no state."""
from max.gpu.host import DeviceBuffer
from core.device_lent import device_view
from core.launch_words import launch_tid as _gid
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import IMAGE_CTX_SLOT
from core.transfer import transfer_download_list

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I32P = MutPointer[Int32, MutAnyOrigin]

#: the matrix' forms
comptime AFFINE_DIAGONAL = 1
comptime AFFINE_SQUARE = 2
comptime AFFINE_WITH_OFFSET = 3  # rank x (rank + 1)
comptime AFFINE_HOMOGENEOUS = 4  # (rank + 1) x (rank + 1)


def affine_words_kernel(m: _F32P, words: _F32P, wrong: _I32P, rank_in: Int32, form: Int32, b0: Float32, b1: Float32,
                        b2: Float32):
    """The words of the matrix `m` of `form`; b0 .. b2 the offset of a form without one."""
    if _gid() != 0:
        return
    var rank = Int(rank_in)
    var step = rank if form == AFFINE_SQUARE else rank + 1
    for i in range(rank):  # small-loop(rank <= 3)
        for j in range(rank):  # small-loop(rank <= 3)
            if form == AFFINE_DIAGONAL:
                words.unsafe_store(i * rank + j, m.unsafe_load(i) if i == j else Float32(0))
            else:
                words.unsafe_store(i * rank + j, m.unsafe_load(i * step + j))
        if form >= AFFINE_WITH_OFFSET:
            words.unsafe_store(rank * rank + i, m.unsafe_load(i * step + rank))
        else:
            words.unsafe_store(rank * rank + i, b0 if i == 0 else (b1 if i == 1 else b2))
    var bad = False
    if form == AFFINE_HOMOGENEOUS:
        for j in range(rank):  # small-loop(rank <= 3)
            if m.unsafe_load(rank * step + j) != Float32(0):
                bad = True
        if m.unsafe_load(rank * step + rank) != Float32(1):
            bad = True
    wrong.unsafe_store(0, Int32(1) if bad else Int32(0))


def affine_words_lent(matrix: Int, rank: Int, form: Int, offset: List[Float32], mut whole: Bool) raises -> DeviceBuffer[DType.float32]:
    """The operation's words from the float32 matrix at device `matrix`; `offset`: 3 numbers. `whole`: False where a
    homogeneous matrix' last row is not 0, .., 0, 1. Waits."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")
    else:
        var ctx = process_ctx[IMAGE_CTX_SLOT]()
        var count = rank if form == AFFINE_DIAGONAL else (rank * rank if form == AFFINE_SQUARE else (
            rank * (rank + 1) if form == AFFINE_WITH_OFFSET else (rank + 1) * (rank + 1)))
        var given = device_view[DType.float32](ctx, matrix, count)
        var words = ctx.enqueue_create_buffer[DType.float32](rank * rank + rank)
        var wrong = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_function[affine_words_kernel](
            given.unsafe_ptr(), words.unsafe_ptr(), wrong.unsafe_ptr(), Int32(rank), Int32(form), offset[0], offset[1],
            offset[2], grid_dim=1, block_dim=1)
        whole = True
        if form == AFFINE_HOMOGENEOUS:
            var found = transfer_download_list[DType.int32](ctx, wrong, 1)
            whole = found[0] == 0
        else:
            ctx.synchronize()
        _ = given^  # a view: the caller holds the words
        _ = wrong^
        return words^
