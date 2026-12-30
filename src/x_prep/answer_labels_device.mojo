# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PREDICTION'S LABELS, MADE WHERE ITS CODES OR SCORES LIE (lane w1132b; core/transport_abi.mojo XP_DEV_LABELS): what the
host door does to a classifier's answer (core/member_labels.mojo `member_labels_decode_rows`), for a caller that keeps
answers on the device (core/member_host_door.mojo `_labels_there`). A slot of the hand-off store is read, a slot is written:

  codes   an int32 slot of n x cols class codes, or the class each row of a float32 slot of scores names
          (core/largest_code.mojo, the body predict's own codes are decided by where the member says so)
  labels  the code's words in its column's table: one word a label (int32, float32) or two (int64), moved as integers, so
          no label's bits pass through a float

One launch, a thread a label, and one wait, which brings one status word home: a code of no class is refused by the caller.
No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.device_zero import enqueue_fill
from core.largest_code import largest_code_of_row
from x_prep.pass_grid import PASS_TPB as _TPB, pass_grid as _grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


def answer_labels_kernel(src: _U32P, width: Int64, cols: Int64, table: _I32P, k: Int64, words: Int64, labels: Int64,
                         dst: _I32P, status: _I32P):
    """One thread a label: its code (`width` 0: the source's own word; else the class its row names) read through its
    column's table. A code of no class sets the status word (every writer stores 1) and reads no word of the table."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var each = Int(words)
    while i < Int(labels):
        var code: Int
        if width == 0:
            code = Int(src.unsafe_bitcast[Int32]()[unsafe_offset=i])
        else:
            code = largest_code_of_row(src.unsafe_offset(i * Int(width)), Int(width))
        if k == 0:
            # no table: the int32 word itself, its sign its second word (little-endian int64)
            dst[unsafe_offset=i * each] = Int32(code)
            if each == 2:
                dst[unsafe_offset=i * each + 1] = Int32(-1) if code < 0 else Int32(0)
        elif code < 0 or code >= Int(k):
            status[unsafe_offset=0] = Int32(1)
            for w in range(each):  # small-loop(one label's words)
                dst[unsafe_offset=i * each + w] = Int32(0)
        else:
            var at = ((i % Int(cols)) * Int(k) + code) * each
            for w in range(each):  # small-loop(one label's words)
                dst[unsafe_offset=i * each + w] = table[unsafe_offset=at + w]
        i += Int(grid_dim.x) * Int(block_dim.x)


def answer_labels_device(src: Int, n: Int, cols: Int, width: Int, k: Int, words: Int, dst: Int, table_at: Int) raises -> Int:
    """The n x cols labels of slot `src`'s codes or scores into slot `dst` (module note): `table_at` the host address of
    cols x k x words int32 words. A code of no class: -1. k 0, no table: the int32 words are the labels, widened to int64
    for `words` 2 (an outlier detector's -1 and 1). The answer is complete on return."""
    if (n < 1 or cols < 1 or k < 0 or width < 0 or (width > 0 and cols != 1) or (words != 1 and words != 2)
            or (k > 0 and table_at == 0)):
        raise Error("x_prep: a prediction's labels need rows, a class, and one or two words a label")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var labels = n * cols
    var held = store[]._held(src, labels if width == 0 else n * width)
    var into = store[]._held(dst, labels * words)
    var table = ctx.enqueue_create_buffer[DType.int32](max(cols * k * words, 1))
    if k > 0:
        ctx.enqueue_copy(dst_buf=table, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=table_at))
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    var bad = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_function[answer_labels_kernel](
        held.unsafe_ptr().unsafe_bitcast[UInt32](), Int64(width), Int64(cols), table.unsafe_ptr(), Int64(k), Int64(words),
        Int64(labels), into.unsafe_ptr().unsafe_bitcast[Int32](), status.unsafe_ptr(), grid_dim=_grid(labels),
        block_dim=_TPB)
    ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
    ctx.synchronize()  # the host table is read by now
    _ = held^  # every buffer stays referenced past the launch that reads it
    _ = into^
    _ = table^
    _ = status^
    return -1 if bad[0] != 0 else 0
