# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS OF AN ANSWER PUT IN THEIR PLACES ON THE DEVICE (lane w1041): rows x columns four-byte words of one hand-off
slot, each column read from where another slot holds it (a start and a step from row to row) or zero. A prediction whose
kernel writes the present classes' columns, or one block an output after another, becomes the member's own layout (every
class a column, an absent one 0) without coming home (core/member_predict_dst.mojo `member_handoff_placed`). One launch,
a thread a word, one wait; the two column lists alone cross. Words are moved, never computed. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.fold_x_wide import fold_x_wide_kernel, fold_x_wide_store
from core.fold_x_word import fold_x_word
from x_prep.pass_grid import PASS_TPB, pass_grid
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE


def placed_kernel(src: MutPointer[Float32, MutAnyOrigin], starts: MutPointer[Int64, MutAnyOrigin],
                  steps: MutPointer[Int64, MutAnyOrigin], cols: Int64, words: Int64, dst: MutPointer[UInt32, MutAnyOrigin]):
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var from_words = src.unsafe_bitcast[UInt32]()
    while t < Int(words):
        var r = t // Int(cols)
        var c = t - r * Int(cols)
        var start = Int(starts[unsafe_offset=c])
        dst[unsafe_offset=t] = from_words[unsafe_offset=start + r * Int(steps[unsafe_offset=c])] if start >= 0 else UInt32(0)
        t += Int(grid_dim.x) * Int(block_dim.x)


def placed_device(p: List[Int]) raises:
    """XP_DEV_PLACED's integers `p`: [src, src_words, rows, cols, dst, cols starts, cols steps]. Slot `dst`'s rows x cols
    words from slot `src`'s first `src_words`: word (r, c) is src[starts[c] + r steps[c]], 0 for a negative start; every
    place is inside `src_words` (tested here)."""
    var src = p[0]
    var src_words = p[1]
    var rows = p[2]
    var cols = p[3]
    var dst = p[4]
    if rows < 1 or cols < 1 or src == dst or len(p) != 5 + 2 * cols:
        raise Error("x_prep: an answer's columns are placed from one slot into another, rows and columns of them")
    var first = List[Int64](capacity=cols)
    var step = List[Int64](capacity=cols)
    for c in range(cols):  # small-loop(the answer's columns, once per call)
        var start = p[5 + c]
        var by = p[5 + cols + c]
        if start >= 0 and (by < 0 or start + (rows - 1) * by >= src_words):
            raise Error("x_prep: a placed column lies outside its slot")
        first.append(Int64(start))
        step.append(Int64(by))
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, src_words)
    var into = store[]._held(dst, rows * cols)
    var starts = ctx.enqueue_create_buffer[DType.int64](cols)
    var steps = ctx.enqueue_create_buffer[DType.int64](cols)
    ctx.enqueue_copy(dst_buf=starts, src_ptr=first.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=steps, src_ptr=step.unsafe_ptr())
    var words = rows * cols
    ctx.enqueue_function[placed_kernel](
        held.unsafe_ptr(), starts.unsafe_ptr(), steps.unsafe_ptr(), Int64(cols), Int64(words),
        into.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=pass_grid(words), block_dim=PASS_TPB)
    ctx.synchronize()
    _ = len(first)  # both lists are read by the uploads above, which the wait ended
    _ = len(step)
    _ = starts^
    _ = steps^
    _ = held^  # both slots' buffers stay referenced past the launch
    _ = into^


def narrowed_device(src: Int, words: Int, dst: Int) raises:
    """Slot `dst`'s `words` float32 words from the float64 words slot `src` holds (two of its words each, low word first),
    each rounded once to nearest even (core/fold_x_wide.mojo): a program's float64 answer as a prediction's slot holds it."""
    if words < 1 or src == dst:
        raise Error("x_prep: an answer is rounded from one slot into another")
    var held = X_PREP_STORE.get_or_create_ptr()[]._held(src, 2 * words)
    fold_x_wide_store(x_prep_ctx(), held.create_sub_buffer[DType.uint64](0, words), fold_x_word(dst), words)  # (waits)
    _ = held^


def widened_device(src: Int, words: Int, dst: Int) raises:
    """Slot `dst`'s `words` float64 words (two of its words each, low word first) from the float32 words slot `src` holds,
    each widened exactly (core/fold_x_wide.mojo `fold_x_wide_kernel`): the public answer of a member that computes it in
    float32, as a RESULT's device field holds it. One launch, a thread a word, one wait."""
    if words < 1 or src == dst:
        raise Error("x_prep: an answer is widened from one slot into another")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, words)
    var into = store[]._held(dst, 2 * words)
    ctx.enqueue_function[fold_x_wide_kernel](
        held.unsafe_ptr(), into.unsafe_ptr().unsafe_bitcast[UInt64](), Int64(words), grid_dim=pass_grid(words),
        block_dim=PASS_TPB)
    ctx.synchronize()
    _ = held^  # both slots' buffers stay referenced past the launch
    _ = into^
