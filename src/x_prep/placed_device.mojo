# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE COLUMNS OF AN ANSWER PUT IN THEIR PLACES ON THE DEVICE (lane w1041): rows x columns four-byte words of one hand-off
slot, each column read from where another slot holds it (a start and a step from row to row) or zero. A prediction whose
kernel writes the present classes' columns, or one block an output after another, becomes the member's own layout (every
class a column, an absent one 0) without coming home (core/member_predict_dst.mojo `member_handoff_placed`). One launch,
a thread a word, one wait; the two column lists alone cross. Words are moved, never computed. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from core.fold_x_wide import fold_x_wide_store
from core.fold_x_word import fold_x_word
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
comptime _HostWords = MutPointer[Int64, MutUntrackedOrigin]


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


def placed_device(src: Int, src_words: Int, rows: Int, cols: Int, dst: Int, starts_at: Int, steps_at: Int) raises:
    """Slot `dst`'s rows x cols words from slot `src`'s first `src_words`: word (r, c) is src[starts[c] + r steps[c]], 0
    for a negative start. The lists are `cols` host int64 words each; every place is inside `src_words` (tested here)."""
    if rows < 1 or cols < 1 or src == dst or starts_at == 0 or steps_at == 0:
        raise Error("x_prep: an answer's columns are placed from one slot into another, rows and columns of them")
    var first = _HostWords(unsafe_from_address=starts_at)
    var step = _HostWords(unsafe_from_address=steps_at)
    for c in range(cols):  # small-loop(the answer's columns, once per call)
        var start = Int(first[unsafe_offset=c])
        if start >= 0 and (step[unsafe_offset=c] < 0 or start + (rows - 1) * Int(step[unsafe_offset=c]) >= src_words):
            raise Error("x_prep: a placed column lies outside its slot")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var held = store[]._held(src, src_words)
    var into = store[]._held(dst, rows * cols)
    var starts = ctx.enqueue_create_buffer[DType.int64](cols)
    var steps = ctx.enqueue_create_buffer[DType.int64](cols)
    ctx.enqueue_copy(dst_buf=starts, src_ptr=first)
    ctx.enqueue_copy(dst_buf=steps, src_ptr=step)
    var words = rows * cols
    ctx.enqueue_function[placed_kernel](
        held.unsafe_ptr(), starts.unsafe_ptr(), steps.unsafe_ptr(), Int64(cols), Int64(words),
        into.unsafe_ptr().unsafe_bitcast[UInt32](), grid_dim=max(1, min((words + _TPB - 1) // _TPB, _MAX_BLOCKS)),
        block_dim=_TPB)
    ctx.synchronize()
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
