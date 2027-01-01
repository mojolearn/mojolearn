# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TRANSPOSE OF A CSR MATRIX ON THE DEVICE (lane w1204's steps; one body since lane w1332, 2026-12-31): a stable sort of the
entries by their column (core/fast_radix_sort.mojo) between three launches, a thread a row or an entry. The order is the one
stable one, so the words are those of the host's counting sort (core/sparse_coo_csr_impl.mojo). Read by the multigrid setup, whose
level has the transpose among its own words (multigrid/setup.mojo), and by an operator whose matrix a session has on the device
(operators/held.mojo).

CARE: once a matrix. The values are words, their bits as they are. No state. Unsafe memory operations: none."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from core.launch_words import launch_tid as _gid

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _TPB = 256

comptime TURN_OPEN = 0   # of row t's entries: the row, the column and the entry's number
comptime TURN_PTR = 1    # where column t's entries begin among the sorted: one item more than columns
comptime TURN_LINE = 2   # the row of the entry that sorted entry t is
comptime TURN_VALUE = 3  # its value, where the columns were


struct TurnAt(ImplicitlyCopyable, Movable):
    """The int32 words of a rows x cols matrix of e entries and of its transpose: the first three arrays are given. Of a square
    matrix the first six stand where multigrid/setup_cells.mojo `MgAt` has them, so a level's transpose is made in the level's own
    words; the rest is the sort's room, which a level writes over afterwards."""
    var ptr: Int
    var idx: Int
    var val: Int
    var t_ptr: Int
    var t_idx: Int
    var place: Int
    var line: Int
    var key: Int
    var other_key: Int
    var other: Int
    var tally: Int
    var ints: Int  # without the sort's own words from `tally` on

    @always_inline
    def __init__(out self, rows: Int, cols: Int, e: Int):
        self.ptr = 1
        self.idx = self.ptr + rows + 1
        self.val = self.idx + e
        self.t_ptr = self.val + e
        self.t_idx = self.t_ptr + cols + 1
        self.place = self.t_idx + e
        self.line = self.place + e
        self.key = self.line + e
        self.other_key = self.key + e
        self.other = self.other_key + e
        self.tally = self.other + e
        self.ints = self.tally


def csr_turn_room(rows: Int, cols: Int, e: Int) -> Int:
    """The int32 words a matrix, its transpose and the sort between them take."""
    return TurnAt(rows, cols, e).ints + frs_counts_len(max(e, 1))


def turn_kernel[STEP: Int](i: _I32P, rows: Int64, cols: Int64, entries: Int64, count: Int64):
    """Item t of a step (TURN_*) over the words of `TurnAt`."""
    var t = _gid()
    if t >= Int(count):
        return
    var at = TurnAt(Int(rows), Int(cols), Int(entries))
    comptime if STEP == TURN_OPEN:
        for e in range(Int(i.unsafe_load(at.ptr + t)), Int(i.unsafe_load(at.ptr + t + 1))):
            i.unsafe_store(at.line + e, Int32(t))
            i.unsafe_store(at.key + e, i.unsafe_load(at.idx + e))
            i.unsafe_store(at.place + e, Int32(e))
    elif STEP == TURN_PTR:
        var low = 0
        var high = Int(entries)
        while low < high:  # the first sorted entry of column t or of a later one
            var middle = (low + high) // 2
            if Int(i.unsafe_load(at.key + middle)) < t:
                low = middle + 1
            else:
                high = middle
        i.unsafe_store(at.t_ptr + t, Int32(low))
    elif STEP == TURN_LINE:
        i.unsafe_store(at.t_idx + t, i.unsafe_load(at.line + Int(i.unsafe_load(at.place + t))))
    else:
        i.unsafe_store(at.key + t, i.unsafe_load(at.val + Int(i.unsafe_load(at.place + t))))


def _step[STEP: Int](ctx: DeviceContext, mut words: DeviceBuffer[DType.int32], rows: Int, cols: Int, e: Int, count: Int) raises:
    if count > 0:
        ctx.enqueue_function[turn_kernel[STEP]](words.unsafe_ptr(), Int64(rows), Int64(cols), Int64(e), Int64(count),
                                                grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)


def csr_turn_structure(ctx: DeviceContext, mut words: DeviceBuffer[DType.int32], rows: Int, cols: Int, e: Int) raises:
    """The transpose's offsets, its columns and, in `place`, which entry each of its own is, of the matrix whose three arrays stand
    in `words` (`TurnAt`; `csr_turn_room` words). Waits for the sort; the last two launches are enqueued."""
    var at = TurnAt(rows, cols, e)
    _step[TURN_OPEN](ctx, words, rows, cols, e, rows)
    if e > 0:
        var keys = words.create_sub_buffer[DType.uint32](at.key, e)  # (a column is never negative)
        var places = words.create_sub_buffer[DType.uint32](at.place, e)
        var spare_keys = words.create_sub_buffer[DType.uint32](at.other_key, e)
        var spare = words.create_sub_buffer[DType.uint32](at.other, e)
        var tally = words.create_sub_buffer[DType.int32](at.tally, frs_counts_len(e))
        fast_radix_sort_pairs_u32(ctx, e, keys, places, spare_keys, spare, tally)
        ctx.synchronize()
        _ = keys^  # views, read by the sort the wait ended
        _ = places^
        _ = spare_keys^
        _ = spare^
        _ = tally^
    _step[TURN_PTR](ctx, words, rows, cols, e, cols + 1)
    _step[TURN_LINE](ctx, words, rows, cols, e, e)


def csr_turn_values(ctx: DeviceContext, mut words: DeviceBuffer[DType.int32], rows: Int, cols: Int, e: Int) raises:
    """After `csr_turn_structure`: the transpose's values, in `key`. Enqueued."""
    _step[TURN_VALUE](ctx, words, rows, cols, e, e)
