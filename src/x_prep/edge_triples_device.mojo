# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EDGES OF A SPARSE CONNECTIVITY GRAPH LENT ON THE DEVICE (lane w1090; hierarchy/connectivity_lent.mojo): the rows, then
the columns, then the values of its stored entries, each as float32, in a slot, the words
hierarchy/hierarchy_connectivity_plan.mojo writes on the host (stored order, duplicates and zeros kept). Three parts of the
caller's in device memory: float32 values, int32 indices and int32 pointers (COO: the entries' rows). A thread a stored
entry, which finds its row by a binary search of the pointers; before it a thread a pointer. An index outside [0, n),
pointers that do not start at 0, do not end at the entry count or are not in order: no slot, and the host's own reading
says the refusal. One status word comes home. No state."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer

from core.device_zero import enqueue_fill
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE

comptime _TPB = 256
comptime _MAX_BLOCKS = 65535
comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]
#: the descriptor's layouts (core/sparse_admit.mojo SPARSE_CSR 1, SPARSE_CSC 2, SPARSE_COO 3)
comptime _CSC = 2
comptime _COO = 3


def edge_pointers_kernel(pointers: _I32P, n: Int64, stored: Int64, status: _I32P):
    """One thread a line of the matrix: its pointers in order and inside the stored entries, the first 0, the last their
    count; else the status word (every writer stores 1)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        var begin = Int(pointers[unsafe_offset=i])
        var end = Int(pointers[unsafe_offset=i + 1])
        if (begin < 0 or end < begin or end > Int(stored) or (i == 0 and begin != 0)
                or (i == Int(n) - 1 and end != Int(stored))):
            status[unsafe_offset=0] = Int32(1)
        i += Int(grid_dim.x) * Int(block_dim.x)


def edge_triples_kernel(values: _F32P, indices: _I32P, pointers: _I32P, layout: Int32, n: Int64, stored: Int64,
                        dst: _F32P, status: _I32P):
    """One thread a stored entry e: its line (the last whose pointer is at most e; COO: `pointers[e]`) and its index as
    row and column, float32, and its value. The search stays inside the n + 1 pointers whatever they hold."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while e < Int(stored):
        var line = 0
        if layout == Int32(_COO):
            line = Int(pointers[unsafe_offset=e])
        else:
            var lo = 0
            var hi = Int(n)
            while lo < hi:
                var middle = (lo + hi) // 2
                if Int(pointers[unsafe_offset=middle + 1]) <= e:
                    lo = middle + 1
                else:
                    hi = middle
            line = lo
        var index = Int(indices[unsafe_offset=e])
        if line < 0 or line >= Int(n) or index < 0 or index >= Int(n):
            status[unsafe_offset=0] = Int32(1)
        var row = index if layout == Int32(_CSC) else line
        var col = line if layout == Int32(_CSC) else index
        dst[unsafe_offset=e] = Float32(row)
        dst[unsafe_offset=Int(stored) + e] = Float32(col)
        dst[unsafe_offset=2 * Int(stored) + e] = values[unsafe_offset=e]
        e += Int(grid_dim.x) * Int(block_dim.x)


def _grid(units: Int) -> Int:
    return max(1, min((units + _TPB - 1) // _TPB, _MAX_BLOCKS))


def edge_triples_device(values: Int, indices: Int, pointers: Int, layout: Int, n: Int, stored: Int) raises -> Int:
    """The slot of the 3 x `stored` words of the graph of n points whose parts lie at the three device addresses, or -1
    where they are no such graph. The caller frees it."""
    if values == 0 or indices == 0 or pointers == 0 or n < 1 or stored < 1 or layout < 1 or layout > _COO:
        raise Error("x_prep: the edges of a graph need its three parts, a point and an entry")
    var ctx = x_prep_ctx()
    var store = X_PREP_STORE.get_or_create_ptr()
    var status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, status, Int32(0))
    # views of the caller's words, which its session keeps for the length of the call (as a lent X's: XP_DEV_LENT)
    var lines = stored if layout == _COO else n + 1
    var held_values = DeviceBuffer[DType.float32](ctx, _F32P(unsafe_from_address=values), stored, owning=False)
    var held_indices = DeviceBuffer[DType.int32](ctx, _I32P(unsafe_from_address=indices), stored, owning=False)
    var held_pointers = DeviceBuffer[DType.int32](ctx, _I32P(unsafe_from_address=pointers), lines, owning=False)
    var slot = store[].create(ctx, 3 * stored)
    var bad = List[Int32](length=1, fill=Int32(0))
    try:
        var into = store[]._held(slot, 3 * stored)
        if layout != _COO:
            ctx.enqueue_function[edge_pointers_kernel](
                held_pointers.unsafe_ptr(), Int64(n), Int64(stored), status.unsafe_ptr(), grid_dim=_grid(n),
                block_dim=_TPB)
        ctx.enqueue_function[edge_triples_kernel](
            held_values.unsafe_ptr(), held_indices.unsafe_ptr(), held_pointers.unsafe_ptr(), Int32(layout), Int64(n),
            Int64(stored), into.unsafe_ptr(), status.unsafe_ptr(), grid_dim=_grid(stored), block_dim=_TPB)
        ctx.enqueue_copy(dst_ptr=bad.unsafe_ptr(), src_buf=status)
        ctx.synchronize()
        _ = into^
    except error:
        store[].free(ctx, slot)
        raise error^
    _ = held_values^  # every buffer stays referenced past the launch that reads it
    _ = held_indices^
    _ = held_pointers^
    _ = status^
    if bad[0] != 0:
        store[].free(ctx, slot)
        return -1
    return slot
