# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COLUMN BLOCKS OF A SCALER'S FIT OVER SEVERAL DEVICES (lane w1142; the driver parallel/parallel_devices_shard.mojo
`devices_fit_scaler`): X goes up once, each block's columns are gathered on the first device and lie, dense, on the block's
own device, as a slot of the preprocessing image's member store (scaler_slot_store.mojo), which the block's fit reads
in place (SCALER_OP_FIT_SLOT, `prep_slot_fit`: the kernels of every fit of rows on the device).

COST for n rows of d columns over D devices: 4 n d bytes over the host link, as before; none copied in host memory (it was
4 n d, by the host's workers, into a list a block); on a device its own blocks, 4 n bytes a column, about 4 n d / D, and on
the first one the room beside them (core/column_parts_device.mojo).

THE ROUNDS. Before, a device held one block at a time, which columns_per_shard bounds. It holds as many now as its memory
takes (`part_stays`), one at least: the blocks from the first one that does not fit on are left for another call, which the
driver makes once the blocks before them are fitted and freed, and which sends X up again. One round wherever the devices
hold their share of X, which is what a fit on one device needs of one."""
from core.column_parts_device import ColumnParts, columns_cut, part_stays
from core.driver_device_ctx import driver_process_ctx
from core.neural_context import process_ctx
from core.session_queue import PREPROCESSING_CTX_SLOT
from preprocessing.scaler_slot_store import PREP_MEMBER_STORE

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def scaler_column_blocks(x: Int, first: Int, width: Int, devices: Int, slots: Int, n: Int, d: Int, blocks: Int,
                         cells: Int) raises -> Int:
    """The `blocks` column ranges (`first`, `width`: Ints at those addresses) of the host rows at `x`, n x d float32, each
    into a new slot on its device (`devices`), its number written at `slots`; from the calling thread's device, the first.
    The unit that fits a block frees its slot on that device. The ranges from the first one its device has no room for on
    keep their word at `slots` (module note THE ROUNDS). Returns the words staged between two AMD devices."""
    if x == 0 or first == 0 or width == 0 or devices == 0 or slots == 0 or n < 1 or d < 1 or blocks < 1:
        raise Error("scaler: the column blocks of a fit over several devices need rows, ranges and devices")
    var from_col = _IntP(unsafe_from_address=first)
    var cols = _IntP(unsafe_from_address=width)
    var on = _IntP(unsafe_from_address=devices)
    var into = _IntP(unsafe_from_address=slots)
    var ctx = process_ctx[PREPROCESSING_CTX_SLOT]()
    var parts = ColumnParts(blocks)
    var here = Int(ctx.id())
    var room = min(cells, n * d)  # the most words the cut's room takes beside the first device's blocks
    var holds = List[Int]()  # the devices with a block of this round
    var store = PREP_MEMBER_STORE.get_or_create_ptr()
    var staged = 0
    try:
        for b in range(blocks):  # driver-loop: over the column blocks
            var there = driver_process_ctx[PREPROCESSING_CTX_SLOT](on[unsafe_offset=b])
            var words = n * cols[unsafe_offset=b]
            var device = Int(there.id())
            if device not in holds:
                holds.append(device)
            elif not part_stays(there, words, room if device == here else 0):
                break
            # (a slot of the store, so the next fit takes the memory this one gives back)
            var slot = store[].create(there, words)
            into[unsafe_offset=b] = slot
            there.synchronize()  # the memory exists before another device's queue writes it
            parts.add(from_col[unsafe_offset=b], cols[unsafe_offset=b], store[]._held(slot, words), there^)
        staged = columns_cut(ctx, x, n, d, parts, cells)
    except error:
        for b in range(len(parts.blocks)):  # driver-loop: over the blocks made
            store[].free(parts.contexts[b], into[unsafe_offset=b])
            into[unsafe_offset=b] = -1
        raise error^
    _ = parts^
    return staged
