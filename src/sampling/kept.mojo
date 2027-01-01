# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAMPLER'S TABLE ON THE DEVICE, sent once: the table of the last sampler that drew stays there, and a call whose table is the same
words copies it from there, device to device. The compare reads the caller's words once and stops at the first that differs, so a call
of another sampler pays the upload it always needs. On the CPU column a table is a copy of host words.

STATE: one slot of the process, `MojolearnSamplingTable*V1` (a table's words and its device buffer; at most KEPT_MOST words, a longer
table is sent each time). It is read and written inside a function call, under the device's work lock (core/device_work_lock.mojo), which
that call holds. Two libraries that compile this file share the slot; its layout word (core/shared_slot.mojo) refuses another layout."""
from core.shared_slot import SharedSlot
from core.transfer import TRANSFER_TIER_IDENTICAL
from max.gpu.host import DeviceBuffer
from sampling.density import ON_DEVICE, Run
from std.memory import unsafe_memcpy

#: 512 MiB of words
comptime KEPT_MOST = 1 << 26


struct _Kept(Defaultable, Movable):
    var words: List[UInt64]
    var there: List[DeviceBuffer[DType.uint64]]  # none, or one

    def __init__(out self):
        self.words = List[UInt64]()
        self.there = List[DeviceBuffer[DType.uint64]]()


comptime _NAME: StaticString = ("MojolearnSamplingTableIdenticalV2" if TRANSFER_TIER_IDENTICAL else "MojolearnSamplingTableFastV2")
comptime _KEPT = SharedSlot[_Kept, _NAME, 2]


def _same(a: List[UInt64], b: List[UInt64]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # admission: a table's words, up to the first that differs
        if a[k] != b[k]:
            return False
    return True


def table_placed(mut run: Run, table: List[UInt64], at: Int) raises:
    """The table's words into the run's, from `at`."""
    var n = len(table)
    comptime if ON_DEVICE:
        var part = run.on_u[0].create_sub_buffer[DType.uint64](at, n)
        if n > KEPT_MOST:
            run.ctx[0].enqueue_copy(dst_buf=part, src_ptr=table.unsafe_ptr())
            run.ctx[0].synchronize()  # (the caller's words are read before this returns)
        else:
            var slot = _KEPT.get_or_create_ptr()
            if len(slot[].there) == 0 or not _same(slot[].words, table):
                var fresh = run.ctx[0].enqueue_create_buffer[DType.uint64](n)
                run.ctx[0].enqueue_copy(dst_buf=fresh, src_ptr=table.unsafe_ptr())
                run.ctx[0].synchronize()  # (as above; and no launch reads the buffer this one replaces)
                slot[].there.clear()
                slot[].there.append(fresh^)
                slot[].words = table.copy()
            run.ctx[0].enqueue_copy(dst_buf=part, src_buf=slot[].there[0])
        _ = part^
    else:
        unsafe_memcpy(dest=run.u.unsafe_ptr().unsafe_offset(at), src=table.unsafe_ptr(), count=n)
