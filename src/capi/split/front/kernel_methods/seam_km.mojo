# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""kernel_methods/seam_km.mojo IN A SPLIT BUILD (lane w8-core, 2026-12-12; staged over it by tools/ops/capi_split.py,
overlay "kernel_methods/seam_km.mojo", for the front and every unit): the same name, the table's code address asked of
the kernel unit (core/split_unit.mojo SPLIT_OP_SEAM, id core/seam_ids_map.mojo SEAM_KERNEL_KM_ENTRY;
kernel_methods/seam_km_answer.mojo answers with the address of its own compiled table), so the cluster unit (KernelPCA's
fourth slot) compiles no copy of the kernel methods provider. Asked once per process and section (SplitKmEntry,
capi/split/front/neighbors/seam_entries.mojo's form): a route row asking again (every KernelRidge / KernelPCA
construction) is one acquire load. The kernel unit is never closed, so the address stays valid for the process.
Imports no kernel methods module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_KERNEL
from core.seam_ids_map import SEAM_KERNEL_KM_ENTRY


struct SplitKmEntry(Defaultable, Movable):
    """The kernel unit's table address per section (core/split_unit.mojo SPLIT_SECTION), 0 until the first answer
    (release store, acquire load; two first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS, fill=Int64(0))


comptime _ENTRY = SharedSlot[SplitKmEntry, "MojolearnSplitKmEntryV1", 1]


def seam_km_table() raises -> NativeDescriptorCall:
    """The kernel methods provider table of this column, from the kernel unit. Once per route."""
    var slot = _ENTRY.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses: List[Int] = [Int(Pointer(to=word))]
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_KERNEL, SEAM_KERNEL_KM_ENTRY, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the kernel unit answered no kernel methods table")
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
