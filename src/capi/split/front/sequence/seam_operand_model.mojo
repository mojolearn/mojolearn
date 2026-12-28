# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sequence/seam_operand_model.mojo IN A SPLIT BUILD (lane w951, 2026-12-26; staged over it by tools/ops/capi_split.py, the
"overlay"): the same name, asking the reduced-format model unit (capi/split/unit_operandsnn.mojo
answers SEAM_OPERANDSNN_ENTRY with the entry's code address) instead of naming the table, so the unit that holds the multi-layer perceptron's member (nnmodels)
compiles no reduced-format file. Asked once a fit or predict call of a model built with a reduced operand format; the unit is opened
at its first use and kept (core/split_unit.mojo), its entry's address is kept here per section (afterwards one acquire
load), and the member then calls the entry as the single library does: nothing is added per launch. A float32 model
never reaches this file, so it never opens the unit. Imports no family or stack module
(capi/split/front/autograd/seam_nnrt_entries.mojo's form)."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_OPERANDSNN
from core.seam_ids_operandsnn import SEAM_OPERANDSNN_ENTRY, OPERANDSNN_ENTRY_COUNT


struct SplitOperandsnnEntries(Defaultable, Movable):
    """The reduced-format model unit's entry addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section *
    OPERANDSNN_ENTRY_COUNT + which]`, 0 until the first answer (written with a release store, read with an acquire load; two
    first askers store the same address). The unit is never closed, so an address stays valid."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * OPERANDSNN_ENTRY_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitOperandsnnEntries, "MojolearnSplitOperandsnnEntriesV1", 1]


def _operandsnn_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (OPERANDSNN_ENTRY_*) of the reduced-format model unit on this library's column: its address from the unit at its
    first use on this section, kept in `SplitOperandsnnEntries` (afterwards one acquire load), as the thin C function type
    (core/split_unit.mojo `_entry_of`'s form)."""
    if which < 0 or which >= OPERANDSNN_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no reduced-format model unit entry " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTION * OPERANDSNN_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if address == 0:
        var addresses: List[Int] = [Int(UnsafePointer(to=address))]
        var ints: List[Int] = [which]
        _ = split_unit_seam(SPLIT_UNIT_OPERANDSNN, SEAM_OPERANDSNN_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the reduced-format model unit has no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(address))
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def operandsnn_entry_mlp_model(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (OPERANDSNN_ENTRY_*: the operand format's word less one; lane w970), as the single form answers it."""
    return _operandsnn_entry(which)
