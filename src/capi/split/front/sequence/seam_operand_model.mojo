# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""sequence/seam_fp8_model.mojo IN A SPLIT BUILD (lane w951, 2026-12-26; staged over it by tools/ops/capi_split.py, the
"overlay"): the same name, asking the FP8 model unit (capi/split/unit_fpeightnn.mojo answers SEAM_FP8NN_ENTRY with the
entry's code address) instead of naming the table, so the unit that holds the multi-layer perceptron's member (nnmodels)
compiles no FP8 file. Asked once a fit or predict call of a model built with operand_format='fp8'; the unit is opened
at its first use and kept (core/split_unit.mojo), its entry's address is kept here per section (afterwards one acquire
load), and the member then calls the entry as the single library does: nothing is added per launch. A float32 model
never reaches this file, so it never opens the unit. Imports no family or stack module
(capi/split/front/autograd/seam_nnrt_entries.mojo's form)."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_FPEIGHTNN
from core.seam_ids_fp8nn import SEAM_FP8NN_ENTRY, FP8NN_ENTRY_COUNT


struct SplitFp8nnEntries(Defaultable, Movable):
    """The FP8 model unit's entry addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section *
    FP8NN_ENTRY_COUNT + which]`, 0 until the first answer (written with a release store, read with an acquire load; two
    first askers store the same address). The unit is never closed, so an address stays valid."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * FP8NN_ENTRY_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitFp8nnEntries, "MojolearnSplitFp8nnEntriesV1", 1]


def _fp8nn_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (FP8NN_ENTRY_*) of the FP8 model unit on this library's column: its address from the unit at its
    first use on this section, kept in `SplitFp8nnEntries` (afterwards one acquire load), as the thin C function type
    (core/split_unit.mojo `_entry_of`'s form)."""
    if which < 0 or which >= FP8NN_ENTRY_COUNT:
        raise Error("RuntimeError: mojolearn core: no FP8 model unit entry " + String(which))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()) + (
        SPLIT_SECTION * FP8NN_ENTRY_COUNT + which)
    var address = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if address == 0:
        var addresses: List[Int] = [Int(UnsafePointer(to=address))]
        var ints: List[Int] = [which]
        _ = split_unit_seam(SPLIT_UNIT_FPEIGHTNN, SEAM_FP8NN_ENTRY, addresses, ints^)
        if address == 0:
            raise Error("RuntimeError: mojolearn core: the FP8 model unit has no entry " + String(which))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(address))
    var word = address
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def fp8nn_entry_mlp_model(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (FP8NN_ENTRY_*: the operand format's word less one; lane w970), as the single form answers it."""
    return _fp8nn_entry(which)
