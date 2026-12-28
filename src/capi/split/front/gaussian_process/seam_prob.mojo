# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""gaussian_process/seam_prob.mojo IN A SPLIT BUILD (lane untangle-classical, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "gaussian_process/seam_prob.mojo"): the same name, the GP device table's code address
asked of the prob unit (capi/split/unit_prob.mojo answers SEAM_PROB_GP_DEVICE_TABLE with the address of its own
compiled table). Once per Cholesky route or route-word fill (the single form's note); the address is asked of the
unit once per process and section (SplitProbEntries, audit untangle-classical: capi/split/front/x_decomp/seam_linalg.mojo
SplitLinalgEntries' form), afterwards one acquire load. The entry the rows store points into the prob unit's code,
which is never closed. Imports no GP module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTION, SPLIT_SECTIONS
from core.split_unit_names import SPLIT_UNIT_PROB
from core.seam_ids_prob import SEAM_PROB_GP_DEVICE_TABLE


struct SplitProbEntries(Defaultable, Movable):
    """The prob unit's GP device table address per section (core/split_unit.mojo SPLIT_SECTION): `entries[section]`,
    0 until the first answer (written with a release store, read with an acquire load; two first askers store the
    same address). A Cholesky construction asking again is one acquire load, not a unit call with two request
    lists."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitProbEntries, "MojolearnSplitProbEntriesV1", 1]


def prob_gp_device_table() raises -> NativeDescriptorCall:
    """The prob unit's `gp_native_v1[GPDeviceKernels]` as a thin C function (core/split_unit.mojo `_entry_of`'s
    form): asked of the unit at its first use on this section, kept in `SplitProbEntries`; afterwards one acquire
    load."""
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses = List[Int]()
        var ints = List[Int]()
        word = split_unit_seam(SPLIT_UNIT_PROB, SEAM_PROB_GP_DEVICE_TABLE, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the prob unit has no GP device table on this column")
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
