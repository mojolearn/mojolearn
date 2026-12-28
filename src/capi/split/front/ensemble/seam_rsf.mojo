# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ensemble/seam_rsf.mojo IN A SPLIT BUILD (lane untangle2-meta, 2026-12-09; staged over it by tools/ops/capi_split.py,
overlay "ensemble/seam_rsf.mojo", for the front and every unit): the same names, each table's code address asked of
the trees unit (capi/split/unit_trees.mojo answers SEAM_RSF_* with the address of its own compiled table). Once per
Survx route (the single form's note); each address is asked of the unit once per process and section
(`SplitRsfEntries`, the SplitProbEntries form of capi/split/front/gaussian_process/seam_prob.mojo), afterwards one
acquire load. The route keeps the pointer; it points into the trees unit's code, which is never closed. Imports no
trees module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTION, SPLIT_SECTIONS
from core.split_unit_names import SPLIT_UNIT_TREES
from core.seam_ids_meta import SEAM_RSF_HOST_TABLE, SEAM_RSF_DEVICE_TABLE, SEAM_RSF_RELEASE, SEAM_RSF_ENTRIES


struct SplitRsfEntries(Defaultable, Movable):
    """The trees unit's RSF table addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section *
    SEAM_RSF_ENTRIES + which]` (which 0 host table, 1 device table, 2 release entry), 0 until the first answer (a
    release store; read with an acquire load; two first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * SEAM_RSF_ENTRIES, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitRsfEntries, "MojolearnSplitRsfEntriesV1", 1]


def _rsf_entry(which: Int, seam: Int) raises -> NativeDescriptorCall:
    """Entry `which` (asked with `seam`) of the trees unit, kept in `SplitRsfEntries`; afterwards one acquire load."""
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        SPLIT_SECTION * SEAM_RSF_ENTRIES + which)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses = List[Int]()
        var ints = List[Int]()
        word = split_unit_seam(SPLIT_UNIT_TREES, seam, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the trees unit answered no RSF entry " + String(seam))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def seam_rsf_host_table() raises -> NativeDescriptorCall:
    return _rsf_entry(0, SEAM_RSF_HOST_TABLE)


def seam_rsf_device_table() raises -> NativeDescriptorCall:
    return _rsf_entry(1, SEAM_RSF_DEVICE_TABLE)


def seam_rsf_release() raises -> NativeDescriptorCall:
    return _rsf_entry(2, SEAM_RSF_RELEASE)
