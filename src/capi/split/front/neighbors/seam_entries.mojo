# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""neighbors/seam_entries.mojo IN A SPLIT BUILD (sub-lane split-stack-nbr, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py, overlay "neighbors/seam_entries.mojo"): the same names, each entry's code address asked of
the nbr stack unit (capi/split/unit_nbr.mojo answers SEAM_NBR_ENTRY with the address of its own compiled entry).
Once per route or function plan (the single form's note); each table is asked of the unit once per process
(SplitNbrEntries), afterwards one acquire load. The entries the rows store point into the nbr unit's code,
which is never closed. Imports no neighbor-search module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_NBR
from core.seam_ids_nbr import (
    SEAM_NBR_ENTRY, SEAM_NBR_OPS_PUBLISHER,
    NBR_TABLE_XN_HOST, NBR_TABLE_XN_DEVICE, NBR_TABLE_ANN_HOST, NBR_TABLE_ANN_DEVICE,
    NBR_TABLE_NB_HOST, NBR_TABLE_NB_DEVICE, NBR_TABLE_IVF_HOST, NBR_TABLE_IVF_DEVICE, NBR_TABLE_COUNT,
    NBR_TABLE_OC_RESIDENT_DEVICE,
)


struct SplitNbrEntries(Defaultable, Movable):
    """audit-round3 (2026-12-09; capi/split/front/x_decomp/seam_linalg.mojo SplitLinalgEntries' form): the nbr unit's
    entry addresses per section (core/split_unit.mojo SPLIT_SECTION): `entries[section * NBR_TABLE_COUNT + table]`,
    0 until the first answer (written with a release store, read with an acquire load; two first askers store the
    same address). A route row asking again (every construction of a neighbor-using state) is one acquire load, not a
    unit call with two request lists. The unit is never closed, so an address stays valid for the process."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS * NBR_TABLE_COUNT, fill=Int64(0))


comptime _ENTRIES = SharedSlot[SplitNbrEntries, "MojolearnSplitNbrEntriesV1", 1]


def _nbr_entry(table: Int) raises -> NativeDescriptorCall:
    """The nbr unit's entry `table` as a thin C function (core/split_unit.mojo `_entry_of`'s form): asked of the unit
    at its first use on this section, kept in `SplitNbrEntries`; afterwards one acquire load."""
    if table < 0 or table >= NBR_TABLE_COUNT:
        raise Error("RuntimeError: mojolearn core: no nbr entry table " + String(table))
    var slot = _ENTRIES.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(
        SPLIT_SECTION * NBR_TABLE_COUNT + table)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses = List[Int]()
        var ints: List[Int] = [table]
        word = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_ENTRY, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the nbr unit has no entry table " + String(table))
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def nbr_xn_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_XN_HOST)


def nbr_xn_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_XN_DEVICE)


def nbr_ann_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_ANN_HOST)


def nbr_ann_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_ANN_DEVICE)


def nbr_neighbors_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_NB_HOST)


def nbr_neighbors_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_NB_DEVICE)


def nbr_ivf_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_IVF_HOST)


def nbr_ivf_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_IVF_DEVICE)


def nbr_oc_resident_device_entry() raises -> NativeDescriptorCall:
    # lane untangle2-map: the OneClassSVM resident solve's entry, asked once per process like the tables above
    return _nbr_entry(NBR_TABLE_OC_RESIDENT_DEVICE)


def nbr_neighbors_host_publisher() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [0]
    return split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_OPS_PUBLISHER, addresses, ints^)


def nbr_neighbors_device_publisher() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [1]
    return split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_OPS_PUBLISHER, addresses, ints^)
