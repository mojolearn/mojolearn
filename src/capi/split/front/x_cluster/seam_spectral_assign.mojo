# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""x_cluster/seam_spectral_assign.mojo IN A SPLIT BUILD (lane w1083, 2026-12-28; staged over it by
tools/ops/capi_split.py, overlay "x_cluster/seam_spectral_assign.mojo", for the front and every unit): the same name, the
entry's code address asked of the cluster unit (core/split_unit.mojo SPLIT_OP_SEAM, id core/seam_ids_map.mojo
SEAM_CLUSTER_SPECTRAL_ASSIGN; x_cluster/seam_spectral_assign_answer.mojo answers with its own compiled entry), so the
spectral unit compiles no x_cluster fit. Asked once per process and section (SplitSpectralAssign,
capi/split/front/kernel_methods/seam_km.mojo's form): a route asking again (every Spectral construction) is one acquire
load. The cluster unit is never closed, so the address stays valid for the process. Imports no x_cluster module."""
from std.atomic import Atomic, Ordering
from core.native_descriptor_abi import NativeDescriptorCall
from core.shared_slot import SharedSlot
from core.split_unit import split_unit_seam, SPLIT_SECTIONS, SPLIT_SECTION
from core.split_unit_names import SPLIT_UNIT_CLUSTER
from core.seam_ids_map import SEAM_CLUSTER_SPECTRAL_ASSIGN


struct SplitSpectralAssign(Defaultable, Movable):
    """The cluster unit's entry address per section (core/split_unit.mojo SPLIT_SECTION), 0 until the first answer
    (release store, acquire load; two first askers store the same address)."""
    var entries: List[Int64]

    def __init__(out self):
        # side-effect free besides building the value (core/shared_slot.mojo, FIRST CREATION)
        self.entries = List[Int64](length=SPLIT_SECTIONS, fill=Int64(0))


comptime _ENTRY = SharedSlot[SplitSpectralAssign, "MojolearnSplitSpectralAssignV1", 1]


def seam_spectral_assign_entry() raises -> NativeDescriptorCall:
    """The spectral label assignment entry of this column, from the cluster unit. Once per route."""
    var slot = _ENTRY.get_or_create_ptr()
    var at = rebind[MutPointer[Int64, MutUntrackedOrigin]](slot[].entries.unsafe_ptr()).unsafe_offset(SPLIT_SECTION)
    var word = Int(Atomic.load[ordering=Ordering.ACQUIRE](at))
    if word == 0:
        var addresses: List[Int] = [Int(Pointer(to=word))]
        var ints = List[Int]()
        _ = split_unit_seam(SPLIT_UNIT_CLUSTER, SEAM_CLUSTER_SPECTRAL_ASSIGN, addresses, ints^)
        if word == 0:
            raise Error("RuntimeError: mojolearn core: the cluster unit answered no spectral assignment entry")
        Atomic.store[ordering=Ordering.RELEASE](at, Int64(word))
    var entry = Pointer(to=word).unsafe_bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
