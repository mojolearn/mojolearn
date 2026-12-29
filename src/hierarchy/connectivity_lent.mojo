# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A MERGE TREE'S SPARSE CONNECTIVITY LENT ON THE DEVICE (lane w1090): the three parts of a session's CSR, CSC or COO matrix
stay where they lie, and a launch makes the edges the tree reads, in a slot (x_prep/edge_triples_device.mojo): the words
hierarchy/hierarchy_connectivity_plan.mojo `connectivity_descriptor` writes for a host matrix. A matrix it does not take so
(a part on the host, another dtype, no stored entry, a shape or counts that differ, an index or pointers out of order) is
none here: the caller brings the parts home once (core/lent_sparse.mojo `HomeSparse`) and the host reader reads or refuses
them in its words. Once a fit given one. No state."""
from core.device_route import DeviceRoute
from core.device_write import on_device
from core.fn_entry_kit import fn_lent
from core.member_device_io import MemberHandoff
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_slot_note
from core.sparse_admit import SPARSE_COO, SPARSE_DESC_WORDS
from core.sparse_counts import SPARSE_COUNTED, SPARSE_COUNT_WORD
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_EDGES


def connectivity_lent(descriptor: Int, n: Int) -> Bool:
    """Whether the sparse descriptor (0: none) is an n x n matrix whose three parts lie on the device in the dtypes the
    launch reads, each as long as its shape says. One test of the values' dtype word for a host matrix."""
    if descriptor == 0:
        return False
    var w = fn_lent[DType.int64](descriptor, SPARSE_DESC_WORDS)
    if not on_device(Int(w[5])):
        return False
    var stored = Int(w[3])
    if (not on_device(Int(w[7])) or not on_device(Int(w[9])) or (Int(w[5]) & 255) != MEMBER_F32
            or (Int(w[7]) & 255) != MEMBER_I32 or (Int(w[9]) & 255) != MEMBER_I32 or Int(w[1]) != n or Int(w[2]) != n
            or stored < 1 or Int(w[0]) < 1 or Int(w[0]) > Int(SPARSE_COO)
            or (Int(w[10]) & ~(2 | SPARSE_COUNTED)) != 0 or (Int(w[10]) & SPARSE_COUNTED) == 0 or Int(w[11]) != 0):
        return False
    var counts = fn_lent[DType.int64](descriptor, SPARSE_COUNT_WORD + 3)
    var lines = stored if Int(w[0]) == Int(SPARSE_COO) else n + 1
    return (Int(counts[SPARSE_COUNT_WORD]) == lines and Int(counts[SPARSE_COUNT_WORD + 1]) == stored
            and Int(counts[SPARSE_COUNT_WORD + 2]) == stored)


def connectivity_edges(route: DeviceRoute, descriptor: Int, n: Int) raises -> MemberHandoff:
    """The 3 x nnz edge words of a matrix `connectivity_lent` answers for, in a fresh slot the caller frees; a value with no
    slot where its indices or pointers are no matrix's."""
    var w = fn_lent[DType.int64](descriptor, SPARSE_DESC_WORDS)
    var h = MemberHandoff()
    h.store = xp_store_ref(route.mode, route.vendor)
    h.rows = 3
    h.cols = Int(w[3])
    h.slot = xp_transport_call(h.store, XP_DEV_EDGES, List[Int](),
                               [Int(w[4]), Int(w[6]), Int(w[8]), Int(w[0]), n, Int(w[3])])
    if h.given():
        handoff_slot_note()
    return h^
