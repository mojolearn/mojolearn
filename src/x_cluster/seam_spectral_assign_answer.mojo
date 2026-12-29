# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLUSTER UNIT'S ANSWER TO THE SPECTRAL ASSIGNMENT SEAM (lane w1083, 2026-12-28; asked by
capi/split/unit_cluster.mojo `_seam`; kernel_methods/seam_km_answer.mojo's form): the code address of the entry the
single form x_cluster/seam_spectral_assign.mojo names, over the x_cluster dispatcher this unit compiles for its own
members. It names the entry itself, never `seam_spectral_assign_entry`, which a split build stages as the question. Each
entry is referenced only on its column. Once per route; the split form keeps the address for the process."""
from core.split_unit import split_int, split_code_of
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_map import SEAM_CLUSTER_SPECTRAL_ASSIGN
from x_cluster.spectral_assignment_api import spectral_assign_native_v1
from x_cluster.spectral_assignment_host import SpectralAssignmentHost
from x_cluster.spectral_assignment_device import SpectralAssignmentDevice


def spectral_assign_seam_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is the spectral assignment seam (answered: the entry's code address written into the caller's
    word); False otherwise."""
    if seam != SEAM_CLUSTER_SPECTRAL_ASSIGN:
        return False
    var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        at[] = split_code_of(spectral_assign_native_v1[SpectralAssignmentHost])
    else:
        at[] = split_code_of(spectral_assign_native_v1[SpectralAssignmentDevice])
    return True
