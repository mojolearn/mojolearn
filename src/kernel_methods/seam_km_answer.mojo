# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KERNEL UNIT'S ANSWER TO THE KERNEL METHODS TABLE SEAM (lane w8-core, 2026-12-12; asked by
capi/split/unit_kernel.mojo `_answer`): the split form of kernel_methods/seam_km.mojo asks for this column's kernel
methods provider table (layout: core/seam_ids_map.mojo SEAM_KERNEL_KM_ENTRY), answered with the code address of the
same table the single form names (pkpd/seam_pkpd_answer.mojo's form). It names the tables themselves, never
`seam_km_table`: the split build stages the split form over kernel_methods/seam_km.mojo in every unit, so that name
would ask this unit again. Each table is referenced only on its column (THE COLUMN GUARD). Once per route; the split
form keeps the address for the process."""
from core.split_unit import split_int, split_code_of
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_map import SEAM_KERNEL_KM_ENTRY
from kernel_methods.descriptor_host import km_host_v1
from kernel_methods.native_descriptor_dispatch import km_native_v1


def km_seam_answer(seam: Int, aa: Int, na: Int, pp: Int, np: Int) raises -> Bool:
    """True when `seam` is the kernel methods table seam (answered: the entry's code address written into the caller's
    word); False otherwise."""
    if seam != SEAM_KERNEL_KM_ENTRY:
        return False
    var at = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        at[] = split_code_of(km_host_v1)
    else:
        at[] = split_code_of(km_native_v1)
    return True
