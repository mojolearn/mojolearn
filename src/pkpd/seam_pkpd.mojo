# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PKPD OPERATIONS TABLE, HANDED OUT (lane untangle2-map, 2026-12-09). The linalg function table's row
(decomposition/function_rows_f3a.mojo `fn_f3a_route`) names this column's pkpd table as its companion at
LINALG_FN_PKPD, once per function plan.

In the single library the function here is the table itself, inlined (@always_inline: the same value the row took from
the import before, no call added). A split build stages capi/split/front/pkpd/seam_pkpd.mojo over this file: the same
name, asking the pharma unit (capi/split/unit_pharma.mojo, answered by pkpd/seam_pkpd_answer.mojo) for the entry's code
address through core/split_unit.mojo SPLIT_OP_SEAM (id core/seam_ids_map.mojo SEAM_STATS_PKPD_ENTRY), so the
decomposition unit compiles none of the pkpd engine.

COST (Care): once per function plan (a plan holds its row for the process); the linalg function's calls afterwards are
the same indirect call through the same kind of pointer, now into the pharma unit's code. Nothing per call or per row.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from pkpd.pkpd_host import pkpd_host_v1
from pkpd.pkpd_device import pkpd_device_v1


@always_inline
def seam_pkpd_entry() raises -> NativeDescriptorCall:
    """This column's pkpd operations table: pkpd/pkpd_host.mojo `pkpd_host_v1` on the CPU column, pkpd/pkpd_device.mojo
    `pkpd_device_v1` on a GPU column (each referenced only on its column, as the row did)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return pkpd_host_v1
    else:
        return pkpd_device_v1
