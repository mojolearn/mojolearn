# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The decomposition unit's answer to SEAM_DECOMP_UMAP_OPS_ENTRY (lane w981, 2026-12-28; core/seam_ids_decomp.mojo):
the value decomposition/seam_umap_ops.mojo's single form returns, from this unit's own compiled entry (the one the
Manifold family's route row names, decomposition/member_route_rows_fam2e.mojo: nothing is instantiated here that the
unit did not hold). Once per function of the graph table per process. The device answer exists only on a GPU column,
as the single library's row asks it only there."""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import split_int, split_put_result, split_not_here, split_code_of
from core.seam_ids_decomp import SEAM_DECOMP_UMAP_OPS_ENTRY
from umap.ops_entry_host import umap_ops_host_v1
from umap.ops_entry_device import umap_ops_device_v1


def umap_ops_unit_answer(seam: Int, pp: Int, np: Int, result: Int) raises -> Bool:
    """True when `seam` is SEAM_DECOMP_UMAP_OPS_ENTRY: the answer written to `result`."""
    if seam != SEAM_DECOMP_UMAP_OPS_ENTRY:
        return False
    var device = split_int(pp, np, 1)
    # each column answers only the entry its single library's row names (the host entry on the CPU column, the device
    # entry on a GPU column), so the unit instantiates nothing its single form did not
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if device != 0:
            raise split_not_here("decomposition", "the UMAP operations device entry on the CPU column")
        split_put_result(result, split_code_of(umap_ops_host_v1))
        return True
    else:
        if device == 0:
            raise split_not_here("decomposition", "the UMAP operations host entry on a GPU column")
        split_put_result(result, split_code_of(umap_ops_device_v1))
        return True
