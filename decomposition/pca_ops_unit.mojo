# SPDX-License-Identifier: Apache-2.0
"""The decomposition unit's answer to SEAM_DECOMP_PCA_OPS_ENTRY / SEAM_DECOMP_PCA_OPS_PUBLISHER (lane
untangle-classical, 2026-12-09; core/seam_ids_decomp.mojo): the values decomposition/seam_pca_ops.mojo's single form
returns, from this unit's own compiled tables. Once per Scrublet construction that finds the table unpublished. The
device answers exist only on a GPU column, as the single library's rows ask them only there."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.split_unit import split_int, split_put_result, split_not_here
from core.seam_ids_decomp import SEAM_DECOMP_PCA_OPS_ENTRY, SEAM_DECOMP_PCA_OPS_PUBLISHER
from decomposition.pca_ops_entry_host import PCA_OPS_HOST_API, pca_ops_host_v1
from decomposition.pca_ops_entry_device import PCA_OPS_DEVICE_API, pca_ops_device_v1


def _code_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form, as capi/split/unit_nbr.mojo)."""
    var held = entry
    var code = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return code


def pca_ops_unit_answer(seam: Int, pp: Int, np: Int, result: Int) raises -> Bool:
    """True when `seam` is one of the two: the answer written to `result`."""
    if seam != SEAM_DECOMP_PCA_OPS_ENTRY and seam != SEAM_DECOMP_PCA_OPS_PUBLISHER:
        return False
    var device = split_int(pp, np, 1)
    # each column answers only the table its single library's rows name (fam2f: the host table on the CPU column,
    # the device table on a GPU column), so a unit instantiates nothing its single form did not
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if device != 0:
            raise split_not_here("decomposition", "the PCA ops device table on the CPU column")
        if seam == SEAM_DECOMP_PCA_OPS_ENTRY:
            split_put_result(result, _code_of(pca_ops_host_v1))
        else:
            var api = PCA_OPS_HOST_API.get_or_create_ptr()
            split_put_result(result, Int(api[].entries.unsafe_ptr()))
        return True
    else:
        if device == 0:
            raise split_not_here("decomposition", "the PCA ops host table on a GPU column")
        if seam == SEAM_DECOMP_PCA_OPS_ENTRY:
            split_put_result(result, _code_of(pca_ops_device_v1))
        else:
            var api = PCA_OPS_DEVICE_API.get_or_create_ptr()
            split_put_result(result, Int(api[].entries.unsafe_ptr()))
        return True
