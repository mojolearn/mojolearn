# SPDX-License-Identifier: Apache-2.0
"""gaussian_process/seam_prob.mojo IN A SPLIT BUILD (lane untangle-classical, 2026-12-09; staged over it by
tools/ops/capi_split.py, overlay "gaussian_process/seam_prob.mojo"): the same name, the GP device table's code address
asked of the prob unit (capi/split/unit_prob.mojo answers SEAM_PROB_GP_DEVICE_TABLE with the address of its own
compiled table). Once per Cholesky route or route-word fill (the single form's note); the unit is opened at its first
use and kept. The entry the rows store points into the prob unit's code, which is never closed. Imports no GP
module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_PROB
from core.seam_ids_prob import SEAM_PROB_GP_DEVICE_TABLE


def prob_gp_device_table() raises -> NativeDescriptorCall:
    """The prob unit's `gp_native_v1[GPDeviceKernels]` as a thin C function (core/split_unit.mojo `_entry_of`'s
    form)."""
    var addresses = List[Int]()
    var ints = List[Int]()
    var word = split_unit_seam(SPLIT_UNIT_PROB, SEAM_PROB_GP_DEVICE_TABLE, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the prob unit has no GP device table on this column")
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry
