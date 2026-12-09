# SPDX-License-Identifier: Apache-2.0
"""core/seam_nn_optim.mojo IN A SPLIT BUILD (lane split-build round 2; staged over it by tools/ops/capi_split.py): the
call through the neural unit's entry (SEAM_OPTIM_DEVICE_SET). Once per NN_OPTIM construction. Imports no neural module."""
from core.split_unit import split_unit_seam, SEAM_OPTIM_DEVICE_SET
from core.split_unit_map import SPLIT_UNIT_NNSESSION


def seam_optim_device_set(state: Int, word: String, schedule_handle: Int) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints: List[Int] = [state, schedule_handle]
    _ = split_unit_seam(SPLIT_UNIT_NNSESSION, SEAM_OPTIM_DEVICE_SET, addresses, ints^)
    _ = word
