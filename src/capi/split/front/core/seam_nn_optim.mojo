# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_nn_optim.mojo IN A SPLIT BUILD (lane split-build round 2; staged over it by tools/ops/capi_split.py): the
calls through the neural session unit's entry (SEAM_OPTIM_DEVICE_SET; SEAM_SCHEDULE_CONFIG_DEVICE, lane core10). Once
per NN_OPTIM construction / per schedule from_config. Imports no neural module."""
from core.split_unit import split_unit_seam, SEAM_OPTIM_DEVICE_SET, SEAM_SCHEDULE_CONFIG_DEVICE
from core.split_unit_names import SPLIT_UNIT_NNSESSION
from core.member_schema_types import SchemaValue


def seam_optim_device_set(state: Int, word: String, schedule_handle: Int) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=word))]
    var ints: List[Int] = [state, schedule_handle]
    _ = split_unit_seam(SPLIT_UNIT_NNSESSION, SEAM_OPTIM_DEVICE_SET, addresses, ints^)
    _ = word


def seam_schedule_config_device_put(given_keys: List[String], given_values: List[SchemaValue], mut keys: List[String],
                                    mut values: List[SchemaValue]) raises:
    """addresses: the from_config call's keys, its values, the made record's keys, its values (the unit appends)."""
    var addresses: List[Int] = [
        Int(UnsafePointer(to=given_keys)), Int(UnsafePointer(to=given_values)), Int(UnsafePointer(to=keys)),
        Int(UnsafePointer(to=values)),
    ]
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_NNSESSION, SEAM_SCHEDULE_CONFIG_DEVICE, addresses, ints^)
    _ = given_keys
    _ = given_values
    _ = keys
    _ = values
