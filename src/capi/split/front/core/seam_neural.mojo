# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_neural.mojo IN A SPLIT BUILD (lane split-build round 2, 2026-12-08; staged over it by
tools/ops/capi_split.py): the same names, each call made through the neural unit's entry (core/split_unit.mojo
SPLIT_OP_SEAM; capi/split/unit_neural.mojo answers with the direct call). Once per construction, save or load (the
single form's note); the unit is opened at its first use and kept, then each call is one acquire load and one
indirect call. Imports no neural module."""
from core.archive_member_common import ArchiveLoad
from core.device_route import DeviceRoute
from core.member_schema_types import SchemaValue
from core.split_unit import (
    split_unit_seam, SEAM_SCVI_SETTINGS, SEAM_SCVI_DEVICE_SET, SEAM_SCVI_FILE_BYTES, SEAM_SCVI_ARCHIVE_LOAD,
    SEAM_SEQUENTIAL_MODEL_BYTES,
)
from core.split_unit_names import SPLIT_UNIT_NNSCVI, SPLIT_UNIT_NNLAYER


def seam_scvi_publish_late() raises:
    """Nothing here: the neural unit publishes NnScvi's member entry at its HELLO, before any route or load of it."""
    pass


def seam_scvi_settings(state: Int, mut keys: List[String], mut values: List[SchemaValue]) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=keys)), Int(UnsafePointer(to=values))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVI, SEAM_SCVI_SETTINGS, addresses, ints^)
    _ = keys
    _ = values


def seam_scvi_device_set(state: Int, device: String) raises:
    var addresses: List[Int] = [Int(UnsafePointer(to=device))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVI, SEAM_SCVI_DEVICE_SET, addresses, ints^)
    _ = device


def seam_scvi_file_bytes(state: Int) raises -> List[UInt8]:
    var out = List[UInt8]()
    var addresses: List[Int] = [Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVI, SEAM_SCVI_FILE_BYTES, addresses, ints^)
    return out^


def seam_scvi_archive_load(bytes: Int, length: Int, family_block: Int) raises -> ArchiveLoad:
    var load = ArchiveLoad(String(""))
    var addresses: List[Int] = [Int(UnsafePointer(to=load))]
    var ints: List[Int] = [bytes, length, family_block]
    _ = split_unit_seam(SPLIT_UNIT_NNSCVI, SEAM_SCVI_ARCHIVE_LOAD, addresses, ints^)
    return load^


def seam_sequential_model_bytes(route: DeviceRoute, state: Int) raises -> List[UInt8]:
    var out = List[UInt8]()
    var addresses: List[Int] = [Int(UnsafePointer(to=route)), Int(UnsafePointer(to=out))]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_NNLAYER, SEAM_SEQUENTIAL_MODEL_BYTES, addresses, ints^)  # Sequential: the layers unit
    _ = route
    return out^
