# SPDX-License-Identifier: Apache-2.0
"""x_prep/seam_prep.mojo IN A SPLIT BUILD (sub-lane split-stack-prep, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py for the front and every unit): the same names, each asking the prep unit
(capi/split/unit_prep.mojo, core/split_unit.mojo SPLIT_OP_SEAM) for the entry's C pointer, or for the one whole
answer. Imports no prep-stack operation, so no family unit and not the front compiles one.

COST (the single form's WHEN): one ask per route row, function plan, score call, Scaler route or Scrublet
construction: the unit's entry (one acquire load once the unit is open) and one indirect call with two small request
lists. The pointer it answers is kept in the caller's plan; every later call is the same indirect call as the single
library's, now into the prep unit's code.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_PREP
from x_prep.seam_prep_ids import (
    SEAM_PREP_ENTRY, SEAM_PREP_SCALER_DIRECT, SEAM_PREP_R2_VALUE, SEAM_PREP_R2_WEIGHTED_VALUE,
    SEAM_PREP_SCRUBLET_PUBLISH,
    PREP_ENTRY_XP_TRANSPORT_HOST, PREP_ENTRY_XP_TRANSPORT_DEVICE, PREP_ENTRY_METRICS_PROGRAM_HOST,
    PREP_ENTRY_METRICS_PROGRAM_DEVICE, PREP_ENTRY_METRICS_R2_HOST, PREP_ENTRY_METRICS_R2_DEVICE,
    PREP_ENTRY_METRICS_CLUSTER_HOST, PREP_ENTRY_METRICS_CLUSTER_DEVICE, PREP_ENTRY_SCORECARD_OPS_HOST,
    PREP_ENTRY_SCORECARD_OPS_DEVICE, PREP_ENTRY_SCALER_NATIVE_HOST, PREP_ENTRY_SCALER_NATIVE_DEVICE,
    PREP_ENTRY_PREP_PROGRAM_HOST, PREP_ENTRY_PREP_PROGRAM_DEVICE, PREP_ENTRY_PREP_MEMBER_STORE,
    prep_entry_of,
)


def _prep_entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` of the prep unit of this library's column (its address is the seam's result word)."""
    var addresses = List[Int]()
    var ints: List[Int] = [which]
    var address = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_ENTRY, addresses, ints^)
    if address == 0:
        raise Error("RuntimeError: mojolearn core: the prep unit answered no entry " + String(which))
    return prep_entry_of(address)


def seam_xp_transport_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_XP_TRANSPORT_HOST)


def seam_xp_transport_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_XP_TRANSPORT_DEVICE)


def seam_scorecard_ops_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCORECARD_OPS_HOST)


def seam_scorecard_ops_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCORECARD_OPS_DEVICE)


def seam_prep_program_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_PROGRAM_HOST)


def seam_prep_program_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_PROGRAM_DEVICE)


def seam_scrublet_ops_publish() raises:
    var addresses = List[Int]()
    var ints = List[Int]()
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCRUBLET_PUBLISH, addresses, ints^)


def seam_metrics_program_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_PROGRAM_HOST)


def seam_metrics_program_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_PROGRAM_DEVICE)


def seam_metrics_r2_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_R2_HOST)


def seam_metrics_r2_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_R2_DEVICE)


def seam_metrics_cluster_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_CLUSTER_HOST)


def seam_metrics_cluster_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_METRICS_CLUSTER_DEVICE)


def seam_metrics_r2_value(y_addr: Int, yh_addr: Int, n: Int) raises -> Float32:
    var value = Float32(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    var ints: List[Int] = [y_addr, yh_addr, n]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_R2_VALUE, addresses, ints^)
    _ = addresses
    return value


def seam_metrics_r2_weighted_value(y_addr: Int, yh_addr: Int, w_addr: Int, n: Int) raises -> Float32:
    var value = Float32(0.0)
    var addresses: List[Int] = [Int(UnsafePointer(to=value))]
    var ints: List[Int] = [y_addr, yh_addr, w_addr, n]
    _ = split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_R2_WEIGHTED_VALUE, addresses, ints^)
    _ = addresses
    return value


def seam_scaler_native_host() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_HOST)


def seam_scaler_native_device() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_SCALER_NATIVE_DEVICE)


def seam_scaler_host_direct() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [0]
    return split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCALER_DIRECT, addresses, ints^)


def seam_scaler_device_direct() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [1]
    return split_unit_seam(SPLIT_UNIT_PREP, SEAM_PREP_SCALER_DIRECT, addresses, ints^)


def seam_prep_member_store() raises -> NativeDescriptorCall:
    return _prep_entry(PREP_ENTRY_PREP_MEMBER_STORE)
