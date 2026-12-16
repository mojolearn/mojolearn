# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE NEIGHBOR STACK'S ENTRY TABLES, HANDED OUT (sub-lane split-stack-nbr, round 3, 2026-12-08). The route rows of
the families that use the neighbor search (core/member_route_rows_fam2b / fam2d / fam2e / fam2f / graph / p3nbr,
core/function_rows_f7) put these NativeDescriptorCall entries into a state's DeviceRoute or a function's companion
slots; every later call of the member goes through that pointer.

In the single library each function here is the entry itself, inlined (@always_inline: the same value the rows took
from the import before, no call added). A split build stages capi/split/front/neighbors/seam_entries.mojo over this
file: the same names, each asking the nbr stack unit (capi/split/unit_nbr.mojo) for the entry's address through
core/split_unit.mojo SPLIT_OP_SEAM, so a family unit compiles none of the neighbor search's tables and their kernels.

COST (Care): each is called once per route (a state's construction, a route question) or once per function plan, as
the rows already ran; the member's calls afterwards are the same indirect call through the same kind of pointer, now
into the nbr unit's code. Nothing per call, per row or per iteration.
"""
from core.native_descriptor_abi import NativeDescriptorCall
from x_neighbors.native_descriptor_host import xn_native_v1 as xn_native_host_v1
from x_neighbors.native_descriptor_device import xn_native_v1 as xn_native_device_v1
from x_ann.ops_entry_host import ann_ops_host_v1
from x_ann.ops_entry_device import ann_ops_device_v1
from neighbors.ops_entry_host import NEIGHBORS_OPS_HOST_API, neighbors_ops_host_v1
from neighbors.ops_entry_device import NEIGHBORS_OPS_DEVICE_API, neighbors_ops_device_v1
from ivf.ops_entry_host_build import ivf_ops_host_v1
from ivf.ops_entry_device import ivf_ops_device_v1
from svm.ocsvm_resident_api import OcResidentAPI
from x_neighbors.ocsvm_resident_native_device import OcDeviceResident


@always_inline
def nbr_xn_host_entry() raises -> NativeDescriptorCall:
    """x_neighbors/native_descriptor_host.mojo `xn_native_v1` (the CPU column's x_neighbors entry)."""
    return xn_native_host_v1


@always_inline
def nbr_xn_device_entry() raises -> NativeDescriptorCall:
    """x_neighbors/native_descriptor_device.mojo `xn_native_v1` (a GPU column's x_neighbors entry)."""
    return xn_native_device_v1


@always_inline
def nbr_ann_host_entry() raises -> NativeDescriptorCall:
    """x_ann/ops_entry_host.mojo `ann_ops_host_v1`."""
    return ann_ops_host_v1


@always_inline
def nbr_ann_device_entry() raises -> NativeDescriptorCall:
    """x_ann/ops_entry_device.mojo `ann_ops_device_v1`."""
    return ann_ops_device_v1


@always_inline
def nbr_neighbors_host_entry() raises -> NativeDescriptorCall:
    """neighbors/ops_entry_host.mojo `neighbors_ops_host_v1`."""
    return neighbors_ops_host_v1


@always_inline
def nbr_neighbors_device_entry() raises -> NativeDescriptorCall:
    """neighbors/ops_entry_device.mojo `neighbors_ops_device_v1`."""
    return neighbors_ops_device_v1


@always_inline
def nbr_ivf_host_entry() raises -> NativeDescriptorCall:
    """ivf/ops_entry_host_build.mojo `ivf_ops_host_v1`."""
    return ivf_ops_host_v1


@always_inline
def nbr_ivf_device_entry() raises -> NativeDescriptorCall:
    """ivf/ops_entry_device.mojo `ivf_ops_device_v1`."""
    return ivf_ops_device_v1


@always_inline
def nbr_oc_resident_device_entry() raises -> NativeDescriptorCall:
    """svm/ocsvm_resident_api.mojo `OcResidentAPI[OcDeviceResident].entry` (x_neighbors/ocsvm_resident_native_device.mojo:
    OneClassSVM's resident solve; a GPU column's XNeighbors OCSVM route names it only where OCSVM_CLS2_RES and the
    library's mode is `fast`: cluster/member_route_rows_fam2d.mojo `_device_slots`, once per route)."""
    return OcResidentAPI[OcDeviceResident].entry


@always_inline
def nbr_neighbors_host_publisher() raises -> Int:
    """The address of neighbors/ops_entry_host.mojo `NEIGHBORS_OPS_HOST_API`'s entry words (the publisher word of
    core/neighbors_entry_table.mojo `neighbors_ops_publish`; a named SharedSlot: one value per process)."""
    var api = NEIGHBORS_OPS_HOST_API.get_or_create_ptr()
    return Int(api[].entries.unsafe_ptr())


@always_inline
def nbr_neighbors_device_publisher() raises -> Int:
    """The address of neighbors/ops_entry_device.mojo `NEIGHBORS_OPS_DEVICE_API`'s entry words."""
    var api = NEIGHBORS_OPS_DEVICE_API.get_or_create_ptr()
    return Int(api[].entries.unsafe_ptr())
