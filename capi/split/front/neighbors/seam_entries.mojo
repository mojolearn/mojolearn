# SPDX-License-Identifier: Apache-2.0
"""neighbors/seam_entries.mojo IN A SPLIT BUILD (sub-lane split-stack-nbr, round 3, 2026-12-08; staged over it by
tools/ops/capi_split.py, overlay "neighbors/seam_entries.mojo"): the same names, each entry's code address asked of
the nbr stack unit (capi/split/unit_nbr.mojo answers SEAM_NBR_ENTRY with the address of its own compiled entry).
Once per route or function plan (the single form's note); the unit is opened at its first use and kept, then each
question is one acquire load and one indirect call. The entries the rows store point into the nbr unit's code,
which is never closed. Imports no neighbor-search module."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.split_unit import split_unit_seam
from core.split_unit_map import SPLIT_UNIT_NBR
from neighbors.seam_ids import (
    SEAM_NBR_ENTRY, SEAM_NBR_OPS_PUBLISHER,
    NBR_TABLE_XN_HOST, NBR_TABLE_XN_DEVICE, NBR_TABLE_ANN_HOST, NBR_TABLE_ANN_DEVICE,
    NBR_TABLE_NB_HOST, NBR_TABLE_NB_DEVICE, NBR_TABLE_IVF_HOST, NBR_TABLE_IVF_DEVICE,
)


def _nbr_entry(table: Int) raises -> NativeDescriptorCall:
    """The nbr unit's entry `table` as a thin C function (core/split_unit.mojo `_entry_of`'s form)."""
    var addresses = List[Int]()
    var ints: List[Int] = [table]
    var word = split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_ENTRY, addresses, ints^)
    if word == 0:
        raise Error("RuntimeError: mojolearn core: the nbr unit has no entry table " + String(table))
    var entry = UnsafePointer(to=word).bitcast[NativeDescriptorCall]()[]
    _ = word
    return entry


def nbr_xn_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_XN_HOST)


def nbr_xn_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_XN_DEVICE)


def nbr_ann_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_ANN_HOST)


def nbr_ann_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_ANN_DEVICE)


def nbr_neighbors_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_NB_HOST)


def nbr_neighbors_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_NB_DEVICE)


def nbr_ivf_host_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_IVF_HOST)


def nbr_ivf_device_entry() raises -> NativeDescriptorCall:
    return _nbr_entry(NBR_TABLE_IVF_DEVICE)


def nbr_neighbors_host_publisher() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [0]
    return split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_OPS_PUBLISHER, addresses, ints^)


def nbr_neighbors_device_publisher() raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [1]
    return split_unit_seam(SPLIT_UNIT_NBR, SEAM_NBR_OPS_PUBLISHER, addresses, ints^)
