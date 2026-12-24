# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_law_objects.mojo IN A SPLIT BUILD (lane w822, 2026-12-24; staged over it by tools/ops/capi_split.py): the same
names, the entry's code address asked of the laws unit (core/seam_ids_tails.mojo SEAM_LAW_ENTRY; capi/split/unit_laws.mojo).
Once per function per process: its plan keeps the pointer, and a unit is never closed. Imports none of the objects' loops."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_prep import prep_entry_of
from core.seam_ids_tails import LAW_ENTRY_OBJECTS_DEVICE, LAW_ENTRY_OBJECTS_HOST, SEAM_LAW_ENTRY
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LAWS


def _entry(which: Int) raises -> NativeDescriptorCall:
    var addresses = List[Int]()
    var ints: List[Int] = [which]
    var address = split_unit_seam(SPLIT_UNIT_LAWS, SEAM_LAW_ENTRY, addresses, ints^)
    if address == 0:
        raise Error("RuntimeError: mojolearn core: the laws unit answered no entry " + String(which))
    return prep_entry_of(address)


def seam_law_objects_host() raises -> NativeDescriptorCall:
    return _entry(LAW_ENTRY_OBJECTS_HOST)


def seam_law_objects_device() raises -> NativeDescriptorCall:
    return _entry(LAW_ENTRY_OBJECTS_DEVICE)
