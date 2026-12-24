# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_tails.mojo IN A SPLIT BUILD (lane w822, 2026-12-24; staged over it by tools/ops/capi_split.py): the same names,
each entry's code address asked of the unit that holds the range (core/seam_ids_tails.mojo SEAM_LAW_ENTRY) at its first use on
this section and kept (core/split_law_entries.mojo): afterwards one acquire load. The range is a compile-time parameter of the
asker, so no range is compared at run time. Imports none of the loops."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_prep import prep_entry_of
from core.seam_ids_tails import LAW_ENTRY_METHOD_DEVICE, LAW_ENTRY_METHOD_HOST, SEAM_LAW_ENTRY
from core.split_law_entries import law_entry_keep, law_entry_kept
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_TAILS, SPLIT_UNIT_TAILSLAST, SPLIT_UNIT_TAILSMORE


def _ask(unit: Int, which: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [which]
    return split_unit_seam(unit, SEAM_LAW_ENTRY, addresses, ints^)


def _entry[RANGE: Int](which: Int) raises -> NativeDescriptorCall:
    var address = law_entry_kept(RANGE, which)
    if address == 0:
        comptime if RANGE == 0:
            address = _ask(SPLIT_UNIT_TAILS, which)
        elif RANGE == 1:
            address = _ask(SPLIT_UNIT_TAILSMORE, which)
        else:
            address = _ask(SPLIT_UNIT_TAILSLAST, which)
        law_entry_keep(RANGE, which, address)
    return prep_entry_of(address)


def seam_dist_method_host[RANGE: Int]() raises -> NativeDescriptorCall:
    return _entry[RANGE](LAW_ENTRY_METHOD_HOST)


def seam_dist_method_device[RANGE: Int]() raises -> NativeDescriptorCall:
    return _entry[RANGE](LAW_ENTRY_METHOD_DEVICE)
