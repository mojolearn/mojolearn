# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""core/seam_dists.mojo IN A SPLIT BUILD (lane w822, 2026-12-24; staged over it by tools/ops/capi_split.py): the same names,
each entry's code address asked of the unit that holds the range of the summaries (core/seam_ids_tails.mojo SEAM_LAW_ENTRY) at
its first use on this section and kept (core/split_law_entries.mojo): afterwards one acquire load. Imports none of the loops."""
from core.native_descriptor_abi import NativeDescriptorCall
from core.seam_ids_prep import prep_entry_of
from core.seam_ids_tails import LAW_ENTRY_SUMMARY_DEVICE, LAW_ENTRY_SUMMARY_HOST, SEAM_LAW_ENTRY
from core.split_law_entries import law_entry_keep, law_entry_kept
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_DISTS, SPLIT_UNIT_DISTSLAST, SPLIT_UNIT_DISTSMORE

#: the laws unit's own method loops leave out the summaries' two quantile methods, which no step of an object names
#: (core/seam_dists.mojo)
comptime OBJECT_LOOPS_DRAW = False


def _ask(unit: Int, which: Int) raises -> Int:
    var addresses = List[Int]()
    var ints: List[Int] = [which]
    return split_unit_seam(unit, SEAM_LAW_ENTRY, addresses, ints^)


def _entry(range_: Int, which: Int) raises -> NativeDescriptorCall:
    var address = law_entry_kept(range_, which)
    if address == 0:
        if range_ == 0:
            address = _ask(SPLIT_UNIT_DISTS, which)
        elif range_ == 1:
            address = _ask(SPLIT_UNIT_DISTSMORE, which)
        else:
            address = _ask(SPLIT_UNIT_DISTSLAST, which)
        law_entry_keep(range_, which, address)
    return prep_entry_of(address)


def seam_dist_summary_host(which: Int) raises -> NativeDescriptorCall:
    return _entry(which, LAW_ENTRY_SUMMARY_HOST)


def seam_dist_summary_device(which: Int) raises -> NativeDescriptorCall:
    return _entry(which, LAW_ENTRY_SUMMARY_DEVICE)
