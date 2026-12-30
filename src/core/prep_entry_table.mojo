# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""One operation of a transport entry (core/transport_abi.mojo has the operations and layouts): the x_prep program
transport, or a family store that answers its numbering, through the entry a route holds (x_prep/seam_prep.mojo hands
out x_prep's)."""
from core.entry_table import EntryRef, entry_ref_call


def xp_transport_call(entry: EntryRef, operation: Int, addresses: List[Int], ints: List[Int]) raises -> Int:
    """One x_prep transport operation through the resolved entry: one
    indirect call. The caller keeps every addressed buffer alive until the
    call returns."""
    var result = entry_ref_call(entry, operation, Int(addresses.unsafe_ptr()), len(addresses),
                                Int(ints.unsafe_ptr()), len(ints), 0, 0)
    _ = addresses
    _ = ints
    return result
