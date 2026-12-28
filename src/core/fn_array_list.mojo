# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN ARRAY LIST OF A FUNCTION'S REQUEST, READ ONCE (lane w785): the typed form of the table core/function_call.mojo lends for
an unnamed list whose items are of any rank (THE ARRAY LIST): the item count, then four words an item: its address, its
columns, its dtype and the address of its shape block (the rank, then the extents). A module of its own beside
core/fn_entry_kit.mojo, whose `FnArray` an item is, so that the families without such a list are not compiled again for it.

The two addresses the table is made of become pointers here and nowhere else. Once per call; no state."""
from core.fn_entry_kit import FnArray, FnIntPtr


def fn_array_list(table: Int) -> List[FnArray]:
    """The items of the list whose table is at the address `table`, in the caller's order; none for 0 (not given)."""
    var items = List[FnArray]()
    if table == 0:
        return items^
    var words = FnIntPtr(unsafe_from_address=table)
    for k in range(words[unsafe_offset=0]):  # small-loop(the list's arrays)
        var block = FnIntPtr(unsafe_from_address=words[unsafe_offset=4 * k + 4])
        var dims = List[Int](capacity=block[unsafe_offset=0])
        for e in range(block[unsafe_offset=0]):  # small-loop(the axes: at most 8)
            dims.append(block[unsafe_offset=1 + e])
        items.append(FnArray(words[unsafe_offset=4 * k + 1], words[unsafe_offset=4 * k + 3], dims^))
    return items^
