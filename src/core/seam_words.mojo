# SPDX-License-Identifier: Apache-2.0
"""READING A SEAM'S REQUEST IN A FAMILY MODULE (lane split-seams-b, 2026-12-08): the words and addresses of a
SPLIT_OP_SEAM request (core/split_unit.mojo: `split_int`'s rule), for the family modules that answer their own seams
(`<module>_answer(seam, aa, na, pp, np)`, called by a unit root's `_seam`). Kept apart from core/split_unit.mojo,
which imports the split build's generated map: these family modules are also compiled into the single library (their
direct calls), where that map does not exist. Once per seam call."""


@always_inline
def seam_word(span: Int, count: Int, at: Int) raises -> Int:
    """Request word `at` of an Int span (`count` words): core/split_unit.mojo `split_int`."""
    if at < 0 or at >= count:
        raise Error("RuntimeError: mojolearn core: a split unit request has " + String(count) + " words; word "
            + String(at) + " was read")
    return MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=span)[unsafe_offset=at]
