# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PART OF A SQUARE MATRIX A FUNCTION READS (linalg.solve's and linalg.inv's assume_a; XD_PART_* of
x_decomp/descriptor_schema.mojo): which word of the matrix an entry of the part is. One body for the host's copy of a
part (x_decomp/fn_entry.mojo), the device's copy of one matrix (x_decomp/resident_lent.mojo) and both columns of a stack
(x_decomp/lu_stack.mojo). Integer compares only; no value is touched. No state."""
from x_decomp.descriptor_schema import (
    XD_PART_DIAGONAL, XD_PART_LOWER, XD_PART_SYM_LOWER, XD_PART_SYM_UPPER, XD_PART_UPPER,
)

#: the whole matrix, each entry its own word (no XD_PART_* word: a caller with one matrix makes no copy then)
comptime PART_WHOLE = -1


@always_inline
def part_source(part: Int, n: Int, i: Int, j: Int) -> Int:
    """The place, in the n x n row-major matrix, of the word that entry (i, j) of its part `part` is; -1 for a zero. What is
    no other part is the tridiagonal one."""
    if part == PART_WHOLE:
        return i * n + j
    if part == XD_PART_SYM_LOWER:
        return max(i, j) * n + min(i, j)
    if part == XD_PART_SYM_UPPER:
        return min(i, j) * n + max(i, j)
    var kept: Bool
    if part == XD_PART_LOWER:
        kept = j <= i
    elif part == XD_PART_UPPER:
        kept = j >= i
    elif part == XD_PART_DIAGONAL:
        kept = i == j
    else:
        kept = j - i <= 1 and i - j <= 1
    return i * n + j if kept else -1
