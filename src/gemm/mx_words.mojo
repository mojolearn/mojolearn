# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BLOCK-SCALED FORMATS' WORDS (audit w965a, 2026-12-27; moved unchanged out of gemm/mx_cells.mojo, whose note defines
them): the element formats, the block and how many bytes a row of elements takes. What a module needs that stores or sizes
packed tensors and converts none (training/byte_lm_packed.mojo), so an edit of a conversion does not rebuild it. A LEAF:
no import, no state."""

comptime MX_E4M3 = 0
comptime MX_E5M2 = 1
comptime MX_E2M1 = 2
#: IEEE 754 binary16, a tensor-scaled element only (3 is gemm/operand_cells.mojo FP8_F32, float32 words); lane w970
comptime MX_F16 = 4

#: elements a block (Table 1)
comptime MX_BLOCK = 32
#: a request's largest element count, the host entries' bound (a kernel counts in Int32)
comptime MX_MAX_COUNT = 1073741824


@always_inline
def mx_blocks(cols: Int) -> Int:
    """The blocks, and the scale bytes, of a row of `cols` elements."""
    return (cols + MX_BLOCK - 1) // MX_BLOCK


@always_inline
def mx_code_bytes(element: Int, cols: Int) -> Int:
    """The code bytes of a row of `cols` elements."""
    return (cols + 1) // 2 if element == MX_E2M1 else cols
