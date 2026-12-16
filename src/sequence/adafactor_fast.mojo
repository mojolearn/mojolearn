# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The `fast` body of Adafactor's whole-tensor norm (sequence/adafactor.mojo `_sumsq_or_parts`): the ordered sum of
the strided partials `op_chunk_sumsq` wrote. Moved unchanged out of sequence/adafactor.mojo, which names it only
inside its `comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL` branch (False in every identical build and in a
fast-rows build, both of which compile the identical kernels). Imports only sequence/ops.mojo, never
sequence/adafactor.mojo."""
from sequence.ops import FP, add, ld


@always_inline
def _psum(p: FP, n: Int) -> Float32:
    """The partials p[0:n] added in order."""
    var s = Float32(0.0)
    for k in range(n):
        s = add(s, ld(p, k))
    return s
