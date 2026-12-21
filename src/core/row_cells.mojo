# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Row and cell bodies that more than one family's kernels compute with the
same words (lane fx-dup-next, 2026-11-19). One body each; the families'
kernels, item functions and launches stay where they are and call it.

- TOMBSTONE-NOTE (lane w530-t5, 2026-12-20): `softmax_row_from_max_f32` (the
  float32 softmax of one row given its maximum, the sum serial ascending) is
  gone: its callers call core/lse_line.mojo `lse_softmax_from_max`, the one
  body of softmax, log-softmax and log-sum-exp that the public
  `special.softmax` shares (the sum in the fold32 order: bits change on every
  column together). Code recoverable at 5027208c0e.
- `sqdist_diff_cell`: the squared euclidean distance of two rows by
  difference, features ascending, one fused multiply-add per term. It was
  written twice (`x_neighbors/items.mojo::sqdist_item`,
  `x_decomp/cells.mojo::sqdist_cell`). `x_cluster/bodies.mojo::sq_dist_rows`
  is NOT this body: its product is rounded before the add, so its words
  differ.

`@always_inline` bodies, called from kernels and from the host columns'
item loops: no launch, no allocation. No bit moves: every flush of the
replaced statements is here.
"""
from checks.numerics import ftz, identical_mul_add


@always_inline
def sqdist_diff_cell(
    a: MutPointer[Float32, MutAnyOrigin], b: MutPointer[Float32, MutAnyOrigin], i: Int, j: Int, d: Int,
) -> Float32:
    """`||a_i - b_j||^2` over `d` features, ascending: `t = a - b` on flushed
    operands, flushed; `acc = fma(t, t, acc)`, flushed."""
    var acc = Float32(0)
    for p in range(d):
        var t = ftz(ftz(a.unsafe_load(i * d + p)) - ftz(b.unsafe_load(j * d + p)))
        acc = ftz(identical_mul_add(t, t, acc))
    return acc
