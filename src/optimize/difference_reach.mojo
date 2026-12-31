# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""HOW FAR A POINT OF A DIFFERENCE OF TWO EXACT GRADIENTS LIES FROM ITS MIDDLE (lane w1325): the one rule of the families whose
second derivatives are such differences, because a replay or a guide answers a gradient and no Hessian (odr/adjoint_cells.mojo,
control/asked_cells.mojo, vi/adjoint_cells.mojo and scale_cells.mojo, manifoldopt/solve_cells.mojo).

  the reach      share max(1, |x|)            along one number x
  along v        share max(1, |x|) / |v|      x the largest number of the point and v the largest of the direction

`share` is the family's: it weighs the rounding of its gradients (the word a replay answers in, how many digits the family's own
arithmetic keeps) against the third derivative left out. W is the word: float32, or DType.uint64 for binary64 in 64-bit words.
Inlined cells: no launch, no allocation, no state."""
from core.width_words import uabs, ule, unum, uover, utimes


@always_inline
def difference_reach[W: DType](share: Scalar[W], x: Scalar[W]) -> Scalar[W]:
    """share max(1, |x|); no number where x is none."""
    var size = uabs[W](x)
    return utimes[W](share, unum[W, 1.0]() if ule[W](size, unum[W, 1.0]()) else size)


@always_inline
def difference_reach_along[W: DType](share: Scalar[W], x: Scalar[W], v: Scalar[W]) -> Scalar[W]:
    """share max(1, |x|) / v, v the largest size of the direction, above 0."""
    return uover[W](difference_reach[W](share, x), v)
