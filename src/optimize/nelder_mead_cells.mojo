# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NELDER AND MEAD'S METHOD, ITS ARITHMETIC AND ITS DECISIONS (lane w774, 2026-12-23), scipy.optimize's
`_minimize_neldermead`: the one body of the two loops that run it, each with its own storage and its own way to evaluate.

  optimize/min_body.mojo `_opt_nelder_mead`     float32, the objective evaluated in the same thread, one point after another
  x_prep/stats_search_step.mojo `sf_search_step_unit`   float64 words, the points of an iteration evaluated together over the blocks
                                                of a sample (scipy.stats.<distribution>.fit)

The word type is a parameter: float32 (checks/numerics.mojo's pinned operations) or a float64 word (core/d64_words.mojo). No
state, no pointer, no allocation: values in, values out, inlined into both loops."""
from checks.numerics import _nd_add, _nd_mul, _nd_sub
from core.d64_words import D64, dadd, dle, dlt, dmul, dsub

#: what the reflected point's value asks for: a point twice as far, itself, a point half as far, a point half way in
comptime NM_EXPAND = 0
comptime NM_REFLECT = 1
comptime NM_OUTSIDE = 2
comptime NM_INSIDE = 3


@always_inline
def _less[DT: DType](a: Scalar[DT], b: Scalar[DT]) -> Bool:
    comptime if DT == DType.uint64:
        return dlt(rebind[D64](a), rebind[D64](b))
    else:
        return rebind[Float32](a) < rebind[Float32](b)


@always_inline
def _at_most[DT: DType](a: Scalar[DT], b: Scalar[DT]) -> Bool:
    comptime if DT == DType.uint64:
        return dle(rebind[D64](a), rebind[D64](b))
    else:
        return rebind[Float32](a) <= rebind[Float32](b)


@always_inline
def nm_point[DT: DType](a: Scalar[DT], centre: Scalar[DT], c: Scalar[DT], last: Scalar[DT]) -> Scalar[DT]:
    """One coordinate of a trial point, a centre - c last: two products, one subtraction."""
    comptime if DT == DType.uint64:
        return rebind[Scalar[DT]](dsub(dmul(rebind[D64](a), rebind[D64](centre)), dmul(rebind[D64](c), rebind[D64](last))))
    else:
        return rebind[Scalar[DT]](_nd_sub(_nd_mul(rebind[Float32](a), rebind[Float32](centre)),
                                          _nd_mul(rebind[Float32](c), rebind[Float32](last))))


@always_inline
def nm_shrunk[DT: DType](best: Scalar[DT], v: Scalar[DT], sigma: Scalar[DT]) -> Scalar[DT]:
    """One coordinate of a vertex moved to the best one: best + sigma (v - best)."""
    comptime if DT == DType.uint64:
        return rebind[Scalar[DT]](dadd(rebind[D64](best), dmul(rebind[D64](sigma), dsub(rebind[D64](v), rebind[D64](best)))))
    else:
        return rebind[Scalar[DT]](_nd_add(rebind[Float32](best),
                                          _nd_mul(rebind[Float32](sigma), _nd_sub(rebind[Float32](v), rebind[Float32](best)))))


@always_inline
def nm_asks[DT: DType](reflected: Scalar[DT], best: Scalar[DT], next_worst: Scalar[DT], worst: Scalar[DT]) -> Int:
    """What the reflected point's value asks for (NM_*), of the simplex's smallest, last but one and largest values."""
    if _less(reflected, best):
        return NM_EXPAND
    if _less(reflected, next_worst):
        return NM_REFLECT
    return NM_OUTSIDE if _less(reflected, worst) else NM_INSIDE


@always_inline
def nm_takes[DT: DType](asked: Int, second: Scalar[DT], reflected: Scalar[DT], worst: Scalar[DT]) -> Bool:
    """The second point (`asked`: NM_EXPAND, NM_OUTSIDE or NM_INSIDE) takes the worst vertex's place: an expansion below the
    reflected point, an outside contraction at or below it, an inside one below the worst vertex. No: the reflected point
    after an expansion, else the simplex shrinks."""
    if asked == NM_OUTSIDE:
        return _at_most(second, reflected)
    return _less(second, reflected if asked == NM_EXPAND else worst)
