# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AXES OF scipy.stats' SAMPLES (audit w742a, 2026-12-23; moved unchanged out of
x_prep/stats_measures_entry.mojo, whose `_axis_set` is `_axes_named` and `_axes_reduced` over its request's words, so
that x_prep/scorecard_table.mojo's two-sample Kolmogorov-Smirnov plan reads them too): SciPy's `_axis_nan_policy` decorator as shapes. The samples are aligned to one rank and broadcast apart from the
reduced axes; `_Plan` is one operand's target, `_desc` the strides that read the operand as d lines of n values or as
an n x d matrix. A leaf: no import, no array element read. Once per call; every loop is over an array's axes."""


def _count(dims: List[Int]) -> Int:
    var total = 1
    for k in range(len(dims)):  # small-loop(the array's axes: at most 8)
        total *= dims[k]
    return total


def _axes_named(values: List[Float64]) raises -> List[Int]:
    """The axes of a tuple value; a non-integer element is refused in the decorator's words."""
    var named = List[Int]()
    for i in range(len(values)):  # small-loop(the axes named: at most a handful)
        var v = values[i]
        if Float64(Int(v)) != v:
            raise Error("ValueError: `axis` must be an integer, a tuple of integers, or `None`.")
        named.append(Int(v))
    return named^


def _axes_reduced(named: List[Int], rank: Int) raises -> List[Bool]:
    """The named axes of a rank-`rank` target, a negative one counted from the end, with the decorator's refusals (an
    axis out of range, an axis named twice)."""
    var red = List[Bool](length=rank, fill=False)
    for i in range(len(named)):  # small-loop(the axes named)
        var ax = named[i]
        var k = ax + rank if ax < 0 else ax
        if k < 0 or k >= rank:
            raise Error("ValueError: `axis` is out of bounds for array of dimension " + String(rank))
        if red[k]:
            raise Error("ValueError: `axis` must contain only distinct elements")
        red[k] = True
    return red^


def _aligned(dims: List[Int], rank: Int) -> List[Int]:
    """`dims` with ones prepended to `rank` axes (numpy's broadcasting alignment)."""
    var out = List[Int]()
    for _ in range(rank - len(dims)):  # small-loop(the axes)
        out.append(1)
    for k in range(len(dims)):  # small-loop(the axes)
        out.append(dims[k])
    return out^


def _broadcast(shapes: List[List[Int]], red: List[Bool], who: String) raises -> List[Int]:
    """numpy's broadcast of shapes already aligned to one rank, the reduced axes left out (each shape keeps its own
    extent there); SciPy's words for shapes that do not broadcast."""
    var rank = len(shapes[0])
    var out = List[Int](length=rank, fill=1)
    for k in range(rank):  # small-loop(the axes)
        if red[k]:
            continue
        var e = 1
        for j in range(len(shapes)):  # small-loop(the operands)
            var ej = shapes[j][k]
            if ej != 1:
                if e != 1 and e != ej:
                    raise Error("ValueError: " + who)
                e = ej
        # an empty extent wins (numpy: an axis of 0 broadcast against 1 is 0)
        for j in range(len(shapes)):  # small-loop(the operands)
            if shapes[j][k] == 0:
                e = 0
        out[k] = e
    return out^


@fieldwise_init
struct _Plan(Copyable, Movable):
    """One operand's target: its extents after broadcasting (`tgt`, the operand's own extents on the reduced axes),
    the reduced axes, d kept and n reduced elements, and the answer's shape without and with keepdims."""
    var tgt: List[Int]
    var red: List[Bool]
    var d: Int
    var n: Int
    var shape: List[Int]
    var keep_shape: List[Int]


def _plan_of(tgt: List[Int], red: List[Bool], none_rank: Int) -> _Plan:
    """The plan of a target; `none_rank` >= 0 marks axis=None (the flattened arrays: a scalar answer, `none_rank`
    ones with keepdims)."""
    var d = 1
    var n = 1
    var shape = List[Int]()
    var keep = List[Int]()
    for k in range(len(tgt)):  # small-loop(the axes)
        if red[k]:
            n *= tgt[k]
            keep.append(1)
        else:
            d *= tgt[k]
            shape.append(tgt[k])
            keep.append(tgt[k])
    if none_rank >= 0:
        keep = List[Int](length=none_rank, fill=1)
    return _Plan(tgt.copy(), red.copy(), d, n, shape^, keep^)


def _src_strides(src: List[Int], rank: Int) -> List[Int]:
    """The C-order strides of `src` aligned to `rank` target axes (0 on a prepended axis)."""
    var st = List[Int](length=rank, fill=0)
    var acc = 1
    var rs = len(src)
    for kk in range(rs):  # small-loop(the axes)
        var k = rs - 1 - kk
        st[rank - rs + k] = acc
        acc *= src[k]
    return st^


def _desc(src: List[Int], pl: _Plan, lines: Bool, mut identity: Bool) -> List[Int]:
    """SP_ORDER_GATHER's descriptor reading operand `src` (its own extents, aligned to the target) as the planned array:
    the kept axes then the reduced ones (`lines`) or the reduced axes then the kept ones (Z), each in its axis order,
    every target extent read with the source's stride (0 where the source holds one value: broadcast). `identity`: the
    source is already laid out so (no gather needed)."""
    var rank = len(pl.tgt)
    # a flattened plan (axis=None) reads the operand as one line of its elements
    var s = src.copy()
    if len(s) > rank:
        s = [_count(src)]
    var st = _src_strides(s, rank)
    var al = _aligned(s, rank)
    var order = List[Int]()
    for pass_ in range(2):  # small-loop(the two groups of axes)
        var want_red = (pass_ == 1) if lines else (pass_ == 0)
        for k in range(rank):  # small-loop(the axes)
            if pl.red[k] == want_red:
                order.append(k)
    var desc: List[Int] = [rank]
    var strides = List[Int]()
    for i in range(rank):  # small-loop(the axes)
        var k = order[i]
        desc.append(pl.tgt[k])
        strides.append(0 if (al[k] == 1 and pl.tgt[k] != 1) else st[k])
    identity = True
    var acc = 1
    for ii in range(rank):  # small-loop(the axes)
        var i = rank - 1 - ii
        var e = desc[1 + i]
        if e != 1 and strides[i] != acc:
            identity = False
        acc *= e
    for i in range(rank):  # small-loop(the axes)
        desc.append(strides[i])
    return desc^
