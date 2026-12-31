# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WORDS OF ONE CALL of the numerical derivatives, a leaf: the ints (`DQ_*`, int32), the numbers (`PR_*`, a float64's bits a word)
and a unit's workspace (`DQ_AT_*`, 64-bit words), laid out once a call by differentiate/admit.mojo and read by every body.

A UNIT is one device thread, or a turn of a host task. It moves some of the program's inputs along the stencil and follows every value it
answers for until each has stopped:

  DK_ELEMENTS   derivative: unit e is element e of the answer: x moves, one value is followed (the program's value number `pick`)
  DK_WHOLE      derivative(preserve_shape=True) of a program that takes all of x: one unit moves every element of x at once, each by its
                own step, and follows a value for each
  DK_JACOBIAN   jacobian: unit j B + b moves variable j of point b and follows every value of the program
  DK_HESSIAN    hessian: unit p B + b is the pair p of variables i >= j of point b

An array read along the answer's axes has a row of strides (`DQ_ROWS`), 0 along an axis it does not have."""

comptime PW = MutPointer[UInt64, MutAnyOrigin]
comptime PF = MutPointer[Float32, MutAnyOrigin]
comptime PI = MutPointer[Int32, MutAnyOrigin]
comptime PB = MutPointer[UInt8, MutAnyOrigin]

comptime DK_ELEMENTS = 0
comptime DK_WHOLE = 1
comptime DK_JACOBIAN = 2
comptime DK_HESSIAN = 3

# ---- the ints
comptime DQ_KIND = 0
comptime DQ_D = 1          # the program's inputs, in numbers: x's, then args'
comptime DQ_M = 2          # those that are x's
comptime DQ_MOVED = 3      # the inputs a unit moves
comptime DQ_OUT = 4        # the values a unit follows
comptime DQ_POINTS = 5     # B, the points of a Jacobian or a Hessian; the elements of DK_ELEMENTS; 1 of DK_WHOLE
comptime DQ_SLOTS = 6      # the words of one evaluation
comptime DQ_HALF = 7       # half the order
comptime DQ_MAXITER = 8
comptime DQ_COUNT = 9      # the numbers of the answer
comptime DQ_PAIRS = 10     # the directions summed over in a gradient: 1, the variables, or the pairs of them
comptime DQ_PLAN = 11      # where in the numbers the program's plan lies
comptime DQ_TABLE = 12     # the steps' fractions
comptime DQ_CENTRAL = 13   # the central weights
comptime DQ_SIDED = 14     # the one-sided weights
comptime DQ_AXES = 15      # the axes of DQ_SHAPE
comptime DQ_GIVES_X = 16   # the answer holds x too
comptime DQ_X_WORDS = 17   # x's numbers
comptime DQ_ARG_STEP = 18  # DK_ELEMENTS: the numbers of one array of args
comptime DQ_ARGS = 19      # args' numbers
comptime DQ_UNITS = 20
comptime DQ_AT_BASE = 21   # the inputs where they stand (DQ_D words)
comptime DQ_AT_STEP = 22   # each moved input's first step
comptime DQ_AT_SIDE = 23   # and SIDE_*
comptime DQ_AT_RING = 24   # the last 2 DQ_HALF values of each value followed
comptime DQ_AT_MIDDLE = 25 # its value at x, where a one-sided stencil reads it
comptime DQ_AT_DF = 26
comptime DQ_AT_ERROR = 27
comptime DQ_AT_MARK = 28   # MARK_*
comptime DQ_AT_NIT = 29
comptime DQ_AT_NFEV = 30
comptime DQ_AT_OUTER = 31  # DK_HESSIAN: the ring of the outer stencil
comptime DQ_WORDS = 32     # a unit's workspace
comptime DQ_SHAPE = 33     # eight extents
comptime DQ_ROWS = 41      # eight strides a row
comptime ROW_X = 0
comptime ROW_STEP = 1
comptime ROW_SIDE = 2
comptime ROW_PICK = 3
comptime ROW_ARGS = 4
comptime DQ_MOST_AXES = 8
comptime DQ_LEN = DQ_ROWS + 5 * DQ_MOST_AXES

# ---- the numbers
comptime PR_ATOL = 0
comptime PR_RTOL = 1
comptime PR_INNER = 2      # rtol of the inner derivative of a Hessian
comptime PR_AGREE_ATOL = 3
comptime PR_AGREE_RTOL = 4
comptime PR_HEAD = 5

# ---- where a moved input's stencil lies
comptime SIDE_CENTRAL = 0
comptime SIDE_RIGHT = 1
comptime SIDE_LEFT = 2

# ---- how a value stands
comptime MARK_CONVERGED = 0
comptime MARK_RUNNING = 1
comptime MARK_WORSE = 2    # status -1
comptime MARK_LIMIT = 3    # status -2
comptime MARK_BROKEN = 4   # status -3

#: the terms one thread adds up of a gradient's sum
comptime DQ_RUN = 256


@always_inline
def dq(spec: PI, w: Int) -> Int:
    return Int(spec[unsafe_offset=w])


@always_inline
def dq_place(spec: PI, row: Int, e: Int) -> Int:
    """Where element e of the answer's grid lies in the array of a row of strides."""
    var at = 0
    var rest = e
    var axis = dq(spec, DQ_AXES) - 1
    while axis >= 0:  # the axes, the last first
        var extent = dq(spec, DQ_SHAPE + axis)
        var up = rest // extent
        at += (rest - up * extent) * dq(spec, DQ_ROWS + row * DQ_MOST_AXES + axis)
        rest = up
        axis -= 1
    return at


@always_inline
def dq_spread(spec: PI, row: Int, own: Int, f: Int) -> Int:
    """The f-th element of the grid that reads number `own` of the array of a row: the axes the array has are fixed by
    `own`, the others counted by f."""
    var e = 0
    var step = 1
    var fixed = own
    var free = f
    var axis = dq(spec, DQ_AXES) - 1
    while axis >= 0:  # the axes, the last first
        var extent = dq(spec, DQ_SHAPE + axis)
        if dq(spec, DQ_ROWS + row * DQ_MOST_AXES + axis) != 0:
            var up = fixed // extent
            e += (fixed - up * extent) * step
            fixed = up
        else:
            var up = free // extent
            e += (free - up * extent) * step
            free = up
        step *= extent
        axis -= 1
    return e


@always_inline
def dq_pair(m: Int, p: Int, mut i: Int, mut j: Int):
    """Pair p of the variables i >= j: j = 0 with every i, then j = 1 with i = 1 .., and so on."""
    var rest = p
    j = 0
    while rest >= m - j:  # small-loop(the variables)
        rest -= m - j
        j += 1
    i = j + rest


def dq_layout(mut p: List[Int], tangent: Bool):
    """The workspace of a unit (once a call). `tangent`: an evaluation sweeps the values' tangents too."""
    var ring = 2 * p[DQ_HALF]
    var at = p[DQ_SLOTS] * (2 if tangent else 1)
    p[DQ_AT_BASE] = at
    at += p[DQ_D]
    p[DQ_AT_STEP] = at
    at += p[DQ_MOVED]
    p[DQ_AT_SIDE] = at
    at += p[DQ_MOVED]
    p[DQ_AT_RING] = at
    at += p[DQ_OUT] * ring
    p[DQ_AT_MIDDLE] = at
    at += p[DQ_OUT]
    p[DQ_AT_DF] = at
    at += p[DQ_OUT]
    p[DQ_AT_ERROR] = at
    at += p[DQ_OUT]
    p[DQ_AT_MARK] = at
    at += p[DQ_OUT]
    p[DQ_AT_NIT] = at
    at += p[DQ_OUT]
    p[DQ_AT_NFEV] = at
    at += p[DQ_OUT]
    p[DQ_AT_OUTER] = at
    at += ring if p[DQ_KIND] == DK_HESSIAN else 0
    p[DQ_WORDS] = at
