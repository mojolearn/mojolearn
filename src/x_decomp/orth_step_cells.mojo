# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE STEP OF AN ORTHOGONAL BASIS: a vector less its part in the rows the basis has, taken off twice, its length, and the
unit vector as the basis' next row. The words of it, shared by the device's launches (x_decomp/orth_step_device.mojo) and
the host's tasks (x_decomp/orth_step_host.mojo). The Lanczos bidiagonalization of x_decomp/pca_randomized.mojo makes both of
its bases with it.

THE ORDER OF THE ARITHMETIC, THE SAME ON EVERY COLUMN. A sum over the vector's elements (a coefficient, the square of the
length) is made in three levels, each ascending from zero: OS_RUN elements a partial sum, one fused multiply-add each;
OS_RUN partial sums a group; the groups. An element takes the basis' rows ascending, one fused multiply-add each. Every
operand and result goes through `ftz`. A vector of at most OS_RUN^2 elements has one group, whose sum is then the total
whichever launch adds it up (0 + x is x: no sum that starts from zero is -0).

HOW ORTHOGONAL. This is classical Gram-Schmidt: every coefficient of a pass is taken of the same vector, which is what makes a
pass one product. Once, it loses orthogonality with the square of the basis' condition; it is taken TWICE, always. Let m be
the rows, u = 2^-24, and k the part of |v| that one pass leaves in the span by rounding: k = O(sqrt(m) c u), c the error of
one coefficient in u (at most 2 OS_RUN + the groups, a few in practice). The first pass leaves r1 with |Q r1| <= k |v|, the
second r2 with |Q r2| <= k |r1|, and |r1|^2 <= |r2|^2 + (k |v|)^2. A vector is kept only when |r2| > 2^-20 top = 16 u top
(THE LENGTH), and in the bidiagonalization |v|^2 is the sum of the squares of two of B's words, at most 2 top^2. So the unit
vector r2 / |r2| has a part in the span of at most k sqrt(1 + (sqrt(2) k / (16 u))^2): k itself, but for a factor below 1.4
while k <= 11 u. A third pass would gain nothing, and one pass alone would leave up to k |v| / |r2|, 2^20 k at the threshold.

THE LENGTH. The largest length so far, `level`, decides what a length is worth: at most OS_ATTAIN of the largest is what
rounding leaves of a vector inside the basis' span, and stands as an exact 0, whose vector is zero. A NaN stays one.

No launch, no allocation, no state."""
from checks.numerics import ftz, identical_mul_add
from x_decomp.cells import F32Ptr, add, mul
from x_decomp.qr_cells import div0, sqrt0

#: the elements of a partial sum, the partial sums of a group, and the threads of a block
comptime OS_RUN = 128
#: 2^-20, eight float32 roundings
comptime OS_ATTAIN = Float32(9.5367431640625e-07)


struct OrthStep(ImplicitlyCopyable, Movable):
    """What one step reads and writes."""
    var length: Int  # the vector's elements
    var taken: Int  # the basis' rows it is made orthogonal to, the first ones
    var row: Int  # the row it becomes
    var at: Int  # the state word its length is written to
    var level: Int  # the state word of the largest length so far, the next one's after it; -1: `opened`, none is written
    var opened: Float32  # that length as the host has it, where no step before wrote one; below 0: the state's

    def __init__(out self, length: Int, taken: Int, row: Int, at: Int, level: Int, opened: Float32):
        self.length = length
        self.taken = taken
        self.row = row
        self.at = at
        self.level = level
        self.opened = opened


@always_inline
def os_runs(count: Int) -> Int:
    """The partial sums over `count` elements, or the groups of `count` partial sums."""
    return (count + OS_RUN - 1) // OS_RUN


def os_scratch_words(length: Int, most: Int) -> Int:
    """The words a device's step of a vector of `length` elements on at most `most` rows works in: two sets of partial sums,
    one read while the other is written, and a set of groups."""
    var runs = os_runs(length)
    return (2 * runs + os_runs(runs)) * max(most, 1)


@always_inline
def os_times(a: Float32, b: Float32, held: Float32) -> Float32:
    """held + a b."""
    return ftz(identical_mul_add(ftz(a), ftz(b), held))


@always_inline
def os_less(held: Float32, c: Float32, b: Float32) -> Float32:
    """held - c b."""
    return ftz(identical_mul_add(-ftz(c), ftz(b), held))


@always_inline
def os_group(parts: F32Ptr, runs: Int, width: Int, g: Int, i: Int) -> Float32:
    """Group g of the sum i, of `width` sums side by side."""
    var held = Float32(0)
    for b in range(g * OS_RUN, min((g + 1) * OS_RUN, runs)):  # the group's partial sums
        held = add(held, parts.unsafe_load(b * width + i))
    return held


@always_inline
def os_length(square: Float32) -> Float32:
    return sqrt0(square) if square == square else square


@always_inline
def os_top(length: Float32, before: Float32) -> Float32:
    """The largest length so far."""
    return length if length > before else before


@always_inline
def os_kept(length: Float32, top: Float32) -> Float32:
    """The length as it stands."""
    return Float32(0) if length <= mul(OS_ATTAIN, top) else length


@always_inline
def os_inverse(kept: Float32) -> Float32:
    return Float32(0) if kept == Float32(0) else div0(Float32(1), kept)
