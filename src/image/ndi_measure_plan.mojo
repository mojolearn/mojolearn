# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One call of a labelled measurement (lane w753, 2026-12-23): the array, the labels, the groups asked for, and the
steps a column offers (image/ndi_measure_device.mojo, image/host/ndi_measure_host.mojo). The entry
(image/ndi_measure_entry.mojo) is written once over either. No kernel."""
from optimize.program_request import ProgramRequest


@fieldwise_init
struct NdiLent(Copyable, Movable):
    """An array the caller lends: the address of its `count` float64 words (`there`: in device memory, lane w912), and for
    one that is broadcast to the common shape the words of `measure_spread` (else none: it has that shape)."""
    var address: Int
    var count: Int
    var spread: List[Int32]
    var there: Bool


@fieldwise_init
struct NdiMeasure(Copyable, Movable):
    """`x` and `labels` (address 0: none, every element is group 0): arrays of n elements. `positive`: group 0 is the
    elements whose label is above 0 (scipy's index None). Else `keys`: the groups' labels as `measure_key` words,
    distinct and ascending, and `wanted`: the group of each label asked for, in the caller's order."""
    var x: NdiLent
    var labels: NdiLent
    var dims: List[Int]
    var strides: List[Int]
    var n: Int
    var positive: Bool
    var keys: List[UInt64]
    var wanted: List[Int32]

    def groups(self) -> Int:
        return max(len(self.keys), 1)


def measure_groups_into(start: List[Int32], k: Int, mut r: ProgramRequest) -> Int:
    """The first element and the count of each of `k` groups, whose first places are `start` (one more than the groups), into
    `r`; how many elements have a group."""
    r.first = List[Int](capacity=k)
    r.counts = List[Int](capacity=k)
    for g in range(k):  # driver-loop: over the groups (labels asked for: a parameter, not data)
        r.first.append(Int(start[g]))
        r.counts.append(Int(start[g + 1]) - Int(start[g]))
    r.count = Int(start[k])
    return r.count


trait NdiMeasureColumn(Deinitable, Movable):
    """The steps over one prepared call: its elements ordered by group. Every method writes or reads whole arrays. `stays`:
    the answer's words are device memory (never on the host's column)."""

    def __init__(out self, plan: NdiMeasure, by_value: Bool) raises:
        """The elements ordered by group (`by_value`: by value within it), and the groups' bounds."""
        ...

    def fold[KIND: Int](mut self, slot: Int, axis: Int) raises:
        """The groups' words of a fold (MEASURE_SUM ..) into slot 0 or 1; SQUARES reads slot 0's sums, MOMENT's axis."""
        ...

    def begin(mut self, width: Int) raises:
        """An answer of `width` float64 words for each label asked for."""
        ...

    def answer(mut self, slot: Int, how: Int, at: Int) raises:
        """Word `at` of every label's answer from its group's word in `slot` (MEASURE_RAW ..)."""
        ...

    def finish(mut self, dst: Int, stays: Bool) raises:
        """The answer begun, into the caller's float64 words."""
        ...

    def places(mut self, slot: Int, dst: Int) raises:
        """The positions in `slot`, one int64 for each axis, for every label asked for."""
        ...

    def median(mut self, dst: Int, stays: Bool) raises:
        """The groups' medians (the elements ordered by value too), float64."""
        ...

    def histogram(mut self, bins: Int, low: Float64, high: Float64, dst: Int, stays: Bool) raises:
        """The groups' counts in `bins` equal bins, int64."""
        ...

    def ordered(mut self, mut r: ProgramRequest) raises:
        """The elements that have a group into `r`, group by group, a group's by position, and with its `passed` their positions
        as float64 numbers, in the column's own memory; and each group's first place among them and its count."""
        ...
