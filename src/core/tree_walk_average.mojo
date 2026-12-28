# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEIGHTED WALK OF FITTED TREES AT A GRID POINT (lane w830, 2026-12-24): scikit-learn's
`compute_partial_dependence` (sklearn/tree/_tree.pyx) over the arrays model_selection/inspection_recursion.mojo makes of
a fitted model: at a node that splits on one of the features the point takes its own side (a missing value the right
one), at any other node both sides, each with its share of the node's training weight; a node with no split on a feature
at or under it answers its weighted mean leaf value.

ONE BODY, TWO PASSES, on every column (x_prep/inspection_device.mojo runs them as kernels, `tree_walk_host` over the
host's cores): `walk_tree`, one tree at one point, its sides still to walk on a stack of `cap` places (a walk that takes
the left side first holds at most one place a level, so `cap` is the deepest tree's levels and one more);
`walk_total`, one point's trees added in the model's order and divided. Binary64 over core/d64_words.mojo words, every
product pinned: one order of the additions, the same word on every column.
"""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, dmul, dsub
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk

comptime WalkI32P = MutPointer[Int32, MutAnyOrigin]
comptime WalkF32P = MutPointer[Float32, MutAnyOrigin]
comptime WalkU8P = MutPointer[UInt8, MutAnyOrigin]
comptime WalkD64P = MutPointer[UInt64, MutAnyOrigin]


@always_inline
def walk_tree(offsets: WalkI32P, column: WalkI32P, threshold: WalkF32P, left: WalkI32P, share: WalkD64P,
              mean: WalkD64P, below: WalkU8P, features: WalkI32P, grid: WalkF32P, trees: Int, width: Int, nf: Int,
              nodes: WalkI32P, parts: WalkD64P, cap: Int, place: Int, dst: WalkD64P, unit: Int):
    """Tree `unit % trees` at point `unit // trees`: `width` words at dst[unit x width]. `nodes` / `parts` hold `cap`
    places at place x cap for this unit alone."""
    var g = unit // trees
    var base = Int(offsets.unsafe_load(unit - g * trees))
    for k in range(width):  # small-loop(the leaf's columns)
        dst.unsafe_store(unit * width + k, D64_ZERO)
    var at_stack = place * cap
    nodes.unsafe_store(at_stack, Int32(base))
    parts.unsafe_store(at_stack, D64_ONE)
    var held = 1
    while held > 0:  # driver-loop: over tree nodes (those the grid point reaches)
        held -= 1
        var at = Int(nodes.unsafe_load(at_stack + held))
        var part = parts.unsafe_load(at_stack + held)
        if below.unsafe_load(at) == 0:
            for k in range(width):  # small-loop(the leaf's columns)
                var to = unit * width + k
                dst.unsafe_store(to, dadd(dst.unsafe_load(to), dmul(part, mean.unsafe_load(at * width + k))))
            continue
        var child = base + Int(left.unsafe_load(at))
        var own = -1
        for j in range(nf):  # small-loop(the features)
            if features.unsafe_load(j) == column.unsafe_load(at):
                own = j
        if own >= 0:
            var goes_left = grid.unsafe_load(g * nf + own) <= threshold.unsafe_load(at)
            nodes.unsafe_store(at_stack + held, Int32(child if goes_left else child + 1))
            parts.unsafe_store(at_stack + held, part)
            held += 1
            continue
        var to_left = share.unsafe_load(at)
        nodes.unsafe_store(at_stack + held, Int32(child + 1))
        parts.unsafe_store(at_stack + held, dmul(part, dsub(D64_ONE, to_left)))
        nodes.unsafe_store(at_stack + held + 1, Int32(child))
        parts.unsafe_store(at_stack + held + 1, dmul(part, to_left))
        held += 2


@always_inline
def walk_total(parts: WalkD64P, trees: Int, width: Int, divisor: D64, dst: WalkD64P, cell: Int):
    """Cell `cell` = point x width + column: its trees' words added in the model's order, over `divisor`."""
    var g = cell // width
    var k = cell - g * width
    var total = D64_ZERO
    for t in range(trees):  # driver-loop: over the model's trees
        total = dadd(total, parts.unsafe_load((g * trees + t) * width + k))
    dst.unsafe_store(cell, dcanon(ddiv(total, divisor)))


def tree_walk_host(a: List[Int], trees: Int, nodes: Int, width: Int, nf: Int, points: Int, cap: Int, divisor: UInt64,
                   dst: Int) raises:
    """The host column (module note): points x width float64 words at `dst`. `a`: the addresses of offsets, column,
    threshold, left, share, mean, below, features, grid."""
    var units = points * trees
    var sums = List[UInt64](length=max(units * width, 1), fill=UInt64(0))
    var sums_at = Int(sums.unsafe_ptr())
    # the work of a unit is at most the average tree's nodes
    var tasks = max(host_predict_task_count_work(units, points * nodes), 1)
    var chunk = host_predict_chunk(units, tasks)
    var held = List[Int32](length=tasks * cap, fill=Int32(0))
    var parts = List[UInt64](length=tasks * cap, fill=UInt64(0))
    var held_at = Int(held.unsafe_ptr())
    var parts_at = Int(parts.unsafe_ptr())
    var at = Int(a.unsafe_ptr())

    def walk(t: Int) {imm at, imm trees, imm width, imm nf, imm cap, imm held_at, imm parts_at, imm sums_at, imm units,
                       imm chunk}:
        var w = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=at)
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # driver-loop: over one task's trees and grid points
            walk_tree(WalkI32P(unsafe_from_address=w[unsafe_offset=0]), WalkI32P(unsafe_from_address=w[unsafe_offset=1]),
                      WalkF32P(unsafe_from_address=w[unsafe_offset=2]), WalkI32P(unsafe_from_address=w[unsafe_offset=3]),
                      WalkD64P(unsafe_from_address=w[unsafe_offset=4]), WalkD64P(unsafe_from_address=w[unsafe_offset=5]),
                      WalkU8P(unsafe_from_address=w[unsafe_offset=6]), WalkI32P(unsafe_from_address=w[unsafe_offset=7]),
                      WalkF32P(unsafe_from_address=w[unsafe_offset=8]), trees, width, nf, WalkI32P(unsafe_from_address=held_at),
                      WalkD64P(unsafe_from_address=parts_at), cap, t, WalkD64P(unsafe_from_address=sums_at), u)

    host_parallelize(walk, tasks)
    var cells = points * width

    def add(cell: Int) {imm sums_at, imm trees, imm width, imm divisor, imm dst}:
        walk_total(WalkD64P(unsafe_from_address=sums_at), trees, width, divisor, WalkD64P(unsafe_from_address=dst), cell)

    host_parallelize(add, cells, 2 * cells * (trees + 8))  # a cell: a sum over the trees and a division
    _ = len(sums)  # read through their addresses above
    _ = len(held)
    _ = len(parts)
    _ = len(a)
