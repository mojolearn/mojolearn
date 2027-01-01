# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UMAP's init='recursive' (umap/recursive_cells.mojo) where verify's fits do not see it: the weights of a contracted graph
by hand, who gives a row its part, and a graph of so many rows that two levels are made."""
from std.builtin.sort import sort
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from umap.graph_out import UmapFitOut
from umap.host.recursive_host import host_rec_coarsen, host_rec_contract
from umap.host.output_metric_host import _words_f, _words_u
from umap.host.umap_oracle import host_umap_fit_initial
from umap.params import UMAPParams
from umap.recursive_cells import REC_FLOOR, REC_NONE, rec_joined, rec_weight, rec_word
from umap.sparse_graph_cells import SparseFuzzySimplicialGraph, UG_I32P


def _near(value: Float32, want: Float32, within: Float32) -> Bool:
    return abs(value - want) <= within


def test_contracted_weights() raises:
    """Rows 0 and 1 are the part a, row 2 is b, row 3 is c; the edges 0-1 (1), 1-2 (1/2), 2-3 (1/4). Between the parts
    1/2 and 1/4 are left. Their strengths are 1/2, 3/4 and 1/4, so 'transition' weighs a-b (1 + 2/3) / 2 = 5/6 and b-c
    (1/3 + 1) / 2 = 2/3."""
    var offsets: List[Int] = [0, 1, 3, 5, 6]
    var indices: List[UInt32] = [1, 0, 2, 1, 3, 2]
    var values: List[Float32] = [1.0, 1.0, 0.5, 0.5, 0.25, 0.25]
    var part: List[Int32] = [0, 0, 1, 2]
    var wanted: List[Int] = [0, 1, 3, 4]
    var columns: List[UInt32] = [1, 0, 2, 1]
    var sums: List[Float32] = [0.5, 0.5, 0.25, 0.25]
    var means: List[Float32] = [0.8333333, 0.8333333, 0.6666667, 0.6666667]
    for which in range(2):  # small-loop(the two words of coarse_layout_weights)
        var union = which == 1
        var made = host_rec_contract(offsets, indices, values, 4, part.copy(), 3, union, 4)
        require(made.graph.n_samples == 3 and len(made.graph.indices) == 4, "three parts, two edges stored both ways")
        for p in range(4):  # small-loop(the parts' offsets)
            require(made.graph.offsets[p] == wanted[p], "the coarse graph's offsets")
        for e in range(4):  # small-loop(the coarse edges)
            require(made.graph.indices[e] == columns[e], "the coarse graph's columns")
            require(made.sums[e] == sums[e], "the sums between the parts")
            require(_near(made.graph.values[e], sums[e] if union else means[e], 2e-7), "the layout's weights")


def test_long_sums() raises:
    """2^31 units are 1; a sum past 53 bits keeps its value too."""
    require(rec_weight(UInt64(1) << UInt64(31)) == Float32(1.0), "one")
    require(rec_weight(UInt64(3) << UInt64(56)) == Float32(100663296.0), "3 x 2^25")


def test_light_edges_wait() raises:
    """Row 0 has the neighbors 1 (weight 1, no part yet) and 2 (weight 1/4, a part): it waits, and takes the part of 1 once
    1 has one. Were 2's weight 1/2 it would take 2's at once."""
    var off: List[Int32] = [0, 2]
    var col: List[UInt32] = [1, 2]
    var val: List[Float32] = [1.0, 0.25]
    var label: List[UInt32] = [REC_NONE, REC_NONE, 2]
    var offp = rebind[UG_I32P](off.unsafe_ptr())
    require(rec_joined(offp, _words_u(col), _words_f(val), _words_u(label), 0) == REC_NONE, "the light edge gives none")
    val[1] = 0.5
    require(rec_joined(offp, _words_u(col), _words_f(val), _words_u(label), 0) == UInt32(2), "half is enough")
    label[1] = 1
    require(rec_joined(offp, _words_u(col), _words_f(val), _words_u(label), 0) == UInt32(1), "the heavier one's part")
    _ = len(off)  # read through their addresses above
    _ = len(col)
    _ = len(val)
    _ = len(label)


def _two_blocks(small: Int, large: Int, between: Float32, steps: List[Int]) -> SparseFuzzySimplicialGraph:
    """Two blocks, each row at weight 1 to the rows `steps` before and behind it in its block's circle; the first rows of
    the two at `between`."""
    var offsets: List[Int] = [0]
    var indices = List[UInt32]()
    var values = List[Float32]()
    var n = small + large
    for row in range(n):  # small-loop(fixture)
        var first = 0 if row < small else small
        var size = small if row < small else large
        var near = List[Int]()
        for k in range(len(steps)):
            near.append(first + (row - first + steps[k]) % size)
            near.append(first + (row - first + size - steps[k]) % size)
        if row == first:
            near.append(small - first)
        sort(near)
        for k in range(len(near)):
            indices.append(UInt32(near[k]))
            values.append(between if (near[k] < small) != (row < small) else Float32(1.0))
        offsets.append(len(indices))
    return SparseFuzzySimplicialGraph(
        n, 7, List[Float32](), List[Float32](), List[Int](), List[UInt32](), List[Float32](), offsets^, indices^, values^,
    )


def test_the_verify_draw() raises:
    """The one draw (random_state 0, level 0) that identity.w1289d.umap-recursive and -settings rest on, over their graph:
    two circles of 32 and 96 rows. Their expectation holds where every part lies in one circle, the smaller has two parts
    or more and the larger fewer than 50: along a circle of L parts the value falls by 10 / 256 x L / 8, 0.24 at 50 and at most
    0.16 on the smaller, under their tolerance 0.3."""
    var graph = _two_blocks(32, 96, 0.00390625, [1])
    for which in range(2):  # small-loop(the two tests' settings)
        var word = rec_word(3, True, False) if which == 1 else rec_word(4, False, True)
        var made = host_rec_coarsen(graph.offsets, graph.indices, graph.values, 128, 0, word, 0, 6, 5)
        require(len(made.part) == 128, "a level is made")
        var small = List[Bool](length=made.graph.n_samples, fill=False)
        var large = List[Bool](length=made.graph.n_samples, fill=False)
        for row in range(128):  # small-loop(the graph's rows)
            if row < 32:
                small[Int(made.part[row])] = True
            else:
                large[Int(made.part[row])] = True
        var of_small = 0
        var of_large = 0
        for p in range(len(small)):  # small-loop(the parts)
            require(small[p] != large[p], "a part lies in one circle")
            of_small += Int(small[p])
            of_large += Int(large[p])
        require(of_small >= 2, "the smaller circle has " + String(of_small) + " parts: give the two tests another random_state")
        require(of_large < 50, "the larger circle has " + String(of_large) + " parts: give the two tests another random_state")


def test_two_levels() raises:
    """600 and 1,800 rows at a ratio of 4: a level of about 600 rows, over REC_FLOOR, and one of about 150. The one light
    edge between the blocks makes the start's one component 10 on the smaller block and 0 on the larger (its one epoch
    moves nothing): the smaller block has the greater size of the two values, which is made positive."""
    var graph = _two_blocks(600, 1800, 0.015625, [1, 7, 50])
    var first = host_rec_coarsen(graph.offsets, graph.indices, graph.values, 2400, 0, rec_word(4, False, True), 0, 6, 7)
    require(first.graph.n_samples > REC_FLOOR and first.graph.n_samples < 800, "the first level is coarsened again")
    for which in range(2):  # small-loop(the two forms of coarsen_on_layout_weights)
        var params = UMAPParams(n_neighbors=7, n_components=1, n_epochs=1, learning_rate=1e-6, negative_sample_rate=0)
        params.recursive = rec_word(4, False, which == 0)
        var start = host_umap_fit_initial(graph, params, False, List[Float32](), UmapFitOut(0, 0, 0, 0))
        require(len(start) == 2400, "a place a row")
        for row in range(2400):  # small-loop(the start's rows)
            require(_near(start[row], Float32(10.0 if row < 600 else 0.0), 0.5), "row " + String(row) + " is at its block's end")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
