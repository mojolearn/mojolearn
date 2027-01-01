# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER OF THE MICRO-CLUSTERS (streaming/micro_cells.mojo): a batch is one launch, or, of a very long one, a launch a run of rows, each of which
goes on from the record the one before left. Nothing comes home. State: none."""
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.micro_cells import micro_words
from streaming.request import Given
from streaming.words import SC_MICRO_LEARN, SC_MICRO_NEAREST, SC_MICRO_TELL, TH_HEAD

#: the numbers the one unit of a launch works through at most
comptime _LAUNCH_WORK = 4194304


def micro_made_on[C: WordColumn](head: List[Float64], count: Int, to: Given) raises:
    """A model without a micro-cluster, `count` numbers."""
    var words = List[UInt64](length=count, fill=UInt64(0))
    for k in range(TH_HEAD):  # small-loop(the settings)
        words[k] = dw(head[k])
    var c = C(count, 1)
    c.put(0, words^)
    c.give(0, count, to.address, to.wide, to.there)
    c.finish()


def micro_learned_on[C: WordColumn](d: Int, q: Int, init: Int, x_at: Int, state: Given, x: Given, n: Int, to: Given, labels: Given) raises:
    """n rows into the record of `x_at` numbers at `state`, the record after them to `to`, and the micro-cluster each went to. `init`: n_samples_init."""
    var told = x_at + n * d
    var c = C(told + n, 1)
    c.load(0, state.address, x_at, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    # (a row is compared with every centre, and where two are joined every two centres with each other; the rows that wait are compared with each other once,
    # which is laid on them one and all)
    var work = d * (q * (4 + q // 2) + 2 * init)
    var span = max(_LAUNCH_WORK // work, 1)
    var first = 0
    while first < n:  # driver-loop: over the launches of a long batch
        var count = min(span, n - first)
        c.run[SC_MICRO_LEARN](1, 0, 0, work * count, QuadArgs(0, x_at + first * d, count, told + first))
        first += count
    c.give(0, x_at, to.address, to.wide, to.there)
    c.give(told, n, labels.address, labels.wide, labels.there)
    c.finish()


def micro_answered_on[C: WordColumn](d: Int, q: Int, state: Given, x: Given, n: Int, labels: Given) raises:
    """The nearest micro-cluster of each of n rows."""
    var x_at = micro_words(d, q)
    var told = x_at + n * d
    var c = C(told + n, 1)
    c.load(0, state.address, x_at, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    c.run[SC_MICRO_NEAREST](n, 0, 0, 3 * d * q, QuadArgs(0, x_at, told))
    c.give(told, n, labels.address, labels.wide, labels.there)
    c.finish()


def micro_told_on[C: WordColumn](d: Int, q: Int, state: Given, to: List[Given]) raises:
    """The centres, the weights, the radii and what each is (`to`, in this order)."""
    var centres = micro_words(d, q)
    var weights = centres + q * d
    var radii = weights + q
    var kinds = radii + q
    var c = C(kinds + q, 1)
    c.load(0, state.address, centres, state.wide, state.there)
    c.run[SC_MICRO_TELL](q, 0, 0, d + 64, QuadArgs(0, centres, weights, radii, kinds))
    c.give(centres, q * d, to[0].address, to[0].wide, to[0].there)
    c.give(weights, q, to[1].address, to[1].wide, to[1].there)
    c.give(radii, q, to[2].address, to[2].wide, to[2].there)
    c.give(kinds, q, to[3].address, to[3].wide, to[3].there)
    c.finish()
