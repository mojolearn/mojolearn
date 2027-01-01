# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER OF THE MICRO-CLUSTERS (streaming/micro_cells.mojo): a batch is one launch, or, of a very long one, a launch a run of rows, each of which
goes on from the record the one before left. Where a DenStream's first rows wait (n_samples_init) the last of them is followed by two launches more:
which of them lie near each other, a unit a row, and the micro-clusters they begin. Nothing comes home but one number of `micro_told_back_on`.
State: none."""
from core.d64_words import dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.learn import _came_home
from streaming.micro_back_cells import micro_tape_words
from streaming.micro_cells import micro_words, near_words
from streaming.request import Given
from streaming.tree_cells import KEEP_RUN
from streaming.words import (
    SC_ADD, SC_CLEAR, SC_MICRO_BACK, SC_MICRO_FIRST, SC_MICRO_FIRST_BACK, SC_MICRO_LEARN, SC_MICRO_NEAR, SC_MICRO_NEAREST, SC_MICRO_REPLAY,
    SC_MICRO_TELL, SC_MICRO_TELL_BACK, TH_HEAD,
)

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


struct MicroWaits(ImplicitlyCopyable, Movable):
    """The first rows of a batch of n that wait: `init` in all (n_samples_init), `left` of them from the batch's first row on."""

    var init: Int
    var left: Int
    var begins: Bool     # the batch holds the last of them

    def __init__(out self, init: Int, left: Int, n: Int):
        self.init = init
        self.left = left
        self.begins = left > 0 and left <= n

    def words(self) -> Int:
        """What the two launches behind the last of them write beside the record."""
        return (self.init + 1) * near_words(self.init) if self.begins else 0

    def count(self, first: Int, n: Int, d: Int, span: Int) -> Int:
        """The rows of the launch that begins at row `first` of the batch: of those that wait, which are copied, or of the others, `span` at most."""
        if first < self.left:
            return min(max(_LAUNCH_WORK // (d + 1), 1), min(self.left, n) - first)
        return min(span, n - first)


def _first_on[C: WordColumn](mut c: C, d: Int, q: Int, waits: MicroWaits, near: Int) raises:
    """The micro-clusters that the rows that waited begin."""
    c.run[SC_MICRO_NEAR](waits.init, 0, 0, 3 * d * waits.init, QuadArgs(near))
    c.run[SC_MICRO_FIRST](1, 0, 0, waits.init * (near_words(waits.init) + 6 * d + q), QuadArgs(near))


def micro_learned_on[C: WordColumn](d: Int, q: Int, waits: MicroWaits, x_at: Int, state: Given, x: Given, n: Int, to: Given, labels: Given) raises:
    """n rows into the record of `x_at` numbers at `state`, the record after them to `to`, and the micro-cluster each went to."""
    var told = x_at + n * d
    var near = told + n
    var c = C(near + waits.words(), 1)
    c.load(0, state.address, x_at, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    # (a row is compared with every centre, and where two are joined every two centres with each other)
    var work = d * q * (4 + q // 2)
    var span = max(_LAUNCH_WORK // work, 1)
    var first = 0
    while first < n:  # driver-loop: over the launches of a long batch
        var count = waits.count(first, n, d, span)
        c.run[SC_MICRO_LEARN](1, 0, 0, work * count, QuadArgs(0, x_at + first * d, count, told + first))
        first += count
        if waits.begins and first == waits.left:
            _first_on[C](c, d, q, waits, near)
    c.give(0, x_at, to.address, to.wide, to.there)
    c.give(told, n, labels.address, labels.wide, labels.there)
    c.finish()


def micro_pulled_on[C: WordColumn](d: Int, q: Int, waits: MicroWaits, all: Int, state: Given, x: Given, n: Int, bar: Given, to_x: Given,
                                   to_state: Given) raises:
    """The gradients in n rows and in the record of `all` words at `state` before them, given those in the record after them, `bar`
    (streaming/micro_back_cells.mojo): the rows into the record again, a tape a row, then backwards over the tapes. A long batch is as many
    launches each way as its learning took."""
    var x_at = all
    var bars = x_at + n * d
    var grads = bars + all
    var tapes = grads + n * d
    var before = tapes + n * micro_tape_words(d)
    var near = before + micro_words(d, q)
    var c = C(near + waits.words(), 1)
    c.load(0, state.address, all, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    c.load(bars, bar.address, all, bar.wide, bar.there)
    # (as the learning's, and the micro-clusters' words, which are kept before every row)
    var work = d * q * (4 + q // 2) + micro_words(d, q)
    var span = max(_LAUNCH_WORK // work, 1)
    var first = 0
    while first < n:  # driver-loop: over the launches of a long batch
        var count = waits.count(first, n, d, span)
        c.run[SC_MICRO_REPLAY](1, 0, 0, work * count, QuadArgs(0, x_at, first, count, tapes, before))
        first += count
        if waits.begins and first == waits.left:
            _first_on[C](c, d, q, waits, near)
    var left = n
    while left > 0:  # driver-loop: over the launches, the last rows first
        var upto = waits.left if left > waits.left else 0  # (the rows that waited are behind the launch that reads what they began)
        if waits.begins and left == waits.left:
            c.run[SC_MICRO_FIRST_BACK](q, 0, 0, waits.init * (1 + 3 * d), QuadArgs(bars))
        var taken = min(span, left - upto)
        left -= taken
        c.run[SC_MICRO_BACK](1, 0, 0, (4 * d + 16) * taken + all, QuadArgs(0, x_at, left, taken, tapes, bars, grads))
    c.give(grads, n * d, to_x.address, to_x.wide, to_x.there)
    c.give(bars, all, to_state.address, to_state.wide, to_state.there)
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


def micro_told_back_on[C: WordColumn](d: Int, q: Int, all: Int, state: Given, bars: List[Given], to: Given, where: String) raises:
    """Of the gradients `bars` in the centres, the weights and the radii (address 0: none) those in the record of `all` words. Comes home: one number,
    whether a radius of 0 has a gradient."""
    var centres = micro_words(d, q)
    var weights = centres + q * d
    var radii = weights + q
    var made = radii + q
    var strange = made + all
    var c = C(strange + q + 1, 1)
    c.load(0, state.address, centres, state.wide, state.there)
    c.load(centres, bars[0].address, q * d, bars[0].wide, bars[0].there)
    c.load(weights, bars[1].address, q, bars[1].wide, bars[1].there)
    c.load(radii, bars[2].address, q, bars[2].wide, bars[2].there)
    c.run[SC_CLEAR]((all + KEEP_RUN - 1) // KEEP_RUN, 0, 0, KEEP_RUN, QuadArgs(made, all))
    c.run[SC_MICRO_TELL_BACK](q, 0, 0, 2 * d + 64, QuadArgs(centres if bars[0].address != 0 else 0, weights if bars[1].address != 0 else 0,
                                                            radii if bars[2].address != 0 else 0, made, strange))
    c.run[SC_ADD](1, 0, 0, q, QuadArgs(strange, q, strange + q))
    c.give(made, all, to.address, to.wide, to.there)
    _came_home()
    if c.take(strange + q, 1)[0] != UInt64(0):
        raise Error("ValueError: " + where + ": a micro-cluster whose rows lie at one point has the radius 0, which has no slope")
    c.finish()
