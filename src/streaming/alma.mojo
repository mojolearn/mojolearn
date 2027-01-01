# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVER OF ALMA (streaming/alma_cells.mojo): a batch is two launches a block of rows, the margins side by side and the rows in order. The
weights stay on the column between two blocks. One number comes home, whether a label was none. State: none."""
from core.d64_words import dw
from core.device_lent import lent_home_counted
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from streaming.request import Given
from streaming.words import AL_HEAD, SC_ALMA_ANSWER, SC_ALMA_FOLD, SC_ALMA_MARGIN, SC_ALMA_PULL

#: the numbers the one unit of a launch works through at most, and the rows of a block
comptime _LAUNCH_WORK = 4194304
comptime _BLOCK_ROWS = 1024


def alma_made_on[C: WordColumn](head: List[Float64], d: Int, to: Given) raises:
    """A model that has learned nothing: weights of 0."""
    var words = List[UInt64](length=AL_HEAD + d, fill=UInt64(0))
    for k in range(AL_HEAD):  # small-loop(the settings)
        words[k] = dw(head[k])
    var c = C(AL_HEAD + d, 1)
    c.put(0, words^)
    c.give(0, AL_HEAD + d, to.address, to.wide, to.there)
    c.finish()


def alma_learned_on[C: WordColumn](d: Int, state: Given, x: Given, y: Given, n: Int, to: Given, says: Given, where: String) raises:
    """n rows into the record at `state`, the record after them to `to`; `says` (where it has an address): the class of each before it was learned."""
    var tells = says.address != 0
    var block = max(min(min(n, _BLOCK_ROWS), _LAUNCH_WORK // (4 * d)), 1)
    var x_at = AL_HEAD + d
    var y_at = x_at + n * d
    var margins = y_at + n
    var bad = margins + block
    var told = bad + 1
    var c = C(told + (n if tells else 0), 1)
    c.load(0, state.address, AL_HEAD + d, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    c.load(y_at, y.address, n, y.wide, y.there)
    c.put(bad, List[UInt64](length=1, fill=UInt64(0)))
    var first = 0
    while first < n:  # driver-loop: over the blocks of rows, each of which goes on from the weights the one before left
        var count = min(block, n - first)
        c.run[SC_ALMA_MARGIN](count, 0, 0, 2 * d, QuadArgs(0, d, x_at + first * d, margins))
        c.run[SC_ALMA_FOLD](1, 0, 0, 4 * d * count, QuadArgs(0, d, x_at + first * d, y_at + first, margins, count, told + first if tells else 0, bad))
        first += count
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        lent_home_counted()
    if c.take(bad, 1)[0] != UInt64(0):
        raise Error("ValueError: " + where + ": y must hold the classes 0 to 1 as whole numbers")
    c.give(0, AL_HEAD + d, to.address, to.wide, to.there)
    c.give(told, n, says.address, says.wide, says.there)
    c.finish()


def alma_answered_on[C: WordColumn](d: Int, state: Given, x: Given, n: Int, labels: Given, shares: Given) raises:
    """Of n rows the class (`labels`) and the two probabilities (`shares`, n x 2)."""
    var x_at = AL_HEAD + d
    var to = x_at + n * d
    var told = to + 2 * n
    var c = C(told + n, 1)
    c.load(0, state.address, AL_HEAD + d, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    c.run[SC_ALMA_ANSWER](n, 0, 0, 2 * d + 64, QuadArgs(0, d, x_at, to, told))
    c.give(told, n, labels.address, labels.wide, labels.there)
    c.give(to, 2 * n, shares.address, shares.wide, shares.there)
    c.finish()


def alma_pulled_on[C: WordColumn](d: Int, state: Given, x: Given, n: Int, bar: Given, to: Given) raises:
    """The gradient in n rows of a number whose gradient in their probabilities is `bar` (n x 2)."""
    var x_at = AL_HEAD + d
    var bars = x_at + n * d
    var made = bars + 2 * n
    var c = C(made + n * d, 1)
    c.load(0, state.address, AL_HEAD + d, state.wide, state.there)
    c.load(x_at, x.address, n * d, x.wide, x.there)
    c.load(bars, bar.address, 2 * n, bar.wide, bar.there)
    c.run[SC_ALMA_PULL](n, 0, 0, 4 * d + 64, QuadArgs(0, d, x_at, bars, made))
    c.give(made, n * d, to.address, to.wide, to.there)
    c.finish()
