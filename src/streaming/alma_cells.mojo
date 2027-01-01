# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ALMA, THE APPROXIMATE LARGE MARGIN ALGORITHM for two classes (C. Gentile, A New Approximate Maximal Margin Classification Algorithm, JMLR 2,
2001), in the euclidean norm: weights w of length at most 1, and a count k, 1 at first. With y = 1 or -1 the row x moves the weights where

    y w.x <= (1 - alpha) B / sqrt(k):    w = w + C / sqrt(k) y x,  w = w / max(1, |w|),  k = k + 1.

WHAT IS SIDE BY SIDE. The margins w.x of a block of rows are found by a unit a row, by the weights that stood before the block. The rows are then
gone through in order by one unit, since whether a row moves the weights depends on the ones before it: until one does, the margins found hold, and
behind it the unit finds them itself. Both are the one sum `alma_margin`, so neither the blocks nor the batches change a bit. Once the weights hardly
move, the serial unit only compares. No allocation, no state outside the record."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, deq, dexp, dfrom_int, dgt, dle, dmul, dneg, dsqrt, dsub
from optimize.word_column import WordP
from streaming.words import AL_B, AL_HEAD, AL_SLACK, AL_STEP, AL_TURN, put_place, put_whole, whole


@always_inline
def alma_margin(r: WordP, x: WordP, d: Int) -> D64:
    """w.x, the features in their order."""
    var sum = D64_ZERO
    for f in range(d):  # the features
        sum = dadd(sum, dmul(r[unsafe_offset=AL_HEAD + f], x[unsafe_offset=f]))
    return sum


@always_inline
def alma_folded(r: WordP, d: Int, xs: WordP, ys: WordP, margins: WordP, n: Int, says: Int, bad: Int, words: WordP):
    """SC_ALMA_FOLD. n rows, in order, into the record r. `says` (0: not asked): the class each was given before it was learned, plain integers.
    `bad`: set to 1 by a label that is neither 0 nor 1, which moves nothing."""
    var moved = False
    for i in range(n):  # the rows, in order (module note)
        var x = xs.unsafe_offset(i * d)
        var y = ys[unsafe_offset=i]
        var margin = alma_margin(r, x, d) if moved else margins[unsafe_offset=i]
        if says != 0:
            put_place(words, says + i, 1 if dgt(margin, D64_ZERO) else 0)
        var is_one = deq(y, D64_ONE)
        if not is_one and not deq(y, D64_ZERO):
            put_place(words, bad, 1)
            continue
        var turn = whole(r, AL_TURN)
        var root = dsqrt(dfrom_int(turn))
        if not dle(margin if is_one else dneg(margin), ddiv(dmul(r[unsafe_offset=AL_SLACK], r[unsafe_offset=AL_B]), root)):
            continue
        var step = ddiv(r[unsafe_offset=AL_STEP], root)
        if not is_one:
            step = dneg(step)
        var squares = D64_ZERO
        for f in range(d):  # the features
            var v = dadd(r[unsafe_offset=AL_HEAD + f], dmul(step, x[unsafe_offset=f]))
            r[unsafe_offset=AL_HEAD + f] = v
            squares = dadd(squares, dmul(v, v))
        if dgt(squares, D64_ONE):
            var length = dsqrt(squares)
            for f in range(d):  # the features
                r[unsafe_offset=AL_HEAD + f] = ddiv(r[unsafe_offset=AL_HEAD + f], length)
        put_whole(r, AL_TURN, turn + 1)
        moved = True


@always_inline
def alma_share(margin: D64) -> D64:
    """The probability of class 1, 1 / (1 + e^-margin), by the exponential that does not overflow."""
    if dgt(margin, D64_ZERO):
        return ddiv(D64_ONE, dadd(D64_ONE, dexp(dneg(margin))))
    var e = dexp(margin)
    return ddiv(e, dadd(D64_ONE, e))


@always_inline
def alma_answered(r: WordP, x: WordP, d: Int, shares: WordP, labels: WordP, row: Int):
    """SC_ALMA_ANSWER. Row `row`: the probabilities of 0 and 1, and the class, a plain integer."""
    var margin = alma_margin(r, x, d)
    var p = alma_share(margin)
    shares[unsafe_offset=2 * row] = dsub(D64_ONE, p)
    shares[unsafe_offset=2 * row + 1] = p
    put_place(labels, row, 1 if dgt(margin, D64_ZERO) else 0)


@always_inline
def alma_pulled(r: WordP, x: WordP, d: Int, bar: WordP, to: WordP):
    """SC_ALMA_PULL. The gradient in a row, given that in its two probabilities: p (1 - p) (g1 - g0) w."""
    var p = alma_share(alma_margin(r, x, d))
    var slope = dmul(dmul(p, dsub(D64_ONE, p)), dsub(bar[unsafe_offset=1], bar[unsafe_offset=0]))
    for f in range(d):  # the features
        to[unsafe_offset=f] = dmul(slope, r[unsafe_offset=AL_HEAD + f])
