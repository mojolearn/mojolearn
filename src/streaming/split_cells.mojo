# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A LEAF KNOWS OF A FEATURE, AND WHAT A SPLIT BY IT IS WORTH: the observers' folds, the splits they offer and the merit of one. The trees of
streaming/tree_cells.mojo call these bodies, and nothing here knows a tree.

A CLASSIFIER'S OBSERVER, of a number: of each class the count, the mean, the sum of squares about it, the least and the largest (a Gaussian a
class: B. Pfahringer, G. Holmes and R. Kirkby, Handling Numeric Attributes in Hoeffding Trees, 2008). The splits offered are n_splits values evenly
between the least and the largest; a class goes to a side by its normal distribution, or whole where the value is past its range. Of a category: a
count a class and category.

A REGRESSOR'S OBSERVER, of a number: the quantization of S. M. Mastelini and A. C. P. L. F. de Carvalho, Using dynamical quantization to perform
split attempts in online tree regressors, 2021: slots of width `radius`, in order, each with the count and the mean of x and the count, mean and sum
of squares of y. A split stands midway between the means of two neighbours. QO_SLOTS slots are kept; a value of a new slot past them goes to the
nearest one. Of a category: the count, mean and sum of squares of y.

THE MERIT is what a split gains over none, so that of not splitting is 0: the entropy (in bits) or the Gini index before less the weighted mean
after, the distance of Hellinger between the two sides' classes, or the variance before less the weighted mean after.

A mean and a sum of squares are folded a row at a time in the rows' order (Welford), so the numbers do not depend on how a stream was cut into
batches. No allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfloor, dfrom_int, dge, dgt, dle, dlog, dlt, dmax, dmin, dmul, dneg,
    dsqrt, dsub, dto_int,
)
from core.special_d64 import sd_ndtr
from optimize.word_column import WordP
from streaming.words import (
    MT_FORM, MT_MERIT, MT_VALUE, NF_AT_MOST, NF_EACH, NF_IS, QO_SLOTS, QO_WORDS, TC_GINI, TC_HELLINGER, put_whole, whole,
)

comptime _LOG_2PI = UInt64(0x3FFD67F1C864BEB5)  # 1.8378770664093453
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)      # 0.6931471805599453

#: a count, a mean and a sum of squares about it
comptime Moments = SIMD[DType.uint64, 4]


@always_inline
def moments_none() -> Moments:
    return Moments(D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)


@always_inline
def moments_at(w: WordP) -> Moments:
    return Moments(w[unsafe_offset=0], w[unsafe_offset=1], w[unsafe_offset=2], D64_ZERO)


@always_inline
def moments_put(w: WordP, m: Moments):
    w[unsafe_offset=0] = m[0]
    w[unsafe_offset=1] = m[1]
    w[unsafe_offset=2] = m[2]


@always_inline
def moments_fold(m: Moments, x: D64, weight: D64) -> Moments:
    """`weight` times x; above 0."""
    var n = dadd(m[0], weight)
    var e = dsub(x, m[1])
    var mean = dadd(m[1], ddiv(dmul(weight, e), n))
    return Moments(n, mean, dadd(m[2], dmul(dmul(weight, e), dsub(x, mean))), D64_ZERO)


@always_inline
def moments_join(a: Moments, b: Moments) -> Moments:
    """Of both parts together."""
    if not dgt(a[0], D64_ZERO):
        return b
    if not dgt(b[0], D64_ZERO):
        return a
    var n = dadd(a[0], b[0])
    var e = dsub(b[1], a[1])
    var share = ddiv(b[0], n)
    return Moments(n, dadd(a[1], dmul(e, share)), dadd(dadd(a[2], b[2]), dmul(dmul(e, e), dmul(a[0], share))), D64_ZERO)


@always_inline
def moments_less(all: Moments, part: Moments) -> Moments:
    """What is left of `all` without `part`."""
    var n = dsub(all[0], part[0])
    if not dgt(n, D64_ZERO):
        return moments_none()
    var mean = dadd(all[1], ddiv(dmul(part[0], dsub(all[1], part[1])), n))
    var e = dsub(mean, part[1])
    var apart = dmul(dmul(e, e), ddiv(dmul(n, part[0]), all[0]))
    return Moments(n, mean, dmax(dsub(dsub(all[2], part[2]), apart), D64_ZERO), D64_ZERO)


@always_inline
def moments_variance(m: Moments) -> D64:
    """Over n - 1; 0 of one or none."""
    return ddiv(m[2], dsub(m[0], D64_ONE)) if dgt(m[0], D64_ONE) else D64_ZERO


# ---------------------------------------------------------------- the bound


@always_inline
def bound_of(span: D64, delta: D64, n: D64) -> D64:
    """Hoeffding's: with probability 1 - delta the mean of n independent numbers, each within a range of `span`, is at most this far from its own
    expectation: span sqrt(ln(1 / delta) / (2 n))."""
    return dmul(span, dsqrt(ddiv(dlog(ddiv(D64_ONE, delta)), dmul(D64_TWO, n))))


# ---------------------------------------------------------------- a classifier's observer


@always_inline
def class_fold(o: WordP, categories: Int, y: Int, x: D64, weight: D64):
    """`weight` rows of class y with the value x."""
    if categories > 0:
        var at = y * categories + dto_int(x)
        o[unsafe_offset=at] = dadd(o[unsafe_offset=at], weight)
        return
    var g = o.unsafe_offset(5 * y)
    var fresh = not dgt(g[unsafe_offset=0], D64_ZERO)
    moments_put(g, moments_fold(moments_at(g), x, weight))
    g[unsafe_offset=3] = x if fresh else dmin(g[unsafe_offset=3], x)
    g[unsafe_offset=4] = x if fresh else dmax(g[unsafe_offset=4], x)


@always_inline
def class_likelihood(o: WordP, categories: Int, c: Int, x: D64) -> D64:
    """The logarithm of the likelihood of x in class c: its normal density, or the share of the category with one more of each. -inf where the class
    was not seen, and off the one value of a class that had one alone (0 there)."""
    if categories > 0:
        var total = D64_ZERO
        for v in range(categories):  # the categories
            total = dadd(total, o[unsafe_offset=c * categories + v])
        if not dgt(total, D64_ZERO):
            return D64_NEG_INF
        return dlog(ddiv(dadd(o[unsafe_offset=c * categories + dto_int(x)], D64_ONE), dadd(total, dfrom_int(categories))))
    var g = moments_at(o.unsafe_offset(5 * c))
    if not dgt(g[0], D64_ZERO):
        return D64_NEG_INF
    var variance = moments_variance(g)
    var e = dsub(x, g[1])
    if not dgt(variance, D64_ZERO):
        return D64_ZERO if deq(e, D64_ZERO) else D64_NEG_INF
    return dneg(dmul(D64_HALF, dadd(ddiv(dmul(e, e), variance), dadd(_LOG_2PI, dlog(variance)))))


@always_inline
def class_first(o: WordP, form: Int, value: D64, categories: Int, c: Int) -> D64:
    """How many of class c go to the first side of a split in two."""
    if form == NF_IS:
        return o[unsafe_offset=c * categories + dto_int(value)]
    var g = o.unsafe_offset(5 * c)
    var n = g[unsafe_offset=0]
    if not dgt(n, D64_ZERO) or dlt(value, g[unsafe_offset=3]):
        return D64_ZERO
    if dge(value, g[unsafe_offset=4]):
        return n
    var variance = moments_variance(moments_at(g))
    if not dgt(variance, D64_ZERO):
        return n if dle(g[unsafe_offset=1], value) else D64_ZERO
    return dmul(n, sd_ndtr(ddiv(dsub(value, g[unsafe_offset=1]), dsqrt(variance))))


@always_inline
def _impurity(criterion: Int, counts: WordP, classes: Int, total: D64) -> D64:
    """The entropy in bits, or the Gini index, of `classes` counts that sum to `total`, above 0."""
    var sum = D64_ZERO
    for c in range(classes):  # the classes
        var n = counts[unsafe_offset=c]
        if not dgt(n, D64_ZERO):
            continue
        var share = ddiv(n, total)
        if criterion == TC_GINI:
            sum = dadd(sum, dmul(share, share))
        else:
            sum = dsub(sum, dmul(share, ddiv(dlog(share), _LN2)))
    return dsub(D64_ONE, sum) if criterion == TC_GINI else sum


@always_inline
def _total(counts: WordP, classes: Int) -> D64:
    var sum = D64_ZERO
    for c in range(classes):  # the classes
        sum = dadd(sum, counts[unsafe_offset=c])
    return sum


@always_inline
def class_merit(criterion: Int, before: WordP, sides: WordP, branches: Int, classes: Int, least_share: D64) -> D64:
    """What a split into `branches` sides, a row of counts each, gains; -inf where fewer than two of them hold more than `least_share` of the rows."""
    var total = _total(before, classes)
    var held = 0
    for b in range(branches):  # the sides
        if dgt(ddiv(_total(sides.unsafe_offset(b * classes), classes), total), least_share):
            held += 1
    if held < 2:
        return D64_NEG_INF
    if criterion == TC_HELLINGER:
        var first = _total(sides, classes)
        var second = _total(sides.unsafe_offset(classes), classes)
        var sum = D64_ZERO
        for c in range(classes):  # the classes
            var e = dsub(dsqrt(ddiv(sides[unsafe_offset=c], first)), dsqrt(ddiv(sides[unsafe_offset=classes + c], second)))
            sum = dadd(sum, dmul(e, e))
        return dsqrt(sum)
    var merit = _impurity(criterion, before, classes, total)
    for b in range(branches):  # the sides
        var side = sides.unsafe_offset(b * classes)
        var size = _total(side, classes)
        if dgt(size, D64_ZERO):
            merit = dsub(merit, dmul(ddiv(size, total), _impurity(criterion, side, classes, size)))
    return merit


@always_inline
def merit_span(criterion: Int, counts: WordP, classes: Int) -> D64:
    """The range of the merit: log2 of the classes seen (two at least), 1, or sqrt 2."""
    if criterion == TC_GINI:
        return D64_ONE
    if criterion == TC_HELLINGER:
        return dsqrt(D64_TWO)
    var seen = 0
    for c in range(classes):  # the classes
        if dgt(counts[unsafe_offset=c], D64_ZERO):
            seen += 1
    return ddiv(dlog(dfrom_int(max(seen, 2))), _LN2)


@always_inline
def _take(to: WordP, merit: D64, form: Int, value: D64):
    """The better of two offers, the first of equal ones."""
    if dgt(merit, to[unsafe_offset=MT_MERIT]):
        to[unsafe_offset=MT_MERIT] = merit
        put_whole(to, MT_FORM, form)
        to[unsafe_offset=MT_VALUE] = value


@always_inline
def class_offer(o: WordP, categories: Int, before: WordP, classes: Int, criterion: Int, splits: Int, least_share: D64, binary: Bool, sides: WordP,
                to: WordP):
    """The best split by this feature, to `to`. `sides`: room for max(2, categories) rows of counts."""
    if categories > 0:
        if not binary and criterion != TC_HELLINGER:  # (that distance is between two sides)
            for v in range(categories):  # a side a category
                for c in range(classes):  # the classes
                    sides[unsafe_offset=v * classes + c] = o[unsafe_offset=c * categories + v]
            _take(to, class_merit(criterion, before, sides, categories, classes, least_share), NF_EACH, D64_ZERO)
    var least = D64_ZERO
    var most = D64_ZERO
    if categories == 0:
        var seen = False
        for c in range(classes):  # the classes' ranges
            var g = o.unsafe_offset(5 * c)
            if dgt(g[unsafe_offset=0], D64_ZERO):
                least = dmin(least, g[unsafe_offset=3]) if seen else g[unsafe_offset=3]
                most = dmax(most, g[unsafe_offset=4]) if seen else g[unsafe_offset=4]
                seen = True
    var step = ddiv(dsub(most, least), dfrom_int(splits + 1))
    var form = NF_IS if categories > 0 else NF_AT_MOST
    for k in range(categories if categories > 0 else splits):  # the splits in two
        var value = dfrom_int(k) if categories > 0 else dadd(least, dmul(step, dfrom_int(k + 1)))
        if categories == 0 and not (dlt(least, value) and dlt(value, most)):
            continue
        for c in range(classes):  # the classes
            var first = class_first(o, form, value, categories, c)
            sides[unsafe_offset=c] = first
            sides[unsafe_offset=classes + c] = dsub(_seen_of(o, categories, c), first)
        _take(to, class_merit(criterion, before, sides, 2, classes, least_share), form, value)


@always_inline
def _seen_of(o: WordP, categories: Int, c: Int) -> D64:
    """The rows of class c the observer has seen."""
    return _total(o.unsafe_offset(c * categories), categories) if categories > 0 else o[unsafe_offset=5 * c]


# ---------------------------------------------------------------- a regressor's observer


@always_inline
def _slots_behind(slots: WordP, count: Int, key: D64) -> Int:
    """How many of the slots, which stand in the order of their keys, have one of at most `key`."""
    var k = count
    while k > 0 and dgt(slots[unsafe_offset=(k - 1) * QO_WORDS], key):  # the slots above it
        k -= 1
    return k


@always_inline
def _slot_taking(slots: WordP, count: Int, key: D64, behind: Int) -> Int:
    """The slot that takes a value of `key` where no new one is made: its own, or the nearest, the lower of two as near."""
    if behind == 0:
        return 0
    if behind == count or deq(slots[unsafe_offset=(behind - 1) * QO_WORDS], key):
        return behind - 1
    var above = dsub(slots[unsafe_offset=behind * QO_WORDS], key)
    return behind - 1 if dle(dsub(key, slots[unsafe_offset=(behind - 1) * QO_WORDS]), above) else behind


@always_inline
def number_side(o: WordP, form: Int, value: D64, radius: D64, x: D64) -> Int:
    """Which child's statistics a row that the observer folded, of value x, began with, where its leaf was split by (form, value): `number_first`'s
    rule, a slot whole. (A slot's rows go by its mean, so one of them may go another way than it would have as a new row.)"""
    if form == NF_EACH:
        return dto_int(x)
    if form == NF_IS:
        return 0 if deq(x, value) else 1
    var slots = o.unsafe_offset(1)
    var count = whole(o, 0)
    var key = dfloor(ddiv(x, radius))
    var k = _slot_taking(slots, count, key, _slots_behind(slots, count, key))
    return 1 if dgt(slots[unsafe_offset=k * QO_WORDS + 2], value) else 0


@always_inline
def number_fold(o: WordP, categories: Int, radius: D64, x: D64, y: D64, weight: D64):
    """`weight` rows with the value x and the target y."""
    if categories > 0:
        var at = o.unsafe_offset(3 * dto_int(x))
        moments_put(at, moments_fold(moments_at(at), y, weight))
        return
    var slots = o.unsafe_offset(1)
    var count = whole(o, 0)
    var key = dfloor(ddiv(x, radius))
    var k = _slots_behind(slots, count, key)
    if count < QO_SLOTS and not (k > 0 and deq(slots[unsafe_offset=(k - 1) * QO_WORDS], key)):
        for e in range(count * QO_WORDS - 1, k * QO_WORDS - 1, -1):  # one place further
            slots[unsafe_offset=e + QO_WORDS] = slots[unsafe_offset=e]
        for e in range(QO_WORDS):  # a new slot
            slots[unsafe_offset=k * QO_WORDS + e] = D64_ZERO
        slots[unsafe_offset=k * QO_WORDS] = key
        put_whole(o, 0, count + 1)
    else:
        k = _slot_taking(slots, count, key, k)
    var slot = slots.unsafe_offset(k * QO_WORDS)
    var n = dadd(slot[unsafe_offset=1], weight)
    slot[unsafe_offset=2] = dadd(slot[unsafe_offset=2], ddiv(dmul(weight, dsub(x, slot[unsafe_offset=2])), n))
    var after = moments_fold(Moments(slot[unsafe_offset=1], slot[unsafe_offset=3], slot[unsafe_offset=4], D64_ZERO), y, weight)
    slot[unsafe_offset=1] = after[0]
    slot[unsafe_offset=3] = after[1]
    slot[unsafe_offset=4] = after[2]


@always_inline
def _slot(o: WordP, k: Int) -> Moments:
    """The targets of slot k."""
    var slot = o.unsafe_offset(1 + k * QO_WORDS)
    return Moments(slot[unsafe_offset=1], slot[unsafe_offset=3], slot[unsafe_offset=4], D64_ZERO)


@always_inline
def number_seen(o: WordP, categories: Int) -> Moments:
    """The targets of every row the observer has seen."""
    var all = moments_none()
    for k in range(categories if categories > 0 else whole(o, 0)):  # the slots, in order
        all = moments_join(all, moments_at(o.unsafe_offset(3 * k)) if categories > 0 else _slot(o, k))
    return all


@always_inline
def number_first(o: WordP, form: Int, value: D64) -> Moments:
    """The targets of the first side of a split in two."""
    if form == NF_IS:
        return moments_at(o.unsafe_offset(3 * dto_int(value)))
    var part = moments_none()
    for k in range(whole(o, 0)):  # the slots, in order
        if dgt(o[unsafe_offset=1 + k * QO_WORDS + 2], value):
            break
        part = moments_join(part, _slot(o, k))
    return part


@always_inline
def _gain(all: Moments, first: Moments, least: D64) -> D64:
    """The variance a split in two takes away; -inf where a side has fewer than `least` rows."""
    var second = moments_less(all, first)
    if dlt(first[0], least) or dlt(second[0], least):
        return D64_NEG_INF
    var kept = dadd(dmul(ddiv(first[0], all[0]), moments_variance(first)), dmul(ddiv(second[0], all[0]), moments_variance(second)))
    return dsub(moments_variance(all), kept)


@always_inline
def number_offer(o: WordP, categories: Int, least: D64, binary: Bool, to: WordP):
    """The best split by this feature, to `to`."""
    var all = number_seen(o, categories)
    if not dgt(all[0], D64_ZERO):
        return
    if categories > 0:
        if not binary:
            var merit = moments_variance(all)
            var fine = True
            var held = 0
            for v in range(categories):  # a side a category
                var side = moments_at(o.unsafe_offset(3 * v))
                if dgt(side[0], D64_ZERO):
                    fine = fine and dge(side[0], least)
                    held += 1
                    merit = dsub(merit, dmul(ddiv(side[0], all[0]), moments_variance(side)))
            if fine and held > 1:
                _take(to, merit, NF_EACH, D64_ZERO)
        for v in range(categories):  # one category against the others
            _take(to, _gain(all, moments_at(o.unsafe_offset(3 * v)), least), NF_IS, dfrom_int(v))
        return
    var part = moments_none()
    for k in range(whole(o, 0) - 1):  # between two neighbours
        part = moments_join(part, _slot(o, k))
        var value = dmul(D64_HALF, dadd(o[unsafe_offset=1 + k * QO_WORDS + 2], o[unsafe_offset=1 + (k + 1) * QO_WORDS + 2]))
        _take(to, _gain(all, part, least), NF_AT_MOST, value)
