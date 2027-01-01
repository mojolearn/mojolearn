# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A LAW MADE, AND A LAW MADE FROM ANOTHER (lane w805, 2026-12-23): the steps that write the words of core/dist_law_words.mojo for
Normal, Uniform, Logistic, Binomial and make_distribution, and those that add a transformation to a law: its parameters, the
corners of the density taken along, a truncation's masses. The parameters' work is the column's, as every step's
(core/dist_law_run.mojo); the host writes the structure. Once per call; no state."""
from core.d64_words import D64_ONE, D64_ZERO, dw
from core.dist_law_cell_words import (
    corner_count, corner_placed, corner_row, DLC_CORNER, DLC_FORTH, DLC_MASS, DLC_MERGE, DLC_NEXT_END, DLC_PLUS, DLC_POINT, DLC_RISING,
    DLC_UPRIGHT, DLC_WORDS,
)
from core.dist_law_run import _closed_quantile, law_tails, LawRun, Pair, Spread
from core.dist_law_words import (
    Law, LawPart, CW_CORNERS, CW_FIXED, CW_OPS, CW_S1, DL_HEAD, DL_MAGIC, DLO_ABS, DLO_AFFINE, DLO_ORDER, DLO_RECIP, DLO_TRUNC,
    OPW,
)
from core.fn_f5_shared import f5_count
from core.law_codes import ST_PPF
from core.law_kinds import dist_discrete, dist_fourth


def law_words_of(base: Int, corners: Int, load: Int) -> List[UInt64]:
    """The words of a law of one base with no transformation, its parameters, corners and table still 0."""
    var words = List[UInt64](length=DL_HEAD + CW_FIXED + corners + load, fill=D64_ZERO)
    words[0] = dw(Float64(DL_MAGIC))
    words[1] = D64_ONE
    words[DL_HEAD] = D64_ONE
    words[DL_HEAD + 1] = dw(Float64(base))
    words[DL_HEAD + CW_CORNERS] = dw(Float64(corners))
    words[DL_HEAD + 4] = dw(Float64(load))
    return words^


def base_law(mut r: LawRun, dist: Int, shapes: List[Int], to: List[Int]) -> Law:
    """The law `dist` of the shape parameters at the places `shapes` (rows over `to`), standardized. A fourth shape parameter
    (lane w815: gausshyper's z, dpareto_lognorm's b) is the one word of the law's load, behind the corners."""
    var count = f5_count(to)
    var inner = 0 if dist_discrete(dist) else corner_count(dist)
    var corners = 2 + inner
    var load = 1 if dist_fourth(dist) else 0
    var constants = law_words_of(dist, corners, load)
    var words = len(constants)
    var sources = r.constant(dw(-1.0), words)
    var place = r.hold(words * count)
    var plan = r.plan(Spread(1, to.copy()), to)
    r.cell(DLC_WORDS, words * count, plan, sources, r.put(constants), place, count, count, place)
    var parts = List[LawPart]()
    parts.append(LawPart(DL_HEAD, dist, corners, load, List[Int]()))
    var law = Law(words, to.copy(), count, parts^, place)
    for k in range(len(shapes)):  # driver-loop: over the law's shape parameters
        var word = DL_HEAD + CW_S1 + k if k < 3 else law.parts[0].load_word()
        r.copy_to(shapes[k], law.row(word), count)
    # the ends of the support are the quantiles of 0 and 1 (a discrete law's of 0 is one below its first number)
    var ends = List[UInt64](length=2 * count, fill=D64_ZERO)
    for b in range(count):  # small-loop(the parameters)
        ends[count + b] = D64_ONE
    var low = law.row(law.parts[0].corner_word())
    var discrete = dist_discrete(dist)
    var twice = r.plan(Spread(2, to.copy()), to, discrete)
    r.base(law, 0, ST_PPF, twice, 2 * count, r.put(ends), low)
    if discrete:
        r.cell(DLC_PLUS, count, low, 1)
    for k in range(inner):  # driver-loop: over the corners inside the support
        var given = Pair(r.hold(count), r.hold(count))
        r.cell(DLC_CORNER + corner_row(dist), count, law.row(DL_HEAD + CW_S1), count, k, given.low, given.high)
        var x = given.low if corner_placed(dist) else _closed_quantile(r, law, Spread(1, to.copy()), given)
        r.copy_to(x, low + (2 + k) * count, count)
    return law^


def grown(mut r: LawRun, law: Law, to: List[Int], op: Int) -> Law:
    """The law over the broader shape `to`, with room for one more transformation of code `op` (0: none) on each component.
    After DLO_ABS the corners are the two new ends, then all the old ones."""
    var sources = List[UInt64]()
    var constants = List[UInt64]()
    var none = dw(-1.0)
    var parts = List[LawPart]()
    for word in range(DL_HEAD):  # small-loop(the head)
        sources.append(dw(Float64(word)))
        constants.append(D64_ZERO)
    for k in range(len(law.parts)):  # driver-loop: over the components
        ref part = law.parts[k]
        var at = len(sources)
        var added = 2 if op == DLO_ABS else 0
        for word in range(CW_FIXED):  # small-loop(a component's first words)
            var stated = (word == CW_OPS and op != 0) or (word == CW_CORNERS and added != 0)
            sources.append(none if stated else dw(Float64(part.at + word)))
            constants.append(dw(Float64(len(part.ops) + 1 if word == CW_OPS else part.corners + added)))
        for c in range(added):  # small-loop(the new ends)
            sources.append(dw(Float64(part.corner_word() + c)))
            constants.append(D64_ZERO)
        for word in range(part.corner_word(), part.load_word()):  # small-loop(the corners and the transformations)
            sources.append(dw(Float64(word)))
            constants.append(D64_ZERO)
        var codes = part.ops.copy()
        if op != 0:
            codes.append(op)
            for word in range(OPW):  # small-loop(the new transformation's words)
                sources.append(none)
                constants.append(dw(Float64(op)) if word == 0 else D64_ZERO)
        for word in range(part.load):  # small-loop(the table's words)
            sources.append(dw(Float64(part.load_word() + word)))
            constants.append(D64_ZERO)
        parts.append(LawPart(at, part.base, part.corners + added, part.load, codes^))
    var words = len(sources)
    var count = f5_count(to)
    var place = r.hold(words * count)
    var plan = r.plan(Spread(1, to.copy()), law.shape)
    r.cell(DLC_WORDS, words * count, plan, r.put(sources), r.put(constants), law.place, law.count, count, place)
    return Law(words, to.copy(), count, parts^, place)


def _last_row(law: Law, k: Int) -> Int:
    """The place of component k's last transformation."""
    return law.row(law.parts[k].op_word(len(law.parts[k].ops) - 1))


def _corners_forth(mut r: LawRun, law: Law, k: Int, op: Int, row: Int, first: Int):
    """Component k's corners from the `first` on through the transformation `op` whose words are at `row`."""
    var held = law.parts[k].corners - first
    if held > 0:
        r.cell(DLC_FORTH + op, held * law.count, r.plan(Spread(held, law.shape.copy()), law.shape), row, law.count,
               law.row(law.parts[k].corner_word() + first))


def shifted(mut r: LawRun, law: Law, to: List[Int], loc: Int, scale: Int, positive: Bool) -> Law:
    """loc + scale x, rows over `to`; one shift and scale after another is one. `positive`: a scale that is not positive is
    outside the domain (rv_histogram's and rv_discrete's loc and scale)."""
    var count = f5_count(to)
    var row = r.hold(4 * count)
    r.copy_to(loc, row + count, count)
    r.copy_to(scale, row + 2 * count, count)
    r.copy_to(r.constant(D64_ONE if positive else D64_ZERO, count), row + 3 * count, count)
    var joined = not positive
    for part in law.parts:  # small-loop(the components)
        joined = joined and len(part.ops) > 0 and part.ops[len(part.ops) - 1] == DLO_AFFINE
    var made = grown(r, law, to, 0 if joined else DLO_AFFINE)
    for k in range(len(made.parts)):  # driver-loop: over the components
        _corners_forth(r, made, k, DLO_AFFINE, row, 0)
        var low = made.row(made.parts[k].corner_word())
        r.cell(DLC_RISING, count, low, low + count)
        if joined:
            r.cell(DLC_MERGE, count, _last_row(made, k), count, row + count, row + 2 * count)
        else:
            r.copy_to(row + count, _last_row(made, k) + count, 3 * count)
    return made^


def scaled_law(mut r: LawRun, law: Law, to: List[Int], loc: Int, scale: Int) -> Law:
    """`shifted` of a new law's own shift and scale: NaN where the scale is not positive."""
    var count = f5_count(to)
    var row = r.hold(4 * count)
    r.copy_to(loc, row + count, count)
    r.copy_to(scale, row + 2 * count, count)
    r.copy_to(r.constant(D64_ONE, count), row + 3 * count, count)
    var checked = Pair(r.hold(count), r.hold(count))
    var sign = r.hold(count)
    r.cell(DLC_UPRIGHT, count, 0, row, count, checked.low, checked.high, sign)
    return shifted(r, law, to, checked.low, checked.high, False)


def truncated(mut r: LawRun, law: Law, to: List[Int], lb: Int, ub: Int) -> Law:
    """X between lb and ub, and the masses its methods divide by."""
    var count = f5_count(to)
    var made = grown(r, law, to, DLO_TRUNC)
    var row = _last_row(made, 0)
    r.copy_to(lb, row + count, count)
    r.copy_to(ub, row + 2 * count, count)
    var before = made.alone(0, len(made.parts[0].ops) - 1)
    var t = law_tails(r, before, Spread(2, to.copy()), row + count, True)
    r.cell(DLC_MASS, count, row, count, t.low, t.high)
    _corners_forth(r, made, 0, DLO_TRUNC, row, 0)
    return made^


def ordered(mut r: LawRun, law: Law, to: List[Int], rank: Int, size: Int) -> Law:
    """The rank-th smallest of `size` draws."""
    var count = f5_count(to)
    var made = grown(r, law, to, DLO_ORDER)
    var row = _last_row(made, 0)
    r.copy_to(rank, row + count, count)
    r.copy_to(size, row + 2 * count, count)
    # (the support stays; NaN where r and n are no rank and size)
    var held = made.parts[0].corners
    var at = made.row(made.parts[0].corner_word())
    r.cell(DLC_POINT + DLO_ORDER, held * count, r.plan(Spread(held, to.copy()), to), row, count, at, at, held * count)
    return made^


def mapped(mut r: LawRun, law: Law, op: Int, parameter: Float64) -> Law:
    """|x|, e^x, log x, 1 / x (the parameter the side of 0 x is on) or x^parameter."""
    var count = law.count
    var made = grown(r, law, law.shape, op)
    var row = _last_row(made, 0)
    r.copy_to(r.constant(dw(parameter), count), row + count, count)
    _corners_forth(r, made, 0, op, row, 2 if op == DLO_ABS else 0)
    var low = made.row(made.parts[0].corner_word())
    if op == DLO_ABS:
        r.cell(DLC_NEXT_END, count, low, low + count)
    elif op == DLO_RECIP:
        r.cell(DLC_RISING, count, low, low + count)
    return made^
