# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DIMENSIONS OF A SYSTEM, AS A REPORT (module integrate's system_dimensions): of every equation the dimension of both sides and what does not fit, in
words that name the equation, the term and both dimensions; of every name its unit, and where none was declared the one that the equations leave it.

ONE CHECK. `sides_measured` is the judgment of one equation. `units_checked` raises the first one that does not fit, which is what a compile asks;
`Dimensions` keeps every one, which is what the report is. A compile judges what was declared and infers nothing: a parameter without a unit says that
nothing is known of it, and is not refused for what an equation would make of it.

WHAT IS INFERRED. An equation in which one symbol alone has no dimension may say it (equations/units.mojo `units_told`), and a symbol so told may leave
another equation with one unknown: the equations are read again, forward and backward by turns, while one of them tells something. An inferred unit is
the SI's own. What two equations say differently of one name is a mismatch of the later one.

Host, once a call over a model's equations; no state."""
from equations.structure import connected
from equations.system import System
from equations.units import Measure, measured, unit_read, units_told

comptime DECLARED = 0
comptime INFERRED = 1
comptime UNKNOWN = 2


def sides_measured(mut s: System, e: Int, measures: List[Measure], names: List[String], what: String) raises -> List[Measure]:
    """The dimensions of equation e's two sides; raises what does not fit, its words begun by `what`."""
    var a = measured(s.pool, s.left[e], measures, names, s.time, what)
    var b = measured(s.pool, s.right[e], measures, names, s.time, what)
    if a.known and b.known and not a.same(b):
        raise Error("ValueError: " + what + ": its left side is in " + a.text() + " and its right side in " + b.text())
    var both = List[Measure]()
    both.append(a^)
    both.append(b^)
    return both^


def _equation(mut s: System, e: Int, names: List[String]) -> String:
    return "equation " + String(e) + ", '" + s.equation_text(e, names) + "'"


def _units_of(s: System, where: String, mut some: Bool) raises -> List[Measure]:
    """Of each symbol its declared unit; `some`: whether one has any."""
    var measures = List[Measure](capacity=len(s.symbols))
    for k in range(len(s.symbols)):  # driver-loop: over the symbols
        var one = unit_read(s.symbols[k].unit, where + ": " + s.symbols[k].name)
        some = some or one.known
        measures.append(one^)
    return measures^


def units_checked(mut s: System, where: String) raises -> List[Float64]:
    """Of each symbol how many of the SI's unit its own is; the dimensions of every equation judged, where a system says any."""
    var some = False
    var measures = _units_of(s, where, some)
    var scales = List[Float64](capacity=len(measures))
    for k in range(len(measures)):  # small-loop(the symbols)
        scales.append(measures[k].scale)
    if not some:
        return scales^
    var names = s.names()
    for e in range(len(s.left)):  # driver-loop: over the equations
        var what = where + ": " + _equation(s, e, names)
        _ = sides_measured(s, e, measures, names, what)
    for k in range(len(s.quantities)):  # small-loop(the quantities said to be conserved)
        var root = s.quantities[k].root
        var what = where + ": the quantity '" + s.quantities[k].name + "'"
        _ = measured(s.pool, root, measures, names, s.time, what)
    return scales^


def units_of_roots(mut s: System, roots: List[Int], where: String) raises -> List[String]:
    """The SI's unit of each expression, "" where the declared units do not say it."""
    var some = False
    var measures = _units_of(s, where, some)
    var names = s.names()
    var made = List[String](capacity=len(roots))
    for k in range(len(roots)):  # small-loop(the expressions)
        var said = _side(s, roots[k], measures, names) if some else String("")
        made.append(String("1") if said.startswith("1 (") else said^)
    return made^


struct Dimensions(Movable):
    """The report of a system, the equations of its connections among its own (`connected` writes them)."""

    var equations: List[String]
    var left: List[String]      # the dimension of a side, "" where nothing says it or the side itself does not fit
    var right: List[String]
    var problems: List[String]  # "" for an equation that fits
    var names: List[String]
    var measures: List[String]  # the dimension of each name, "" for none known
    var origins: List[Int]      # DECLARED, INFERRED or UNKNOWN

    def __init__(out self, mut s: System, where: String) raises:
        _ = connected(s)
        self.equations = List[String]()
        self.left = List[String]()
        self.right = List[String]()
        self.problems = List[String]()
        self.names = s.names()
        self.measures = List[String]()
        self.origins = List[Int]()
        var some = False
        var measures = _units_of(s, where, some)
        for k in range(len(measures)):  # small-loop(the symbols)
            self.origins.append(DECLARED if measures[k].known else UNKNOWN)
        _inferred(s, self.names, measures)
        for k in range(len(measures)):  # small-loop(the symbols)
            if measures[k].known and self.origins[k] == UNKNOWN:
                self.origins[k] = INFERRED
            self.measures.append(measures[k].text() if measures[k].known else String(""))
        for e in range(len(s.left)):  # driver-loop: over the equations
            self.equations.append(s.equation_text(e, self.names))
            var what = _equation(s, e, self.names)
            var problem = String("")
            try:
                _ = sides_measured(s, e, measures, self.names, what)
            except wrong:
                var said = String(wrong)
                problem = String(said.removeprefix("ValueError: "))
            self.problems.append(problem^)
            var first = s.left[e]
            var second = s.right[e]
            self.left.append(_side(s, first, measures, self.names))
            self.right.append(_side(s, second, measures, self.names))


def _side(mut s: System, root: Int, measures: List[Measure], names: List[String]) -> String:
    """The dimension of one side by itself, in words; "" where none is known, or its own terms do not fit."""
    try:
        var one = measured(s.pool, root, measures, names, s.time, String(""))
        return one.text() if one.known else String("")
    except:  # (`problems` says why)
        return String("")


def _inferred(mut s: System, names: List[String], mut measures: List[Measure]):
    """What the equations say of the symbols without a unit, into `measures` (module note WHAT IS INFERRED)."""
    var open = List[Int]()  # the equations that hold a symbol without a unit
    for e in range(len(s.left)):  # driver-loop: over the equations
        open.append(e)
    var turn = 0
    while len(open) > 0:  # driver-loop: over the readings, each of which tells a symbol or is the last
        var still = List[Int]()
        var told = False
        for at in range(len(open)):  # driver-loop: over the equations left
            var e = open[at] if turn % 2 == 0 else open[len(open) - 1 - at]
            var sides: List[Int] = [s.left[e], s.right[e]]
            try:
                told = units_told(s.pool, sides, measures, names, s.time) or told
            except:  # (an equation that does not fit says nothing of a unit: `problems` names it)
                continue
            if _holds_unknown(s, sides, measures):
                still.append(e)
        if turn % 2 == 1:  # (kept in their order)
            still.reverse()
        if not told:
            return
        open = still^
        turn += 1


def _holds_unknown(mut s: System, sides: List[Int], measures: List[Measure]) -> Bool:
    for side in range(2):  # small-loop(the two sides)
        var codes = s.pool.unknowns(sides[side])
        for k in range(len(codes)):  # small-loop(an equation's symbols)
            if not measures[codes[k] // 2].known:
                return True
    return False
