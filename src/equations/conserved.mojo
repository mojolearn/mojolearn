# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SYSTEM'S EQUATIONS CONSERVE: the linear quantities found in their structure, and those a caller declared. Host, once a call over a model's
equations; no state.

WHAT IS FOUND (`laws_found`). Every equation is written as 0 = a sum of terms (equations/terms.mojo). A term p D(x), p a number times powers of args, is
the derivative of p x, since args stand still. So a combination of the equations, w_e of equation e, in which every other term cancels says that
sum w_e p x is constant: whatever the values, along every solution, at every time. The w are the left null space of the matrix that has a row an
equation and a column a term that is no such derivative. For D(A) == -k A, D(B) == k A the one column is k A with the numbers 1 and -1 (the sides less one
another), w = (1, 1), and A + B is conserved; for m1 D(v1) == F, m2 D(v2) == -F it is m1 v1 + m2 v2. Algebraic equations take part with their rows, so what
passes through an unknown that no solver integrates is found too.

  WHOLE NUMBERS. A column may be multiplied by any number, and a row too where its w is divided by it; each row is divided by its least number and
  then each column, and a column whose numbers then stand to one another as whole numbers up to _MOST_WHOLE goes into the library's whole-number
  elimination (equations/asked.mojo `whole_laws`), which is exact: of such columns every law is found. A column that is not so has each of its numbers in a
  column of its own: then no law passes through it, and one may be missed, but none is made up. A number counts as the whole one that it is off by 1e-14
  of itself or less (equations/terms.mojo ROUNDING), and each law is held against the numbers as they stood before it is believed: so what is said to
  cancel cancels but for the rounding of the equations' own numbers.
  TWICE. Each equation as it stands; then each times the args it is divided by (D(v) == F / m as m D(v) == F), where there are such. A law of the second
  reading that is a combination of those before it is not said again.
  WHICH BASIS. The laws are reduced so that the first equation of each stands in no other. Any combination of the quantities is conserved too.

What holds for nonlinear quantities (an energy) is for the caller to declare. `shown` says whether the equations themselves make the derivative of a declared
quantity 0: its derivative, with every D(x) put in as the compiled equations say it, has no term left, as an expression; no number is put in for a state or an
arg anywhere, so it is a proof for all of them. Where a term is left the quantity may still be conserved
by a law this table of atoms does not know, or not be; its drift along a solution says (integrate.invariant_drift)."""
from core.d64_words import dsqrt64
from equations.asked import whole_laws
from equations.compiled import Compiled
from equations.expr import Pool
from equations.structure import Structure
from equations.system import System
from equations.terms import Atoms, TERMS_ROUNDED, Term, joined, term_of
from usermodel.lower import _OPS_ADD, _OPS_MUL, _OPS_POW, _OPS_SUB

#: the cells of the elimination. It holds, as int64, the matrix with the unit matrix beside it, (rows, terms + rows), and each pivot passes over all of
#: them; kinetics.network_structure takes as many cells of a matrix (sde/network_entry.mojo `_MOST_CELLS`). 128 MiB: 2896 equations that bind one another by as many
#: terms, 4096 by few
comptime _MOST_CELLS = 16777216
#: the largest whole number of a matrix that function takes (sde/network.mojo NET_MOST_COPIES)
comptime _MOST_WHOLE = 1000
comptime _LARGEST = 1.7976931348623157e308
comptime _LONGEST_NAME = 64


struct Conserved(Movable):
    """The conserved quantities of a system: the declared ones, then the found."""

    var names: List[String]
    var roots: List[Int]       # their expressions
    var declared: Int          # how many, the first ones, were declared
    var shown: List[Bool]

    def __init__(out self, mut s: System, t: Structure) raises:
        """Nothing is shown of the declared ones here (`show`). `t`: the structure, which has written the connections' equations."""
        self.names = List[String]()
        self.roots = List[Int]()
        self.shown = List[Bool]()
        self.declared = len(s.quantities)
        for k in range(len(s.quantities)):  # small-loop(the quantities)
            self.names.append(s.quantities[k].name.copy())
            self.roots.append(s.quantities[k].root)
            self.shown.append(False)
        var names = s.names()
        var found = laws_found(s, t)
        for k in range(len(found)):  # small-loop(the laws)
            var said = s.pool.text(found[k], names, s.time)
            if said.byte_length() > _LONGEST_NAME:
                said = "conserved_" + String(k)
            self.names.append(said^)
            self.roots.append(found[k])
            self.shown.append(True)

    def show(mut self, mut s: System, c: Compiled) raises:
        """Whether the compiled equations make the derivative of each declared quantity 0 (module note)."""
        var rates = List[Int](length=2 * len(s.symbols), fill=-1)
        var known = List[Bool](length=len(s.symbols), fill=True)
        for k in range(len(c.states)):  # small-loop(the numbers of y)
            var x = c.states[k]
            if c.solved[k]:
                rates[2 * x] = c.given[2 * x + 1]
            else:  # (its derivative is in no closed form)
                known[x] = False
        var one = s.pool.number(1.0)
        for k in range(self.declared):  # driver-loop: over the quantities
            var whole = s.pool.replaced(self.roots[k], c.given)
            var codes = s.pool.unknowns(whole)
            var ready = True
            for j in range(len(codes)):  # small-loop(an expression's symbols)
                ready = ready and codes[j] % 2 == 0 and known[codes[j] // 2]
            if not ready:
                continue
            var slope = s.pool.moved(whole, rates, one)
            if slope < 0:
                self.shown[k] = True
                continue
            var atoms = Atoms()
            self.shown[k] = len(atoms.expanded(s.pool, slope)) == 0

    def rows(self, mut pool: Pool, c: Compiled, names: List[String], time: String, where: String) raises -> List[Int]:
        """The quantities in the numbers of y and args alone, an expression each."""
        var made = List[Int](capacity=len(self.roots))
        for k in range(len(self.roots)):  # driver-loop: over the quantities
            var whole = pool.replaced(self.roots[k], c.given)
            var codes = pool.unknowns(whole)
            for j in range(len(codes)):  # small-loop(an expression's symbols)
                if codes[j] % 2 == 1:
                    raise Error("ValueError: " + where + ": the quantity '" + self.names[k] + "' holds D(" + names[codes[j] // 2] + "), which the compiled system "
                                + "says in no closed form: write '" + pool.text(self.roots[k], names, time) + "' in the states")
            made.append(whole)
        return made^


# ---------------------------------------------------------------- the laws


struct _Entry(ImplicitlyCopyable, Movable):
    """A number of the matrix: its column's number, and the row's number of it."""

    var col: Int
    var value: Float64

    def __init__(out self, col: Int, value: Float64):
        self.col = col
        self.value = value


def _whole_args(mask: List[Bool], code: Int) -> Bool:
    """Whether an atom is a number of args."""
    return code >= 0 and code % 2 == 0 and mask[code // 2]


def _moving(term: Term, atoms: Atoms, mask: List[Bool]) -> Int:
    """The symbol x of a term p D(x), p of args alone; -1 for any other."""
    var which = -1
    for k in range(len(term.atoms)):  # small-loop(a term's atoms)
        var code = atoms.codes[term.atoms[k]]
        if code >= 0 and code % 2 == 1:
            if which >= 0 or term.powers[k] != 1:
                return -1
            which = code // 2
        elif not _whole_args(mask, code):
            return -1
    return which


def _cleared(terms: List[Term], atoms: Atoms, mask: List[Bool], mut changed: Bool) -> List[Term]:
    """An equation times the args it is divided by."""
    var by = Term(1.0)
    for k in range(len(terms)):  # driver-loop: over an equation's terms
        for j in range(len(terms[k].atoms)):  # small-loop(a term's atoms)
            var atom = terms[k].atoms[j]
            if not _whole_args(mask, atoms.codes[atom]):
                continue
            var lacks = -terms[k].powers[j] - by.power_of(atom)
            for _ in range(lacks):  # small-loop(a power; none where it has enough)
                by = by.times(term_of(atom), 1)
    if len(by.atoms) == 0:
        return terms.copy()
    changed = True
    var made = List[Term](capacity=len(terms))
    for k in range(len(terms)):  # driver-loop: over an equation's terms
        made.append(terms[k].times(by, 1))
    return made^


def _lightened(terms: List[Term], atoms: Atoms, mask: List[Bool]) -> List[Term]:
    """A quantity without the powers of args that all its terms share, its first number above 0 and its least one 1."""
    var made = terms.copy()
    for j in range(len(terms[0].atoms)):  # small-loop(a term's atoms)
        var atom = terms[0].atoms[j]
        if not _whole_args(mask, atoms.codes[atom]):
            continue
        var least = terms[0].powers[j]
        for k in range(len(terms)):  # small-loop(a quantity's terms)
            least = min(least, terms[k].power_of(atom))
        var one = term_of(atom)
        for _ in range(abs(least)):  # small-loop(a power)
            for k in range(len(made)):  # small-loop(a quantity's terms)
                made[k] = made[k].times(one, -1 if least > 0 else 1)
    var size = abs(made[0].number)
    for k in range(len(made)):  # small-loop(as above)
        size = min(size, abs(made[k].number))
    if made[0].number < 0.0:
        size = -size
    for k in range(len(made)):  # small-loop(as above)
        made[k].number = _near_whole(made[k].number / size)
    return made^


def _near_whole(value: Float64) -> Float64:
    """The whole number that a quotient of two whole ones is but for rounding."""
    if abs(value) > 1e9:
        return value
    var whole = Float64(Int(value + (0.5 if value > 0.0 else -0.5)))
    return whole if abs(value - whole) <= TERMS_ROUNDED * abs(value) else value


def laws_found(mut s: System, t: Structure) raises -> List[Int]:
    """The linear conserved quantities of a system, an expression each (module note WHAT IS FOUND)."""
    var mask = List[Bool](length=len(s.symbols), fill=False)
    for k in range(len(t.numbers)):  # small-loop(the numbers of args)
        mask[t.numbers[k]] = True
    var atoms = Atoms()
    var rows = List[List[Term]](capacity=len(s.left))
    for e in range(len(s.left)):  # driver-loop: over the equations
        var first = s.left[e]
        var second = s.right[e]
        var apart = s.pool.made(_OPS_SUB, first, second)
        rows.append(atoms.expanded(s.pool, apart))
    var found = List[Int]()
    var held = List[List[Float64]]()  # the quantities so far as directions at right angles to one another, a number a symbol, args at `_stand_in`
    for reading in range(2):  # small-loop(the two readings of the equations)
        if reading == 1:
            var changed = False
            var cleared = List[List[Term]](capacity=len(rows))
            for e in range(len(rows)):  # driver-loop: over the equations
                cleared.append(_cleared(rows[e], atoms, mask, changed))
            if not changed:
                break
            rows = cleared^
        var weights = _null(rows, atoms, mask)
        for w in range(len(weights)):  # driver-loop: over the laws
            var parts = List[Term]()
            for e in range(len(rows)):  # driver-loop: over the equations
                if weights[w][e] == 0.0:
                    continue
                for k in range(len(rows[e])):  # small-loop(an equation's terms)
                    var x = _moving(rows[e][k], atoms, mask)
                    if x < 0:
                        continue
                    var part = Term(rows[e][k].number * weights[w][e])
                    for j in range(len(rows[e][k].atoms)):  # small-loop(a term's atoms)
                        var atom = rows[e][k].atoms[j]
                        if atoms.codes[atom] % 2 == 1:
                            atom = atoms.unknown(2 * x)
                        var factor = term_of(atom)
                        for _ in range(abs(rows[e][k].powers[j])):  # small-loop(a power)
                            part = part.times(factor, 1 if rows[e][k].powers[j] > 0 else -1)
                    parts.append(part^)
            var quantity = joined(parts)
            var held_by_float = len(quantity) > 0
            for k in range(len(quantity)):  # small-loop(a quantity's terms)
                held_by_float = held_by_float and abs(quantity[k].number) <= _LARGEST
            if not held_by_float:
                continue
            if _is_new(quantity, atoms, mask, held, len(s.symbols)):
                found.append(_written(s.pool, _lightened(quantity, atoms, mask), atoms, mask))
    return found^


def _stand_in(symbol: Int) -> Float64:
    """A number in the place of an arg, such that no two products of them are alike: only whether two quantities are one is read from it."""
    return 1.0 + 0.6180339887498949 * Float64(symbol + 1) - Float64(Int(0.6180339887498949 * Float64(symbol + 1)))


def _is_new(quantity: List[Term], atoms: Atoms, mask: List[Bool], mut held: List[List[Float64]], symbols: Int) -> Bool:
    """Whether a quantity is no combination of those `held`, which then get its direction."""
    var own = List[Float64](length=symbols, fill=0.0)
    for k in range(len(quantity)):  # small-loop(a quantity's terms)
        var number = quantity[k].number
        var x = 0
        for j in range(len(quantity[k].atoms)):  # small-loop(a term's atoms)
            var symbol = atoms.codes[quantity[k].atoms[j]] // 2
            if not mask[symbol]:
                x = symbol
                continue
            var power = quantity[k].powers[j]
            for _ in range(abs(power)):  # small-loop(a power)
                number = number * _stand_in(symbol) if power > 0 else number / _stand_in(symbol)
        own[x] += number
    var size = _length(own)
    for _ in range(2):  # small-loop(twice: what the first leaves of rounding goes)
        for h in range(len(held)):  # small-loop(the quantities so far)
            var along = 0.0
            for x in range(symbols):  # small-loop(the symbols)
                along += own[x] * held[h][x]
            for x in range(symbols):  # small-loop(the symbols)
                own[x] -= along * held[h][x]
    var rest = _length(own)
    if not (rest > 1e-9 * size):
        return False
    for x in range(symbols):  # small-loop(the symbols)
        own[x] /= rest
    held.append(own^)
    return True


def _length(v: List[Float64]) -> Float64:
    """The root of the sum of the squares."""
    var total = 0.0
    for k in range(len(v)):  # small-loop(the symbols)
        total += v[k] * v[k]
    return dsqrt64(total)


def _written(mut pool: Pool, quantity: List[Term], atoms: Atoms, mask: List[Bool]) -> Int:
    """A quantity as an expression: of each term its number, the args, the state."""
    var total = -1
    for k in range(len(quantity)):  # small-loop(a quantity's terms)
        var made = -1
        var state = -1
        for j in range(len(quantity[k].atoms)):  # small-loop(a term's atoms)
            var symbol = atoms.codes[quantity[k].atoms[j]] // 2
            var node = pool.symbol(symbol)
            if not mask[symbol]:
                state = node
                continue
            if quantity[k].powers[j] != 1:
                var power = pool.number(Float64(quantity[k].powers[j]))
                node = pool.made(_OPS_POW, node, power)
            made = node if made < 0 else pool.made(_OPS_MUL, made, node)
        made = state if made < 0 else pool.made(_OPS_MUL, made, state)
        var number = pool.number(abs(quantity[k].number))
        made = pool.made(_OPS_MUL, number, made)
        if total < 0:
            total = made if quantity[k].number > 0.0 else pool.minus(made)
        else:
            total = pool.made(_OPS_ADD if quantity[k].number > 0.0 else _OPS_SUB, total, made)
    return total


# ---------------------------------------------------------------- the null space


def _null(rows: List[List[Term]], atoms: Atoms, mask: List[Bool]) raises -> List[List[Float64]]:
    """The combinations of the equations `rows` in which every term cancels that is no derivative of a linear one: a number an equation each."""
    var count = len(rows)
    var place = Dict[String, Int]()
    var entries = List[List[_Entry]](capacity=count)
    var holders = List[List[Int]]()  # of each column the equations that hold it
    for e in range(count):  # driver-loop: over the equations
        var own = List[_Entry]()
        for k in range(len(rows[e])):  # small-loop(an equation's terms)
            if _moving(rows[e][k], atoms, mask) >= 0:
                continue
            var key = rows[e][k].key()
            var col = place.get(key, -1)
            if col < 0:
                col = len(holders)
                place[key^] = col
                holders.append(List[Int]())
            own.append(_Entry(col, rows[e][k].number))
            holders[col].append(e)
        entries.append(own^)
    # an equation that alone holds a term is in no law; what it held is then held by one fewer
    var alive = List[Bool](length=count, fill=True)
    var left = List[Int](capacity=len(holders))
    var waits = List[Int]()
    for c in range(len(holders)):  # small-loop(the columns)
        left.append(len(holders[c]))
        if left[c] == 1:
            waits.append(c)
    while len(waits) > 0:  # driver-loop: over the columns that one equation alone holds
        var c = waits.pop()
        for h in range(len(holders[c])):  # small-loop(a column's equations)
            var e = holders[c][h]
            if not alive[e]:
                continue
            alive[e] = False
            for k in range(len(entries[e])):  # small-loop(an equation's terms)
                var other = entries[e][k].col
                left[other] -= 1
                if left[other] == 1:
                    waits.append(other)
    var made = List[List[Float64]]()
    var bound = List[Int]()  # the equations that hold a term, all of them shared
    for e in range(count):  # driver-loop: over the equations
        if not alive[e]:
            continue
        if len(entries[e]) > 0:
            bound.append(e)
            continue
        var alone = List[Float64](length=count, fill=0.0)
        alone[e] = 1.0
        made.append(alone^)
    if len(bound) == 0:
        return made^
    var number = List[Int](length=len(holders), fill=-1)  # of each column its place among those that are left
    var cols = 0
    for c in range(len(holders)):  # small-loop(the columns)
        if left[c] > 0:
            number[c] = cols
            cols += 1
    if len(bound) * len(bound) >= _MOST_CELLS:
        raise _too_many(len(bound))
    # each row over its least number, each column over its own, and the factor that makes it whole
    var least = List[Float64](capacity=len(bound))
    var by_col = List[List[_Entry]](capacity=cols)  # (here `col` is the row's place in `bound`)
    for _ in range(cols):  # small-loop(the columns)
        by_col.append(List[_Entry]())
    for r in range(len(bound)):  # driver-loop: over the equations left
        ref own = entries[bound[r]]
        var size = abs(own[0].value)
        for k in range(1, len(own)):  # small-loop(an equation's terms)
            size = min(size, abs(own[k].value))
        least.append(size)
        for k in range(len(own)):  # small-loop(as above)
            by_col[number[own[k].col]].append(_Entry(r, own[k].value / size))
    var wide = len(bound)
    var taken = List[Int32]()
    var given = List[Int32]()
    var terms = 0
    for c in range(cols):  # driver-loop: over the columns
        var factor = _factor_of(by_col[c])
        for part in range(1 if factor > 0.0 else len(by_col[c])):  # small-loop(the column, or each of its numbers by itself)
            if (terms + 1 + wide) * wide > _MOST_CELLS:
                raise _too_many(wide)
            for _ in range(wide):  # small-loop(a row of the matrices)
                taken.append(Int32(0))
                given.append(Int32(0))
            for k in range(len(by_col[c])):  # small-loop(a column's numbers)
                if factor <= 0.0 and k != part:
                    continue
                var value = _near_whole(by_col[c][k].value * factor) if factor > 0.0 else 1.0
                if value > 0.0:
                    given[terms * wide + by_col[c][k].col] = Int32(Int(value))
                else:
                    taken[terms * wide + by_col[c][k].col] = Int32(Int(-value))
            terms += 1
    var whole = List[Int]()
    try:
        whole = whole_laws(taken, given, terms, wide)
    except problem:
        if String(problem).find("2147483647") < 0:
            raise problem^
        raise Error("ValueError: mojolearn.integrate: what these equations conserve cannot be found in whole numbers up to 2147483647: give the quantities you "
                    + "know to integrate.invariant_drift, as weights or as a program")
    for w in range(len(whole) // wide):  # driver-loop: over the laws
        var law = List[Float64](length=count, fill=0.0)
        for r in range(wide):  # small-loop(the equations left)
            law[bound[r]] = Float64(whole[w * wide + r]) / least[r]
        if _cancels(law, by_col, bound, least):
            made.append(law^)
    return made^


def _too_many(rows: Int) -> Error:
    return Error("ValueError: mojolearn.integrate: " + String(rows) + " equations of the system bind one another, by too many terms for a search for conserved "
                 + "quantities: give those you know to integrate.invariant_drift, as weights or as a program")


def _factor_of(column: List[_Entry]) -> Float64:
    """What a column is multiplied by to be whole numbers up to _MOST_WHOLE; 0 where nothing does it."""
    var size = abs(column[0].value)
    var most = size
    for k in range(len(column)):  # small-loop(a column's numbers)
        var value = abs(column[k].value)
        if not (value > 0.0 and value <= _LARGEST):
            return 0.0
        size = min(size, value)
        most = max(most, value)
    for factor in range(1, _MOST_WHOLE + 1):  # small-loop(the factors)
        if most * (Float64(factor) / size) > Float64(_MOST_WHOLE) + 0.5:  # (and so with every larger one)
            break
        var fits = True
        for k in range(len(column)):  # small-loop(a column's numbers)
            var value = abs(column[k].value) * (Float64(factor) / size)
            var whole = Float64(Int(value + 0.5))
            if whole > Float64(_MOST_WHOLE) or not (abs(value - whole) <= TERMS_ROUNDED * value):
                fits = False
                break
        if fits:
            return Float64(factor) / size
    return 0.0


def _cancels(law: List[Float64], by_col: List[List[_Entry]], bound: List[Int], least: List[Float64]) -> Bool:
    """Whether a law holds for the numbers as the equations have them."""
    for c in range(len(by_col)):  # driver-loop: over the columns
        var total = 0.0
        var size = 0.0
        for k in range(len(by_col[c])):  # small-loop(a column's numbers)
            var r = by_col[c][k].col
            if law[bound[r]] == 0.0:
                continue
            var part = law[bound[r]] * by_col[c][k].value * least[r]
            total += part
            size += abs(part)
        # (a number is off its whole one by TERMS_ROUNDED at most, and each term adds a rounding or so, 1.1e-16, a 64th of 1e-14 or less)
        if not (abs(total) <= TERMS_ROUNDED * (2.0 + Float64(len(by_col[c])) / 64.0) * size):
            return False
    return True
