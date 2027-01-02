# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN EXPRESSION AS A SUM OF TERMS, a number times powers of atoms each, like terms joined: the form in which "this is 0 whatever the quantities are" can
be read off (no term is left). Host, over a model's equations; no state but the table of atoms its caller holds.

THE ATOMS (`Atoms`). A symbol, a symbol's derivative and the time are atoms; so is everything that is no product and no sum: a function of something, a
power that is not whole, 1 over a sum. Such a one is known by the terms it is made of, in an order that does not depend on how they were written, so
exp(-k x) and exp(x (-k)) are one atom. Two atoms that are equal for a reason this table does not know (1 - sin(x)^2 and cos(x)^2) stay two: what is
found to cancel does cancel, and what is not found to may cancel all the same.

ROUNDING. Two like terms whose numbers cancel but for 1e-14 of them are gone, as where a node is made (equations/expr.mojo `_ROUNDED`): some 90 float64
roundings, more than what a few products of a model's numbers make, so two numbers that agree to fourteen digits count as one. A number beyond float64's
largest cancels nothing."""
from core.float_text import schema_float_repr
from equations.expr import EX_NUMBER, EX_RATE, EX_SYMBOL, EX_TIME, Pool
from usermodel.lower import _OPS_ADD, _OPS_DIV, _OPS_MUL, _OPS_POW, _OPS_SUB

comptime TERMS_ROUNDED = 1e-14
comptime _LARGEST = 1.7976931348623157e308
#: the most terms of one expression; what would have more is one atom
comptime _MOST_TERMS = 4096
#: the most terms that are told apart in what an atom is made of; one of more is like no other
comptime _MOST_INSIDE = 128
#: the highest whole power that is multiplied out
comptime _MOST_POWER = 8

#: an atom that is no symbol and no derivative of one
comptime ATOM_OTHER = -1
comptime ATOM_TIME = -2


struct Term(Copyable, Movable):
    """number * product of atoms[k] ** powers[k], the atoms rising, no power 0."""

    var number: Float64
    var atoms: List[Int]
    var powers: List[Int]

    def __init__(out self, number: Float64):
        self.number = number
        self.atoms = List[Int]()
        self.powers = List[Int]()

    def key(self) -> String:
        """What two like terms share."""
        var said = String("")
        for k in range(len(self.atoms)):  # small-loop(a term's atoms)
            said += String(self.atoms[k]) + "^" + String(self.powers[k]) + "*"
        return said^

    def power_of(self, atom: Int) -> Int:
        for k in range(len(self.atoms)):  # small-loop(a term's atoms)
            if self.atoms[k] == atom:
                return self.powers[k]
        return 0

    def times(self, other: Term, power: Int) -> Term:
        """This times `other` to the power 1 or -1."""
        var made = Term(self.number * other.number if power > 0 else self.number / other.number)
        var i = 0
        var j = 0
        while i < len(self.atoms) or j < len(other.atoms):  # small-loop(the atoms of both)
            if j == len(other.atoms) or (i < len(self.atoms) and self.atoms[i] < other.atoms[j]):
                made.atoms.append(self.atoms[i])
                made.powers.append(self.powers[i])
                i += 1
            elif i == len(self.atoms) or other.atoms[j] < self.atoms[i]:
                made.atoms.append(other.atoms[j])
                made.powers.append(power * other.powers[j])
                j += 1
            else:
                var both = self.powers[i] + power * other.powers[j]
                if both != 0:
                    made.atoms.append(self.atoms[i])
                    made.powers.append(both)
                i += 1
                j += 1
        return made^


def term_of(atom: Int) -> Term:
    var one = Term(1.0)
    one.atoms.append(atom)
    one.powers.append(1)
    return one^


def joined(terms: List[Term]) -> List[Term]:
    """Like terms as one, in the order of the first of each; none whose number is 0."""
    var place = Dict[String, Int]()
    var made = List[Term]()
    var sizes = List[Float64]()
    for k in range(len(terms)):  # driver-loop: over an expression's terms
        var key = terms[k].key()
        var at = place.get(key, -1)
        if at < 0:
            place[key] = len(made)
            made.append(terms[k].copy())
            sizes.append(abs(terms[k].number))
        else:
            made[at].number += terms[k].number
            sizes[at] += abs(terms[k].number)
    var left = List[Term]()
    for k in range(len(made)):  # driver-loop: over the terms told apart
        if abs(made[k].number) <= TERMS_ROUNDED * sizes[k] and sizes[k] <= _LARGEST:  # (what float64 does not hold has not cancelled)
            continue
        left.append(made[k].copy())
    return left^


struct Atoms(Movable):
    """The atoms met so far: of each its key and the `unknown_code` of a symbol (equations/expr.mojo), ATOM_TIME or ATOM_OTHER."""

    var places: Dict[String, Int]
    var codes: List[Int]

    def __init__(out self):
        self.places = Dict[String, Int]()
        self.codes = List[Int]()

    def atom(mut self, key: String, code: Int) -> Int:
        var at = self.places.get(key, -1)
        if at < 0:
            at = len(self.codes)
            self.places[key.copy()] = at
            self.codes.append(code)
        return at

    def unknown(mut self, code: Int) -> Int:
        """The atom of a symbol or of a derivative."""
        return self.atom("u" + String(code), code)

    def _inside(self, terms: List[Term], node: Int) -> String:
        """What an atom is made of, whatever order it was written in; of very many terms the node alone, which no other atom is."""
        if len(terms) > _MOST_INSIDE:
            return "node" + String(node)
        var said = List[String]()
        for k in range(len(terms)):  # small-loop(at most _MOST_INSIDE terms)
            var one = schema_float_repr(terms[k].number) + "*" + terms[k].key()
            var at = len(said)
            while at > 0 and one < said[at - 1]:  # small-loop(one insertion)
                at -= 1
            said.insert(at, one^)
        var whole = String("")
        for k in range(len(said)):  # small-loop(as above)
            whole += said[k] + "+"
        return whole^

    def expanded(mut self, mut pool: Pool, root: Int) raises -> List[Term]:
        """The expression at `root` as terms (module note)."""
        var order = pool.order(root)
        var found = Dict[Int, List[Term]]()
        for e in range(len(order)):  # driver-loop: over an expression's nodes
            var k = order[e]
            var n = pool.nodes[k]
            var made = List[Term]()
            if n.op == EX_NUMBER:
                if n.value != 0.0:
                    made.append(Term(n.value))
            elif n.op == EX_SYMBOL or n.op == EX_RATE:
                made.append(term_of(self.unknown(n.unknown())))
            elif n.op == EX_TIME:
                made.append(term_of(self.atom(String("time"), ATOM_TIME)))
            else:
                var a = found[n.a].copy()
                var b = found[n.b].copy() if n.b >= 0 else List[Term]()
                var told = True  # whether the terms say the operation; else it is an atom
                if n.op == _OPS_ADD or n.op == _OPS_SUB:
                    for j in range(len(b)):  # small-loop(a side's terms)
                        var one = b[j].copy()
                        if n.op == _OPS_SUB:
                            one.number = -one.number
                        a.append(one^)
                    made = joined(a)
                elif n.op == _OPS_MUL and len(a) * len(b) <= _MOST_TERMS:
                    made = _products(a, b)
                elif n.op == _OPS_DIV and len(b) >= 1:
                    var under = self._alone(b, n.b)  # (1 over a sum is an atom)
                    for j in range(len(a)):  # small-loop(a side's terms)
                        made.append(a[j].times(under, -1))
                elif n.op == _OPS_POW and _whole_power(pool, n.b) != 0:
                    told = self._powers(a, n.a, _whole_power(pool, n.b), made)
                else:
                    told = False
                if not told:
                    made = List[Term]()
                    var key = String(n.op) + "(" + self._inside(a, n.a) + ("," + self._inside(b, n.b) if n.b >= 0 else String("")) + ")"
                    made.append(term_of(self.atom(key, ATOM_OTHER)))
            found[k] = made^
        return found[root].copy()

    def _alone(mut self, terms: List[Term], node: Int) -> Term:
        """One term for a sum, which is not 0: its own, or an atom made of it."""
        if len(terms) == 1:
            return terms[0].copy()
        var key = "(" + self._inside(terms, node) + ")"
        return term_of(self.atom(key, ATOM_OTHER))

    def _powers(mut self, base: List[Term], node: Int, power: Int, mut made: List[Term]) -> Bool:
        """A whole power of a sum, into `made`: multiplied out where it is small, else the power of one term. False: too many factors."""
        if len(base) == 0:
            return power > 0
        if len(base) == 1 or power < 0 or power > _MOST_POWER:
            if abs(power) > 64:
                return False
            var one = self._alone(base, node)
            var whole = Term(1.0)
            for _ in range(abs(power)):  # small-loop(at most 64 factors)
                whole = whole.times(one, 1 if power > 0 else -1)
            made.append(whole^)
            return True
        var grown = List[Term]()
        grown.append(Term(1.0))
        for _ in range(power):  # small-loop(at most _MOST_POWER factors)
            if len(grown) * len(base) > _MOST_TERMS:
                return False
            grown = _products(grown, base)
        made = grown^
        return True


def _whole_power(pool: Pool, k: Int) -> Int:
    """The whole number, other than 0, that a power is; 0 for any other."""
    var n = pool.nodes[k]
    if n.op != EX_NUMBER or abs(n.value) > 1e6 or Float64(Int(n.value)) != n.value:
        return 0
    return Int(n.value)


def _products(a: List[Term], b: List[Term]) -> List[Term]:
    var made = List[Term](capacity=len(a) * len(b))
    for i in range(len(a)):  # driver-loop: over the terms of one factor
        for j in range(len(b)):  # small-loop(the other's)
            made.append(a[i].times(b[j], 1))
    return joined(made)
