# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A REACTION NETWORK as its two whole-number matrices, a row a reaction and a column a species: what a reaction takes and what it makes. What
follows from them alone is worked out here, in whole numbers, so nothing is rounded:

  the stoichiometry N, (species, reactions): made less taken
  the conservation laws: a basis of the l with l N = 0, by fraction-free elimination (`left_null`)
  the complexes (the distinct sides of the reactions), the linkage classes (the parts of the graph whose edges are the reactions) and the
  deficiency, complexes - linkage classes - rank N (M. Feinberg, Chem. Eng. Sci. 42 (1987) 2229)
  the reversible pairs: two reactions that turn each other's sides round
  the pattern of the rate equations' Jacobian: entry (i, j) where a reaction that changes species i has a rate that reads species j
  the tables the simulation reads (`net_tables`)

ON THE HOST, once a call: these are the model's structure, of the size of the two matrices, which the caller gives on the host; no number of a
simulation or of a batch passes here. No state."""
from sde.network_words import (
    LAW_HILL, LAW_MASS, NP_BY_AT, NP_BY_MANY, NP_BY_PTR, NP_COPIES, NP_IN_AT, NP_IN_MANY, NP_IN_PTR, NP_LAW, NP_NEXT_AT, NP_NEXT_PTR, NP_OF_AT,
    NP_OF_MANY, NP_OF_PTR, NP_ORDER, NP_READS,
)

#: the largest entry of a side and the largest number an elimination may hold (a product of two stays in an int64)
comptime NET_MOST_COPIES = 1000
comptime _MOST = 2147483647


struct Network(Copyable, Movable):
    """The two matrices, row by row, and each reaction's law with the species it reads (mass action reads what it takes)."""

    var species: Int
    var reactions: Int
    var taken: List[Int]   # reactions x species
    var made: List[Int]
    var laws: List[Int]    # LAW_*
    var reads: List[Int]   # the species a law that is not mass action reads; -1 for mass action
    var whole: Bool        # a caller's program reads every species

    def __init__(out self, species: Int, reactions: Int, var taken: List[Int], var made: List[Int]):
        self.species = species
        self.reactions = reactions
        self.taken = taken^
        self.made = made^
        self.laws = List[Int](length=reactions, fill=LAW_MASS)
        self.reads = List[Int](length=reactions, fill=-1)
        self.whole = False

    def change(self, r: Int, i: Int) -> Int:
        return self.made[r * self.species + i] - self.taken[r * self.species + i]

    def by_mass(self) -> Bool:
        """Whether every law is mass action: the rates are then one number a reaction."""
        for r in range(self.reactions):  # small-loop(the reactions)
            if self.laws[r] != LAW_MASS:
                return False
        return True

    def read_by(self, r: Int, i: Int) -> Bool:
        """Whether reaction r's rate reads species i. (A reaction that lacks what it takes does not fire, whatever its law.)"""
        return self.whole or self.reads[r] == i or (self.laws[r] == LAW_MASS and self.taken[r * self.species + i] > 0)


def _gcd(a: Int, b: Int) -> Int:
    var x = -a if a < 0 else a
    var y = -b if b < 0 else b
    while y != 0:  # small-loop(Euclid's steps)
        var rest = x % y
        x = y
        y = rest
    return x


def _reduced(mut rows: List[Int], at: Int, width: Int, where: String) raises:
    """A row divided by the greatest common divisor of its numbers, which then must stay where a product of two fits."""
    var common = 0
    for j in range(width):  # small-loop(a row)
        common = _gcd(common, rows[at + j])
    for j in range(width):  # small-loop(a row)
        if common > 1:
            rows[at + j] = rows[at + j] // common
        if rows[at + j] > _MOST or rows[at + j] < -_MOST:
            raise Error("ValueError: " + where + ": the conservation laws of this network need whole numbers above 2147483647")


def left_null(n: Network, mut rank: Int, where: String) raises -> List[Int]:
    """A basis of the whole-number vectors l, one number a species, with l N = 0, a row each; and N's rank.

    The matrix (N | I), a row a species, is brought to reduced echelon form by rows over the whole numbers: a row is replaced by p row - q pivot row,
    p the pivot and q the entry it removes, and divided by its common divisor, so every row stays a combination of species with whole
    weights. Where the left half is 0, the right half is a law. Each is given with its first number above 0."""
    var s = n.species
    var width = n.reactions + s
    var rows = List[Int](length=s * width, fill=0)
    for i in range(s):  # driver-loop: over the model's species
        for r in range(n.reactions):  # small-loop(the reactions)
            rows[i * width + r] = n.change(r, i)
        rows[i * width + n.reactions + i] = 1
    rank = 0
    for r in range(n.reactions):  # driver-loop: over the model's reactions (each pivot reads the rows the last one left)
        var pivot = -1
        for i in range(rank, s):  # small-loop(the species)
            if rows[i * width + r] != 0:
                pivot = i
                break
        if pivot < 0:
            continue
        if pivot != rank:
            for j in range(width):  # small-loop(a row)
                var held = rows[pivot * width + j]
                rows[pivot * width + j] = rows[rank * width + j]
                rows[rank * width + j] = held
        var p = rows[rank * width + r]
        for i in range(s):  # small-loop(the species)
            var q = rows[i * width + r]
            if i == rank or q == 0:
                continue
            var common = _gcd(p, q)
            var keeps = p // common
            var takes = q // common
            for j in range(width):  # small-loop(a row)
                rows[i * width + j] = keeps * rows[i * width + j] - takes * rows[rank * width + j]
            _reduced(rows, i * width, width, where)
        rank += 1
        if rank == s:
            break
    # THE LAWS reduced among themselves, so that the basis is one: each law's first species is in no other
    var laws = List[Int]()
    var count = s - rank
    for i in range(rank, s):  # small-loop(the laws)
        for j in range(s):  # small-loop(the species)
            laws.append(rows[i * width + n.reactions + j])
    var done = 0
    for j in range(s):  # small-loop(the species)
        if done == count:
            break
        var pivot = -1
        for i in range(done, count):  # small-loop(the laws)
            if laws[i * s + j] != 0:
                pivot = i
                break
        if pivot < 0:
            continue
        for e in range(s):  # small-loop(a law)
            var held = laws[pivot * s + e]
            laws[pivot * s + e] = laws[done * s + e]
            laws[done * s + e] = held
        if laws[done * s + j] < 0:
            for e in range(s):  # small-loop(a law)
                laws[done * s + e] = -laws[done * s + e]
        var p = laws[done * s + j]
        for i in range(count):  # small-loop(the laws)
            var q = laws[i * s + j]
            if i == done or q == 0:
                continue
            var common = _gcd(p, q)
            var keeps = p // common
            var takes = q // common
            for e in range(s):  # small-loop(a law)
                laws[i * s + e] = keeps * laws[i * s + e] - takes * laws[done * s + e]
            _reduced(laws, i * s, s, where)
        _reduced(laws, done * s, s, where)
        done += 1
    return laws^


struct Complexes(Movable):
    """The distinct sides of the reactions, numbered as they are first met: each reaction's left one, then its right one."""

    var count: Int
    var left: List[Int]    # a reaction's own
    var right: List[Int]
    var classes: Int       # the linkage classes
    var reverse: List[Int]   # the reaction that turns this one round, or -1

    def __init__(out self, n: Network):
        var s = n.species
        self.count = 0
        self.left = List[Int]()
        self.right = List[Int]()
        self.reverse = List[Int]()
        var sides = List[Int]()
        for r in range(n.reactions):  # driver-loop: over the model's reactions (a side is compared with those met before it)
            for side in range(2):  # small-loop(what it takes, what it makes)
                var which = -1
                for c in range(self.count):  # small-loop(the sides met)
                    var same = True
                    for i in range(s):  # small-loop(the species)
                        if sides[c * s + i] != (n.taken[r * s + i] if side == 0 else n.made[r * s + i]):
                            same = False
                            break
                    if same:
                        which = c
                        break
                if which < 0:
                    which = self.count
                    self.count += 1
                    for i in range(s):  # small-loop(the species)
                        sides.append(n.taken[r * s + i] if side == 0 else n.made[r * s + i])
                if side == 0:
                    self.left.append(which)
                else:
                    self.right.append(which)
        # the parts of the graph: two joined sides take the smaller of their parts' numbers
        var part = List[Int]()
        for c in range(self.count):  # small-loop(the sides)
            part.append(c)
        self.classes = self.count
        for r in range(n.reactions):  # small-loop(the reactions)
            var a = part[self.left[r]]
            var b = part[self.right[r]]
            if a == b:
                continue
            self.classes -= 1
            for c in range(self.count):  # small-loop(the sides)
                if part[c] == max(a, b):
                    part[c] = min(a, b)
        for r in range(n.reactions):  # small-loop(the reactions)
            var other = -1
            for q in range(n.reactions):  # small-loop(the reactions)
                if self.left[q] == self.right[r] and self.right[q] == self.left[r] and q != r:
                    other = q
                    break
            self.reverse.append(other)


def jacobian_pattern(n: Network) -> List[Int32]:
    """(species, species), 1 where the rate equations' derivative may be other than 0."""
    var s = n.species
    var pattern = List[Int32](length=s * s, fill=Int32(0))
    for r in range(n.reactions):  # driver-loop: over the model's reactions
        for i in range(s):  # small-loop(the species)
            if n.change(r, i) == 0:
                continue
            for j in range(s):  # small-loop(the species)
                if n.read_by(r, j):
                    pattern[i * s + j] = Int32(1)
    return pattern^


def net_tables(n: Network, mut spec: List[Int]):
    """The tables behind the call's first NP_HEAD ints (sde/network_words.mojo), each one's place in its own word."""
    var s = n.species
    var reactions = n.reactions
    spec[NP_LAW] = len(spec)
    spec.extend(n.laws.copy())
    spec[NP_READS] = len(spec)
    spec.extend(n.reads.copy())
    var starts: List[Int] = [NP_IN_PTR, NP_BY_PTR, NP_OF_PTR, NP_NEXT_PTR]
    var ats: List[Int] = [NP_IN_AT, NP_BY_AT, NP_OF_AT, NP_NEXT_AT]
    # the reactions whose rate reads a species (what it takes is read by every law: a reaction that lacks it does not fire). A caller's program is
    # evaluated whole at every turn, so its call reads no such table, and has none
    var reader_ptr: List[Int] = [0]
    var readers = List[Int]()
    for i in range(s):  # driver-loop: over the model's species
        for r in range(reactions):  # small-loop(the reactions)
            if not n.whole and (n.read_by(r, i) or n.taken[r * s + i] > 0):
                readers.append(r)
        reader_ptr.append(len(readers))
    var met = List[Int](length=reactions, fill=-1)  # the last reaction a reader was listed for
    for which in range(4):  # small-loop(taken, changed, a species' reactions, a reaction's readers)
        var outer = s if which == 2 else reactions
        var inner = s if which < 2 else (reactions if which == 2 else 0)
        var pointers: List[Int] = [0]
        var at = List[Int]()
        var many = List[Int]()
        for a in range(outer):  # driver-loop: over the model's reactions or species
            if which == 3:
                for i in range(s):  # small-loop(the species)
                    if n.change(a, i) == 0:
                        continue
                    for e in range(reader_ptr[i], reader_ptr[i + 1]):  # small-loop(its readers)
                        if met[readers[e]] != a:
                            met[readers[e]] = a
                            at.append(readers[e])
            for b in range(inner):  # small-loop(the species or the reactions)
                var v: Int
                if which == 0:
                    v = n.taken[a * s + b]
                elif which == 1:
                    v = n.change(a, b)
                else:
                    v = n.change(b, a)
                if v != 0:
                    at.append(b)
                    many.append(v)
            pointers.append(len(at))
        spec[starts[which]] = len(spec)
        spec.extend(pointers^)
        spec[ats[which]] = len(spec)
        spec.extend(at^)
        if which < 3:
            var places: List[Int] = [NP_IN_MANY, NP_BY_MANY, NP_OF_MANY]
            spec[places[which]] = len(spec)
            spec.extend(many^)
    var orders = List[Int]()
    var copies = List[Int]()
    for i in range(s):  # driver-loop: over the model's species
        var order = 1 if n.whole else 0
        var most = 1
        var hill = False
        for r in range(reactions):  # small-loop(the reactions)
            if n.reads[r] == i:
                order = max(order, 1)
                hill = hill or n.laws[r] == LAW_HILL
            var mine = n.taken[r * s + i]
            if mine == 0 or n.laws[r] != LAW_MASS:
                continue
            var whole = 0
            for j in range(s):  # small-loop(the species)
                whole += n.taken[r * s + j]
            if whole > order:
                order = whole
                most = mine
            elif whole == order:
                most = max(most, mine)
        orders.append(order)
        copies.append(-1 - most if hill else most)
    spec[NP_ORDER] = len(spec)
    spec.extend(orders^)
    spec[NP_COPIES] = len(spec)
    spec.extend(copies^)
