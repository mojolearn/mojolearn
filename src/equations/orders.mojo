# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW OFTEN EACH EQUATION HAS TO BE DIFFERENTIATED IN TIME (C. C. Pantelides, "The consistent initialization of differential-algebraic systems", SIAM
J. Sci. Stat. Comput. 9, 1988), so that the equations so differentiated determine the highest derivative of every variable: the structural analysis of a
system whose index is above 1. Read from which variable stands in which equation and to which order, and from no number.

THE STEPS. c[i] says how often equation i is differentiated, 0 at first; d[j] the highest derivative of variable j in the equations so differentiated,
the largest of sigma(i, j) + c[i], sigma the order of j in the declared equation i. Equation i holds the highest derivative of j where the two are equal.
The equations are matched with those highest derivatives (the library's own maximum_bipartite_matching). Where one is left over, the equations that
alternating paths lead to from it hold one variable fewer than they are (equations/structure.mojo `_reached`): all of them are differentiated once more.
Until every equation has a variable of its own. Every equation reached needs its step whichever is taken first, so those of all the equations left over
are taken together, one matching a round; the first round's is the structure's own, so a system of index 0 or 1 pays none. It ends for every system in which each equation has a variable once a state counts with its derivative, which
is what Structure.index == 2 says; any other system is refused before (INDEX_SINGULAR), by its equations' names.

THE INDEX is the most differentiations, and 1 more where a variable is algebraic, d[j] = 0 (J. D. Pryce, 2001).

Host, once a call, over a model's equations; no state."""
from core.int_sort import sort_ints
from equations.structure import Structure, _matched, _reached


struct Orders(Movable):
    var times: List[Int]       # c: of each equation how often it is differentiated
    var highest: List[Int]     # d: of each of Structure.variables the order of its highest derivative
    var rows: List[List[Int]]  # of each equation, so differentiated, the variables whose highest derivative is in it, by their places, rising
    var matching: List[Int]    # of each equation its variable
    var owner: List[Int]       # of each variable its equation
    var index: Int

    def __init__(out self, symbols: Int, t: Structure) raises:
        """Of a structure of index 0, 1 or 2; `symbols`: how many symbols the system has."""
        var count = len(t.held)
        var wide = len(t.variables)
        self.times = List[Int](length=count, fill=0)
        self.highest = List[Int](length=wide, fill=0)
        self.rows = List[List[Int]]()
        self.matching = List[Int]()
        self.owner = List[Int]()
        self.index = t.index
        var place = List[Int](length=symbols, fill=-1)
        for j in range(wide):  # small-loop(the variables)
            place[t.variables[j]] = j
        var first = True
        while True:  # driver-loop: over the differentiations
            for e in range(count):  # driver-loop: over the equations
                for k in range(len(t.held[e])):  # small-loop(an equation's symbols)
                    var code = t.held[e][k]
                    self.highest[place[code // 2]] = max(self.highest[place[code // 2]], code % 2 + self.times[e])
            self.rows = List[List[Int]]()
            for e in range(count):  # driver-loop: over the equations
                var own = List[Int]()
                for k in range(len(t.held[e])):  # small-loop(an equation's symbols)
                    var code = t.held[e][k]
                    if code % 2 + self.times[e] == self.highest[place[code // 2]]:
                        own.append(place[code // 2])
                sort_ints(own)
                self.rows.append(own^)
            # (before any differentiation the graph is the structure's own, a variable an unknown in the same order, and so is its matching)
            self.matching = t.matching.copy() if first else _matched(self.rows, wide)
            first = False
            self.owner = List[Int](length=wide, fill=-1)
            var whole = True
            for e in range(count):  # small-loop(the equations)
                if self.matching[e] >= 0:
                    self.owner[self.matching[e]] = e
                else:
                    whole = False
            if whole:
                break
            var behind = _reached(self.matching, self.rows, self.owner)
            for k in range(len(behind)):  # small-loop(the equations left over, and those reached)
                self.times[behind[k]] += 1
                if self.times[behind[k]] > count:  # (no equation is differentiated more often than there are equations)
                    raise Error("RuntimeError: mojolearn equations: the structural analysis does not end")
        if t.index == 2:
            self.index = 0
            for e in range(count):  # small-loop(the equations)
                self.index = max(self.index, self.times[e])
            for j in range(wide):  # small-loop(the variables)
                if self.highest[j] == 0:
                    self.index += 1
                    break

    def quantities(self) -> Int:
        """The degrees of freedom: how many quantities may be chosen at the start, the numbers of the solver's differential states."""
        var free = 0
        for j in range(len(self.highest)):  # small-loop(the variables)
            free += self.highest[j]
        for e in range(len(self.times)):  # small-loop(the equations)
            free -= self.times[e]
        return free
