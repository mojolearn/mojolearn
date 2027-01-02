# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A SYSTEM'S EQUATIONS DETERMINE, read from which unknowns stand in which equations and from no number.

THE UNKNOWNS of a moment: the derivative of each state whose derivative stands in an equation (the state itself is known then), and every other
state and variable. THE GRAPH joins each equation with the unknowns in it (`Structure.rows`); `Structure.held` joins it with every state too, as itself
or as its derivative, which is what an index reduction walks (C. C. Pantelides, 1988).

  the matching      an equation for each unknown: the library's maximum_bipartite_matching
  the subsystems    the parts that share no unknown: connected_components
  the blocks        the least parts that can be solved one after another (the block lower triangular form: I. S. Duff and J. K. Reid, 1978): the strong
                    components of "equation e holds the unknown that equation f determines", then f's block before e's, the one with the lowest
                    equation first where several may come
  the index         0: no algebraic equation; 1: every unknown has its equation; 2: at least 2, the equations have to be differentiated in time before
                    they determine every unknown (each has an equation once a state counts with its derivative), how often and so which index
                    equations/orders.mojo says; -1: they never do
  what is missing   from an unknown without an equation, every unknown that could be the one left out instead (and so of equations)

The two graph functions are called by their names through the C functions, as a caller calls them, so no second copy of them stands here: on a GPU
library they run there, and their few words come back. Everything else is host work over a model's equations and names, never over data (each loop says
what it is over); once a call; no state.

WHAT THE INDEX REDUCTION READS (equations/orders.mojo Pantelides' algorithm, equations/reduction.mojo dummy derivatives):
  `connected(s)`      writes the connections' equations behind the declared ones, once; `s.left[e]`, `s.right[e]` are then equation e's sides in `s.pool`
  `Structure.held`    of each equation every state and variable in it as `unknown_code(symbol, rate)` = 2 symbol + (1: its derivative in time), each once,
                      in the order they stand: the whole graph (system_structure's `occurrence`: 1 itself, 2 its derivative, 3 both)
  `Structure.rows`    the same restricted to the unknowns of a moment, by their places in `Structure.unknowns`, rising (`incidence`)
  `Structure.matching`, `owner`   an equation's unknown and an unknown's equation by those places, -1 for none (`matching`)
  `Structure.index`   2 exactly where each equation can have a variable of its own once a state counts with its derivative: where the reduction ends
`_matched(rows, cols)` matches any other graph of the same form."""
from core.c_array_block import C_LAYOUT_SPARSE, C_SPARSE_CSR, CArrayBlock, c_sparse_words
from core.device_lent import lent_home
from core.fn_f5_shared import f5_read
from core.int_sort import sort_ints
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.member_schema_types import SCHEMA_VALUE_TEXT, SchemaValue
from core.result_store import result_at, result_field
from core.verify_c import verify_c_function_call, verify_c_function_find, verify_c_result_free
from equations.expr import EX_SYMBOL, unknown_code
from equations.system import PARAMETER, PORT_ACROSS, PORT_FLOW, PORT_INPUT, System
from usermodel.lower import _OPS_ADD, _OPS_SUB

comptime INDEX_SINGULAR = -1


struct Graph(Movable):
    """Edges from rows to columns, a row after another."""

    var rows: Int
    var cols: Int
    var first: List[Int32]
    var to: List[Int32]

    def __init__(out self, rows: List[List[Int]], cols: Int):
        self.rows = len(rows)
        self.cols = cols
        self.first = List[Int32](capacity=len(rows) + 1)
        self.to = List[Int32]()
        self.first.append(Int32(0))
        for e in range(len(rows)):  # driver-loop: over the equations
            for k in range(len(rows[e])):  # small-loop(an equation's unknowns)
                self.to.append(Int32(rows[e][k]))
            self.first.append(Int32(len(self.to)))

    def asked(self, function: String, graph: String, key: String, word: String, answer: String, count: Int) raises -> List[Int]:
        """The `count` whole numbers `answer` of a graph function of the library, its argument `key` the text `word`."""
        var keys: List[String] = [key.copy()]
        var values = List[SchemaValue]()
        values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, word.copy()))
        var block = CArrayBlock()
        var dims: List[Int] = [self.rows, self.cols]
        var scalars = List[Float64](length=1, fill=0.0)  # (a count of components)
        block.add_described(graph, c_sparse_words(C_SPARSE_CSR, self.rows, self.cols, len(self.to), 0, MEMBER_F32, Int(self.to.unsafe_ptr()), MEMBER_I32,
                                                  Int(self.first.unsafe_ptr()), MEMBER_I32), C_LAYOUT_SPARSE, dims)
        var handle = verify_c_function_call(verify_c_function_find(function), keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                            block.dtypes, Int(scalars.unsafe_ptr()), 1)
        _ = len(block.extents)  # read through their addresses during the call
        _ = len(block.descs)
        _ = len(self.to)
        _ = len(self.first)
        _ = len(scalars)
        var found = List[Int](capacity=count)
        try:
            var kept = result_at(handle)
            ref made = kept[].arrays[result_field(kept, answer)]
            var words = lent_home[DType.int32](made.device_word(0), count) if made.on_device() else f5_read[DType.int32](made, count)
            for k in range(count):  # small-loop(a label a node)
                found.append(Int(words[k]))
        except problem:
            verify_c_result_free(handle)
            raise problem^
        verify_c_result_free(handle)
        return found^


def _labels(rows: List[List[Int]], nodes: Int, strong: Bool) raises -> List[Int]:
    """The components of a graph of `nodes` nodes, whose edges are `rows`, numbered by their lowest node."""
    var graph = Graph(rows, nodes)
    if len(graph.to) == 0:
        var apart = List[Int](capacity=nodes)
        for k in range(nodes):  # small-loop(the nodes, none joined)
            apart.append(k)
        return apart^
    var word = String("strong") if strong else String("weak")
    return graph.asked("sparse.csgraph.connected_components", "csgraph", "connection", word, "labels", nodes)


def _matched(rows: List[List[Int]], cols: Int) raises -> List[Int]:
    """Of each row the column a largest matching gives it, -1 for none."""
    var graph = Graph(rows, cols)
    if len(graph.to) == 0:
        return List[Int](length=len(rows), fill=-1)
    return graph.asked("sparse.csgraph.maximum_bipartite_matching", "graph", "perm_type", "column", "perm", len(rows))


# ---------------------------------------------------------------- the connections' equations


def connected(mut s: System) raises -> Int:
    """The equations of the system's connections (equations/system.mojo A CONNECTION) written behind its own; how many were its own."""
    var own = len(s.left)
    var ends = List[Int]()  # a port and the side it is connected on: 2 symbol + (1: its outer side)
    var place = Dict[Int, Int]()
    var joined = List[List[Int]]()
    for k in range(len(s.links)):  # driver-loop: over the connections
        var one = s.links[k]
        if s.symbols[one.a].port >= PORT_INPUT:
            var a = s.pool.symbol(one.a)
            var b = s.pool.symbol(one.b)
            s.left.append(a)
            s.right.append(b)
            continue
        var sides: List[Int] = [2 * one.a + (1 if one.outer_a else 0), 2 * one.b + (1 if one.outer_b else 0)]
        for e in range(2):  # small-loop(a connection's two ends)
            if sides[e] not in place:
                place[sides[e]] = len(ends)
                ends.append(sides[e])
                joined.append(List[Int]())
        joined[place[sides[0]]].append(place[sides[1]])
    var labels = _labels(joined, len(ends), False)
    for k in range(len(ends)):  # driver-loop: over the connected ports
        if labels[k] < 0:
            continue
        var port = s.symbols[ends[k] // 2].port
        var total = -1
        var label = labels[k]
        for e in range(k, len(ends)):  # driver-loop: over the ports of one connection
            if labels[e] != label:
                continue
            labels[e] = -1
            var here = s.pool.symbol(ends[e] // 2)
            if port == PORT_ACROSS:
                if e > k and ends[e] // 2 != ends[k] // 2:
                    var lowest = s.pool.symbol(ends[k] // 2)
                    s.left.append(here)
                    s.right.append(lowest)
            elif total < 0:
                total = here if ends[e] % 2 == 0 else s.pool.minus(here)
            else:
                total = s.pool.made(_OPS_ADD if ends[e] % 2 == 0 else _OPS_SUB, total, here)
        if port == PORT_FLOW:
            var nothing = s.pool.number(0.0)
            s.left.append(total)
            s.right.append(nothing)
    for k in range(len(s.symbols)):  # driver-loop: over the symbols
        if s.symbols[k].port == PORT_FLOW and 2 * k not in place:  # (nothing outside is connected to it)
            var alone = s.pool.symbol(k)
            var nothing = s.pool.number(0.0)
            s.left.append(alone)
            s.right.append(nothing)
    return own


def numbers_of(s: System) -> List[Int]:
    """The symbols that are numbers of args, in their order: the parameters, and the inputs that nothing is connected to."""
    var taken = s.taken()
    var found = List[Int]()
    for k in range(len(s.symbols)):  # small-loop(the symbols)
        if s.symbols[k].kind == PARAMETER or (s.symbols[k].port == PORT_INPUT and not taken[k]):
            found.append(k)
    return found^


# ---------------------------------------------------------------- the structure


struct Structure(Movable):
    var own: Int                  # the equations declared; those behind them are the connections'
    var numbers: List[Int]        # the symbols of args
    var variables: List[Int]      # every other symbol, in its order
    var unknowns: List[Int]       # unknown_code of each unknown, in its symbol's order
    var column: List[Int]         # of each unknown_code its place among them, -1 for what is known
    var rows: List[List[Int]]     # of each equation the unknowns in it, by their places, rising
    var held: List[List[Int]]     # of each equation every state and variable in it, as `unknown_code`
    var matching: List[Int]       # of each equation its unknown, -1 for none
    var owner: List[Int]          # of each unknown its equation, -1 for none
    var subsystem: List[Int]      # of each equation its part
    var block: List[Int]          # of each equation the place of its block in the order of solution; -1 where there is no order
    var index: Int

    def __init__(out self, mut s: System) raises:
        """The structure of a system, whose connections' equations are written into it here."""
        self.own = connected(s)
        self.numbers = numbers_of(s)
        self.variables = List[Int]()
        self.unknowns = List[Int]()
        self.column = List[Int](length=2 * len(s.symbols), fill=-1)
        self.rows = List[List[Int]]()
        self.held = List[List[Int]]()
        self.index = 0
        var given = List[Bool](length=len(s.symbols), fill=False)
        for k in range(len(self.numbers)):  # small-loop(the numbers of args)
            given[self.numbers[k]] = True
        var rated = List[Bool](length=len(s.symbols), fill=False)
        for e in range(len(s.left)):  # driver-loop: over the equations
            var both = s.pool.put(_OPS_SUB, s.left[e], s.right[e], 0.0)
            var codes = s.pool.unknowns(both)
            var kept = List[Int]()
            for k in range(len(codes)):  # small-loop(an equation's symbols)
                if given[codes[k] // 2]:
                    continue
                kept.append(codes[k])
                if codes[k] % 2 == 1:
                    rated[codes[k] // 2] = True
            self.held.append(kept^)
        for k in range(len(s.symbols)):  # driver-loop: over the symbols
            if given[k]:
                continue
            self.variables.append(k)
            var code = unknown_code(k, rated[k])
            self.column[code] = len(self.unknowns)
            self.unknowns.append(code)
        var count = len(self.unknowns)
        for e in range(len(self.held)):  # driver-loop: over the equations
            var marks = List[Int]()
            for k in range(len(self.held[e])):  # small-loop(an equation's symbols)
                var c = self.column[self.held[e][k]]
                if c >= 0:
                    marks.append(c)
            sort_ints(marks)
            self.rows.append(marks^)
        self.matching = _matched(self.rows, count)
        self.owner = List[Int](length=count, fill=-1)
        var full = len(self.rows) == count
        for e in range(len(self.matching)):  # small-loop(the equations)
            if self.matching[e] >= 0:
                self.owner[self.matching[e]] = e
            else:
                full = False
        # the subsystems: the equations and, behind them, the unknowns as the nodes of one graph
        var nodes = len(self.rows) + count
        var joined = List[List[Int]](capacity=nodes)
        for e in range(len(self.rows)):  # driver-loop: over the equations
            var to = List[Int](capacity=len(self.rows[e]))
            for k in range(len(self.rows[e])):  # small-loop(an equation's unknowns)
                to.append(len(self.rows) + self.rows[e][k])
            joined.append(to^)
        for _ in range(count):  # small-loop(the unknowns)
            joined.append(List[Int]())
        var parts = _labels(joined, nodes, False)
        self.subsystem = List[Int](capacity=len(self.rows))
        for e in range(len(self.rows)):  # small-loop(the equations)
            self.subsystem.append(parts[e])
        self.block = List[Int](length=len(self.rows), fill=-1)
        if full:
            self.block = _blocks(self.rows, self.owner)
            for e in range(len(self.rows)):  # small-loop(the equations)
                if self.unknowns[self.matching[e]] % 2 == 0:
                    self.index = 1
            return
        self.index = INDEX_SINGULAR
        if len(self.rows) == count:
            # a state counts where it stands as itself too: each of its columns is the symbol's
            var merged = List[List[Int]]()
            var at = List[Int](length=len(s.symbols), fill=-1)
            for k in range(len(self.variables)):  # small-loop(the variables)
                at[self.variables[k]] = k
            for e in range(len(self.held)):  # driver-loop: over the equations
                var to = List[Int]()
                for k in range(len(self.held[e])):  # small-loop(an equation's symbols)
                    var c = at[self.held[e][k] // 2]
                    var known = False
                    for d in range(len(to)):  # small-loop(as above)
                        known = known or to[d] == c
                    if not known:
                        to.append(c)
                sort_ints(to)
                merged.append(to^)
            var wide = _matched(merged, count)
            self.index = 2
            for e in range(len(wide)):  # small-loop(the equations)
                if wide[e] < 0:
                    self.index = INDEX_SINGULAR

    def algebraic(self, e: Int) -> Bool:
        """Whether equation e holds no derivative."""
        for k in range(len(self.held[e])):  # small-loop(an equation's symbols)
            if self.held[e][k] % 2 == 1:
                return False
        return True

    def loose(self) -> List[Int]:
        """The unknowns of which one or more have no equation: what each unmatched one reaches through an equation that holds it and the
        unknown that equation determines."""
        var holds = List[List[Int]]()
        for _ in range(len(self.unknowns)):  # small-loop(the unknowns)
            holds.append(List[Int]())
        for e in range(len(self.rows)):  # driver-loop: over the equations
            for k in range(len(self.rows[e])):  # small-loop(an equation's unknowns)
                holds[self.rows[e][k]].append(e)
        return _reached(self.owner, holds, self.matching)

    def excess(self) -> List[Int]:
        """The equations of which one or more have no unknown left, likewise."""
        return _reached(self.matching, self.rows, self.owner)

    def words(self, mut s: System) -> String:
        """What the structure says of a system that it does not determine; "" for one that it does."""
        if self.index == 0 or self.index == 1:
            return String("")
        var names = s.names()
        var said = String(len(self.rows)) + (" equation" if len(self.rows) == 1 else " equations") + " for " + String(len(self.unknowns)) + (
            " unknown" if len(self.unknowns) == 1 else " unknowns")
        var loose = self.loose()
        if len(loose) > 0:
            var lacking = _unmatched(self.owner)
            said += ": nothing determines " + _some_of(lacking, len(loose))
            for k in range(len(loose)):  # small-loop(the unknowns)
                said += (", " if k > 0 else "") + self.unknown_text(loose[k], names)
            if self.index != 2:  # (there the equations are there, and say it only once they are differentiated)
                said += String(", an equation is missing") if lacking == 1 else ", " + String(lacking) + " equations are missing"
        var excess = self.excess()
        if len(excess) > 0:
            said += ("; " if len(loose) > 0 else ": ") + "no unknown is left for " + _some_of(_unmatched(self.matching), len(excess))
            for k in range(len(excess)):  # small-loop(the equations)
                said += (", " if k > 0 else "") + "'" + s.equation_text(excess[k], names) + "'"
        if self.index == 2:
            said += (". These equations bind states to one another, and determine every unknown once they are differentiated in time: compile does that, as "
                     + "often as `differentiations` says")
        return said

    def unknown_text(self, c: Int, names: List[String]) -> String:
        var code = self.unknowns[c]
        return "D(" + names[code // 2] + ")" if code % 2 == 1 else names[code // 2].copy()


def _unmatched(partner: List[Int]) -> Int:
    """How many nodes of one side have no partner."""
    var count = 0
    for k in range(len(partner)):  # small-loop(a side's nodes)
        count += 1 if partner[k] < 0 else 0
    return count


def _some_of(count: Int, among: Int) -> String:
    """What stands before the names of `among` of which `count` are meant: nothing for all of them."""
    if count == among:
        return String("")
    return String("one of ") if count == 1 else String(count) + " of "


def _reached(partner: List[Int], holds: List[List[Int]], back: List[Int]) -> List[Int]:
    """The nodes of one side that stand without a partner, and those an alternating path leads to from them, rising."""
    var met = List[Bool](length=len(partner), fill=False)
    var found = List[Int]()
    for k in range(len(partner)):  # small-loop(a side's nodes)
        if partner[k] < 0:
            met[k] = True
            found.append(k)
    var at = 0
    while at < len(found):  # driver-loop: over the nodes reached
        var k = found[at]
        at += 1
        for e in range(len(holds[k])):  # small-loop(a node's edges)
            var other = back[holds[k][e]]
            if other >= 0 and not met[other]:
                met[other] = True
                found.append(other)
    sort_ints(found)
    return found^


def _blocks(rows: List[List[Int]], owner: List[Int]) raises -> List[Int]:
    """Of each equation the place of its block (module note)."""
    var count = len(rows)
    var after = List[List[Int]]()  # of each equation those that hold the unknown it determines
    for _ in range(count):  # small-loop(the equations)
        after.append(List[Int]())
    for e in range(count):  # driver-loop: over the equations
        for k in range(len(rows[e])):  # small-loop(an equation's unknowns)
            if owner[rows[e][k]] != e:
                after[owner[rows[e][k]]].append(e)
    var labels = _labels(after, count, True)  # (numbered by their lowest equation)
    var blocks = 0
    for e in range(count):  # small-loop(the equations)
        blocks = max(blocks, labels[e] + 1)
    var members = List[List[Int]]()
    for _ in range(blocks):  # small-loop(the blocks)
        members.append(List[Int]())
    var waits = List[Int](length=blocks, fill=0)  # the edges into a block from blocks that have no place yet
    for e in range(count):  # driver-loop: over the equations
        members[labels[e]].append(e)
        for k in range(len(after[e])):  # small-loop(the equations behind it)
            if labels[after[e][k]] != labels[e]:
                waits[labels[after[e][k]]] += 1
    var ready = List[Int]()  # the blocks that may come next, falling, so that the lowest is the last
    for b in range(blocks):  # small-loop(the blocks)
        if waits[blocks - 1 - b] == 0:
            ready.append(blocks - 1 - b)
    var place = List[Int](length=count, fill=-1)
    var next = 0
    while len(ready) > 0:  # driver-loop: over the blocks
        var b = ready.pop()
        for m in range(len(members[b])):  # small-loop(a block's equations)
            var e = members[b][m]
            place[e] = next
            for k in range(len(after[e])):  # small-loop(the equations behind it)
                var c = labels[after[e][k]]
                if c == b:
                    continue
                waits[c] -= 1
                if waits[c] == 0:
                    var at = len(ready)
                    while at > 0 and ready[at - 1] < c:  # small-loop(the blocks that may come)
                        at -= 1
                    ready.insert(at, c)
        next += 1
    return place^
