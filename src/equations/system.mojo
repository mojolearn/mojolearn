# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SYSTEM OF EQUATIONS AS IT IS DECLARED, and the array its object holds. Host, once a call over a model's equations; no state.

WHAT IS DECLARED. A state (a quantity whose derivative in time the equations may hold, with its value at the start), a parameter (a number, with
its bounds), a variable (a quantity the equations determine, with a first guess), and equations between them. A variable may be a PORT: what a
component shows to what it is connected to.

A COMPONENT is a system put into another: each of its names gets the component's in front, "r.v", and its equations come with it. Nothing else of it
is kept, so a system of components is a system like every other.

A CONNECTION of ports. 'across' ports of one connection are equal (a voltage, a temperature, a position); the 'flow' ports of one connection sum
to 0, each counted into its component (a current, a heat flow, a force), and a flow port that nothing is connected to is 0; an 'input' is the
'output' it is connected to, and one that nothing is connected to is a number of args, its value. Inside a component that has ports of its own, such
a port stands for what lies outside: its flow counts the other way, and its input gives what an output gives (`Link.outer_a`). A name that begins
several ports ("r.p" of "r.p.v" and "r.p.i") connects each with the other's of the same last part.

A QUANTITY said to be conserved (`conserve`) is a name and an expression. It is no symbol and no equation: nothing is solved for it, and
equations/conserved.mojo says whether the equations keep it.

THE ARRAY (`words`): SY_LEN counts, the name of the time, then the symbols, the nodes, the equations, the connections and the quantities, each number
read back inside the array's end and its own range (`system_read`), so what is made of an array never leaves it."""
from equations.expr import EX_LEAF, EX_RATE, EX_SYMBOL, EX_TIME, Pool, function_names, is_of_two
from equations.parse import is_name_start, name_end, side_read, sides_of
from equations.units import unit_read
from usermodel.packing import number_at, number_put, pack_text, unpack_text

comptime SYSTEM_MAGIC = 0x324C5153  # "SQL2"
comptime SY_MAGIC = 0
comptime SY_WORDS = 1
comptime SY_SYMBOLS = 2
comptime SY_NODES = 3
comptime SY_EQUATIONS = 4
comptime SY_LINKS = 5
comptime SY_QUANTITIES = 6
comptime SY_LEN = 7

comptime STATE = 0
comptime VARIABLE = 1
comptime PARAMETER = 2

comptime PORT_NONE = 0
comptime PORT_ACROSS = 1
comptime PORT_FLOW = 2
comptime PORT_INPUT = 3
comptime PORT_OUTPUT = 4

#: the most symbols, and the most equations, of one system
comptime _MOST = 1 << 16


struct Symbol(Copyable, Movable):
    var name: String
    var kind: Int       # STATE, VARIABLE, PARAMETER
    var port: Int       # PORT_*
    var level: Int      # 0: declared in this system, above: in a component of it
    var value: Float64  # in its unit: a parameter's number, a state's start, a variable's first guess
    var lower: Float64
    var upper: Float64
    var unit: String    # "": none was said

    def __init__(out self, var name: String, kind: Int, port: Int, value: Float64, lower: Float64, upper: Float64, var unit: String):
        self.name = name^
        self.kind = kind
        self.port = port
        self.level = 0
        self.value = value
        self.lower = lower
        self.upper = upper
        self.unit = unit^


@fieldwise_init
struct Link(ImplicitlyCopyable, Movable):
    """Two connected ports; `outer_*`: the port is the system's own, not a component's in it."""

    var a: Int
    var b: Int
    var outer_a: Bool
    var outer_b: Bool


@fieldwise_init
struct Quantity(Copyable, Movable):
    """What was said to be conserved: its name and its expression's place."""

    var name: String
    var root: Int


struct System(Movable):
    var time: String
    var symbols: List[Symbol]
    var pool: Pool
    var left: List[Int]
    var right: List[Int]
    var links: List[Link]
    var quantities: List[Quantity]

    def __init__(out self, var time: String):
        self.time = time^
        self.symbols = List[Symbol]()
        self.pool = Pool()
        self.left = List[Int]()
        self.right = List[Int]()
        self.links = List[Link]()
        self.quantities = List[Quantity]()

    def names(self) -> List[String]:
        var found = List[String](capacity=len(self.symbols))
        for k in range(len(self.symbols)):  # small-loop(the symbols)
            found.append(self.symbols[k].name.copy())
        return found^

    def places(self) -> Dict[String, Int]:
        var found = Dict[String, Int]()
        for k in range(len(self.symbols)):  # small-loop(the symbols)
            found[self.symbols[k].name.copy()] = k
        return found^

    def equation_text(mut self, e: Int, names: List[String]) -> String:
        return self.pool.text(self.left[e], names, self.time) + " == " + self.pool.text(self.right[e], names, self.time)

    def declare(mut self, var symbol: Symbol, where: String) raises:
        """One more symbol, its name and its unit judged."""
        _name_judged(symbol.name, self.time, where)
        var places = self.places()
        if symbol.name in places:
            raise Error("ValueError: " + where + ": '" + symbol.name + "' is declared already")
        if len(self.symbols) >= _MOST:
            raise Error("ValueError: " + where + ": a system has at most " + String(_MOST) + " names")
        _ = unit_read(symbol.unit, where + ": " + symbol.name)
        self.symbols.append(symbol^)

    def equate(mut self, texts: List[String], where: String) raises:
        """The equations of `texts`, read."""
        var places = self.places()
        var rated = self._rated()
        for k in range(len(texts)):  # driver-loop: over the equations given
            var what = where + ": equation " + String(len(self.left))
            var sides = sides_of(texts[k], what)
            var first = side_read(self.pool, sides[0], places, rated, self.time, what)
            var second = side_read(self.pool, sides[1], places, rated, self.time, what)
            self.left.append(first)
            self.right.append(second)
        if len(self.left) > _MOST:
            raise Error("ValueError: " + where + ": a system has at most " + String(_MOST) + " equations")

    def _rated(self) -> List[Bool]:
        """Of each symbol whether an expression may hold its derivative."""
        var rated = List[Bool](capacity=len(self.symbols))
        for k in range(len(self.symbols)):  # small-loop(the symbols)
            rated.append(self.symbols[k].kind == STATE)
        return rated^

    def conserve(mut self, name: String, text: String, where: String) raises:
        """The quantity `name`, the expression `text`, said to be conserved (module note A QUANTITY)."""
        _name_judged(name, self.time, where)
        var places = self.places()
        var taken = name in places
        for k in range(len(self.quantities)):  # small-loop(the quantities)
            taken = taken or self.quantities[k].name == name
        if taken:
            raise Error("ValueError: " + where + ": '" + name + "' is declared already")
        var rated = self._rated()
        var root = side_read(self.pool, text, places, rated, self.time, where + ": " + name)
        self.quantities.append(Quantity(name.copy(), root))

    def include(mut self, name: String, other: System, where: String) raises:
        """`other` as the component `name` (module note)."""
        _name_judged(name, self.time, where)
        if other.time != self.time:
            raise Error("ValueError: " + where + ": the component calls the time '" + other.time + "' and the system '" + self.time + "'")
        var places = self.places()
        if len(self.symbols) + len(other.symbols) > _MOST or len(self.left) + len(other.left) > _MOST:
            raise Error("ValueError: " + where + ": a system has at most " + String(_MOST) + " names and as many equations")
        var first = len(self.symbols)
        for k in range(len(other.symbols)):  # driver-loop: over the component's symbols
            var one = other.symbols[k].copy()
            one.name = name + "." + one.name
            one.level += 1
            if one.name in places:
                raise Error("ValueError: " + where + ": '" + one.name + "' is declared already")
            self.symbols.append(one^)
        var behind = len(self.pool.nodes)
        for k in range(len(other.pool.nodes)):  # driver-loop: over the component's nodes
            var n = other.pool.nodes[k]
            if n.op == EX_SYMBOL or n.op == EX_RATE:
                n.a += first
            elif not n.is_leaf():
                n.a += behind
                n.b = n.b + behind if n.b >= 0 else -1
            _ = self.pool.put(n.op, n.a, n.b, n.value)
        for k in range(len(other.left)):  # driver-loop: over the component's equations
            self.left.append(other.left[k] + behind)
            self.right.append(other.right[k] + behind)
        for k in range(len(other.links)):  # small-loop(the component's connections)
            var one = other.links[k]
            self.links.append(Link(one.a + first, one.b + first, one.outer_a, one.outer_b))
        for k in range(len(other.quantities)):  # small-loop(the component's quantities)
            self.quantities.append(Quantity(name + "." + other.quantities[k].name, other.quantities[k].root + behind))

    # ---------------------------------------------------------------- connections

    def _ports_of(self, name: String) -> List[Int]:
        """The ports a name says: the one called so, or those it begins."""
        var found = List[Int]()
        for k in range(len(self.symbols)):  # small-loop(the symbols)
            if self.symbols[k].port != PORT_NONE and self.symbols[k].name == name:
                found.append(k)
                return found^
        for k in range(len(self.symbols)):  # small-loop(the symbols)
            if self.symbols[k].port != PORT_NONE and self.symbols[k].name.startswith(name + "."):
                found.append(k)
        return found^

    def connect(mut self, first: String, second: String, where: String) raises:
        """The ports of two names connected (module note)."""
        var a = self._ports_of(first)
        var b = self._ports_of(second)
        if len(a) == 0 or len(b) == 0:
            var lacking = first.copy() if len(a) == 0 else second.copy()
            raise Error("ValueError: " + where + ": '" + lacking + "' is no port: declare the variable with port='across', 'flow', 'input' or 'output'")
        if first == second:
            raise Error("ValueError: " + where + ": '" + first + "' cannot be connected to itself")
        if len(a) == 1 and len(b) == 1:
            self._link(a[0], b[0], where)
            return
        if len(a) != len(b):
            raise Error("ValueError: " + where + ": '" + first + "' has " + String(len(a)) + " ports and '" + second + "' " + String(len(b)))
        for k in range(len(a)):  # small-loop(a connector's ports)
            var last = String(self.symbols[a[k]].name.removeprefix(first + "."))
            var other = -1
            for e in range(len(b)):  # small-loop(the other's)
                if self.symbols[b[e]].name == second + "." + last:
                    other = b[e]
            if other < 0:
                raise Error("ValueError: " + where + ": '" + first + "' has the port '" + last + "' and '" + second + "' has none of that name")
            self._link(a[k], other, where)

    def _link(mut self, a: Int, b: Int, where: String) raises:
        """One port connected to another: both across or both flows, or what gives to what takes."""
        ref x = self.symbols[a]
        ref y = self.symbols[b]
        var said = "'" + x.name + "' and '" + y.name + "'"
        var outer_a = x.level == 0
        var outer_b = y.level == 0
        var causal = x.port >= PORT_INPUT and y.port >= PORT_INPUT
        if not causal and x.port != y.port:
            raise Error("ValueError: " + where + ": " + said + " are ports of two kinds: an across port goes to across ports, a flow to flows, an output "
                        + "to inputs")
        if causal:
            var gives_a = (x.port == PORT_OUTPUT) != outer_a
            var gives_b = (y.port == PORT_OUTPUT) != outer_b
            if gives_a == gives_b:
                raise Error("ValueError: " + where + ": of " + said + " one must give and the other take: an output goes to inputs")
            var taker = b if gives_a else a
            for k in range(len(self.links)):  # small-loop(the connections)
                if self._taker(self.links[k]) == taker:
                    raise Error("ValueError: " + where + ": '" + self.symbols[taker].name + "' is connected to an output already")
        self.links.append(Link(a, b, outer_a, outer_b))

    def _taker(self, link: Link) -> Int:
        """The port of a connection of an output to an input that takes; -1 for a connection of another kind."""
        if self.symbols[link.a].port < PORT_INPUT:
            return -1
        var gives = (self.symbols[link.a].port == PORT_OUTPUT) != link.outer_a
        return link.b if gives else link.a

    def taken(self) -> List[Bool]:
        """Of each symbol whether a connection gives it its value."""
        var found = List[Bool](length=len(self.symbols), fill=False)
        for k in range(len(self.links)):  # small-loop(the connections)
            var which = self._taker(self.links[k])
            if which >= 0:
                found[which] = True
        return found^


def _name_judged(name: String, time: String, where: String) raises:
    var bytes = name.as_bytes()
    if len(bytes) == 0 or len(bytes) > 256 or not is_name_start(bytes[0]) or name_end(bytes, 0) != len(bytes):
        raise Error("ValueError: " + where + ": '" + name + "' is no name: a name begins with a letter and holds letters, digits and _, and dots between "
                    + "its parts")
    var held = function_names()
    var taken = name == "D" or name == time
    for k in range(len(held)):  # small-loop(the functions)
        taken = taken or held[k] == name
    if taken:
        raise Error("ValueError: " + where + ": '" + name + "' has a meaning in an equation already: take another name")


def system_new(var time: String, where: String) raises -> System:
    """A system without a declaration, whose time is called `time`."""
    _name_judged(time, String(""), where)
    return System(time^)


# ---------------------------------------------------------------- the array


def system_words(s: System) -> List[UInt32]:
    var words: List[UInt32] = [UInt32(SYSTEM_MAGIC), UInt32(0), UInt32(len(s.symbols)), UInt32(len(s.pool.nodes)), UInt32(len(s.left)), UInt32(len(s.links)),
                               UInt32(len(s.quantities))]
    pack_text(words, s.time)
    for k in range(len(s.symbols)):  # driver-loop: over the symbols
        ref one = s.symbols[k]
        pack_text(words, one.name)
        words.append(UInt32(one.kind))
        words.append(UInt32(one.port))
        words.append(UInt32(one.level))
        number_put[DType.uint32](words, one.value)
        number_put[DType.uint32](words, one.lower)
        number_put[DType.uint32](words, one.upper)
        pack_text(words, one.unit)
    nodes_put(words, s.pool)
    for k in range(len(s.left)):  # driver-loop: over the equations
        words.append(UInt32(s.left[k]))
        words.append(UInt32(s.right[k]))
    for k in range(len(s.links)):  # small-loop(the connections)
        words.append(UInt32(s.links[k].a))
        words.append(UInt32(s.links[k].b))
        words.append(UInt32((1 if s.links[k].outer_a else 0) + (2 if s.links[k].outer_b else 0)))
    for k in range(len(s.quantities)):  # small-loop(the quantities)
        pack_text(words, s.quantities[k].name)
        words.append(UInt32(s.quantities[k].root))
    words[SY_WORDS] = UInt32(len(words))
    return words^


struct WordCut(Movable):
    """An object's words read in order, never behind their end: `wrong` refuses what does not fit."""

    var words: List[UInt32]
    var at: Int
    var wrong: String

    def __init__(out self, var words: List[UInt32], at: Int, var wrong: String):
        self.words = words^
        self.at = at
        self.wrong = wrong^

    def need(self, count: Int) raises:
        if count < 0 or count > len(self.words) - self.at:
            raise Error("TypeError: " + self.wrong)

    def whole(mut self, below: Int) raises -> Int:
        """One whole number, from 0 on and under `below`."""
        self.need(1)
        var value = Int(self.words[self.at])
        self.at += 1
        if value >= below:
            raise Error("TypeError: " + self.wrong)
        return value

    def number(mut self) raises -> Float64:
        self.need(2)
        self.at += 2
        return number_at[DType.uint32](self.words, self.at - 2)

    def text(mut self) raises -> String:
        var at = self.at
        var count = self.whole(1 << 20)
        self.need(count)
        var found = unpack_text(self.words, at)
        self.at = at
        return found^


def nodes_put(mut words: List[UInt32], pool: Pool):
    """The nodes of `pool` behind `words`, five words each."""
    for k in range(len(pool.nodes)):  # driver-loop: over the nodes
        var n = pool.nodes[k]
        words.append(UInt32(n.op))
        words.append(UInt32(n.a + 1))
        words.append(UInt32(n.b + 1))
        number_put[DType.uint32](words, n.value)


def nodes_read(mut c: WordCut, mut pool: Pool, nodes: Int, symbols: Int) raises:
    """The `nodes` nodes that `nodes_put` wrote, each over nodes before it and over symbols below `symbols`."""
    for k in range(nodes):  # driver-loop: over the nodes
        var op = c.whole(EX_TIME + 1)
        var a = c.whole(1 << 32) - 1
        var b = c.whole(1 << 32) - 1
        var value = c.number()
        var fits = a >= 0 and a < k and b < k and (b >= 0) == is_of_two(op)
        if op == EX_SYMBOL or op == EX_RATE:
            fits = a >= 0 and a < symbols
        elif op >= EX_LEAF:
            fits = True
        if not fits:
            raise Error("TypeError: " + c.wrong)
        _ = pool.put(op, a, b, value)


def system_read(var words: List[UInt32], where: String) raises -> System:
    """The system an array holds; any other array is refused."""
    var wrong = where + ": system must be a mojolearn.integrate.EquationSystem, or the uint32 array equation_system answers"
    if len(words) < SY_LEN or Int(words[SY_MAGIC]) != SYSTEM_MAGIC or Int(words[SY_WORDS]) != len(words):
        raise Error("TypeError: " + wrong)
    var symbols = Int(words[SY_SYMBOLS])
    var nodes = Int(words[SY_NODES])
    var equations = Int(words[SY_EQUATIONS])
    var links = Int(words[SY_LINKS])
    var quantities = Int(words[SY_QUANTITIES])
    var c = WordCut(words^, SY_LEN, wrong.copy())
    var s = System(c.text())
    for _ in range(symbols):  # driver-loop: over the symbols
        var name = c.text()
        var kind = c.whole(PARAMETER + 1)
        var port = c.whole(PORT_OUTPUT + 1)
        var level = c.whole(_MOST)
        var value = c.number()
        var lower = c.number()
        var upper = c.number()
        var unit = c.text()
        var one = Symbol(name^, kind, port, value, lower, upper, unit^)
        one.level = level
        s.symbols.append(one^)
    nodes_read(c, s.pool, nodes, symbols)
    for _ in range(equations):  # driver-loop: over the equations
        s.left.append(c.whole(nodes))
        s.right.append(c.whole(nodes))
    for _ in range(links):  # small-loop(the connections)
        var a = c.whole(symbols)
        var b = c.whole(symbols)
        var sides = c.whole(4)
        s.links.append(Link(a, b, sides % 2 == 1, sides >= 2))
    for _ in range(quantities):  # small-loop(the quantities)
        var name = c.text()
        s.quantities.append(Quantity(name^, c.whole(nodes)))
    if c.at != len(c.words):
        raise Error("TypeError: " + wrong)
    return s^
