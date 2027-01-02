# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""UNITS: the powers of the seven base dimensions (metre, kilogram, second, ampere, kelvin, mole, candela) and how many of the SI's own unit one
is. Read from a text: names with an SI prefix, whole powers ("m^2", "s**-1"), products by a space, "*" or ".", quotients by "/", and parentheses:
"kg m/s^2", "J/(kg K)", "1/s". "1" says that a quantity has no dimension; no unit at all says that nothing is known of it, and then nothing is
checked of it.

What is checked of an equation (`measured`): the terms of a sum and the two sides have one dimension, a function takes a number without one, a power
of a quantity with one is a number. The same rules read the other way say what a symbol without a unit has to be in (`units_told`;
equations/dimensions.mojo is the report made of both). Host, once a call: a compiled program holds no unit and computes none, its quantities are in
the SI's."""
from core.float_text import schema_float_repr
from equations.expr import EX_NUMBER, EX_RATE, EX_SYMBOL, EX_TIME, Pool, function_name
from usermodel.lower import (
    _OPS_ABS, _OPS_ADD, _OPS_DIV, _OPS_MAXIMUM, _OPS_MINIMUM, _OPS_MUL, _OPS_POW, _OPS_RELU, _OPS_SQRT, _OPS_SUB,
)

comptime DIMENSIONS = 7


struct Measure(Copyable, Movable):
    """A dimension, where one is known, and the scale to the SI's unit of it."""

    var known: Bool
    var powers: List[Float64]
    var scale: Float64

    def __init__(out self, known: Bool):
        """Without a dimension (`known`), or one that nobody said."""
        self.known = known
        self.powers = List[Float64](length=DIMENSIONS, fill=0.0)
        self.scale = 1.0

    def times(mut self, other: Measure, power: Float64):
        """This times `other` to a power; the scale by whole powers alone (a half one is a computed dimension, whose scale nobody reads)."""
        self.known = self.known and other.known
        for k in range(DIMENSIONS):  # small-loop(the base dimensions)
            self.powers[k] += power * other.powers[k]
        for _ in range(abs(Int(power))):  # small-loop(a unit's power)
            self.scale = self.scale * other.scale if power > 0.0 else self.scale / other.scale

    def same(self, other: Measure) -> Bool:
        for k in range(DIMENSIONS):  # small-loop(the base dimensions)
            if abs(self.powers[k] - other.powers[k]) > 1e-9:
                return False
        return True

    def plain(self) -> Bool:
        """Whether it has no dimension."""
        return self.same(Measure(True))

    def text(self) -> String:
        var names: List[String] = ["m", "kg", "s", "A", "K", "mol", "cd"]
        var said = String("")
        for k in range(DIMENSIONS):  # small-loop(the base dimensions)
            if abs(self.powers[k]) <= 1e-9:
                continue
            said += (" " if said.byte_length() > 0 else "") + names[k]
            if abs(self.powers[k] - 1.0) > 1e-9:
                var whole = Float64(Int(self.powers[k])) == self.powers[k]
                said += "^" + (String(Int(self.powers[k])) if whole else schema_float_repr(self.powers[k]))
        return said if said.byte_length() > 0 else String("1 (no dimension)")


def _named(name: String, mut found: Measure, mut prefixed: Bool) -> Bool:
    """The unit of a name without its prefix; `prefixed`: whether it takes one."""
    # a name, the powers of m, kg, s, A, K, mol, cd, the scale; "+" before those that take a prefix
    var rows: List[String] = [
        "+m 1 0 0 0 0 0 0", "+g 0 1 0 0 0 0 0", "+s 0 0 1 0 0 0 0", "+A 0 0 0 1 0 0 0", "+K 0 0 0 0 1 0 0", "+mol 0 0 0 0 0 1 0", "+cd 0 0 0 0 0 0 1",
        "+Hz 0 0 -1 0 0 0 0", "+N 1 1 -2 0 0 0 0", "+Pa -1 1 -2 0 0 0 0", "+J 2 1 -2 0 0 0 0", "+W 2 1 -3 0 0 0 0", "+C 0 0 1 1 0 0 0",
        "+V 2 1 -3 -1 0 0 0", "+F -2 -1 4 2 0 0 0", "+ohm 2 1 -3 -2 0 0 0", "+Ohm 2 1 -3 -2 0 0 0", "+S -2 -1 3 2 0 0 0", "+Wb 2 1 -2 -1 0 0 0",
        "+T 0 1 -2 -1 0 0 0", "+H 2 1 -2 -2 0 0 0", "+lm 0 0 0 0 0 0 1", "+lx -2 0 0 0 0 0 1", "+Bq 0 0 -1 0 0 0 0", "+Gy 2 0 -2 0 0 0 0",
        "+Sv 2 0 -2 0 0 0 0", "+kat 0 0 -1 0 0 1 0", "+L 3 0 0 0 0 0 0", "+l 3 0 0 0 0 0 0", "+M -3 0 0 0 0 1 0", "+bar -1 1 -2 0 0 0 0",
        "+eV 2 1 -2 0 0 0 0", "atm -1 1 -2 0 0 0 0", "rad 0 0 0 0 0 0 0", "sr 0 0 0 0 0 0 0", "deg 0 0 0 0 0 0 0", "% 0 0 0 0 0 0 0",
        "min 0 0 1 0 0 0 0", "h 0 0 1 0 0 0 0", "hour 0 0 1 0 0 0 0", "d 0 0 1 0 0 0 0", "day 0 0 1 0 0 0 0", "ha 2 0 0 0 0 0 0", "t 0 1 0 0 0 0 0",
    ]
    for k in range(len(rows)):  # small-loop(the units)
        var parts = rows[k].split(" ")
        var own = String(parts[0])
        var takes = own.startswith("+")
        if takes:
            var bare = String(own.removeprefix("+"))  # (a slice of `own` is copied before it is assigned back: AGENTS.md part 6)
            own = bare
        if own != name:
            continue
        prefixed = takes
        found = Measure(True)
        for e in range(DIMENSIONS):  # small-loop(the base dimensions)
            try:
                found.powers[e] = Float64(Int(String(parts[1 + e])))
            except:  # (the rows above hold whole numbers)
                return False
        found.scale = _scale_of(name)
        return True
    return False


def _scale_of(name: String) -> Float64:
    """How many of the SI's unit a unit without a prefix is."""
    if name == "g" or name == "L" or name == "l":
        return 1e-3
    if name == "M":
        return 1e3
    if name == "bar":
        return 1e5
    if name == "atm":
        return 101325.0
    if name == "eV":
        return 1.602176634e-19
    if name == "deg":
        return 0.017453292519943295
    if name == "%":
        return 0.01
    if name == "min":
        return 60.0
    if name == "h" or name == "hour":
        return 3600.0
    if name == "d" or name == "day":
        return 86400.0
    if name == "ha":
        return 1e4
    return 1e3 if name == "t" else 1.0


def _unit_of(name: String, text: String, where: String) raises -> Measure:
    """The unit of a name with its prefix: the whole name first ("min", "cd", "Pa"), then a prefix and a unit that takes one."""
    var found = Measure(True)
    var takes = False
    if _named(name, found, takes):
        return found^
    var signs: List[String] = ["da", "Y", "Z", "E", "P", "T", "G", "M", "k", "h", "d", "c", "m", "u", "µ", "μ", "n", "p", "f", "a", "z", "y"]
    var sizes: List[Float64] = [1e1, 1e24, 1e21, 1e18, 1e15, 1e12, 1e9, 1e6, 1e3, 1e2, 1e-1, 1e-2, 1e-3, 1e-6, 1e-6, 1e-6, 1e-9, 1e-12, 1e-15, 1e-18,
                                1e-21, 1e-24]
    for k in range(len(signs)):  # small-loop(the prefixes)
        if name.startswith(signs[k]) and _named(String(name.removeprefix(signs[k])), found, takes) and takes:
            found.scale *= sizes[k]
            if name == "kg":
                found.scale = 1.0
            return found^
    if name == "degC" or name == "°C" or name == "degF" or name == "°F":
        raise Error("ValueError: " + where + ": the unit '" + text + "' counts from another zero: give the temperature in K")
    raise Error("ValueError: " + where + ": '" + name + "' in the unit '" + text + "' is no unit of the SI or beside it")


def _is_letter(b: UInt8) -> Bool:
    return (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 37 or b >= 128


def unit_read(text: String, where: String) raises -> Measure:
    """The unit a text says (module note); an empty one: not known."""
    var bytes = text.as_bytes()
    var n = len(bytes)
    var made = Measure(True)
    var some = False
    var turned = False  # a "/" stands before the next factor
    var sides: List[Bool] = [False]  # whether what stands in the parentheses around divides
    var at = 0
    while at < n:  # driver-loop: over a unit's characters
        var b = bytes[at]
        if b == 32 or b == 46 or (b == 42 and not (at + 1 < n and bytes[at + 1] == 42)):  # a space, "." or "*"
            at += 1
            continue
        if b == 47:  # "/"
            if turned:
                break
            turned = True
            at += 1
            continue
        if b == 40:  # "("
            sides.append(sides[len(sides) - 1] != turned)
            turned = False
            at += 1
            continue
        if b == 41:  # ")"
            if len(sides) < 2 or turned:
                break
            _ = sides.pop()
            at += 1
            continue
        var first = at
        var one = Measure(True)
        if _is_letter(b):
            while at < n and _is_letter(bytes[at]):  # small-loop(a name)
                at += 1
            one = _unit_of(String(from_utf8=bytes[first:at]), text, where)
        elif b == 49 and not (at + 1 < n and bytes[at + 1] >= 48 and bytes[at + 1] <= 57):  # "1"
            at += 1
        else:
            break
        var power = 1
        if at < n and (bytes[at] == 94 or (bytes[at] == 42 and at + 1 < n and bytes[at + 1] == 42)):  # "^" or "**"
            at += 1 if bytes[at] == 94 else 2
            var less = at < n and bytes[at] == 45
            if at < n and (bytes[at] == 45 or bytes[at] == 43):
                at += 1
            var digits = at
            power = 0
            while at < n and bytes[at] >= 48 and bytes[at] <= 57 and at - digits < 2:  # small-loop(a power's digits)
                power = 10 * power + Int(bytes[at]) - 48
                at += 1
            if at == digits:
                break
            power = -power if less else power
        var divides = sides[len(sides) - 1] != turned
        made.times(one, Float64(-power if divides else power))
        turned = False
        some = True
    if at < n or turned or len(sides) != 1:
        raise Error("ValueError: " + where + ": the unit '" + text + "' is not written as 'kg m/s^2', 'J/(kg K)' or '1/s' are")
    if not some:
        made.known = False
    return made^


# ---------------------------------------------------------------- an equation's dimensions


def measured(mut pool: Pool, root: Int, symbols: List[Measure], names: List[String], time: String, what: String) raises -> Measure:
    """The dimension of an expression whose symbols have those of `symbols` and whose time is in seconds; `what` opens a refusal. A number that is 0
    has every dimension."""
    var found = Dict[Int, Measure]()
    return _measures(pool, root, symbols, names, time, what, found)


def _measures(mut pool: Pool, root: Int, symbols: List[Measure], names: List[String], time: String, what: String,
              mut found: Dict[Int, Measure]) raises -> Measure:
    """`measured`, with the dimension of every node of the expression in `found`."""
    var order = pool.order(root)
    for e in range(len(order)):  # driver-loop: over an expression's nodes
        var k = order[e]
        var n = pool.nodes[k]
        var one = Measure(True)
        if n.op == EX_NUMBER:
            one.known = n.value != 0.0
        elif n.op == EX_SYMBOL:
            one = symbols[n.a].copy()
        elif n.op == EX_RATE:
            one = symbols[n.a].copy()
            one.powers[2] -= 1.0
        elif n.op == EX_TIME:
            one.powers[2] = 1.0
        elif n.op == _OPS_ADD or n.op == _OPS_SUB or n.op == _OPS_MINIMUM or n.op == _OPS_MAXIMUM:
            ref a = found[n.a]
            ref b = found[n.b]
            if a.known and b.known and not a.same(b):
                raise Error("ValueError: " + what + ": " + pool.text(n.a, names, time) + " is in " + a.text() + " and "
                            + pool.text(n.b, names, time) + " in " + b.text() + ": they cannot stand in one sum")
            one = a.copy() if a.known else b.copy()
        elif n.op == _OPS_MUL or n.op == _OPS_DIV:
            one = found[n.a].copy()
            one.times(found[n.b], 1.0 if n.op == _OPS_MUL else -1.0)
        elif n.op == _OPS_ABS or n.op == _OPS_RELU:
            one = found[n.a].copy()
        elif n.op == _OPS_SQRT:
            one.times(found[n.a], 0.5)
        elif n.op == _OPS_POW:
            ref base = found[n.a]
            ref power = found[n.b]
            if power.known and not power.plain():
                raise Error("ValueError: " + what + ": the power " + pool.text(n.b, names, time) + " is in " + power.text() + ": a power has no dimension")
            if base.known and not base.plain() and pool.nodes[n.b].op != EX_NUMBER:
                raise Error("ValueError: " + what + ": " + pool.text(n.a, names, time) + " is in " + base.text() + ", and only a number can be its power")
            one.known = base.known
            if pool.nodes[n.b].op == EX_NUMBER and not base.plain():
                var number = pool.nodes[n.b].value
                for d in range(DIMENSIONS):  # small-loop(the base dimensions)
                    one.powers[d] = number * base.powers[d]
        else:
            ref inside = found[n.a]
            if inside.known and not inside.plain():
                raise Error("ValueError: " + what + ": " + function_name(n.op) + " takes a number without a dimension, and "
                            + pool.text(n.a, names, time) + " is in " + inside.text())
        found[k] = one^
    return found[root].copy()


# ---------------------------------------------------------------- what an equation says of a unit that nobody declared


def _wanted(mut wanted: Dict[Int, Measure], found: Dict[Int, Measure], k: Int, var measure: Measure) raises:
    """Node k has to be in `measure`, where nothing says of it yet what it is in."""
    if measure.known and not found[k].known and k not in wanted:
        wanted[k] = measure^


def units_told(mut pool: Pool, sides: List[Int], mut symbols: List[Measure], names: List[String], time: String) raises -> Bool:
    """The dimensions that an equation whose two sides are `sides` gives to symbols of `symbols` that have none, written there with the SI's own
    scale; whether it gave one. The same rules as `measured`'s, read from an expression to what it is made of: the terms of a sum and the two sides
    have one dimension, what a function takes and what stands in a power has none, and of a product and a root one factor follows from the rest. An
    equation that does not fit raises here as it does there, and says nothing."""
    var found = Dict[Int, Measure]()
    var left = _measures(pool, sides[0], symbols, names, time, String(""), found)
    var right = _measures(pool, sides[1], symbols, names, time, String(""), found)
    var wanted = Dict[Int, Measure]()
    _wanted(wanted, found, sides[0], right.copy())
    _wanted(wanted, found, sides[1], left.copy())
    var told = False
    for side in range(2):  # small-loop(the two sides)
        var order = pool.order(sides[side])
        for e in range(len(order)):  # driver-loop: over an expression's nodes, what is made before what it is made of
            var k = order[len(order) - 1 - e]
            var n = pool.nodes[k]
            var own = found[k].copy()
            if not own.known and k in wanted:
                own = wanted[k].copy()
            if n.op == EX_SYMBOL or n.op == EX_RATE:
                if own.known and not symbols[n.a].known:
                    if n.op == EX_RATE:
                        own.powers[2] += 1.0
                    own.scale = 1.0
                    symbols[n.a] = own^
                    told = True
            elif n.op == EX_NUMBER or n.op == EX_TIME:
                continue
            elif n.op == _OPS_ADD or n.op == _OPS_SUB or n.op == _OPS_MINIMUM or n.op == _OPS_MAXIMUM:
                _wanted(wanted, found, n.a, own.copy())
                _wanted(wanted, found, n.b, own.copy())
            elif n.op == _OPS_MUL or n.op == _OPS_DIV:
                var first = own.copy()  # (a b = c: a is c / b, b is c / a; a / b = c: a is c b, b is a / c)
                first.times(found[n.b], -1.0 if n.op == _OPS_MUL else 1.0)
                var second = own.copy() if n.op == _OPS_MUL else found[n.a].copy()
                if n.op == _OPS_MUL:
                    second.times(found[n.a], -1.0)
                else:
                    second.times(own, -1.0)
                if n.a != n.b:
                    _wanted(wanted, found, n.a, first^)
                    _wanted(wanted, found, n.b, second^)
                elif n.op == _OPS_MUL and own.known:
                    var half = Measure(True)
                    half.times(own, 0.5)
                    _wanted(wanted, found, n.a, half^)
            elif n.op == _OPS_ABS or n.op == _OPS_RELU:
                _wanted(wanted, found, n.a, own.copy())
            elif n.op == _OPS_SQRT:
                var inside = Measure(True)
                inside.times(own, 2.0)
                _wanted(wanted, found, n.a, inside^)
            elif n.op == _OPS_POW:
                var number = pool.nodes[n.b].value if pool.nodes[n.b].op == EX_NUMBER else 0.0
                if pool.nodes[n.b].op != EX_NUMBER:
                    _wanted(wanted, found, n.a, Measure(True))
                    _wanted(wanted, found, n.b, Measure(True))
                elif number != 0.0 and own.known:
                    var base = Measure(True)
                    for d in range(DIMENSIONS):  # small-loop(the base dimensions)
                        base.powers[d] = own.powers[d] / number
                    _wanted(wanted, found, n.a, base^)
            else:
                _wanted(wanted, found, n.a, Measure(True))
    return told
