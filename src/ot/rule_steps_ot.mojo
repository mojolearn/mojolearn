# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DERIVATIVE RULES OF OPTIMAL TRANSPORT ARE WRITTEN WITH (ot/rules_ot.mojo): a function's named values for a call a rule
makes, an answer that is known and moves by known slopes, the cost between points, the pieces of a plan on a line, Sinkhorn's
iteration written out. Each writes steps into a statement (autograd/function_rule_state.mojo), whose backward is derived.

AN ANSWER BY ITS SLOPES. Where a function's value is at hand and theory gives its derivative (the envelope theorem: a plan's cost
moves with M as if the plan stood still), the statement is the value and, for each argument x, the sum of (x - x0) times the slope,
which is 0 and whose derivative is the slope.

THE WEIGHTS move along what keeps their total: a' = a - mean(a) + (the mean, held). A plan exists only for sides of one total, so its
derivative in a alone is known up to one number; the gradient answered has the mean 0, POT's.

CARE: runs when a rule is bound; the loops are over a call's arguments, a problem's columns and an unrolled iteration's steps. State:
none. Unsafe memory operations: none."""
from autograd.function_rule_apart import apart_serves, apart_table
from autograd.function_rule_kit import RULE_EQ, RULE_LT, RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.function_rule_steps import _spread
from checks.numerics import identical_log64
from core.member_schema_types import SCHEMA_VALUE_BOOL, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_INT, SCHEMA_VALUE_TEXT, SchemaValue

comptime _CUMSUM = 75
#: an iteration is written out for at most so many steps
comptime UNROLLED_MOST = 100


struct Named(Copyable, Movable):
    """The named values of a call a rule makes."""
    var keys: List[String]
    var values: List[SchemaValue]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()

    def real(mut self, key: String, value: Float64):
        self.keys.append(key.copy())
        self.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, value, String("")))

    def whole(mut self, key: String, value: Int):
        self.keys.append(key.copy())
        self.values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(value), Int64(value), String("")))

    def truth(mut self, key: String, value: Bool):
        self.keys.append(key.copy())
        self.values.append(SchemaValue(SCHEMA_VALUE_BOOL, 1.0 if value else 0.0, String("")))

    def text(mut self, key: String, value: String):
        self.keys.append(key.copy())
        self.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, value.copy()))

    def take(mut self, call: RuleCall, key: String):
        """The node's own value of `key`, where it named one."""
        var k = call.at(key)
        if k >= 0:
            self.keys.append(key.copy())
            self.values.append(call.values[k].copy())


struct Given(Copyable, Movable):
    """The arrays of a call a rule makes: those that are there."""
    var keys: List[String]
    var values: List[Int]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[Int]()

    def add(mut self, key: String, value: Int):
        if value >= 0:
            self.keys.append(key.copy())
            self.values.append(value)


def asked(mut s: RuleStatement, name: String, given: Given, named: Named, dims: List[Int]) raises -> Int:
    """A call of the library's function `name`: its first output."""
    return s.call_with(name, given.keys, given.values, named.keys, named.values, dims)


def moved(mut s: RuleStatement, y: Int, x: Int, slope: Int) raises -> Int:
    """y (an array of extent 1) and what it moves by with x (module note); x -1: y."""
    if x < 0:
        return y
    var still = s.hold(x)
    var held = s.hold(slope)
    var each = s.p.mul(s.p.sub(x, still), held)
    return s.p.add(y, s.total(each))


def weights(mut s: RuleStatement, x: Int) raises -> Int:
    """Weights that move along what keeps their total (module note); -1 stays -1."""
    if x < 0:
        return x
    var flat = s.p.line(x)
    var mean = s.mean(flat, [0])
    var still = s.hold(mean)
    return s.p.add(s.p.sub(flat, mean), still)


def shares(mut s: RuleStatement, x: Int, count: Int) raises -> Int:
    """The weights x, or one share each of a mass of 1."""
    if x >= 0:
        return s.p.line(x)
    return s.p.full([count], Float32(1.0 / Float64(count)))


def log_shares(mut s: RuleStatement, x: Int, count: Int) raises -> Int:
    if x >= 0:
        return s.log(s.p.line(x))
    return s.p.full([count], Float32(-identical_log64(Float64(count))))


def matrix_points(mut s: RuleStatement, x: Int) raises -> Int:
    """Points as rows: a list of numbers is points on a line."""
    if x >= 0 and s.p.rank(x) == 1:
        return s.p.reshape(x, [s.p.dim(x, 0), 1])
    return x


# ---------------------------------------------------------------- the cost between points


def _rows_sum(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The inner product of each row of a with that of b, (rows, 1)."""
    return s.p.sum(s.p.mul(a, b), [1])


def _by_root(mut s: RuleStatement, known: Int, power: Int, slope: Int) raises -> Int:
    """The distance `known`, whose power `power` has a formula: it moves by `slope` times that, and not at all where it is 0 (two
    equal points, the middle of the two sides)."""
    var none = s.p.number(known, Float32(0))
    var at = s.p.compare(RULE_EQ, known, none)
    var held = s.hold(s.p.pick(at, none, slope))
    var step = s.p.sub(power, s.hold(power))
    return s.p.add(known, s.p.mul(step, held))


def cost_between(mut s: RuleStatement, call: RuleCall, x: Int, y: Int, w: Int) raises -> Int:
    """The cost matrix of the rows of x and y by the call's metric and p: spatial.distance.cdist's own numbers, which move as the
    metric's formula does; -1 for a metric that counts, or whose weights no formula here takes. The table of the squared distance and of
    the cosine is a matrix product (m n numbers); the others are autograd/function_rule_apart.mojo's, a number a pair and a coordinate.
    (cdist's own rule, spatial/rules_distances.mojo, is not one a statement may call: spatial/rule_rows_spatial.mojo `inlines`.)"""
    var metric = call.text("metric", "sqeuclidean")
    var m = s.p.dim(x, 0)
    var n = s.p.dim(y, 0)
    var d = s.p.dim(x, 1)
    var named = Named()
    named.text(String("metric"), metric)
    if metric == "minkowski":
        named.take(call, String("p"))
    var given = Given()
    given.add(String("XA"), s.hold(x))
    given.add(String("XB"), s.hold(y))
    if w >= 0:
        given.add(String("w"), s.hold(w))
    var called = asked(s, String("spatial.distance.cdist"), given, named, [m, n])
    var known = s.hold(called)
    if metric == "sqeuclidean" or metric == "euclidean":
        # (the rows taken from the mean of y's: points far from the origin lose no digit)
        var middle = s.hold(s.mean(y, [0]))
        var a = s.p.sub(x, middle)
        var b = s.p.sub(y, middle)
        var aw = a if w < 0 else s.p.mul(a, s.p.reshape(w, [1, d]))
        var bw = b if w < 0 else s.p.mul(b, s.p.reshape(w, [1, d]))
        var both = s.p.add(_rows_sum(s, aw, a), s.p.transpose(_rows_sum(s, bw, b)))
        var square = s.p.sub(both, s.p.scale(s.p.matmul(aw, s.p.transpose(b)), Float32(2)))
        if metric == "sqeuclidean":
            return s.p.add(known, s.p.sub(square, s.hold(square)))
        return _by_root(s, known, square, s.p.div(s.p.number(known, Float32(0.5)), known))
    if metric == "cosine" or metric == "correlation":
        if w >= 0:
            return -1
        var a = x
        var b = y
        if metric == "correlation":
            a = s.p.sub(x, s.mean(x, [1]))
            b = s.p.sub(y, s.mean(y, [1]))
        a = s.p.div(a, s.p.sqrt(_rows_sum(s, a, a)))
        b = s.p.div(b, s.p.sqrt(_rows_sum(s, b, b)))
        var near = s.p.matmul(a, s.p.transpose(b))
        return s.p.sub(known, s.p.sub(near, s.hold(near)))
    if metric == "jensenshannon":
        if w >= 0:
            return -1
        # (the square: half the sum of p log(p / m) + q log(q / m), m the middle of the two rows as shares)
        var least = s.p.number(x, Float32(0))
        s.refuse(s.p.compare(RULE_EQ, x, least), String("a distribution's entry of 0 has no slope in jensenshannon"))
        s.refuse(s.p.compare(RULE_EQ, y, s.p.number(y, Float32(0))), String("a distribution's entry of 0 has no slope in jensenshannon"))
        var a = s.p.reshape(s.p.div(x, s.p.sum(x, [1])), [m, 1, d])
        var b = s.p.reshape(s.p.div(y, s.p.sum(y, [1])), [1, n, d])
        var middle = s.p.scale(s.p.add(a, b), Float32(0.5))
        var each = s.p.add(s.p.mul(a, s.log(s.p.div(a, middle))), s.p.mul(b, s.log(s.p.div(b, middle))))
        var square = s.p.scale(s.p.reshape(s.p.sum(each, [2]), [m, n]), Float32(0.5))
        return _by_root(s, known, square, s.p.div(s.p.number(known, Float32(0.5)), known))
    if not apart_serves(metric) or (w >= 0 and (metric == "chebyshev" or metric == "canberra")):
        return -1
    var order = call.real("p", 2.0) if metric == "minkowski" else 2.0
    if not (order >= 1.0) or order > 1.0e30:
        return -1
    var a = x
    var b = y
    if w >= 0:
        # w |t|^p is |w^(1/p) t|^p: the weights are taken into the coordinates
        var wide = s.p.reshape(w, [1, d])
        if metric == "minkowski" and order != 1.0:
            wide = s.p.power(wide, Float32(1.0 / order))
        a = s.p.mul(x, wide)
        b = s.p.mul(y, wide)
    var made = apart_table(s, a, b, metric, order)
    if made < 0:
        return -1
    return s.p.add(known, s.p.sub(made, s.hold(made)))


# ---------------------------------------------------------------- a plan on a line


struct LinePieces(ImplicitlyCopyable, Movable):
    """The pieces of the merged quantiles, a problem a row (ot/line_cells.mojo): their masses, the values they join and the places
    these had."""
    var mass: Int
    var x: Int
    var y: Int
    var from_: Int
    var to: Int

    def __init__(out self, mass: Int, x: Int, y: Int, from_: Int, to: Int):
        self.mass = mass
        self.x = x
        self.y = y
        self.from_ = from_
        self.to = to


def _running(mut s: RuleStatement, a: Int, before: Bool) -> Int:
    """The running sums along the rows of a; `before`: without the place's own."""
    var shape = s.p.shapes[a]
    return s.p.node(_CUMSUM, [a], [1, 1 if before else 0, 0], List[Float32](), shape)


def _sums(mut s: RuleStatement, w: Int, order: Int, rows: Int, count: Int) raises -> Tuple[Int, Int]:
    """(the running sums of the weights in the sorted order, those before each place), a problem a row. w: -1, (count,), or
    (count, rows)."""
    var each: Int
    if w < 0:
        each = s.p.full([rows, count], Float32(1.0 / Float64(count)))
    else:
        var wide = s.p.transpose(w) if s.p.rank(w) == 2 else _spread(s.p, s.p.reshape(w, [1, count]), [rows, count])
        each = s.picked(wide, order)
    return (_running(s, each, False), _running(s, each, True))


def line_pieces(mut s: RuleStatement, x: Int, y: Int, a: Int, b: Int) raises -> LinePieces:
    """The pieces of the plans between the rows of x (problems, n) and of y (problems, m) (ot/line_cells.mojo's formula). Which items a
    piece joins stands between two crossings of the breakpoints; its mass moves with the weights."""
    var rows = s.p.dim(x, 0)
    var n = s.p.dim(x, 1)
    var m = s.p.dim(y, 1)
    var order_x = s.places(x, False)
    var order_y = s.places(y, False)
    var sums_x = _sums(s, a, order_x, rows, n)
    var sums_y = _sums(s, b, order_y, rows, m)
    # (y's weights are brought to the total of x's: the ratio is held)
    var total_x = s.p.narrow(sums_x[0], 1, n - 1, 1)
    var total_y = s.p.narrow(sums_y[0], 1, m - 1, 1)
    var ratio = s.hold(s.p.div(total_x, total_y))
    var upper_y = s.p.mul(sums_y[0], ratio)
    var lower_y = s.p.mul(sums_y[1], ratio)
    var breaks = s.p.join([sums_x[0], upper_y], 1)
    var order = s.places(breaks, False)
    var first = s.p.compare(RULE_LT, order, s.p.number(order, Float32(n)))
    var second = s.p.sub(s.p.number(first, Float32(1)), first)
    var i = _running(s, first, True)
    var j = _running(s, second, True)
    var inside = s.p.mul(s.p.compare(RULE_LT, i, s.p.number(i, Float32(n))), s.p.compare(RULE_LT, j, s.p.number(j, Float32(m))))
    i = s.hold(s.least_of(i, s.p.number(i, Float32(n - 1))))
    j = s.hold(s.least_of(j, s.p.number(j, Float32(m - 1))))
    var end = s.least_of(s.picked(sums_x[0], i), s.picked(upper_y, j))
    var start = s.most_of(s.picked(sums_x[1], i), s.picked(lower_y, j))
    var mass = s.p.mul(s.p.sub(end, start), s.hold(inside))
    var sorted_x = s.picked(x, order_x)
    var sorted_y = s.picked(y, order_y)
    return LinePieces(mass, s.picked(sorted_x, i), s.picked(sorted_y, j), s.picked(order_x, i), s.picked(order_y, j))


def line_cost(mut s: RuleStatement, pieces: LinePieces, p: Float64) raises -> Int:
    """The cost |x - y|^p of each row's plan, (problems, 1)."""
    var gap = s.p.sub(pieces.x, pieces.y)
    var each: Int
    if p == 2.0:
        each = s.p.mul(gap, gap)
    else:
        each = s.p.abs(gap)
        if p != 1.0:
            each = s.p.power(each, Float32(p))
    return s.p.sum(s.p.mul(each, pieces.mass), [1])


# ---------------------------------------------------------------- iterations written out


def _soft_most(mut s: RuleStatement, a: Int, axis: Int) raises -> Int:
    """log of the sum of exp(a) along an axis, kept with length 1, from the greatest term (whose place moves no answer)."""
    var top = s.hold(s.p.largest(a, [axis]))
    return s.p.add(s.log(s.p.sum(s.exp(s.p.sub(a, top)), [axis])), top)


def unrolled_plan(mut s: RuleStatement, a: Int, b: Int, cost: Int, reg: Float64, steps: Int) raises -> Int:
    """`steps` of Sinkhorn's iterations in the logarithms' domain, each a step of the program: the plan."""
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var kernel = s.p.scale(cost, Float32(-1.0 / reg))
    var log_a = s.p.reshape(log_shares(s, a, m), [m, 1])
    var log_b = s.p.reshape(log_shares(s, b, n), [1, n])
    var f = s.p.full([m, 1], Float32(0))
    var g = log_b
    for _ in range(steps):  # small-loop(at most UNROLLED_MOST iterations)
        g = s.p.sub(log_b, _soft_most(s, s.p.add(kernel, f), 0))
        f = s.p.sub(log_a, _soft_most(s, s.p.add(kernel, g), 1))
    return s.exp(s.p.add(s.p.add(kernel, f), g))


def unrolled_partial(mut s: RuleStatement, a: Int, b: Int, cost: Int, reg: Float64, log_mass: Int, steps: Int) raises -> Int:
    """The same of an entropic partial plan (ot/scaling_cells.mojo's formulas): log scalings that stay at or below 0, and the factor
    that brings the mass to m, whose logarithm is `log_mass`."""
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var kernel = s.p.scale(cost, Float32(-1.0 / reg))
    var log_a = s.p.reshape(log_shares(s, a, m), [m, 1])
    var log_b = s.p.reshape(log_shares(s, b, n), [1, n])
    var mass = s.p.reshape(log_mass, [1, 1])
    var none = s.p.full([1, 1], Float32(0))
    var f = s.p.full([m, 1], Float32(0))
    var g = s.p.full([1, n], Float32(0))
    var lines = _soft_most(s, s.p.add(kernel, g), 1)
    var by = s.p.sub(mass, _soft_most(s, s.p.add(lines, f), 0))
    for _ in range(steps):  # small-loop(at most UNROLLED_MOST iterations)
        f = s.least_of(s.p.sub(s.p.sub(log_a, lines), by), none)
        g = s.least_of(s.p.sub(s.p.sub(log_b, _soft_most(s, s.p.add(kernel, f), 0)), by), none)
        lines = _soft_most(s, s.p.add(kernel, g), 1)
        by = s.p.sub(mass, _soft_most(s, s.p.add(lines, f), 0))
    return s.exp(s.p.add(s.p.add(s.p.add(kernel, f), g), by))


def unrolled_barycenter(mut s: RuleStatement, data: Int, cost: Int, shares: Int, reg: Float64, steps: Int) raises -> Int:
    """The same of a barycenter of the columns of `data` (ot/average.mojo's formulas), in the scalings, so that an empty place of a
    histogram has a gradient: (dim,)."""
    var dim = s.p.dim(data, 0)
    var h = s.p.dim(data, 1)
    var kernel = s.exp(s.p.scale(cost, Float32(-1.0 / reg)))
    var turned = s.p.transpose(kernel)
    var w = s.p.reshape(shares, [1, h])
    var u = s.p.full([dim, h], Float32(1.0 / Float64(dim)))
    var bar = u
    for _ in range(steps):  # small-loop(at most UNROLLED_MOST iterations)
        var ratio = s.p.div(data, s.p.matmul(kernel, u))
        var mass = s.p.mul(u, s.p.matmul(turned, ratio))
        bar = s.exp(s.p.sum(s.p.mul(s.log(mass), w), [1]))
        u = s.p.mul(u, s.p.div(bar, mass))
    return s.p.reshape(bar, [dim])


def steps_of(call: RuleCall, name: String, default: Int) -> Int:
    """How many iterations a rule writes out: the call's own limit, at most UNROLLED_MOST. A run that settled sooner stands at the
    same point, and the guard asks that it does."""
    return max(1, min(call.whole(name, default), UNROLLED_MOST))
