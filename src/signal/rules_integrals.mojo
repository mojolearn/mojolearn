# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF THE INTEGRALS OF SAMPLES (lane w919, 2026-12-25; moved here unchanged from
autograd/function_rules_maps.mojo by lane w1110c): integrate.trapezoid, cumulative_trapezoid, simpson, cumulative_simpson and
romb, whose bodies are signal/integ_body.mojo's and whose table is mojolearn.signal.functions.v1. Written with the rule kit
(autograd/function_rule_kit.mojo, function_rule_steps.mojo, function_rule_calls.mojo).

Each term of a line is an expression of two or three samples and the widths of their intervals, read and differentiated by
autograd/function_rules_expr.mojo (`_formula`); romb's weights are asked of the function itself, a level at a time. The guard
refuses in words two sample points that coincide, where Simpson's weights have no derivative in x.

CARE: once per node, output and set of shapes; the loops are over axes, terms and levels. Nothing runs per call or per element.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import _settings, _to_last, rule_reads_all
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, RULE_EQ
from autograd.function_rule_steps import _formula, _spread, _from_last, _counting

#: the rule's number (the maps' range, 8970 .. 8988, is cut between the families the maps went to)
comptime FN_RULE_INTEGRALS = 8970

# session operation codes the kit has no method for (autograd/ops_api.mojo OPS_*; not imported: the session's unit compiles no
# rule)
comptime _OP_FLOOR = 58
comptime _OP_CUMSUM = 75


def fn_integrals_find(name: String) raises -> Int:
    """The rule of the integral `name`, -1 for none. Once per function node per session."""
    if (name == "integrate.trapezoid" or name == "integrate.cumulative_trapezoid" or name == "integrate.simpson"
            or name == "integrate.cumulative_simpson" or name == "integrate.romb"):
        return FN_RULE_INTEGRALS
    return -1


def fn_integrals_words(name: String) raises -> String:
    """What the rule of `name` serves, for a refusal; empty: another's function. Error path only."""
    if name == "integrate.romb":
        return String(". Its rule serves y")
    if fn_integrals_find(name) >= 0:
        return String(". Its rule serves y and x")
    return String("")


def fn_integrals_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the rule for this node into `r`; False: no rule for these arguments."""
    return rule_reads_all(call) and _integral(call, r)


def _integral(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Integrals of samples (signal/integ_body.mojo THE TERMS). Each term of a line is an expression of two or three samples
    and the widths of their intervals; the gradient of a sample is the sum of its terms' derivatives. A cumulative answer's
    incoming gradient reaches term t from every later answer: the running sum from the end."""
    var iy = call.array("y")
    var ix = call.array("x")
    if iy < 0 or call.complex:
        return False
    var rank = call.in_shapes[iy].ndim
    var axis = call.whole("axis", -1)
    if axis < 0:
        axis += rank
    if rank < 1 or axis < 0 or axis >= rank:
        return False
    var n = call.in_shapes[iy].d[axis]
    if n < 2:
        return False
    var romb = call.name == "integrate.romb"
    var cumulative = call.name.startswith("integrate.cumulative")
    var parabola = call.name.endswith("simpson") and (n > 2 or not cumulative)
    var in_x = r.wants(ix)
    var y = r.keep_input(iy) if in_x else -1
    var x = r.keep_input(ix) if ix >= 0 else -1
    var g = r.gradient()
    if in_x:
        # two samples at one point: the terms' quotients jump there
        var points = r.guard.values(ix, call.in_ids[ix])
        var ax = axis if call.in_shapes[ix].ndim == rank else r.guard.rank(points) - (rank - axis)
        if call.in_shapes[ix].ndim == 1:
            ax = 0
        if ax >= 0 and r.guard.dim(points, ax) == n and parabola:
            var later = r.guard.narrow(points, ax, 1, n - 1)
            var earlier = r.guard.narrow(points, ax, 0, n - 1)
            var same = r.guard.compare(RULE_EQ, later, earlier)
            r.refuse_if(same, String("two sample points are equal, where Simpson's weights have no derivative in x"))
    # the incoming gradient of every term, the axis last and `lines` in front
    var dims = call.in_shapes[iy].dims()
    var terms = n - 1
    var lined = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        if k != axis:
            lined.append(dims[k])
    if cumulative:
        g = _to_last(r.backward, g, axis)
        if r.backward.dim(g, -1) == n:  # (`initial`: the first answer is a constant)
            g = r.backward.narrow(g, -1, 1, n - 1)
        var shape = r.backward.shapes[g]
        g = r.backward.node(_OP_CUMSUM, [g], [rank - 1, 0, 1], List[Float32](), shape)
    else:
        lined.append(1)
        g = r.backward.reshape(g, lined)
        _ = lined.pop()
    if romb:
        # the weights by level (signal/integ_body.mojo): the function of the samples that are 1 on one level and 0 on the
        # others, over how many they are
        var levels = 0
        while (1 << levels) < n - 1:  # small-loop(the levels)
            levels += 1
        var places = _counting(r.backward, n)
        var weights = r.backward.full([n], Float32(0))
        for l in range(levels + 1):  # small-loop(the levels: at most log2 of the samples)
            # the multiples of the level's step that the level above has not (a power of 2 divides exactly)
            var multiples = List[Int]()
            for up in range(2 if l > 0 else 1):  # small-loop(this level and the one above)
                var over = r.backward.scale(places, Float32(1) / Float32((n - 1) >> (l - up)))
                var whole = r.backward._unary(_OP_FLOOR, over)
                multiples.append(r.backward.compare(RULE_EQ, over, whole))
            var level = multiples[0] if l == 0 else r.backward.sub(multiples[0], multiples[1])
            var held = Float32(2) if l == 0 else Float32(1 << (l - 1))
            var text = _settings(call, [String("axis")])
            var sum = r.backward.call(call.name, [level], String("\"y\": {\"@input\": 0}") + text, List[Int]())
            var each = r.backward.scale(sum, Float32(1) / held)
            var part = r.backward.mul(level, each)
            weights = r.backward.add(weights, part)
        var dy = r.backward.mul(g, weights)
        r.give(iy, _from_last(r.backward, dy, axis))
        return True
    lined.append(terms)
    if not cumulative:
        g = _spread(r.backward, g, lined)
    # the widths of the intervals, along the last axis
    var h: Int
    var along = 0
    if x >= 0:
        x = r.backward.values(x, call.in_ids[ix])
        if call.in_shapes[ix].ndim > 1:
            if call.in_shapes[ix].ndim < rank:  # (numpy's broadcast: the missing axes in front)
                var filled = List[Int](length=rank - call.in_shapes[ix].ndim, fill=1)
                var given = r.backward.dims(x)
                for k in range(len(given)):  # small-loop(the axes)
                    filled.append(given[k])
                x = r.backward.reshape(x, filled)
            x = _to_last(r.backward, x, axis)
            along = 1
        if r.backward.dim(x, -1) != n:  # (one point for every sample: widths of 0)
            var wide = r.backward.dims(x)
            wide[len(wide) - 1] = n
            x = _spread(r.backward, x, wide)
        var later = r.backward.narrow(x, -1, 1, n - 1)
        var earlier = r.backward.narrow(x, -1, 0, n - 1)
        h = r.backward.sub(later, earlier)
    else:
        h = r.backward.full([n - 1], Float32(call.real("dx", 1.0)))
    if y >= 0:
        y = _to_last(r.backward, r.backward.values(y, call.in_ids[iy]), axis)
    var dy = List[Int]()  # terms of the gradient of y, each of n samples
    var dh = List[Int]()  # and of the widths, each of n - 1
    if not parabola:
        var half = r.backward.scale(g, Float32(0.5))
        var each = r.backward.mul(half, h)
        dy.append(r.backward.pad(each, -1, 0, 1))
        dy.append(r.backward.pad(each, -1, 1, 0))
        if in_x:
            var pair = r.backward.add(r.backward.narrow(y, -1, 1, n - 1), r.backward.narrow(y, -1, 0, n - 1))
            dh.append(r.backward.mul(half, pair))
    elif not cumulative:
        _simpson(r.backward, y, h, g, n, in_x, dy, dh)
    else:
        # interval t: the parabola through t, t + 1, t + 2 for an even t with a sample after it, else through t - 1, t, t + 1
        var even = _parity(r.backward, n - 1)
        if n % 2 == 0:  # (the last interval, an even t here, has no sample after it)
            even = r.backward.pad(r.backward.narrow(even, 0, 0, n - 2), 0, 0, 1)
        var ones = r.backward.full([n - 1], Float32(1))
        var odd = r.backward.sub(ones, even)
        var text = String("u=d/(d+e);v=u*d/e;G*d/6*((3-u)*a+(3+v+u)*b-v*c)")
        for way in range(2):  # small-loop(forward and backward)
            var weight = r.backward.mul(g, even if way == 0 else odd)
            weight = r.backward.narrow(weight, -1, way, n - 2)
            var width = r.backward.narrow(h, -1, way, n - 2)
            var other = r.backward.narrow(h, -1, 1 - way, n - 2)
            var first = 2 * way  # where a, b and c begin: (0, 1, 2) forward, (2, 1, 0) backward
            _panel(r.backward, text, [String("a"), String("b"), String("c")], [first, 1, 2 - first], String("d"),
                   String("e"), width, other, way, 1 - way, weight, y, n, 1, in_x, dy, dh)
    var total = dy[0]
    for k in range(1, len(dy)):  # small-loop(the terms' places: at most six)
        total = r.backward.add(total, dy[k])
    r.give(iy, _from_last(r.backward, _spread(r.backward, total, _with(call, axis, rank, iy)), axis))
    if in_x:
        var slope = dh[0]
        for k in range(1, len(dh)):  # small-loop(as above)
            slope = r.backward.add(slope, dh[k])
        # x_i ends interval i - 1 and begins interval i
        var dx = r.backward.sub(r.backward.pad(slope, -1, 1, 0), r.backward.pad(slope, -1, 0, 1))
        if along == 1:
            dx = _from_last(r.backward, dx, axis)
        r.give(ix, dx)
    return True


def _with(call: RuleCall, axis: Int, rank: Int, i: Int) -> List[Int]:
    """Input i's extents with `axis` last."""
    var dims = List[Int]()
    for k in range(rank):  # small-loop(the axes)
        if k != axis:
            dims.append(call.in_shapes[i].d[k])
    dims.append(call.in_shapes[i].d[axis])
    return dims^


def _parity(mut p: RuleProgram, n: Int) raises -> Int:
    """1, 0, 1, 0, ..: n of them."""
    var pairs = (n + 1) // 2
    var ones = p.full([pairs, 1], Float32(1))
    var pattern = p.pad(ones, 1, 0, 1)
    return p.narrow(p.reshape(pattern, [2 * pairs]), 0, 0, n)


def _every_other(mut p: RuleProgram, v: Int, start: Int, count: Int, step: Int) raises -> Int:
    """`count` places of the last axis from `start`, `step` (1 or 2) apart."""
    if step == 1:
        return p.narrow(v, -1, start, count)
    # (count pairs; the last pair's second place may lie past the end: it is dropped)
    var length = 2 * count
    var have = p.dim(v, -1) - start
    var piece = p.narrow(v, -1, start, min(length, have))
    piece = p.fit(piece, -1, length)
    var dims = p.dims(piece)
    dims[len(dims) - 1] = count
    dims.append(2)
    var pairs = p.reshape(piece, dims)
    var one = p.narrow(pairs, -1, 0, 1)
    _ = dims.pop()
    return p.reshape(one, dims)


def _put_every_other(mut p: RuleProgram, v: Int, start: Int, step: Int, n: Int) raises -> Int:
    """The adjoint of `_every_other`: v's last axis laid at start, start + step, .. of n zeros."""
    var count = p.dim(v, -1)
    if step == 1:
        return p.pad(v, -1, start, n - start - count)
    var dims = p.dims(v)
    dims.append(1)
    var pairs = p.pad(p.reshape(v, dims), -1, 0, 1)
    _ = dims.pop()
    dims[len(dims) - 1] = 2 * count
    var laid = p.reshape(pairs, dims)
    return p.pad(laid, -1, start, n - start - 2 * count)


def _panel(
    mut p: RuleProgram, text: String, samples: List[String], starts: List[Int], d: String, e: String, width: Int,
    other: Int, width_at: Int, other_at: Int, weight: Int, y: Int, n: Int, step: Int, in_x: Bool, mut dy: List[Int],
    mut dh: List[Int],
) raises:
    """One family of terms: `text` over the samples named, term t's sample k at starts[k] + step t, and the two widths d
    and e (`width`, `other`, at width_at, other_at + step t) times the terms' weights G. What it gives y and the widths."""
    var count = p.dim(weight, -1)
    var names: List[String] = [String("G"), d.copy(), e.copy()]
    var values: List[Int] = [weight, width, other]
    var none = p.full([1], Float32(0))
    for k in range(len(samples)):  # small-loop(three samples)
        names.append(samples[k].copy())
        values.append(_every_other(p, y, starts[k], count, step) if in_x else none)  # (the slopes in y read no sample)
    var by = samples.copy()
    if in_x:
        by.append(d.copy())
        by.append(e.copy())
    var made = _formula(p, text, names, values, by)
    var whole = p.dims(weight)
    for k in range(len(samples)):  # small-loop(as above)
        dy.append(_put_every_other(p, _spread(p, made[k], whole), starts[k], step, n))
    if in_x:
        dh.append(_put_every_other(p, _spread(p, made[len(samples)], whole), width_at, step, n - 1))
        dh.append(_put_every_other(p, _spread(p, made[len(samples) + 1], whole), other_at, step, n - 1))


def _simpson(mut p: RuleProgram, y: Int, h: Int, g: Int, n: Int, in_x: Bool, mut dy: List[Int], mut dh: List[Int]) raises:
    """simpson: the panels over samples 2t, 2t + 1, 2t + 2, and for an even n Cartwright's correction of the last interval
    (n = 2: the trapezoid). A quotient whose divisor is 0 is 0, as the body's."""
    var panels = (n - 1) // 2
    if panels > 0:
        var weight = p.narrow(g, -1, 0, panels)
        var first = _every_other(p, h, 0, panels, 2)
        var second = _every_other(p, h, 1, panels, 2)
        var text = String("Q=where(eq(e,0),0,d/e);I=where(eq(d,0),0,e/d);P=where(eq(d*e,0),0,(d+e)/(d*e));")
        text += "G*(d+e)/6*(a*(2-I)+b*(d+e)*P+c*(2-Q))"
        _panel(p, text, [String("a"), String("b"), String("c")], [0, 1, 2], String("d"), String("e"), first, second, 0, 1,
               weight, y, n, 2, in_x, dy, dh)
    if n % 2 != 0:
        return
    var one = p.narrow(g, -1, 0, 1)
    if n == 2:
        var width = p.narrow(h, -1, 0, 1)
        _panel(p, String("G*0.5*d*(a+b)+0*e"), [String("a"), String("b")], [0, 1], String("d"), String("e"), width, width,
               0, 0, one, y, n, 1, in_x, dy, dh)
        return
    var text = String("A=where(eq(d+e,0),0,(2*e*e+3*d*e)/(6*(d+e)));B=where(eq(d,0),0,(e*e+3*d*e)/(6*d));")
    text += "E=where(eq(d*(d+e),0),0,e*e*e/(6*d*(d+e)));G*(A*c+B*b-E*a)"
    _panel(p, text, [String("a"), String("b"), String("c")], [n - 3, n - 2, n - 1], String("d"), String("e"),
           p.narrow(h, -1, n - 3, 1), p.narrow(h, -1, n - 2, 1), n - 3, n - 2, one, y, n, 1, in_x, dy, dh)
