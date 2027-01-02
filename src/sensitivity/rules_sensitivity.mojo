# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF mojolearn.sensitivity inside a recorded program (autograd/rule_door.mojo THE RULE INTERFACE). With g the
gradient of the answer:

  problem              the table in bounds, which are its first columns
  sample.*, scale_samples   X in the numbers of the problem's bounds: x = F^-1(u; bounds) at a u that does not move, so its slope in each
                       bound is written in x itself (`_POINT`). scale_samples in u too: 1 / the density at x
  evaluate             Y in X: the slopes evaluate(gradient=True) answers, times g
  analyze.sobol        S1, ST and S2 in Y: each is a mean of products of the columns A, AB, BA and B of Y less its mean, over the variance
                       of A and B
  analyze.morris       mu, mu_star and sigma in Y: the effects are W dY, W the direction of the step that moves each variable over its length;
                       scaled, W holds 1 over the step in the variable's units and the effects the ratio of the deviations of X and Y, so
                       they move with X too
  analyze.dgsm         vi, vi_std and dgsm in Y, X and the slopes given
  analyze.ff           ME and IE in Y: the signs of the design times g, over the rows
  analyze.fast         S1 and ST in Y: with y_S the part of a curve at the frequencies of S and V its variance, d(|y_S|^2 / V) = 2 / N
                       (y_S - S y) / V, two Fourier transforms (fft.rfft, fft.irfft)
  analyze.rbd_fast     S1 in Y: analyze.rbd_fast_backward
  analyze.delta        delta and S1 in Y: analyze.delta_backward (sensitivity/cells_pull.mojo)
  analyze.hdmr         Sa, Sb, S, ST and the sums in Y and X: analyze.hdmr_backward (sensitivity/cells_hdmr.mojo THE GRADIENT, and
                       cells_hdmr_points.mojo THE GRADIENT IN X)
  analyze.hdmr_emulate Y in X: the slopes hdmr_emulate(gradient=True) answers, times g; in Em and X: analyze.hdmr_emulate_backward
  integrate.invariant_drift   values and drift in y, args and weights: integrate.invariant_drift_vjp (sensitivity/rules_drift.mojo)
An index does not depend on the bounds but through X, so its gradient in the problem is 0, dgsm's own excepted, which is refused; and the
order of the points, their classes and the direction of a step do not move with X, so those of morris, ff, rbd_fast and delta are 0 there.
Refused in words: the widths of the intervals (`*_conf`), hdmr's select and Em, and analyze.pawn.

CARE: once per node, output and set of shapes; the loops are over the variables. State: none. Unsafe memory operations: none."""
from core.native_json_value import JSON_OBJECT, JsonDoc, json_kind, json_member, json_write
from autograd.function_rule_kit import RULE_EQ, RULE_LE, RuleBuild, RuleCall, RuleProgram, rule_mark
from autograd.function_rule_steps import _counting, _formula
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from optimize.rule_arguments import rule_opened
from sensitivity.rules_design import design_words, rule_gain, rule_optimality, rule_select
from sensitivity.rules_drift import DRIFT_RULE, drift_rule_find, drift_words, rule_drift
from sensitivity.rules_identify import identify_words, rule_correlation, rule_fisher, rule_profile, rule_rank, rule_region

#: the rules' numbers: 22620 .. 22639, this family's alone, and all taken; and of the family's second block, 23340 .. 23359, which is kept for it,
#: 23350 (sensitivity/rules_drift.mojo)
comptime SENSITIVITY_FIRST = 22620
comptime _SAMPLE = 0
comptime _EVALUATE = 1
comptime _SOBOL = 2
comptime _MORRIS = 3
comptime _DGSM = 4
comptime _FF = 5
comptime _FAST = 6
comptime _RBD_FAST = 7
comptime _PROBLEM = 8
comptime _DELTA = 9
comptime _HDMR = 10
comptime _HDMR_EMULATE = 11
comptime _FISHER = 12  # (this one and those behind it: sensitivity/rules_identify.mojo)
comptime _RANK = 13
comptime _CORRELATION = 14
comptime _REGION = 15
comptime _PROFILE = 16
comptime _OPTIMALITY = 17  # (this one and those behind it: sensitivity/rules_design.mojo)
comptime _GAIN = 18
comptime _SELECT = 19
comptime _RULES = 20
#: the variables whose pairs a rule writes out, a few operations each
comptime _PAIRS_MOST = 64

#: x's slopes in the four numbers l, h, c, s of its variable's bounds, k the distribution (sensitivity/words.mojo): W the width, U the
#: place of log x between the ends, Q that of x; A, B and Z the ends and x in standard units, D the side of the mean on which the interval
#: stands (its shares are read in the tail on that side, where they keep their digits), F, G and H the normal shares there, T = u, and P
#: and R what an end moves a truncated normal's x by
comptime _POINT = "W=h-l;U=(log(x)-log(l))/(log(h)-log(l));Q=(x-l)/W;A=(l-c)/s;B=(h-c)/s;Z=(x-c)/s;D=where(gt(l,c),-1,1);F=ndtr(D*A);G=ndtr(D*B);H=ndtr(D*Z);T=(H-F)/(G-F);P=(1-T)*exp(0.5*(Z*Z-A*A));R=T*exp(0.5*(Z*Z-B*B));where(eq(k,4),P,where(eq(k,1),x*(1-U)/l,where(eq(k,3),1,where(eq(k,5),x,(h-x)/W))))&where(eq(k,4),R,where(eq(k,1),x*U/h,where(eq(k,3),(x-l)/h,where(eq(k,5),x*(log(x)-l)/h,Q))))&where(eq(k,4),1-P-R,where(eq(k,2),W*where(gt(Q,c),(1-Q)/(2*(1-c)),where(gt(c,0),Q/(2*c),0)),0))&where(eq(k,4),Z-P*A-R*B,0)"
#: x's slope in u: 1 over its density
comptime _INVERSE = "W=h-l;Q=(x-l)/W;A=(l-c)/s;B=(h-c)/s;Z=(x-c)/s;V=(x-l)/h;Y=(log(x)-l)/h;D=where(gt(l,c),-1,1);M=D*(ndtr(D*B)-ndtr(D*A));where(eq(k,0),W,where(eq(k,1),x*log(h/l),where(eq(k,2),W*where(gt(Q,c),(1-c)/(2*(1-Q)),where(gt(c,0),c/(2*Q),0.5)),where(eq(k,3),h*2.5066282746310002*exp(0.5*V*V),where(eq(k,4),s*M*2.5066282746310002*exp(0.5*Z*Z),x*h*2.5066282746310002*exp(0.5*Y*Y))))))"


def _rule_of(name: String) -> Int:
    if name == "sensitivity.scale_samples" or name.startswith("sensitivity.sample."):
        return _SAMPLE
    if name == "sensitivity.evaluate":
        return _EVALUATE
    if name == "sensitivity.analyze.sobol":
        return _SOBOL
    if name == "sensitivity.analyze.morris":
        return _MORRIS
    if name == "sensitivity.analyze.dgsm":
        return _DGSM
    if name == "sensitivity.analyze.ff":
        return _FF
    if name == "sensitivity.analyze.fast":
        return _FAST
    if name == "sensitivity.analyze.rbd_fast":
        return _RBD_FAST
    if name == "sensitivity.problem":
        return _PROBLEM
    if name == "sensitivity.analyze.delta":
        return _DELTA
    if name == "sensitivity.analyze.hdmr":
        return _HDMR
    if name == "sensitivity.analyze.hdmr_emulate":
        return _HDMR_EMULATE
    if name == "sensitivity.fisher_information":
        return _FISHER
    if name == "sensitivity.sensitivity_rank":
        return _RANK
    if name == "sensitivity.parameter_correlation":
        return _CORRELATION
    if name == "sensitivity.confidence_region":
        return _REGION
    if name == "sensitivity.profile_likelihood":
        return _PROFILE
    if name == "sensitivity.design.optimality":
        return _OPTIMALITY
    if name == "sensitivity.design.expected_information_gain":
        return _GAIN
    if name == "sensitivity.design.select":
        return _SELECT
    return -1


def _words(name: String) -> String:
    """What a refusal adds. Error path only."""
    if name == "sensitivity.evaluate":
        return String(". Its rule serves the values Y in the points X; the slopes dYdX have none: a second derivative of the program is "
                      + "differentiate.hessian's")
    if name == "sensitivity.analyze.sobol":
        return String(". Its rule serves S1, ST and S2 in Y; the widths of the intervals have none")
    if name == "sensitivity.analyze.morris":
        return String(". Its rule serves mu, mu_star and sigma in Y, of a problem without groups, and the scaled ones in X too; mu_star_conf "
                      + "has none")
    if name == "sensitivity.analyze.dgsm":
        return String(". Its rule serves vi, vi_std and dgsm in Y, X and gradient; dgsm_conf has none, nor has dgsm in the problem's bounds")
    if name == "sensitivity.analyze.fast":
        return String(". Its rule serves S1 and ST in Y; the widths of the intervals have none")
    if name == "sensitivity.analyze.rbd_fast":
        return String(". Its rule serves S1 in Y; S1_conf has none")
    if name == "sensitivity.analyze.ff":
        return String(". Its rule serves ME, and IE of at most 64 variables, in Y")
    if name == "sensitivity.analyze.rbd_fast_backward":
        return String(". It is itself the gradient of sensitivity.analyze.rbd_fast")
    if name == "sensitivity.analyze.pawn":
        return String(". Its distances are counts of points in the order of Y, constant between two orders")
    if name == "sensitivity.analyze.delta":
        return String(". Its rule serves delta and S1 in Y; the widths of the intervals have none")
    if name == "sensitivity.analyze.hdmr":
        return String(". Its rule serves Sa, Sb, S, ST and the sums in Y and X; the widths of the intervals, select and Em have none")
    if name == "sensitivity.analyze.hdmr_emulate":
        return String(". Its rule serves Y in Em and the points X; the slopes dYdX have none")
    if name == "sensitivity.analyze.hdmr_emulate_backward":
        return String(". It is itself the gradient of sensitivity.analyze.hdmr_emulate")
    if name == "sensitivity.analyze.delta_backward":
        return String(". It is itself the gradient of sensitivity.analyze.delta")
    if name == "sensitivity.analyze.hdmr_backward":
        return String(". It is itself the gradient of sensitivity.analyze.hdmr")
    if name == "sensitivity.problem":
        return String(". Its rule serves the table in the numbers of bounds")
    if name.startswith("sensitivity.sample."):
        return String(". Its rule serves the points, with respect to problem: its four numbers a variable, and not its distributions and groups")
    if name.startswith("sensitivity.design."):
        return design_words(name)
    if name.startswith("integrate."):
        return drift_words(name)
    return identify_words(name)


def _column(mut p: RuleProgram, problem: Int, k: Int) raises -> Int:
    """Number k of every variable of a problem, (1, D)."""
    var part = p.narrow(problem, 1, k, 1)
    return p.reshape(part, [1, p.dim(problem, 0)])


def _whole(mut p: RuleProgram, v: Int) raises -> Int:
    """The sum of all of a matrix, (1, 1)."""
    return p.sum(v, [0, 1])


def _problem(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The first columns of the table are bounds itself."""
    var b = call.array("bounds")
    if b < 0 or call.output != 0:
        return False
    var g = r.gradient()
    r.give(b, r.backward.narrow(g, 1, 0, call.in_shapes[b].d[1]))
    return True


def _sample(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var t = call.array("problem")
    var u = call.array("params")
    if t < 0 or call.output != 0:
        return False
    var kept = r.keep_input(t)
    var x = r.keep_answer()
    var g = r.gradient()
    ref p = r.backward
    var d = p.dim(kept, 0)
    if p.dim(x, 1) > d:  # (sample.ff's dummy columns: numbers of no bound)
        x = p.narrow(x, 1, 0, d)
        g = p.narrow(g, 1, 0, d)
    var letters: List[String] = [String("x"), String("l"), String("h"), String("c"), String("s"), String("k")]
    var values: List[Int] = [x]
    for k in range(5):  # small-loop(a variable's bounds and its distribution)
        values.append(_column(p, kept, k))
    var none = List[String]()
    if r.wants(t):
        var slopes = _formula(r.backward, String(_POINT), letters, values, none)
        var parts = List[Int]()
        for k in range(4):  # small-loop(the four numbers)
            var each = r.backward.mul(g, slopes[k])
            parts.append(r.backward.reshape(r.backward.sum(each, [0]), [d, 1]))
        parts.append(r.backward.full([d, 2], Float32(0)))  # (the distribution and the group are no quantities)
        r.give(t, r.backward.join(parts, 1))
    if r.wants(u):
        var slope = _formula(r.backward, String(_INVERSE), letters, values, none)[0]
        r.give(u, r.backward.mul(g, slope))
    r.refuse_answer(False, String("a point is not finite, and has no derivative"))
    return True


def _evaluate(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    var x = call.array("X")
    if x < 0 or call.output != 0:
        return False
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    if root < 0:
        return False
    var program = json_member(doc, root, "func")
    if program < 0:
        return False
    var bytes = List[UInt8]()
    json_write(doc, program, bytes)
    var kept = r.keep_input(x)
    var g = r.gradient()
    var n = r.forward.dim(x, 0)
    var d = r.forward.dim(x, 1)
    var shape = call.out_shape.dims()
    var many = shape[1] if len(shape) > 1 else 1
    ref p = r.backward
    var made = p.call(String("sensitivity.evaluate"), [kept], String("\"func\": ") + String(from_utf8=Span(bytes)) + ", "
                      + rule_mark(String("X"), 0) + ", \"gradient\": true", shape)
    var dims = shape.copy()
    dims.append(d)
    var slopes = p.reshape(p.output(made, 1, dims), [n, many, d])
    var each = p.mul(slopes, p.reshape(g, [n, many, 1]))
    var total = p.reshape(p.sum(each, [1]), [n, d])
    r.give(x, total)
    r.refuse_answer(False, String("a value of the program is not finite, and has no derivative"))
    return True


def _sobol(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of S1 (output 0), ST (2) or S2 (4)."""
    var y = call.array("Y")
    var which = call.output
    if y < 0 or (which != 0 and which != 2 and which != 4):
        return False
    var kept = r.keep_input(y)
    var g_in = r.gradient()
    var second = call.truth("calc_second_order", True)
    var groups = call.out_shape.d[0]
    var step = (2 * groups if second else groups) + 2
    var count = call.in_shapes[y].count()
    var n = count // step
    ref p = r.backward
    var rows = p.reshape(kept, [n, step])
    var z = p.sub(rows, p.scale(_whole(p, rows), Float32(1.0 / Float64(count))))
    var a = p.narrow(z, 1, 0, 1)
    var b = p.narrow(z, 1, step - 1, 1)
    var ab = p.narrow(z, 1, 1, groups)
    var over = Float32(0.5 / Float64(n))
    var mean = p.scale(p.sum(p.add(a, b), [0]), over)
    var squares = p.scale(p.sum(p.add(p.mul(a, a), p.mul(b, b)), [0]), over)
    var variance = p.sub(squares, p.mul(mean, mean))
    var weight = p.scale(p.reciprocal(variance), Float32(1.0 / Float64(n)))  # 1 / (N V)
    var g_ab: Int
    var g_a: Int
    var g_b: Int
    var g_ba = -1
    var total: Int  # the sum of g times the indices
    if which == 2:
        var w = p.mul(p.reshape(g_in, [1, groups]), weight)
        var gap = p.sub(a, ab)
        var pulled = p.mul(gap, w)
        g_ab = p.scale(pulled, Float32(-1))
        g_a = p.sum(pulled, [1])
        g_b = p.scale(b, Float32(0))
        total = p.scale(_whole(p, p.mul(gap, pulled)), Float32(0.5))
    else:
        var first = -1  # the gradient in S1, (1, G)
        var both = -1
        if which == 0:
            first = p.reshape(g_in, [1, groups])
        else:
            # the pairs above the diagonal alone; the other places are no numbers
            var above = p.sub(p.pattern(groups, RULE_LE), p.pattern(groups, RULE_EQ))
            both = p.pick(above, g_in, p.full([groups, groups], Float32(0)))
            var out_of = p.reshape(p.sum(both, [1]), [1, groups])
            first = p.scale(p.add(out_of, p.sum(both, [0])), Float32(-1))
        var w = p.mul(first, weight)
        var gap = p.sub(ab, a)
        g_ab = p.mul(b, w)
        g_b = p.sum(p.mul(gap, w), [1])
        g_a = p.scale(p.mul(b, p.sum(w, [1])), Float32(-1))
        total = _whole(p, p.mul(b, p.mul(gap, w)))
        if both >= 0:
            var ba = p.narrow(z, 1, 1 + groups, groups)
            var pairs = p.mul(both, weight)
            var by_second = p.matmul(ba, pairs)
            g_ba = p.matmul(ab, p.transpose(pairs))
            g_ab = p.add(g_ab, by_second)
            var all_pairs = _whole(p, pairs)
            g_a = p.sub(g_a, p.mul(b, all_pairs))
            g_b = p.sub(g_b, p.mul(a, all_pairs))
            total = p.add(total, p.sub(_whole(p, p.mul(by_second, ab)), p.mul(p.sum(p.mul(a, b), [0]), all_pairs)))
    # each index is over the variance, whose slope is (A - mean) / N and (B - mean) / N
    var fall = p.mul(total, weight)
    g_a = p.sub(g_a, p.mul(p.sub(a, mean), fall))
    g_b = p.sub(g_b, p.mul(p.sub(b, mean), fall))
    var parts: List[Int] = [g_a, g_ab]
    if second:
        parts.append(g_ba if g_ba >= 0 else p.full([n, groups], Float32(0)))
    parts.append(g_b)
    var joined = p.join(parts, 1)
    var centred = p.sub(joined, p.scale(_whole(p, joined), Float32(1.0 / Float64(count))))
    var made = p.reshape(centred, call.in_shapes[y].dims())
    r.give(y, made)
    r.give_zero(call.array("problem"))
    if which != 4:
        r.refuse_answer(False, String("an index is not finite, and has no derivative: Y does not vary"))
    return True


def _morris(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of mu (output 0), mu_star (1) or sigma (2)."""
    var x = call.array("X")
    var y = call.array("Y")
    if x < 0 or y < 0 or call.output > 2:
        return False
    var d = call.in_shapes[x].d[1]
    if call.out_shape.d[0] != d:  # (groups of variables)
        return False
    var width = d + 1
    var n = call.in_shapes[x].d[0] // width
    var levels = call.whole("num_levels", 4)
    var scaled = call.truth("scaled", False)
    var kept_x = r.keep_input(x)
    var kept_y = r.keep_input(y)
    var g = r.gradient()
    ref p = r.backward
    var points = p.reshape(kept_x, [n, width, d])
    var gaps = p.sub(p.narrow(points, 1, 1, d), p.narrow(points, 1, 0, d))
    var moved = p.sign(gaps)
    var values = p.reshape(kept_y, [n, width])
    var rises = p.sub(p.narrow(values, 1, 1, d), p.narrow(values, 1, 0, d))
    var ways: Int
    var x_less = -1  # (scaled) X and Y less their means, their deviations, and the ratio of the two that an effect holds
    var y_less = -1
    var x_spread = -1
    var y_spread = -1
    var ratio = -1
    if scaled:
        var still = p.sub(p.number(moved, Float32(1)), p.abs(moved))
        ways = p.div(p.abs(moved), p.add(gaps, still))  # 1 over the step of the variable that moves, 0 of the others
        var rows = n * width
        var whole = Float32(1.0 / Float64(rows))
        x_less = p.sub(kept_x, p.scale(p.sum(kept_x, [0]), whole))
        x_spread = p.sqrt(p.scale(p.sum(p.mul(x_less, x_less), [0]), whole))
        var flat = p.reshape(kept_y, [rows, 1])
        y_less = p.sub(flat, p.scale(p.sum(flat, [0]), whole))
        y_spread = p.sqrt(p.scale(p.sum(p.mul(y_less, y_less), [0]), whole))
        ratio = p.div(x_spread, y_spread)
    else:
        ways = p.scale(moved, Float32(Float64(levels - 1) / Float64(levels // 2)))
    var effects = p.reshape(p.matmul(p.reshape(rises, [n, 1, d]), ways), [n, d])
    if scaled:
        effects = p.mul(effects, ratio)
    var line = p.reshape(g, [1, d])
    var share = Float32(1.0 / Float64(n))
    var pulled: Int
    if call.output == 0:
        pulled = p.mul(p.scale(line, share), p.full([n, d], Float32(1)))
    elif call.output == 1:
        pulled = p.mul(p.scale(line, share), p.sign(effects))
    else:
        var gap = p.sub(effects, p.scale(p.sum(effects, [0]), share))
        var spread = p.sqrt(p.scale(p.sum(p.mul(gap, gap), [0]), Float32(1.0 / Float64(max(n - 1, 1)))))
        pulled = p.mul(p.scale(p.div(line, spread), Float32(1.0 / Float64(max(n - 1, 1)))), gap)
    var raw = p.mul(pulled, ratio) if scaled else pulled  # the gradient in the rise over the step
    var back = p.reshape(p.matmul(ways, p.reshape(raw, [n, d, 1])), [n, d])
    var made = p.sub(p.pad(back, 1, 1, 0), p.pad(back, 1, 0, 1))
    if scaled:
        # Y's deviation divides every effect, and X's multiplies those of its column
        var held = p.mul(pulled, effects)
        var rows = Float64(n * width)
        var fall = p.div(_whole(p, held), p.mul(y_spread, y_spread))
        var by_spread = p.scale(p.mul(y_less, fall), Float32(-1.0 / rows))
        made = p.add(made, p.reshape(by_spread, [n, width]))
        if r.wants(x):
            ref b = r.backward
            var own = b.scale(b.mul(x_less, b.div(b.sum(held, [0]), b.mul(x_spread, x_spread))), Float32(1.0 / rows))
            var steps = b.mul(b.mul(b.reshape(raw, [n, 1, d]), b.reshape(rises, [n, d, 1])), b.mul(ways, ways))
            var by_step = b.sub(b.pad(steps, 1, 0, 1), b.pad(steps, 1, 1, 0))  # (an effect falls as its step grows)
            r.give(x, r.backward.add(own, r.backward.reshape(by_step, [n * width, d])))
    r.give(y, r.backward.reshape(made, call.in_shapes[y].dims()))
    r.give_zero(x)
    r.give_zero(call.array("problem"))
    r.refuse_answer(call.output == 2, String("an effect's number is not finite, or sigma is 0, and has no derivative"))
    return True


def _dgsm(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of vi (output 0), vi_std (1) or dgsm (2)."""
    var y = call.array("Y")
    var x = call.array("X")
    var s = call.array("gradient")
    var t = call.array("problem")
    var from_x = s < 0
    if y < 0 or t < 0 or (from_x and x < 0) or call.output > 2 or (call.output == 2 and r.wants(t)):
        return False
    var source = x if from_x else s
    var d = call.in_shapes[source].d[1]
    var width = d + 1 if from_x else 1
    var n = call.in_shapes[source].d[0] // width
    var kept_t = r.keep_input(t)
    var kept = r.keep_input(source)
    var kept_y = r.keep_input(y)
    var g = r.gradient()
    ref p = r.backward
    var values = p.reshape(kept_y, [n, width])
    var base = p.narrow(values, 1, 0, 1)
    var slopes = kept
    var steps = -1
    if from_x:
        var points = p.reshape(kept, [n, width, d])
        var gaps = p.sub(p.narrow(points, 1, 1, d), p.narrow(points, 1, 0, 1))
        var own = p.mul(gaps, p.reshape(p.pattern(d, RULE_EQ), [1, d, d]))
        steps = p.reshape(p.sum(own, [1]), [n, d])
        slopes = p.div(p.sub(p.narrow(values, 1, 1, d), base), steps)
    var line = p.reshape(g, [1, d])
    var share = Float32(1.0 / Float64(n))
    var pulled: Int  # the gradient in the slopes
    var g_base = -1
    if call.output == 1:
        var squares = p.mul(slopes, slopes)
        var vi = p.scale(p.sum(squares, [0]), share)
        var spread = p.sub(p.scale(p.sum(p.mul(squares, squares), [0]), share), p.mul(vi, vi))
        var rise = p.mul(p.sub(squares, vi), slopes)
        pulled = p.scale(p.mul(p.div(line, p.sqrt(spread)), rise), Float32(2.0 / Float64(n)))
    else:
        var w = line
        if call.output == 2:
            var letters: List[String] = [String("l"), String("h"), String("k")]
            var columns: List[Int] = [_column(p, kept_t, 0), _column(p, kept_t, 1), _column(p, kept_t, 4)]
            var constant = _formula(p, String("where(eq(k,0),(h-l)*(h-l)/9.869604401089358,h*h)"), letters, columns, List[String]())[0]
            var mean = p.scale(p.sum(base, [0]), share)
            var gap = p.sub(base, mean)
            var variance = p.scale(p.sum(p.mul(gap, gap), [0]), share)
            w = p.div(p.mul(line, constant), variance)
            var total = _whole(p, p.mul(p.mul(slopes, slopes), w))  # N times the sum of g times dgsm
            g_base = p.scale(p.mul(gap, p.div(total, variance)), Float32(-2.0 / (Float64(n) * Float64(n))))
        pulled = p.scale(p.mul(slopes, w), Float32(2.0 / Float64(n)))
    if from_x:
        var up = p.div(pulled, steps)
        var down = p.scale(p.sum(up, [1]), Float32(-1))
        g_base = down if g_base < 0 else p.add(g_base, down)
        if r.wants(y):
            var made = r.backward.join([g_base, up], 1)
            r.give(y, r.backward.reshape(made, call.in_shapes[y].dims()))
        if r.wants(x):
            ref b = r.backward
            var fall = b.scale(b.mul(up, slopes), Float32(-1))  # d s / d step = - s / step
            var own = b.mul(b.reshape(fall, [n, 1, d]), b.reshape(b.pattern(d, RULE_EQ), [1, d, d]))
            var first = b.reshape(b.scale(fall, Float32(-1)), [n, 1, d])
            var made = b.reshape(b.join([first, own], 1), call.in_shapes[x].dims())
            r.give(x, made)
    else:
        r.give(s, pulled)
        if g_base >= 0:
            r.give(y, r.backward.reshape(g_base, call.in_shapes[y].dims()))
        else:
            r.give_zero(y)
    r.give_zero(t)
    r.refuse_answer(call.output == 1, String("a number of the answer is not finite, or vi_std is 0, and has no derivative"))
    return True


def _ff(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of ME (output 0) or IE (1)."""
    var x = call.array("X")
    var y = call.array("Y")
    var t = call.array("problem")
    if x < 0 or y < 0 or t < 0:
        return False
    var rows = call.in_shapes[x].d[0]
    var d = call.in_shapes[t].d[0]
    if call.output == 1 and (d > _PAIRS_MOST or d < 2):
        return False
    var kept_t = r.keep_input(t)
    var kept = r.keep_input(x)
    var g = r.gradient()
    ref p = r.backward
    if p.dim(kept, 1) > d:  # (the design's dummy columns)
        kept = p.narrow(kept, 1, 0, d)
    var middle = p.add(_column(p, kept_t, 0), _column(p, kept_t, 1))
    var signs = p.sign(p.sub(p.scale(kept, Float32(2)), middle))
    var made = -1
    if call.output == 0:
        made = p.matmul(signs, p.reshape(g, [d, 1]))
    else:
        for j in range(1, d):  # small-loop(the variables, at most _PAIRS_MOST: the pairs of each with those before it)
            var own = p.reshape(p.narrow(g, 0, j * (j - 1) // 2, j), [j, 1])
            var part = p.mul(p.narrow(signs, 1, j, 1), p.matmul(p.narrow(signs, 1, 0, j), own))
            made = part if made < 0 else p.add(made, part)
    var mean = p.scale(made, Float32(1.0 / Float64(rows)))
    r.give(y, r.backward.reshape(mean, call.in_shapes[y].dims()))
    r.give_zero(x)
    r.give_zero(t)
    return True


def _fast(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of S1 (output 0) or ST (1)."""
    var y = call.array("Y")
    if y < 0 or call.output > 1:
        return False
    var d = call.out_shape.d[0]
    var n = call.in_shapes[y].count() // d
    var harmonics = call.whole("M", 4)
    var omega = (n - 1) // (2 * harmonics)
    var half = n // 2 + 1
    var kept = r.keep_input(y)
    var g = r.gradient()
    ref p = r.backward
    var curves = p.reshape(kept, [d, n])
    var along = String(", \"axis\": 1, \"pairs\": true")
    var spectrum = p.call(String("fft.rfft"), [curves], rule_mark(String("x"), 0) + along, [d, half, 2])
    var power = p.reshape(p.sum(p.mul(spectrum, spectrum), [2]), [d, half])
    var counted = p.reshape(_counting(p, half), [1, half])
    var none = List[String]()
    var inside = String("where(gt(f,0.5),where(lt(2*f,") + String(n) + "),1,0),0)"
    var part = String("where(gt(f,0.5),where(lt(f,") + String(omega // 2) + ".5),1,0),0)"
    if call.output == 0:
        part = String("where(gt(f,0.5),where(lt(f,") + String(harmonics * omega) + ".5),where(eq(f," + String(omega) + "*floor((f+0.5)/"
            + String(omega) + ")),1,0),0),0)"
    var masks = _formula(p, inside + "&" + part,[String("f")], [counted], none)
    var variance = p.sum(p.mul(power, masks[0]), [1])
    var share = p.div(p.sum(p.mul(power, masks[1]), [1]), variance)
    var signed = p.scale(p.reshape(g, [d, 1]), Float32(n) if call.output == 0 else Float32(-n))
    var weights = p.mul(p.sub(masks[1], p.mul(masks[0], share)), p.div(signed, variance))
    var bent = p.mul(spectrum, p.reshape(weights, [d, half, 1]))
    var made = p.call(String("fft.irfft"), [bent], rule_mark(String("x"), 0) + along + ", \"n\": " + String(n), [d, n])
    r.give(y, r.backward.reshape(made, call.in_shapes[y].dims()))
    r.give_zero(call.array("problem"))
    r.refuse_answer(False, String("an index is not finite, and has no derivative: Y does not vary along a curve"))
    return True


def _handed(call: RuleCall, mut r: RuleBuild, arguments: String, options: List[String], mut kept: List[Int], mut members: String) raises -> Bool:
    """What a gradient that is a function of its own takes of its forward's call: X, Y, the problem, and the `options` as they were written
    (a seed keeps all its digits). `kept` and `members` are the call's, to which its gradient is added."""
    var t = call.array("problem")
    var x = call.array("X")
    var y = call.array("Y")
    var doc = JsonDoc()
    var root = rule_opened(arguments, doc)
    var table = json_member(doc, root, "problem") if root >= 0 else -1
    if t < 0 or x < 0 or y < 0 or table < 0:
        return False
    kept.append(r.keep_input(x))
    kept.append(r.keep_input(y))
    members = rule_mark(String("X"), 0) + ", " + rule_mark(String("Y"), 1) + ", "
    if json_kind(doc, table) == JSON_OBJECT and json_member(doc, table, "@input") >= 0:
        members += rule_mark(String("problem"), 2) + ", "
        kept.append(r.keep_input(t))
    else:  # (the table goes on as it was written: the host reads it, and no tensor of it is brought back)
        var bytes = List[UInt8]()
        json_write(doc, table, bytes)
        members += String("\"problem\": ") + String(from_utf8=Span(bytes)) + ", "
    for k in range(len(options)):  # small-loop(a function's options)
        var at = json_member(doc, root, options[k])
        if at >= 0:
            var bytes = List[UInt8]()
            json_write(doc, at, bytes)
            members += "\"" + options[k] + "\": " + String(from_utf8=Span(bytes)) + ", "
    return True


def _by_function(call: RuleCall, mut r: RuleBuild, name: String, mut kept: List[Int], members: String, given: String, g: Int,
                 points: Bool = False) raises:
    """Y's gradient is function `name` of what `_handed` kept and of g, its argument `given`; the order in which the points stand, all that
    the problem says of them, moves with neither. `points`: the function answers X's too, where it is asked for."""
    var y = call.array("Y")
    var x = call.array("X")
    var of = members + rule_mark(given, len(kept))
    kept.append(g)
    var both = points and r.wants(x)
    if both:
        of += ", \"points\": true"
    var made = r.backward.call(name, kept, of, call.in_shapes[y].dims())
    if both:
        r.give(x, r.backward.output(made, 1, call.in_shapes[x].dims()))
    r.give(y, made)
    r.give_zero(call.array("problem"))
    r.refuse_answer(False, String("an index is not finite, and has no derivative: Y does not vary"))


def _rbd_fast(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    var kept = List[Int]()
    var members = String("")
    if call.output != 0 or not _handed(call, r, arguments, [String("M")], kept, members):
        return False
    var g = r.gradient()
    _by_function(call, r, String("sensitivity.analyze.rbd_fast_backward"), kept, members, String("grad_S1"), g)
    r.give_zero(call.array("X"))  # (the order the points stand in does not move with them)
    return True


def _delta(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of delta (output 0) or S1 (2)."""
    if call.output != 0 and call.output != 2:
        return False
    var kept = List[Int]()
    var members = String("")
    if not _handed(call, r, arguments, [String("num_resamples"), String("seed")], kept, members):
        return False
    var first = call.output == 2
    members += String("\"method\": \"sobol\", ") if first else String("\"method\": \"delta\", ")
    var g = r.gradient()
    ref p = r.backward
    var row = p.reshape(g, [1, call.out_shape.d[0]])
    var none = p.full([1, call.out_shape.d[0]], Float32(0))
    var rows: List[Int] = [none, row] if first else [row, none]
    var both = p.join(rows, 0)
    _by_function(call, r, String("sensitivity.analyze.delta_backward"), kept, members, String("grad"), both)
    r.give_zero(call.array("X"))  # (the classes do not move with the points, but where two change places)
    return True


def _hdmr(call: RuleCall, mut r: RuleBuild, arguments: String) raises -> Bool:
    """Of Sa (output 0), Sb (2), S (4), ST (6) and the three sums (9, 11, 13)."""
    var which = call.output
    var sums = which == 9 or which == 11 or which == 13
    if not sums and which != 0 and which != 2 and which != 4 and which != 6:
        return False
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2:
        return False
    var kept = List[Int]()
    var members = String("")
    var options: List[String] = [String("maxorder"), String("m"), String("K"), String("R"), String("lambdax"), String("seed")]
    if not _handed(call, r, arguments, options, kept, members):
        return False
    var d = call.in_shapes[x].d[1]
    var orders = min(call.whole("maxorder", 2), d)
    var terms = d
    if orders > 1:
        terms += d * (d - 1) // 2
    if orders > 2:
        terms += d * (d - 1) * (d - 2) // 6
    var g = r.gradient()
    ref p = r.backward
    # the four rows are the gradients in Sa, Sb, S and ST; a sum gives each of its terms the one gradient
    var place = (which - 9) // 2 if sums else which // 2
    var row: Int
    if sums:
        row = p.mul(p.reshape(g, [1, 1]), p.full([1, terms], Float32(1)))
    else:
        row = p.reshape(g, [1, call.out_shape.d[0]])
        row = p.pad(row, 1, 0, terms - call.out_shape.d[0])
    var rows = p.pad(row, 0, place, 3 - place)
    _by_function(call, r, String("sensitivity.analyze.hdmr_backward"), kept, members, String("grad"), rows, True)
    return True


def _hdmr_emulate(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """Of Y in the points X alone: the slopes the function itself answers, times g. In the emulator too: analyze.hdmr_emulate_backward."""
    var x = call.array("X")
    var em = call.array("Em")
    if x < 0 or em < 0 or call.output != 0:
        return False
    var dims = call.in_shapes[x].dims()
    var kept = r.keep_input(x)
    var numbers = r.keep_input(em)
    var g = r.gradient()
    ref p = r.backward
    var said = rule_mark(String("Em"), 0) + ", " + rule_mark(String("X"), 1) + ", \"maxorder\": " + String(call.whole("maxorder", 2)) + ", \"m\": "
    said += String(call.whole("m", 2))
    if r.wants(em):
        said += ", " + rule_mark(String("grad"), 2)
        var pulled = p.call(String("sensitivity.analyze.hdmr_emulate_backward"), [numbers, kept, g], said, call.in_shapes[em].dims())
        if r.wants(x):
            r.give(x, p.output(pulled, 1, dims))
        r.give(em, pulled)
        r.refuse_answer(False, String("a value of the expansion is not finite, and has no derivative"))
        return True
    said += ", \"gradient\": true"
    var made = p.call(String("sensitivity.analyze.hdmr_emulate"), [numbers, kept], said, [dims[0]])
    var slopes = p.output(made, 1, dims)
    var each = p.mul(slopes, p.reshape(g, [dims[0], 1]))
    r.give(x, each)
    r.refuse_answer(False, String("a value of the expansion is not finite, and has no derivative"))
    return True


struct SensitivityRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        var rule = _rule_of(name)
        return SENSITIVITY_FIRST + rule if rule >= 0 else drift_rule_find(name)

    @staticmethod
    def holds(rule: Int) -> Bool:
        return (rule >= SENSITIVITY_FIRST and rule < SENSITIVITY_FIRST + _RULES) or rule == DRIFT_RULE

    @staticmethod
    def words(name: String) raises -> String:
        return _words(name)

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == DRIFT_RULE:
            return rule_drift(call, r, arguments)
        var which = rule - SENSITIVITY_FIRST
        if which == _SAMPLE:
            return _sample(call, r)
        if which == _EVALUATE:
            return _evaluate(call, r, arguments)
        if which == _SOBOL:
            return _sobol(call, r)
        if which == _MORRIS:
            return _morris(call, r)
        if which == _DGSM:
            return _dgsm(call, r)
        if which == _FF:
            return _ff(call, r)
        if which == _FAST:
            return _fast(call, r)
        if which == _PROBLEM:
            return _problem(call, r)
        if which == _DELTA:
            return _delta(call, r, arguments)
        if which == _HDMR:
            return _hdmr(call, r, arguments)
        if which == _HDMR_EMULATE:
            return _hdmr_emulate(call, r)
        if which == _FISHER:
            return rule_fisher(call, r)
        if which == _RANK:
            return rule_rank(call, r)
        if which == _CORRELATION:
            return rule_correlation(call, r)
        if which == _REGION:
            return rule_region(call, r)
        if which == _PROFILE:
            return rule_profile(call, r)
        if which == _OPTIMALITY:
            return rule_optimality(call, r)
        if which == _GAIN:
            return rule_gain(call, r, arguments)
        if which == _SELECT:
            return rule_select(call, r)
        return _rbd_fast(call, r, arguments)


def rule_rows_sensitivity(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the sensitivity rules to one question of the rule door."""
    return rule_rows_of[SensitivityRules](operation, ask, made)
