# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE RULES OF utils.extmath's DENSE MAPS (lane w919, 2026-12-25; moved here unchanged from
autograd/function_rules_maps.mojo by lane w1110c), written with the rule kit and answered by x_prep/rule_rows_utils.mojo:
cartesian, safe_sparse_dot, svd_flip, squared_norm, row_norms, make_nonnegative, whose table is mojolearn.utils.functions.v1.
(softmax's table is special's: signal/rules_special_written.mojo; fast_logdet's is decomposition's:
decomposition/rule_rows_logdet.mojo.)

The guard refuses in words: a row of norm 0, a vector whose sign jumps, two equal least elements.

CARE: once per node, output and set of shapes; the loops are over axes and arguments. Nothing runs per call or per element.
State: none. Unsafe memory operations: none."""
from autograd.function_rule_calls import rule_reads_all
from autograd.function_rule_kit import RuleCall, RuleBuild, RULE_EQ, RULE_GT, RULE_LT

#: the rule's number (the maps' range, 8970 .. 8988, is cut between the families the maps went to)
comptime FN_RULE_EXTMATH = 8971


def fn_extmath_find(name: String) raises -> Int:
    """The rule of `name`, -1 for a function without one here. Once per function node per session."""
    if (name == "utils.extmath.squared_norm" or name == "utils.extmath.row_norms"
            or name == "utils.extmath.safe_sparse_dot" or name == "utils.extmath.make_nonnegative"
            or name == "utils.extmath.cartesian" or name == "utils.extmath.svd_flip"):
        return FN_RULE_EXTMATH
    return -1


def fn_extmath_words(name: String) raises -> String:
    """What the rule of `name` serves, for a refusal; empty: another's function. Error path only."""
    if fn_extmath_find(name) >= 0:
        return String(". Its rule serves dense real arrays (safe_sparse_dot: vectors and matrices)")
    return String("")


def fn_extmath_rule(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The programs of the rule for this node into `r`; False: no rule for these arguments."""
    return rule_reads_all(call) and _extmath(call, r)


def _extmath(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    var name = call.name.copy()
    if name == "utils.extmath.cartesian":
        # column j holds array j's elements: the sum of the gradient over the other arrays' places
        var sizes = List[Int]()
        for j in range(len(call.array_keys)):  # small-loop(the arrays)
            sizes.append(call.in_shapes[call.array_inputs[j]].count())
        var many = len(sizes)
        if many > 7:
            return False
        var g = r.gradient()
        for j in range(many):  # small-loop(as above)
            var column = r.backward.narrow(g, 1, j, 1)
            var grid = r.backward.reshape(column, sizes)
            var others = List[Int]()
            for k in range(many):  # small-loop(as above)
                if k != j:
                    others.append(k)
            var total = r.backward.sum(grid, others)
            r.give(call.array_inputs[j], r.backward.reshape(total, call.in_shapes[call.array_inputs[j]].dims()))
        return True
    if name == "utils.extmath.safe_sparse_dot":
        # a a row and b a column where they are vectors: da = G b^T, db = a^T G
        var ia = call.array("a")
        var ib = call.array("b")
        if len(call.array_keys) != 2 or ia < 0 or ib < 0:
            return False
        var ra = call.in_shapes[ia].ndim
        var rb = call.in_shapes[ib].ndim
        if ra < 1 or ra > 2 or rb < 1 or rb > 2:
            return False
        var inner = call.in_shapes[ib].d[0]
        var rows = call.in_shapes[ia].count() // inner
        var columns = call.in_shapes[ib].count() // inner
        var a = r.keep_input(ia) if r.wants(ib) else -1
        var b = r.keep_input(ib) if r.wants(ia) else -1
        var g = r.backward.reshape(r.gradient(), [rows, columns])
        if r.wants(ia):
            b = r.backward.reshape(r.backward.values(b, call.in_ids[ib]), [inner, columns])
            var da = r.backward.matmul(g, r.backward.transpose(b))
            r.give(ia, r.backward.reshape(da, call.in_shapes[ia].dims()))
        if r.wants(ib):
            a = r.backward.reshape(r.backward.values(a, call.in_ids[ia]), [rows, inner])
            var db = r.backward.matmul(r.backward.transpose(a), g)
            r.give(ib, r.backward.reshape(db, call.in_shapes[ib].dims()))
        return True
    if name == "utils.extmath.svd_flip":
        # each column of u and row of v times one sign, which stays as it is under a small step
        var iu = call.array("u")
        var iv = call.array("v")
        var own = iu if call.output == 0 else iv
        var by_u = call.truth("u_based_decision", True)
        var deciding = iu if by_u else iv
        if own < 0 or deciding < 0:
            return False
        var along: List[Int] = [0 if by_u else 1]
        var gd = r.guard.values(deciding, call.in_ids[deciding])
        var top = r.guard.largest(gd, along)
        var low = r.guard.largest(r.guard.scale(gd, Float32(-1)), along)
        r.refuse_if(r.guard.compare(RULE_EQ, top, low),
                    String("a vector's largest entries have both signs, or it is 0, where its sign jumps"))
        if not r.wants(own):
            r.zero_rest()  # (the other one gives signs alone: 0, said so; lane w927)
            return True
        var x = r.keep_input(own)
        var y = r.keep_answer()
        var g = r.gradient()
        ref p = r.backward
        var signs = p.sign(p.sum(p.mul(p.values(x, call.in_ids[own]), y), [call.output]))
        r.give(own, p.mul(g, signs))
        # (u and v of one factorization both require a gradient: the one that is not this answer gives it signs at most, so its
        # gradient is 0. Lane w927a: it was given nothing, and a backward through svd_flip(*svd(a)) was refused by its name)
        r.zero_rest()
        return True
    if len(call.array_keys) != 1 or call.in_ids[0]:
        return False
    var dims = call.in_shapes[0].dims()
    if name == "utils.extmath.squared_norm":
        var x = r.keep_input(0)
        var g = r.gradient()
        r.give(0, r.backward.scale(r.backward.mul(x, g), Float32(2)))
        return True
    if name == "utils.extmath.row_norms":
        if len(dims) != 2:
            return False
        var squared = call.truth("squared", False)
        var x = r.keep_input(0)
        var y = -1 if squared else r.keep_answer()
        var g = r.backward.reshape(r.gradient(), [dims[0], 1])
        if squared:
            r.give(0, r.backward.scale(r.backward.mul(x, g), Float32(2)))
            return True
        r.refuse_answer(True, String("a row has norm 0, where the norm has no derivative"))
        r.give(0, r.backward.div(r.backward.mul(x, g), r.backward.reshape(y, [dims[0], 1])))
        return True
    # make_nonnegative: X + (min_value - min X) where min X is below min_value, else X
    var x = r.keep_input(0)
    var g = r.gradient()
    var axes = List[Int]()
    for k in range(len(dims)):  # small-loop(the axes)
        axes.append(k)
    var floor_value = Float32(call.real("min_value", 0.0))
    # (the guard: a shift whose least element is there twice)
    var gx = r.guard.line(0)
    var least = r.guard.scale(r.guard.largest(r.guard.scale(gx, Float32(-1)), [0]), Float32(-1))
    var ties = r.guard.sum(r.guard.compare(RULE_EQ, gx, least), [0])
    var two = r.guard.compare(RULE_GT, ties, r.guard.number(ties, Float32(1)))
    var shifts = r.guard.compare(RULE_LT, least, r.guard.number(least, floor_value))
    r.refuse_if(r.guard.mul(two, shifts), String("two elements are the least, where the shift has no derivative"))
    var low = r.backward.scale(r.backward.largest(r.backward.scale(x, Float32(-1)), axes), Float32(-1))
    var moves = r.backward.compare(RULE_LT, low, r.backward.number(low, floor_value))
    var at = r.backward.compare(RULE_EQ, x, low)
    var pulled = r.backward.mul(r.backward.mul(at, moves), r.backward.sum(g, axes))
    r.give(0, r.backward.sub(g, pulled))
    return True
