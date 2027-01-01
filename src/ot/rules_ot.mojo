# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF OPTIMAL TRANSPORT inside a recorded program, with the rows of the family for the rule door
(autograd/rule_door.mojo). docs/families/ot.md derives each; three ideas serve all of them.

THE ENVELOPE, for a least cost. V(M, a, b) = min over plans P of a function of (P, M) moves with M, a and b as if P stood still, plus
the duals of the weights: dV = <P, dM> + <u, da> + <v, db>. It serves emd2, partial_wasserstein2, returnCost='total' of the entropic and
of the unbalanced costs, and gromov_wasserstein2 at the stationary plan found.
THE CONVERGED PLAN, for a plan and for its linear cost <P, M>, which is no minimum of a regularized problem: the plan is the fixed
point of its iteration, and the adjoint of the linear system that its differentials solve is ONE call of ot.plan_vjp. It serves the
plans of emd, partial_wasserstein and gromov_wasserstein in the weights (their arcs stand still between two jumps), of sinkhorn and
sinkhorn_unbalanced in the cost and the weights, and sinkhorn2, sinkhorn_unbalanced2 with returnCost='linear'. No iteration is stored.
THE ITERATION WRITTEN OUT, of at most 100 steps: grad='autodiff' of the Sinkhorn functions, the entropic partial plan and the
barycenter of histograms. It is the gradient of the steps taken; the guard refuses it where the steps do not arrive at the answer.

A function of points is its cost matrix (ot/rule_steps_ot.mojo `cost_between`) and the function of a cost it calls; one on lines is the
pieces of the merged quantiles. The entropic Gromov-Wasserstein plan is a fixed point of two maps: its adjoint is that of ot.plan_vjp
inside the adjoint of the products with C1 and C2, repeated until it stands (_SETTLES times, refused where it does not).

THE WEIGHTS' GRADIENT has the mean 0 (ot/rule_steps_ot.mojo THE WEIGHTS), but for the unbalanced and the partial functions, whose
weights need no common total: there it is whole.

WHERE IT IS REFUSED WHEN THE NUMBERS ARE KNOWN (the guards): the first two ideas hold at the end of an iteration alone, so a plan whose
sums are not the weights to 0.002, a relaxed run or a Gromov-Wasserstein one that stopped at its limit, and an exact
Gromov-Wasserstein plan that is a mixture of two answer no gradient; before these guards they answered one that was silently wrong.

REFUSED IN WORDS: an exact plan in its cost, which it does not move with between two jumps, and the plan of solver='PPA'; a metric
that counts; the potentials and the logs of a call.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RULE_EQ, RULE_GT, RULE_LT, RuleBuild, RuleCall
from autograd.function_rule_state import (
    RuleStatement, stated_checked, stated_checked_by_size, stated_number, stated_reads_all,
)
from autograd.function_rule_steps import _add_at, _index
from autograd.function_rule_implicit import ImplicitStep, implicit_fixed_point
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, family_stated, rule_rows_of
from core.native_json_value import json_float_text
from ot.rule_steps_ot import (
    Given, Named, asked, cost_between, cyclic, far_from, line_cost, line_pieces, matrix_points, moved, off_sums, shares, steps_of, told,
    unrolled_barycenter, unrolled_partial, unrolled_plan, unsettled, weights,
)

#: the rules' numbers: 22560 to 22579, this family's alone
comptime OT_FIRST_RULE = 22560
comptime _DIST = OT_FIRST_RULE
comptime _EMD = OT_FIRST_RULE + 1
comptime _EMD2 = OT_FIRST_RULE + 2
comptime _LINE_PLAN = OT_FIRST_RULE + 3
comptime _LINE_COST = OT_FIRST_RULE + 4
comptime _SINKHORN = OT_FIRST_RULE + 5
comptime _SINKHORN2 = OT_FIRST_RULE + 6
comptime _EMPIRICAL = OT_FIRST_RULE + 7
comptime _DIVERGENCE = OT_FIRST_RULE + 8
comptime _UNBALANCED = OT_FIRST_RULE + 9
comptime _UNBALANCED2 = OT_FIRST_RULE + 10
comptime _PARTIAL = OT_FIRST_RULE + 11
comptime _PARTIAL2 = OT_FIRST_RULE + 12
comptime _ENTROPIC_PARTIAL = OT_FIRST_RULE + 13
comptime _BARYCENTER = OT_FIRST_RULE + 14
comptime _FREE_SUPPORT = OT_FIRST_RULE + 15
comptime _GROMOV = OT_FIRST_RULE + 16
comptime _ENTROPIC_GROMOV = OT_FIRST_RULE + 17
comptime _SLICED = OT_FIRST_RULE + 18
comptime _TRANSPORT = OT_FIRST_RULE + 19
comptime OT_LAST_RULE = _TRANSPORT

#: the steps of the adjoint fixed point of an entropic Gromov-Wasserstein plan
comptime _SETTLES = 48


def _own_values(call: RuleCall, keys: List[String]) -> Named:
    """The node's own values of `keys`, for the function a rule calls again."""
    var named = Named()
    for k in range(len(keys)):  # small-loop(a call's named values)
        named.take(call, keys[k])
    return named^


def _unrolls(call: RuleCall) -> Bool:
    return call.text("grad", "envelope") == "autodiff"


def _pulled(mut s: RuleStatement, plan: Int, grad: Int, reg: Float64, m: Int, n: Int, centred: Bool = True) raises -> Tuple[Int, Int, Int]:
    """ot.plan_vjp of a plan for a gradient that is known: what the cost, a and b get."""
    var given = Given()
    given.add(String("G"), s.hold(plan))
    given.add(String("grad"), s.hold(grad))
    var named = Named()
    named.real(String("reg"), reg)
    if not centred:
        named.truth(String("center"), False)
    var called = asked(s, String("ot.plan_vjp"), given, named, [m, n])
    var to_a = s.part(called, 1, [m])
    var to_b = s.part(called, 2, [n])
    return (called, to_a, to_b)


#: a plan whose sums are not the call's weights
comptime _OFF = "the plan's sums are not the weights: the iteration stopped at its limit, or a and b have different totals"
comptime _MOVING = "the scalings still moved when the iteration stopped at its limit"


def _meets(mut s: RuleStatement, plan: Int, a: Int, b: Int) raises:
    """The guard of a rule that takes `plan` for the plan of the weights a and b."""
    if s.side == 1:
        s.refuse(off_sums(s.p, plan, a, b), String(_OFF))


def _logged_values(call: RuleCall) -> Named:
    """The node's own named values, with its log and without its notices."""
    var named = Named()
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k] != "log" and call.keys[k] != "warn" and call.keys[k] != "device":
            named.take(call, call.keys[k])
    named.truth(String("log"), True)
    named.truth(String("warn"), False)
    return named^


# ---------------------------------------------------------------- the plans, by one call of ot.plan_vjp


def _plan_guard(rule: Int, call: RuleCall, mut r: RuleBuild, a: Int, b: Int, m: Int, n: Int, reg_m: Float64) raises:
    """Where the adjoint of `_plan_rule` is not the plan's own (ot/rule_steps_ot.mojo): of a relaxed run by its last change, which the
    same call's log holds; of a partial plan by its mass; of the others by the plan's sums, and of a Gromov-Wasserstein plan by whether
    its arcs form a forest: a mixture of two exact plans moves with its weights in no way they alone decide."""
    var flags = List[Int]()
    var words = String("an answer is not a finite number, or ")
    if rule == _UNBALANCED:
        var given = Given()
        for k in range(len(call.array_keys)):  # small-loop(the node's arrays: a guard's inputs are the node's own)
            given.add(call.array_keys[k], call.array_inputs[k])
        var named = _logged_values(call)
        if call.array("reg_m") < 0 and call.at("reg_m") < 0:
            named.real(String("reg_m"), reg_m)
        var logged = told(r.guard, String("ot.sinkhorn_unbalanced"), given, named, [m, n])
        var err = r.guard.output(logged, 1, List[Int]())
        flags.append(unsettled(r.guard, err, call.real("stopThr", 1e-6)))
        words += _MOVING
    elif rule == _PARTIAL:
        var line = r.guard.line(r.n)
        var moved_mass = r.guard.sum(line, [0])
        flags.append(far_from(r.guard, moved_mass, r.guard.full([1], Float32(call.real("m", 0.0)))))
        words += "the plan does not move the mass m: the method stopped at its limit of pivots"
    else:
        var first = r.guard.values(a, call.in_ids[a]) if a >= 0 else -1
        var second = r.guard.values(b, call.in_ids[b]) if b >= 0 else -1
        flags.append(off_sums(r.guard, r.n, first, second))
        words += _OFF
        if rule == _GROMOV:
            flags.append(cyclic(r.guard, r.n))
            words += ", or the plan is a mixture of two exact plans, which the weights alone do not move"
    flags.append(r.bad_answer(False))
    var all = r.guard.join(flags, 0)
    r.refuse_if(all, words)


def _plan_rule(rule: Int, call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The plan of emd, sinkhorn, sinkhorn_unbalanced, partial_wasserstein and gromov_wasserstein (module note, THE CONVERGED PLAN)."""
    if call.output != 0 or call.out_shape.ndim != 2 or not stated_reads_all(call, True):
        return False
    var exact = rule == _EMD or rule == _PARTIAL or rule == _GROMOV
    var gromov = rule == _GROMOV
    var a = call.array("p" if gromov else "a")
    var b = call.array("q" if gromov else "b")
    var cost = -1 if exact else call.array("M")
    var c = call.array("c")
    if not r.wants(a) and not r.wants(b) and not r.wants(cost) and not r.wants(c):
        return True  # (nothing it moves with asks for a gradient: refused by its name)
    var m = call.out_shape.d[0]
    var n = call.out_shape.d[1]
    var reg = 0.0
    var reg_m = 0.0
    if not exact:
        reg = call.real("reg", 0.0)
        if not (reg > 0.0):
            return False
    var pair = call.array("reg_m") if rule == _UNBALANCED else -1  # (two numbers, or one, given as an array: a tensor here)
    if rule == _UNBALANCED and pair < 0 and (not stated_number(call, String("reg_m"), reg_m) or not (reg_m > 0.0) or reg_m > 1.0e30):
        return False  # (an infinite one)
    if rule == _PARTIAL and call.at("m") < 0 and (r.wants(a) or r.wants(b)):
        return False  # (m is then the smaller total: the cost's rule serves it, partial_wasserstein2)
    var a_at = r.keep_input(a) if a >= 0 and rule != _SINKHORN and rule != _EMD else -1
    var b_at = r.keep_input(b) if b >= 0 and rule != _SINKHORN and rule != _EMD else -1
    var c_at = r.keep_input(c) if r.wants(c) else -1
    var pair_at = r.keep_input(pair) if pair >= 0 else -1
    var plan = r.keep_answer()
    var given = r.gradient()
    ref p = r.backward
    var args = List[Int]()
    var members = String("\"G\": {\"@input\": 0}, \"grad\": {\"@input\": 1}")
    var rows = m
    var columns = n
    if rule == _PARTIAL:
        # the plan with one idle source and one idle sink beside the given ones: what a keeps, and what b does not get
        if a_at < 0:
            a_at = p.full([m], Float32(1.0 / Float64(m)))
        if b_at < 0:
            b_at = p.full([n], Float32(1.0 / Float64(n)))
        var kept = p.sub(p.reshape(a_at, [m, 1]), p.sum(plan, [1]))
        var missed = p.sub(p.reshape(b_at, [1, n]), p.sum(plan, [0]))
        # (what float32 leaves of a weight that is used whole is no arc)
        var least = p.reshape(p.scale(p.worst(plan), Float32(1e-5)), [1, 1])
        var none = p.full([1, 1], Float32(0))
        kept = p.pick(p.compare(RULE_LT, least, kept), kept, none)
        missed = p.pick(p.compare(RULE_LT, least, missed), missed, none)
        var top = p.join([plan, kept], 1)
        var bottom = p.join([missed, p.full([1, 1], Float32(0))], 1)
        args.append(p.join([top, bottom], 0))
        args.append(p.pad(p.pad(given, 0, 0, 1), 1, 0, 1))
        members += ", \"center\": false"
        rows = m + 1
        columns = n + 1
    else:
        args.append(plan)
        args.append(given)
    if not exact:
        members += String(", \"reg\": ") + json_float_text(reg)
    if rule == _UNBALANCED:
        if pair_at >= 0:
            members += String(", \"reg_m\": {\"@input\": ") + String(len(args)) + "}"
            args.append(pair_at)
        else:
            members += String(", \"reg_m\": ") + json_float_text(reg_m)
        if a_at >= 0:
            members += String(", \"a\": {\"@input\": ") + String(len(args)) + "}"
            args.append(a_at)
        if b_at >= 0:
            members += String(", \"b\": {\"@input\": ") + String(len(args)) + "}"
            args.append(b_at)
    var called = p.call(String("ot.plan_vjp"), args, members, [rows, columns])
    var to_a = p.output(called, 1, [rows])
    var to_b = p.output(called, 2, [columns])
    if rule == _PARTIAL:
        # a_i widens the idle sink's share with its own, b_j the idle source's
        var idle_row = p.narrow(to_a, 0, m, 1)
        var idle_column = p.narrow(to_b, 0, n, 1)
        to_a = p.add(p.narrow(to_a, 0, 0, m), idle_column)
        to_b = p.add(p.narrow(to_b, 0, 0, n), idle_row)
    elif rule == _UNBALANCED and call.text("reg_type", "kl") == "kl":
        # the reference plan stands in the kernel: M - reg log(c), c = a b' or the caller's
        var turned = p.scale(called, Float32(-reg))
        if c >= 0:
            if r.wants(c):
                r.give(c, p.div(turned, c_at))
        else:
            if a_at >= 0:
                to_a = p.add(to_a, p.div(p.reshape(p.sum(turned, [1]), [m]), a_at))
            if b_at >= 0:
                to_b = p.add(to_b, p.div(p.reshape(p.sum(turned, [0]), [n]), b_at))
    if r.wants(cost):
        r.give(cost, called)
    r.give(a, to_a)
    r.give(b, to_b)
    _plan_guard(rule, call, r, a, b, m, n, reg_m)
    return True


# ---------------------------------------------------------------- costs of a cost matrix


def _emd2(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 0:
        return -1
    var cost = s.arg(String("M"))
    var a = weights(s, s.arg(String("a")))
    var b = weights(s, s.arg(String("b")))
    if cost < 0:
        return -1
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var given = Given()
    given.add(String("a"), a)
    given.add(String("b"), b)
    given.add(String("M"), cost)
    var named = _own_values(call,[String("numItermax"), String("check_marginals")])
    named.truth(String("log"), True)
    var plan = asked(s, String("ot.emd"), given, named, [m, n])
    _meets(s, plan, a, b)
    var known = s.answer
    var y = s.p.reshape(known, [1])
    y = moved(s, y, cost, plan)
    if a >= 0:
        y = moved(s, y, a, s.part(plan, 2, [m]))
    if b >= 0:
        y = moved(s, y, b, s.part(plan, 3, [n]))
    return y


def _entropic_cost(mut s: RuleStatement, call: RuleCall, a: Int, b: Int, cost: Int, value: Int) raises -> Int:
    """`value`, the entropic cost of one problem, and what it moves by."""
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var reg = call.real("reg", 0.0)
    var total = call.text("returnCost", "linear") == "total"
    if _unrolls(call):
        var made = unrolled_plan(s, a, b, cost, reg, steps_of(call, "numItermax", 1000))
        var y = s.total(s.p.mul(made, cost))
        if total:
            var outer = s.p.mul(s.p.reshape(shares(s, a, m), [m, 1]), s.p.reshape(shares(s, b, n), [1, n]))
            var each = s.p.add(s.p.sub(s.p.mul(made, s.log(s.p.div(made, outer))), made), outer)
            y = s.p.add(y, s.p.scale(s.total(each), Float32(reg)))
        stated_checked(s, y, value)
        return y
    var given = Given()
    given.add(String("a"), a)
    given.add(String("b"), b)
    given.add(String("M"), cost)
    var named = _own_values(call,[String("reg"), String("method"), String("numItermax"), String("stopThr"), String("tau")])
    named.truth(String("log"), True)
    named.truth(String("warn"), False)
    var plan = asked(s, String("ot.sinkhorn"), given, named, [m, n])
    _meets(s, plan, a, b)
    var y = s.p.reshape(value, [1])
    if total:
        # V = min <P, M> + reg KL(P, a b'): the duals are the potentials less reg log a and reg log b
        y = moved(s, y, cost, plan)
        if a >= 0:
            y = moved(s, y, a, s.p.sub(s.part(plan, 5, [m]), s.p.scale(s.log(a), Float32(reg))))
        if b >= 0:
            y = moved(s, y, b, s.p.sub(s.part(plan, 6, [n]), s.p.scale(s.log(b), Float32(reg))))
        return y
    var back = _pulled(s, plan, cost, reg, m, n)
    y = moved(s, y, cost, s.p.add(s.hold(plan), s.hold(back[0])))
    y = moved(s, y, a, back[1])
    return moved(s, y, b, back[2])


def _sinkhorn2(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """sinkhorn2 of one problem, or of a problem a column of b."""
    if call.output != 0 or not (call.real("reg", 0.0) > 0.0):
        return -1
    var cost = s.arg(String("M"))
    var b = s.arg(String("b"))
    if cost < 0:
        return -1
    var a = weights(s, s.arg(String("a")))
    var known = s.answer
    if b < 0 or s.p.rank(b) < 2:
        b = weights(s, b)
        return _entropic_cost(s, call, a, b, cost, known)
    var problems = s.p.dim(b, 1)
    var parts = List[Int]()
    for h in range(problems):  # small-loop(the problems of the call)
        var one = s.p.reshape(s.p.narrow(b, 1, h, 1), [s.p.dim(b, 0)])
        one = weights(s, one)
        var value = s.p.narrow(known, 0, h, 1)
        parts.append(_entropic_cost(s, call, a, one, cost, value))
    return s.p.join(parts, 0)


def _unbalanced2(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var reg = call.real("reg", 0.0)
    var reg_m = 0.0
    var cost = s.arg(String("M"))
    if call.output != 0 or cost < 0 or not (reg > 0.0) or call.out_shape.count() != 1:
        return -1
    var pair = s.arg(String("reg_m"))  # (two numbers, or one, given as an array: a tensor here)
    if pair < 0 and (not stated_number(call, String("reg_m"), reg_m) or not (reg_m > 0.0) or reg_m > 1.0e30):
        return -1  # (an infinite one)
    var known = s.answer
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var c = s.arg(String("c"))
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var given = Given()
    given.add(String("a"), a)
    given.add(String("b"), b)
    given.add(String("M"), cost)
    given.add(String("c"), c)
    var named = _own_values(call,[String("reg"), String("reg_m"), String("method"), String("reg_type"), String("numItermax"),
                                               String("stopThr"), String("tau")])
    if pair >= 0:
        given.add(String("reg_m"), s.hold(pair))
    elif call.at("reg_m") < 0:
        named.real(String("reg_m"), reg_m)
    var kl = call.text("reg_type", "kl") == "kl"
    if call.text("returnCost", "linear") == "linear":
        # the plan's own rule: <P(M, a, b), M>
        var plan = asked(s, String("ot.sinkhorn_unbalanced"), given, named, [m, n])
        var y = s.total(s.p.mul(plan, cost))
        stated_checked(s, y, known)
        return y
    named.truth(String("log"), True)
    var made = asked(s, String("ot.sinkhorn_unbalanced"), given, named, [m, n])
    if s.side == 1:
        var err = s.hold(s.part(made, 1, List[Int]()))
        s.refuse(unsettled(s.p, err, call.real("stopThr", 1e-6)), String(_MOVING))
    var plan = s.hold(made)
    var y = s.p.reshape(known, [1])
    y = moved(s, y, cost, plan)
    var one = s.p.full([1], Float32(1))
    for side in range(2):  # small-loop(the two weights)
        var w = a if side == 0 else b
        if w < 0:
            continue
        var count = m if side == 0 else n
        var share = s.p.div(s.p.reshape(s.p.sum(plan, [1 - side]), [count]), w)
        var hold_by = s.constant(reg_m)
        if pair >= 0:
            var flat = s.p.line(pair)
            hold_by = s.p.narrow(flat, 0, side if s.p.dim(flat, 0) > 1 else 0, 1)
        var slope = s.p.mul(s.p.sub(one, share), hold_by)
        if kl and c < 0:
            var other = shares(s, b if side == 0 else a, n if side == 0 else m)
            slope = s.p.add(slope, s.p.scale(s.p.sub(s.total(other), share), Float32(reg)))
        y = moved(s, y, w, slope)
    if c >= 0:
        y = moved(s, y, c, s.p.scale(s.p.sub(s.p.number(c, Float32(1)), s.p.div(plan, c)), Float32(reg)))
    return y


def _least_total(mut s: RuleStatement, a: Int, b: Int) raises -> Int:
    """The smaller of the two totals, a mass of 1 where weights are not given: an array of extent 1."""
    var one = s.p.full([1], Float32(1))
    var first = s.total(a) if a >= 0 else one
    var second = s.total(b) if b >= 0 else one
    return s.least_of(first, second)


def _partial2(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var cost = s.arg(String("M"))
    if call.output != 0 or cost < 0:
        return -1
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var m = s.p.dim(cost, 0)
    var n = s.p.dim(cost, 1)
    var given = Given()
    given.add(String("a"), a)
    given.add(String("b"), b)
    given.add(String("M"), cost)
    var named = _own_values(call,[String("m"), String("nb_dummies"), String("numItermax")])
    named.truth(String("log"), True)
    var plan = asked(s, String("ot.partial.partial_wasserstein"), given, named, [m, n])
    if s.side == 1:
        var mass = s.constant(call.real("m", 1.0)) if call.at("m") >= 0 else _least_total(s, a, b)
        var sent = s.total(plan)
        s.refuse(far_from(s.p, sent, mass), String("the plan does not move the mass m: the method stopped at its limit of pivots"))
    var known = s.answer
    var y = s.p.reshape(known, [1])
    y = moved(s, y, cost, plan)
    if a >= 0:
        y = moved(s, y, a, s.part(plan, 2, [m]))
    if b >= 0:
        y = moved(s, y, b, s.part(plan, 3, [n]))
    if call.at("m") < 0 and (a >= 0 or b >= 0):
        y = moved(s, y, _least_total(s, a, b), s.p.reshape(s.part(plan, 4, List[Int]()), [1]))
    return y


def _entropic_partial(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var cost = s.arg(String("M"))
    var reg = call.real("reg", 0.0)
    if call.output != 0 or cost < 0 or not (reg > 0.0):
        return -1
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var mass: Int
    if call.at("m") >= 0:
        mass = s.log(s.p.full([1], Float32(call.real("m", 1.0))))
    else:
        mass = s.log(_least_total(s, a, b))
    var made = unrolled_partial(s, a, b, cost, reg, mass, steps_of(call, "numItermax", 1000))
    var known = s.answer
    stated_checked_by_size(s, made, known)
    return made


# ---------------------------------------------------------------- functions of points, of lines, of histograms


def _empirical(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """empirical_sinkhorn and empirical_sinkhorn2: the cost matrix, and sinkhorn or sinkhorn2 of it, whose own rule carries on."""
    if call.output != 0:
        return -1
    var x = matrix_points(s, s.arg(String("X_s")))
    var y = matrix_points(s, s.arg(String("X_t")))
    if x < 0 or y < 0:
        return -1
    var cost = cost_between(s, call, x, y, -1)
    var given = Given()
    given.add(String("a"), s.arg(String("a")))
    given.add(String("b"), s.arg(String("b")))
    given.add(String("M"), cost)
    var linear = call.name == "ot.bregman.empirical_sinkhorn2"
    return asked(s, String("ot.sinkhorn2") if linear else String("ot.sinkhorn"), given, _inner_values(call, linear),
                 call.out_shape.dims())


def _inner_values(call: RuleCall, linear: Bool) -> Named:
    """sinkhorn's named values from those of a function of points."""
    var named = _own_values(call,[String("reg"), String("method"), String("stopThr"), String("tau"), String("grad")])
    named.whole(String("numItermax"), call.whole("numIterMax", 10000))
    if linear:
        named.take(call, String("returnCost"))
    named.truth(String("warn"), False)
    return named^


def _divergence(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = matrix_points(s, s.arg(String("X_s")))
    var y = matrix_points(s, s.arg(String("X_t")))
    if call.output != 0 or x < 0 or y < 0:
        return -1
    var a = s.arg(String("a"))
    var b = s.arg(String("b"))
    var none = List[Int]()
    var values = List[Int]()
    for pair in range(3):  # small-loop(the three problems)
        var cost = cost_between(s, call, x if pair < 2 else y, y if pair != 1 else x, -1)
        var given = Given()
        given.add(String("a"), a if pair < 2 else b)
        given.add(String("b"), b if pair != 1 else a)
        given.add(String("M"), cost)
        var made = asked(s, String("ot.sinkhorn2"), given, _inner_values(call, True), none)
        values.append(s.p.reshape(made, [1]))
    var selves = s.p.scale(s.p.add(values[1], values[2]), Float32(0.5))
    var apart = s.p.sub(values[0], selves)
    # (below 0 by rounding alone, where the answer is 0: the gradient is still that of the difference)
    return apart


def _line_values(mut s: RuleStatement, name: String) raises -> Int:
    """Numbers on a line, (n,), (n, 1) or (n, d), as a problem a row: (d, n)."""
    var x = s.arg(name)
    if x < 0:
        return x
    var n = s.p.dim(x, 0)
    if s.p.rank(x) == 1:
        return s.p.reshape(x, [1, n])
    return s.p.transpose(x)


def _power(call: RuleCall, of_metric: Bool) -> Float64:
    """The power of the distance on a line that a call's cost is; below 1: none."""
    if not of_metric:
        return call.real("p", 1.0)
    var metric = call.text("metric", "sqeuclidean")
    if metric == "sqeuclidean":
        return 2.0
    return call.real("p", 1.0) if metric == "minkowski" else 1.0


def _on_lines(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """wasserstein_1d, emd2_1d and the plan of emd_1d."""
    if call.output != 0:
        return -1
    var many = call.name == "ot.wasserstein_1d"
    var x = _line_values(s, String("u_values") if many else String("x_a"))
    var y = _line_values(s, String("v_values") if many else String("x_b"))
    var a = s.arg(String("u_weights") if many else String("a"))
    var b = s.arg(String("v_weights") if many else String("b"))
    var p = _power(call, not many)
    if x < 0 or y < 0 or not (p >= 1.0):
        return -1
    # (weights of a column each keep their shape: a gradient is then each column's own up to a number)
    if a >= 0 and s.p.rank(a) == 1:
        a = weights(s, a)
    if b >= 0 and s.p.rank(b) == 1:
        b = weights(s, b)
    var pieces = line_pieces(s, x, y, a, b)
    var known = s.answer
    if call.name != "ot.emd_1d":
        var made = s.p.line(line_cost(s, pieces, p))
        stated_checked(s, made, known)
        return made
    var n = s.p.dim(x, 1)
    var m = s.p.dim(y, 1)
    var made = _add_at(s.p, [n, m], [s.p.line(pieces.from_), s.p.line(pieces.to)], [n + m], s.p.line(pieces.mass))
    stated_checked_by_size(s, made, known)
    return made


def _sliced(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = matrix_points(s, s.arg(String("X_s")))
    var y = matrix_points(s, s.arg(String("X_t")))
    var p = call.real("p", 2.0)
    if call.output != 0 or x < 0 or y < 0 or not (p >= 1.0):
        return -1
    var a = weights(s, s.arg(String("a")))
    var b = weights(s, s.arg(String("b")))
    var lines = s.arg(String("projections"))
    if lines < 0:
        # the directions the call drew: the same call's own log
        var given = Given()
        given.add(String("X_s"), s.hold(x))
        given.add(String("X_t"), s.hold(y))
        var named = _own_values(call,[String("n_projections"), String("p"), String("seed")])
        named.truth(String("log"), True)
        var again = asked(s, String("ot.sliced_wasserstein_distance"), given, named, List[Int]())
        lines = s.hold(s.part(again, 1, [s.p.dim(x, 1), call.whole("n_projections", 50)]))
    var turned = s.p.transpose(lines)
    var pieces = line_pieces(s, s.p.matmul(turned, s.p.transpose(x)), s.p.matmul(turned, s.p.transpose(y)), a, b)
    var costs = s.p.line(line_cost(s, pieces, p))
    var made: Int
    if call.name == "ot.max_sliced_wasserstein_distance":
        made = s.p.largest(costs, [0])
    else:
        made = s.mean(costs, [0])
    if p != 1.0:
        made = s.p.power(made, Float32(1.0 / p))
    var known = s.answer
    stated_checked(s, made, known)
    return made


def _barycenter(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var data = s.arg(String("A"))
    var cost = s.arg(String("M"))
    var reg = call.real("reg", 0.0)
    if call.output != 0 or data < 0 or cost < 0 or not (reg > 0.0):
        return -1
    var each = shares(s, s.arg(String("weights")), s.p.dim(data, 1))
    var most = 1000 if call.name == "ot.bregman.barycenter_sinkhorn" else 10000
    var made = unrolled_barycenter(s, data, cost, each, reg, steps_of(call, "numItermax", most))
    var known = s.answer
    stated_checked_by_size(s, made, known)
    return made


def _free_support(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The points at which the iteration stands: x_i = sum_c share_c sum_j T^c_ij y^c_j / b_i, the plans T^c by emd's own rule in the
    weights, and still in the points."""
    if call.output != 0:
        return -1
    var clouds = s.items(String("measures_locations"))
    var masses = s.items(String("measures_weights"))
    var count = len(clouds)
    if count < 1 or len(masses) != count:
        return -1
    var known = s.answer
    var x = s.hold(known)
    var k = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var b = shares(s, s.arg(String("b")), k)
    var each = shares(s, s.arg(String("weights")), count)
    var made = s.p.full([k, d], Float32(0))
    for c in range(count):  # small-loop(the measures)
        var n = s.p.dim(clouds[c], 0)
        var points = Given()
        points.add(String("XA"), x)
        points.add(String("XB"), s.hold(clouds[c]))
        var named = Named()
        named.text(String("metric"), String("sqeuclidean"))
        var cost = s.hold(asked(s, String("spatial.distance.cdist"), points, named, [k, n]))
        var given = Given()
        given.add(String("a"), b)
        given.add(String("b"), masses[c])
        given.add(String("M"), cost)
        var nothing = Named()
        var plan = asked(s, String("ot.emd"), given, nothing, [k, n])
        var sent = s.p.matmul(plan, clouds[c])
        made = s.p.add(made, s.p.mul(sent, s.p.reshape(s.p.narrow(each, 0, c, 1), [1, 1])))
    made = s.p.div(made, s.p.reshape(b, [k, 1]))
    stated_checked_by_size(s, made, known)
    return made


# ---------------------------------------------------------------- Gromov-Wasserstein


struct _Loss(ImplicitlyCopyable, Movable):
    """f1(C1), h1(C1), f2(C2), h2(C2) of a problem's loss."""
    var f1: Int
    var h1: Int
    var f2: Int
    var h2: Int

    def __init__(out self, f1: Int, h1: Int, f2: Int, h2: Int):
        self.f1 = f1
        self.h1 = h1
        self.f2 = f2
        self.h2 = h2


def _loss(mut s: RuleStatement, call: RuleCall, c1: Int, c2: Int) raises -> _Loss:
    if call.text("loss_fun", "square_loss") == "kl_loss":
        # (x log x - x with 0 at 0; the logarithm of a distance of 0 is POT's guard's)
        var tiny = s.p.number(c1, Float32(1e-15))
        var guarded = s.most_of(c1, tiny)
        var f1 = s.p.sub(s.p.mul(c1, s.log(guarded)), c1)
        return _Loss(f1, c1, c2, s.log(s.p.add(c2, s.p.number(c2, Float32(1e-15)))))
    return _Loss(s.p.mul(c1, c1), c1, s.p.mul(c2, c2), s.p.scale(c2, Float32(2)))


def _crossed(mut s: RuleStatement, h1: Int, plan: Int, h2: Int) raises -> Int:
    return s.p.matmul(s.p.matmul(h1, plan), s.p.transpose(h2))


def _plain(mut s: RuleStatement, f: _Loss, p: Int, q: Int, m: Int, n: Int) raises -> Int:
    """f1 p + (f2 q)'."""
    var rows = s.p.matmul(f.f1, s.p.reshape(p, [m, 1]))
    var columns = s.p.matmul(f.f2, s.p.reshape(q, [n, 1]))
    return s.p.add(rows, s.p.transpose(columns))


def _turned_loss(mut s: RuleStatement, f: _Loss) raises -> _Loss:
    return _Loss(s.p.transpose(f.f1), s.p.transpose(f.h1), s.p.transpose(f.f2), s.p.transpose(f.h2))


def _gromov_again(mut s: RuleStatement, call: RuleCall, name: String, m: Int, n: Int, keys: List[String]) raises -> Int:
    """The plan of the same call, with its log."""
    var given = Given()
    var names: List[String] = [String("C1"), String("C2"), String("p"), String("q"), String("G0")]
    for k in range(len(names)):  # small-loop(the call's arrays)
        given.add(names[k], s.arg(names[k]))
    var named = _own_values(call,keys)
    named.truth(String("log"), True)
    return asked(s, name, given, named, [m, n])


def _distortion(mut s: RuleStatement, f: _Loss, p: Int, q: Int, plan: Int, m: Int, n: Int) raises -> Int:
    """E of a plan that stands still, as a function of C1, C2 (and of p, q where they are not held)."""
    var rest = s.p.sub(_plain(s, f, p, q, m, n), _crossed(s, f.h1, plan, f.h2))
    return s.total(s.p.mul(rest, plan))


def _whole_slope(mut s: RuleStatement, f: _Loss, p: Int, q: Int, plan: Int, m: Int, n: Int) raises -> Int:
    """The gradient of E in the plan, with the weights' own part."""
    var turned = _turned_loss(s, f)
    return s.p.add(s.p.sub(_plain(s, f, p, q, m, n), _crossed(s, f.h1, plan, f.h2)),
                   s.p.sub(_plain(s, turned, p, q, m, n), _crossed(s, turned.h1, plan, turned.h2)))


def _stationary(mut s: RuleStatement, f: _Loss, p: Int, q: Int, plan: Int, value: Int, gap: Int, m: Int, n: Int) raises:
    """The guard of the envelope at a plan that is no least of all: `gap`, what a plan of the gradient's own transport problem would
    still take off E, is under 0.002 of the terms E is made of."""
    var terms = s.p.abs(s.total(s.p.mul(_plain(s, f, p, q, m, n), plan)))
    var size = s.p.add(terms, s.p.abs(s.p.reshape(value, [1])))
    var room = s.p.add(s.p.scale(size, Float32(0.002)), s.p.full([1], Float32(1e-5)))
    var near = s.p.compare(RULE_LT, gap, room)
    s.refuse(s.p.sub(s.p.full([1], Float32(1)), near),
             String("the plan is not a stationary one: the outer iterations stopped at their limit"))


def _gromov2(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """gromov_wasserstein2 by the envelope: the plan stands still, the weights by the duals of the plan's own linear problem."""
    var c1 = s.arg(String("C1"))
    var c2 = s.arg(String("C2"))
    if call.output != 0 or c1 < 0 or c2 < 0:
        return -1
    var m = s.p.dim(c1, 0)
    var n = s.p.dim(c2, 0)
    var again = _gromov_again(s, call, String("ot.gromov.gromov_wasserstein"), m, n,
                              [String("loss_fun"), String("symmetric"), String("armijo"), String("max_iter"), String("tol_rel"),
                               String("tol_abs")])
    var plan = s.hold(again)
    var p = s.hold(s.p.reshape(s.p.sum(plan, [1]), [m]))
    var q = s.hold(s.p.reshape(s.p.sum(plan, [0]), [n]))
    var f = _loss(s, call, c1, c2)
    var y = _distortion(s, f, p, q, plan, m, n)
    var known = s.answer
    stated_checked(s, y, known)
    if s.side == 1:
        # (the duals are those of the gradient's own transport problem: what they are worth is its least cost)
        var here = s.total(s.p.mul(_whole_slope(s, f, p, q, plan, m, n), plan))
        var least = s.p.add(s.total(s.p.mul(s.part(again, 2, [m]), p)), s.total(s.p.mul(s.part(again, 3, [n]), q)))
        _stationary(s, f, p, q, plan, known, s.p.sub(here, least), m, n)
    var a = weights(s, s.arg(String("p")))
    var b = weights(s, s.arg(String("q")))
    if a >= 0:
        y = moved(s, y, a, s.part(again, 2, [m]))
    if b >= 0:
        y = moved(s, y, b, s.part(again, 3, [n]))
    return y


@fieldwise_init
struct _GromovTurn(ImplicitStep):
    """One repetition of the adjoint of the entropic plan's fixed point T = sinkhorn(p, q, A(T), epsilon): for a gradient
    `each` of the plan, grad + A'(plan_vjp(each)). A is linear in T but for its constant: T -> -(h1 T h2') - (h1' T h2),
    whose adjoint is itself with the two exchanged. Values of the statement: h1, h2 (held) and their transposes, the plan,
    the gradient that came in."""
    var h1: Int
    var h2: Int
    var h1_turned: Int
    var h2_turned: Int
    var plan: Int
    var grad: Int
    var epsilon: Float64
    var m: Int
    var n: Int

    def turned(self, mut s: RuleStatement, each: Int) raises -> Int:
        var back = _pulled(s, self.plan, each, self.epsilon, self.m, self.n)
        var z = s.hold(back[0])
        var both = s.p.add(s.p.matmul(s.p.matmul(self.h1_turned, z), self.h2),
                           s.p.matmul(s.p.matmul(self.h1, z), self.h2_turned))
        return s.p.sub(self.grad, both)


def _through_fixed_point(mut s: RuleStatement, f: _Loss, p: Int, q: Int, plan: Int, grad: Int, epsilon: Float64, m: Int, n: Int) raises -> Int:
    """A number that is 0 and moves with C1, C2, p and q as <grad, T> does, T the fixed point sinkhorn(p, q, A(T), epsilon) with
    A(T) = the gradient of E: the adjoint l = grad + A'(plan_vjp(l)), repeated until it stands."""
    var h1 = s.hold(f.h1)
    var h2 = s.hold(f.h2)
    var h1_turned = s.p.transpose(h1)
    var h2_turned = s.p.transpose(h2)
    # (lane w1376: the repetition and its test are the kit's, autograd/function_rule_implicit.mojo `implicit_fixed_point`:
    # the same operations in the same order; what one repetition is stays here, `_GromovTurn`)
    var turn = _GromovTurn(h1, h2, h1_turned, h2_turned, plan, grad, epsilon, m, n)
    var each = implicit_fixed_point(
        s, turn, grad, _SETTLES,
        String("the adjoint of the fixed point did not settle: epsilon is too small beside the distances for this rule"))
    var back = _pulled(s, plan, each, epsilon, m, n)
    var z = s.hold(back[0])
    var slope = _whole_slope(s, f, p, q, plan, m, n)
    if s.side == 1:
        # (the plan is the entropic plan of its own gradient)
        var given = Given()
        given.add(String("a"), s.hold(p))
        given.add(String("b"), s.hold(q))
        given.add(String("M"), s.hold(slope))
        var named = Named()
        named.real(String("reg"), epsilon)
        named.text(String("method"), String("sinkhorn_log"))
        named.truth(String("warn"), False)
        var next = asked(s, String("ot.sinkhorn"), given, named, [m, n])
        s.refuse(far_from(s.p, next, plan), String("the plan still moved when the outer iterations stopped at their limit"))
    var y = s.total(s.p.mul(slope, z))
    y = s.p.sub(y, s.hold(y))
    y = moved(s, y, p, back[1])
    return moved(s, y, q, back[2])


def _proximal(call: RuleCall, mut s: RuleStatement, c1: Int, c2: Int) raises -> Int:
    """entropic_gromov_wasserstein2 by proximal steps ('PPA'), which end at a stationary plan of E itself, without the entropy: the
    envelope, as `_gromov2`. The duals are the x, y with x_i + y_j the gradient on the arcs that carry mass, ot.plan_vjp's of an exact
    plan."""
    var m = s.p.dim(c1, 0)
    var n = s.p.dim(c2, 0)
    var again = _gromov_again(s, call, String("ot.gromov.entropic_gromov_wasserstein"), m, n,
                              [String("loss_fun"), String("epsilon"), String("symmetric"), String("max_iter"), String("tol"),
                               String("solver")])
    var plan = s.hold(again)
    var p = s.hold(s.p.reshape(s.p.sum(plan, [1]), [m]))
    var q = s.hold(s.p.reshape(s.p.sum(plan, [0]), [n]))
    var f = _loss(s, call, c1, c2)
    var y = _distortion(s, f, p, q, plan, m, n)
    var known = s.answer
    stated_checked(s, y, known)
    var slope = s.hold(_whole_slope(s, f, p, q, plan, m, n))
    var duals = _pulled(s, plan, slope, 0.0, m, n, False)
    if s.side == 1:
        var rest = s.p.sub(s.p.sub(slope, s.p.reshape(duals[1], [m, 1])), s.p.reshape(duals[2], [1, n]))
        var gap = s.total(s.p.mul(s.p.abs(rest), plan))
        _stationary(s, f, p, q, plan, known, gap, m, n)
    y = moved(s, y, weights(s, s.arg(String("p"))), duals[1])
    return moved(s, y, weights(s, s.arg(String("q"))), duals[2])


def _entropic_gromov(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The plan and the distortion of an entropic run. The solvers 'PGD' and 'PPA' end at different plans: of 'PPA' the distortion
    alone has a rule (`_proximal`)."""
    var c1 = s.arg(String("C1"))
    var c2 = s.arg(String("C2"))
    var epsilon = call.real("epsilon", 0.1)
    if call.output != 0 or c1 < 0 or c2 < 0:
        return -1
    if call.text("solver", "PGD") != "PGD":
        return _proximal(call, s, c1, c2) if call.name == "ot.gromov.entropic_gromov_wasserstein2" else -1
    var m = s.p.dim(c1, 0)
    var n = s.p.dim(c2, 0)
    var p = shares(s, weights(s, s.arg(String("p"))), m)
    var q = shares(s, weights(s, s.arg(String("q"))), n)
    var f = _loss(s, call, c1, c2)
    if call.name == "ot.gromov.entropic_gromov_wasserstein":
        # sum g_ij (dT)_ij, given to the frame as an answer of T's shape: (its number) times g / |g|^2
        var answered = s.answer
        var reached = s.g
        var plan = s.hold(answered)
        var g = s.hold(reached)
        var size = s.p.reshape(s.p.worst(s.p.abs(g)), [1, 1])
        var none = s.p.full([1, 1], Float32(0))
        var safe = s.hold(s.p.pick(s.p.compare(RULE_EQ, size, none), s.p.full([1, 1], Float32(1)), size))
        var unit = s.p.div(g, safe)
        var square = s.p.reshape(s.total(s.p.mul(unit, unit)), [1, 1])
        var over = s.p.pick(s.p.compare(RULE_EQ, square, none), s.p.full([1, 1], Float32(1)), square)
        var direction = s.hold(s.p.div(s.p.div(unit, over), safe))
        var y = _through_fixed_point(s, f, p, q, plan, g, epsilon, m, n)
        return s.p.add(plan, s.p.mul(s.p.reshape(y, [1, 1]), direction))
    var again = _gromov_again(s, call, String("ot.gromov.entropic_gromov_wasserstein"), m, n,
                              [String("loss_fun"), String("epsilon"), String("symmetric"), String("max_iter"), String("tol")])
    var plan = s.hold(again)
    var y = _distortion(s, f, p, q, plan, m, n)
    var known = s.answer
    stated_checked(s, y, known)
    var turned = _turned_loss(s, f)
    var slope = s.hold(s.p.sub(s.p.sub(_plain(s, f, p, q, m, n), _crossed(s, f.h1, plan, f.h2)), _crossed(s, turned.h1, plan, turned.h2)))
    return s.p.add(y, _through_fixed_point(s, f, p, q, plan, slope, epsilon, m, n))


# ---------------------------------------------------------------- domain adaptation


def _shared(mut s: RuleStatement, plan: Int, image: Int) raises -> Int:
    """Each row's mean of the image points by the plan's masses."""
    return s.p.div(s.p.matmul(plan, image), s.p.sum(plan, [1]))


def _is_fit(name: String) -> Bool:
    """Whether it is a transport's fit, alone or with the move of its samples."""
    return name.startswith("ot.da.sinkhorn_transport_fit") or name.startswith("ot.da.emd_transport_fit")


def _transport(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The fits' cost, plan and points, their moved samples (transp_Xs_, output 8), and the two maps."""
    if _is_fit(call.name):
        var x = matrix_points(s, s.arg(String("Xs")))
        var y = matrix_points(s, s.arg(String("Xt")))
        if x < 0 or y < 0:
            return -1
        if call.output == 4 or call.output == 5:
            return s.p.scale(x if call.output == 4 else y, Float32(1))
        var moves = call.output == 8 and call.name.endswith("_transform")
        if call.is_text("norm") or s.arg(String("ys")) >= 0 or (call.output > 1 and not moves):
            return -1
        var cost = cost_between(s, call, x, y, -1)
        if call.output == 0:
            return cost
        var exact = call.name.startswith("ot.da.emd_transport_fit")
        if exact and not moves:
            return -1  # (an exact plan stands still between two jumps)
        var given = Given()
        given.add(String("M"), s.hold(cost) if exact else cost)
        var named = Named()
        if exact:
            named.whole(String("numItermax"), call.whole("max_iter", 100000))
        else:
            named.real(String("reg"), call.real("reg_e", 1.0))
            named.text(String("method"), call.text("method", "sinkhorn_log"))
            named.whole(String("numItermax"), call.whole("max_iter", 1000))
            named.real(String("stopThr"), call.real("tol", 1e-8))
        var plan = asked(s, String("ot.emd") if exact else String("ot.sinkhorn"), given, named, [s.p.dim(x, 0), s.p.dim(y, 0)])
        if not moves:
            return plan
        var made = _shared(s, s.hold(plan) if exact else plan, y)
        var answer = s.answer
        stated_checked_by_size(s, made, answer)
        return made
    var back = call.name == "ot.da.inverse_transport_map"
    var x = matrix_points(s, s.arg(String("Xt") if back else String("Xs")))
    var known = matrix_points(s, s.arg(String("xt_") if back else String("xs_")))
    var image = matrix_points(s, s.arg(String("xs_") if back else String("xt_")))
    var plan = s.arg(String("coupling_"))
    if call.output != 0 or x < 0 or image < 0:
        return -1
    var made: Int
    if call.text("out_of_sample_map", "continuous") == "continuous":
        var potential = s.arg(String("alpha_") if back else String("beta_"))
        if potential < 0:
            return -1
        var cost = cost_between(s, call, x, image, -1)
        var n = s.p.dim(image, 0)
        var level = s.p.scale(s.p.sub(s.p.reshape(potential, [1, n]), cost), Float32(1.0 / call.real("reg_e", 1.0)))
        var top = s.hold(s.p.largest(level, [1]))
        made = _shared(s, s.exp(s.p.sub(level, top)), image)
    else:
        if plan < 0 or known < 0:
            return -1
        var held = s.p.transpose(plan) if back else plan
        var points = Given()
        points.add(String("XA"), s.hold(x))
        points.add(String("XB"), s.hold(known))
        var named = Named()
        named.text(String("metric"), call.text("metric", "sqeuclidean"))
        var apart = asked(s, String("spatial.distance.cdist"), points, named, [s.p.dim(x, 0), s.p.dim(known, 0)])
        var nearest = s.p.line(s.p.narrow(s.places(s.hold(apart), False), 1, 0, 1))
        var step = s.p.sub(_shared(s, held, image), known)
        made = s.p.add(x, _index(s.p, step, [nearest], [s.p.dim(x, 0)]))
    var answer = s.answer
    stated_checked_by_size(s, made, answer)
    return made


# ---------------------------------------------------------------- the family


struct OtRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("ot."):
            return -1
        if name == "ot.dist":
            return _DIST
        if name == "ot.emd":
            return _EMD
        if name == "ot.emd2":
            return _EMD2
        if name == "ot.emd_1d":
            return _LINE_PLAN
        if name == "ot.emd2_1d" or name == "ot.wasserstein_1d":
            return _LINE_COST
        if name == "ot.sinkhorn":
            return _SINKHORN
        if name == "ot.sinkhorn2":
            return _SINKHORN2
        if name == "ot.bregman.empirical_sinkhorn" or name == "ot.bregman.empirical_sinkhorn2":
            return _EMPIRICAL
        if name == "ot.bregman.empirical_sinkhorn_divergence":
            return _DIVERGENCE
        if name == "ot.sinkhorn_unbalanced":
            return _UNBALANCED
        if name == "ot.sinkhorn_unbalanced2":
            return _UNBALANCED2
        if name == "ot.partial.partial_wasserstein":
            return _PARTIAL
        if name == "ot.partial.partial_wasserstein2":
            return _PARTIAL2
        if name == "ot.partial.entropic_partial_wasserstein":
            return _ENTROPIC_PARTIAL
        if name == "ot.barycenter" or name == "ot.bregman.barycenter_sinkhorn":
            return _BARYCENTER
        if name == "ot.lp.free_support_barycenter":
            return _FREE_SUPPORT
        if name == "ot.gromov.gromov_wasserstein" or name == "ot.gromov.gromov_wasserstein2":
            return _GROMOV
        if name == "ot.gromov.entropic_gromov_wasserstein" or name == "ot.gromov.entropic_gromov_wasserstein2":
            return _ENTROPIC_GROMOV
        if name == "ot.sliced_wasserstein_distance" or name == "ot.max_sliced_wasserstein_distance":
            return _SLICED
        if (name == "ot.da.sinkhorn_transport_fit" or name == "ot.da.emd_transport_fit"
                or name == "ot.da.sinkhorn_transport_fit_transform" or name == "ot.da.emd_transport_fit_transform"
                or name == "ot.da.transport_map" or name == "ot.da.inverse_transport_map"):
            return _TRANSPORT
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= OT_FIRST_RULE and rule <= OT_LAST_RULE

    @staticmethod
    def words(name: String) raises -> String:
        if not name.startswith("ot."):
            return String("")
        if name == "ot.dist":
            return String(". Its rule serves x1 and x2 of the metrics sqeuclidean, euclidean, cityblock, chebyshev, minkowski, canberra, "
                          + "braycurtis, cosine, correlation and jensenshannon, and w of the first three, minkowski and braycurtis; a metric "
                          + "that counts has no derivative")
        if name == "ot.emd" or name == "ot.gromov.gromov_wasserstein":
            return String(". Its rule serves the plan in the two weights; an exact plan does not move with its cost between two jumps: "
                          + "the cost of the plan does (the function whose name ends in 2)")
        if name == "ot.partial.partial_wasserstein":
            return String(". Its rule serves the plan in a and b where m is given; an exact plan does not move with its cost between two "
                          + "jumps: partial_wasserstein2, the cost of the plan, does")
        if name == "ot.emd_1d":
            return String(". Its rule serves the plan in a and b; the plan does not move with the values between two crossings: emd2_1d does")
        if name == "ot.emd2" or name == "ot.partial.partial_wasserstein2" or name == "ot.sinkhorn2":
            return String(". Its rule serves the cost in M, a and b; the log of a call has none")
        if name == "ot.sinkhorn":
            return String(". Its rule serves the plan in M, a and b of one problem; the scalings and the potentials of its log have none")
        if name.startswith("ot.sinkhorn_unbalanced"):
            return String(". Its rule serves the first answer in M, a, b and c of one problem, with reg_m one finite number or a pair of "
                          + "them")
        if name == "ot.plan_vjp":
            return String(". It is itself the gradient of a plan, and a second derivative of one is not offered")
        if name.startswith("ot.da."):
            return String(". The rule of a fit serves cost_, coupling_ and a fit_transform's transp_Xs_ in Xs and Xt without norm and "
                          + "labels (an exact plan does not move, and its transp_Xs_ moves with Xt alone); that of the maps their answer in "
                          + "every array but xs_ of the continuous map")
        if name == "ot.gromov.entropic_gromov_wasserstein" or name == "ot.gromov.entropic_gromov_wasserstein2":
            return String(". Its rule serves the first answer in C1, C2, p and q; of solver='PPA', whose plan is no regularized one, "
                          + "entropic_gromov_wasserstein2, the cost of the plan, alone")
        if name == "ot.barycenter" or name == "ot.bregman.barycenter_sinkhorn":
            return String(". Its rule serves the barycenter, with respect to A, M and weights; err and niter have none")
        return String(". Its rule serves the first answer in the points, the values, the cost, the weights and the histograms it takes")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        """What an answer does not depend on: where an iteration begins."""
        var none = List[String]()
        if (call.name == "ot.sinkhorn" or call.name == "ot.sinkhorn2" or call.name.startswith("ot.sinkhorn_unbalanced")
                or call.name == "ot.bregman.empirical_sinkhorn" or call.name == "ot.bregman.empirical_sinkhorn2"):
            none.append(String("warmstart_f"))
            none.append(String("warmstart_g"))
        elif call.name == "ot.lp.free_support_barycenter":
            none.append(String("X_init"))
        elif call.name.startswith("ot.gromov."):
            none.append(String("G0"))
        elif call.name == "ot.da.transport_map" or call.name == "ot.da.inverse_transport_map":
            # (the continuous map reads the potentials and the image alone; the other no potential)
            if call.text("out_of_sample_map", "continuous") == "continuous":
                none.append(String("coupling_"))
                none.append(String("xt_") if call.name == "ot.da.inverse_transport_map" else String("xs_"))
            else:
                none.append(String("alpha_"))
                none.append(String("beta_"))
        return none^

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return True

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        if rule == _EMD or rule == _UNBALANCED or rule == _PARTIAL:
            return _plan_rule(rule, call, r)
        if rule == _SINKHORN and not _unrolls(call):
            return _plan_rule(rule, call, r)
        if rule == _GROMOV and call.name == "ot.gromov.gromov_wasserstein":
            return _plan_rule(rule, call, r)
        return family_stated[OtRules](rule, call, r)

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if call.complex:
            return -1
        if rule == _DIST:
            var x = matrix_points(s, s.arg(String("x1")))
            var y = matrix_points(s, s.arg(String("x2")))
            return -1 if x < 0 else cost_between(s, call, x, y if y >= 0 else x, s.arg(String("w")))
        if rule == _EMD2:
            return _emd2(call, s)
        if rule == _LINE_PLAN or rule == _LINE_COST:
            return _on_lines(call, s)
        if rule == _SINKHORN:
            var cost = s.arg(String("M"))
            var reg = call.real("reg", 0.0)
            if call.output != 0 or cost < 0 or not (reg > 0.0) or call.out_shape.ndim != 2:
                return -1
            var made = unrolled_plan(s, weights(s, s.arg(String("a"))), weights(s, s.arg(String("b"))), cost, reg,
                                     steps_of(call, "numItermax", 1000))
            var known = s.answer
            stated_checked_by_size(s, made, known)
            return made
        if rule == _SINKHORN2:
            return _sinkhorn2(call, s)
        if rule == _EMPIRICAL:
            return _empirical(call, s)
        if rule == _DIVERGENCE:
            return _divergence(call, s)
        if rule == _UNBALANCED2:
            return _unbalanced2(call, s)
        if rule == _PARTIAL2:
            return _partial2(call, s)
        if rule == _ENTROPIC_PARTIAL:
            return _entropic_partial(call, s)
        if rule == _BARYCENTER:
            return _barycenter(call, s)
        if rule == _FREE_SUPPORT:
            return _free_support(call, s)
        if rule == _GROMOV:
            return _gromov2(call, s)
        if rule == _ENTROPIC_GROMOV:
            return _entropic_gromov(call, s)
        if rule == _SLICED:
            return _sliced(call, s)
        return _transport(call, s)


def rule_rows_ot(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of optimal transport's rules to one question of the rule door (module note)."""
    return rule_rows_of[OtRules](operation, ask, made)
