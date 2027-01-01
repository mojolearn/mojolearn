# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""KERNEL MODELS THROUGH THEIR FIT (lane w1100 and audit w1100b, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c); beside the
kernel methods since lane w1110e, answered by kernel_methods/rule_rows_kernels.mojo): a prediction of a state that was fitted, in the
same graph, on tensors that require a gradient. The linear models' (and the frame of the theorem) are glm/rules_implicit_fit.mojo's,
the Gaussian process' kernel_methods/rules_process.mojo's.

KERNEL RIDGE (KernelRidge.predict; the kernels linear, rbf, poly and sigmoid, which have a derivative everywhere). The fit
is the closed dual problem (K(F, F) + alpha I) a = y and the answer K(X, F) a. With G the gradient of the answer and
dK = G a^T that of K(X, F): one solve (K + alpha I) u = K(X, F)^T G; y gets u; the fitted rows get the kernel's own pull
(kernel_methods/rules_kernels.mojo `pair_kernel_pull`, the one body the method's rule in X has) of K(F, X) at dK^T and of
K(F, F) at S + S^T, S = -u a^T, a fitted row being on both sides of its own kernel matrix. The guard refuses a matrix
that is singular to float32. Sample weights and a penalty a target answer False. alpha given as a tensor (autograd/member_node.mojo A
SETTING THAT IS A TENSOR): its gradient is -sum(u * a), a the dual coefficients.

SUPPORT VECTORS (SVC.decision_function of two classes and SVR.predict, with the kernels above; gamma a number or
'auto'). The dual's solution is f(x) = K(x, S) beta + b over the support rows S. Where the support set stays as it is, a
FREE support vector (0 < |beta_i| < C) keeps f(x_i) = t_i, its side +1 or -1, or y_i less or plus epsilon; one on its
bound keeps beta_i = C or -C; and sum beta = 0. So with F the free ones,
    [ K_FF  1 ] [ dbeta_F ]     [ dt_F - (dK beta)_F ]
    [ 1^T   0 ] [ db      ]  =  [ 0                  ]
and for the gradient G of f(X): one solve of that system for (u, v) from (K(S, X) G on F, sum G). SVR's y_i gets u_i; the
support rows get the kernel's pull of K(S, X) at beta G^T, and of K(S, S) at S' + S'^T, S' = -u beta^T, as kernel ridge's do; a
training row that is no support vector gets 0. THE GUARD: the support set is locally constant only where no other row lies
on the margin (within twice the fit's tol), every free one does (within ten times), none has a coefficient that is 0, and
the bordered system is not singular. Not served: gamma='scale' (a number of the rows' variance), class or sample weights,
C given as a tensor, more classes (the answer counts votes), NuSVC, NuSVR and OneClassSVM (nu holds a second sum).

THE FITTED ATTRIBUTES (lane w1432): KernelRidge.dual_coef_, and dual_coef_, intercept_ and support_vectors_ of the machines: the same
systems with the attribute's own gradient on the right, and no X; a support row's gradient is its training row's. A method's rule
keeps them, so its second derivative goes through these rules.

WHY KernelRidge SOLVES AGAIN: its fit factors K + alpha I and keeps the dual coefficients alone (core/schema/kernel_ridge.json: the
blocks X_fit_ and dual_coef_); keeping the factor for a backward would cost every fit m^2 words, so the rule solves once with the
matrix it forms again.

CARE: once per node, output and set of shapes. A recorded call through such a fit pays the guard: one singular value decomposition of
the kernel's matrix; a call that asks no gradient through a fit pays nothing. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import (
    RuleBuild, RuleCall, RuleProgram, rule_mark, RULE_EPS, RULE_EQ, RULE_GT, RULE_LT,
)
from autograd.member_rule_kit import (
    member_keep, member_kept, member_read, member_whole, MR_CUMSUM,
)
# lane w1376: the solve and the guard of the implicit function theorem are the kit's one piece
from autograd.function_rule_implicit import implicit_finite, implicit_refuse_unsettled, implicit_solve, implicit_unsolved
from autograd.rule_door import RULE_FIT_SETTINGS, RULE_FIT_XL, RULE_FIT_XY
from kernel_methods.rules_kernels import PairKernel, pair_kernel_pull, pair_kernel_value

#: a support vector on its bound: |beta| within this part of C (the square root of float32's spacing, as
#: optimize/rules_solvers.mojo ACTIVE is)
comptime _HELD = Float32(3.4526698e-4)

comptime _MARGIN_WORDS = "the machine's support set is not one that stays the same under a small change of its data: a row that is not a free support vector lies on the margin to the fit's tolerance, or a free one lies off it (the fit stopped early: lower tol), or a coefficient is 0 to float32's precision, or the free support vectors do not determine the function (none is free, or two are one row): the implicit function theorem gives the fitted function no derivative"


def kernel_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """The rule of KernelRidge.predict, SVC.decision_function or SVR.predict through the state's fit (module note); False: none
    for these settings. The node's inputs: the state, X, (alpha given as a tensor,) then the fit's X and y."""
    var given = call.whole("@fit", 0)
    if call.name == "SVC._gamma" or call.name == "SVR._gamma":
        # (lane w1432) a number the machine was made with, or one over the count of columns: no gradient reaches the rows
        if call.at("gamma") < 0 or call.is_text("gamma") and call.text("gamma", String("scale")) != "auto":
            return False
        for i in range(1, len(call.in_shapes)):  # small-loop(the fit's X and y)
            r.give_zero(i)
        return True
    if call.name == "SVC.decision_function" or x < 0 and call.name.startswith("SVC."):
        return given == RULE_FIT_XL and _machine_rule(call, r, x, state, False)
    if call.name == "SVR.predict" or x < 0 and call.name.startswith("SVR."):
        return given == RULE_FIT_XY and _machine_rule(call, r, x, state, True)
    if call.name != "KernelRidge.predict" and call.name != "KernelRidge.dual_coef_":
        return False
    if given == RULE_FIT_XY:
        return _kernel_ridge(call, r, x, state, -1)
    if given != RULE_FIT_SETTINGS + RULE_FIT_XY:
        return False
    # THE PENALTY GIVEN AS A TENSOR: the one setting this rule reads, by its mark "@set:alpha", whose number is its place among
    # the tensors behind the node's own inputs
    var marks = 0
    for j in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[j].startswith("@set:"):
            marks += 1
    var mark = call.at("@set:alpha")
    if marks != 1 or mark < 0:
        return False  # (another setting given as a tensor: no rule reads it, and its refusal names it)
    var set_at = (2 if x >= 0 else 1) + Int(call.values[mark].number)
    if set_at >= len(call.in_shapes) or call.in_ids[set_at] or call.in_shapes[set_at].count() != 1:
        return False
    return _kernel_ridge(call, r, x, state, set_at)


def _kernel_ridge(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, set_at: Int) raises -> Bool:
    """KernelRidge.predict through its fit (module note KERNEL RIDGE), for the kernels that have a derivative everywhere:
    linear, rbf, poly, sigmoid. The node's inputs: the state, X, (`set_at` >= 0: alpha given as a tensor,) then the fit's
    X and y. x < 0: the node is dual_coef_ itself (lane w1432), which reads no X: the gradient of the dual coefficients is its
    own. False: no rule for these settings (sample weights, a penalty a target, another kernel)."""
    var first = len(call.in_shapes) - 2
    var own_inputs = 2 if x >= 0 else 1
    if state < 0 or first != (own_inputs + 1 if set_at >= 0 else own_inputs) or call.output != 0 or call.complex:
        return False
    if x >= 0 and (call.in_ids[x] or call.in_shapes[x].ndim != 2):
        return False
    if call.in_ids[first] or call.in_ids[first + 1] or call.in_shapes[first].ndim != 2:
        return False
    var m = call.in_shapes[first].d[0]
    var d = call.in_shapes[first].d[1]
    var n = call.in_shapes[x].d[0] if x >= 0 else m
    if m < 1 or x >= 0 and call.in_shapes[x].d[1] != d:
        return False
    var targets = call.in_shapes[first + 1].count() // m
    if targets < 1 or targets * m != call.in_shapes[first + 1].count() or call.out_shape.count() != n * targets:
        return False
    var at = call.at("alpha")
    if at >= 0 and len(call.values[at].numbers) > 0:
        return False  # (a penalty a target)
    var alpha = 1.0 if set_at >= 0 else call.real("alpha", 1.0)  # (a tensor: its value is the program's, `strength`)
    if not (alpha >= 0.0) or call.is_text("gamma") or (call.at("kernel") >= 0 and not call.is_text("kernel")):
        return False
    # (the kernel's numbers as the method's own rule reads them: kernel_methods/rules_expansions.mojo `expansion_rule`, link ridge)
    var kernel = PairKernel(call.text("kernel", String("linear")), call.real("gamma", 1.0 / Float64(d)),
                            call.real("coef0", 1.0), 3)
    if kernel.kind == "polynomial":
        kernel.kind = String("poly")
    var degree = call.real("degree", 3.0)
    if kernel.kind == "poly" and (degree < 1.0 or degree != Float64(Int(degree))):
        return False
    kernel.degree = Int(degree)
    if kernel.kind != "linear" and kernel.kind != "rbf" and kernel.kind != "poly" and kernel.kind != "sigmoid":
        return False
    var weights = member_keep(r, call, state, String("dual_coef_"), [m, targets]) if x >= 0 else r.keep_answer()
    var data = r.keep_input(first)
    var asked = -1
    if x >= 0:
        asked = r.keep_input(x)
    var setting = -1
    if set_at >= 0:
        setting = r.keep_input(set_at)
    var g = r.gradient()
    var own = -1
    var data_bar = -1
    var goal_bar = -1
    var set_bar = -1
    ref p = r.backward
    var strength = -1
    if setting >= 0:
        strength = p.reshape(setting, [1, 1])
    var dz = p.reshape(g, [n, targets])
    if x < 0:
        weights = p.reshape(weights, [m, targets])
    var weights_turned = p.transpose(weights)
    var dk = -1
    var k_fx = -1
    var dual_bar = dz                                        # the gradient of the dual coefficients, (m, targets)
    if x >= 0:
        dk = p.matmul(dz, weights_turned)                    # the gradient of K(X, F), (n, m)
        var k_xf = pair_kernel_value(p, kernel, asked, data)
        own = pair_kernel_pull(p, kernel, dk, asked, data, k_xf)
        k_fx = p.transpose(k_xf)
        dual_bar = p.matmul(k_fx, dz)
    var k_ff = pair_kernel_value(p, kernel, data, data)
    var system = k_ff
    if alpha != 0.0:
        var eye = p.pattern(m, RULE_EQ)
        var ridge = p.scale(eye, Float32(alpha))
        if strength >= 0:
            ridge = p.mul(ridge, strength)
        system = p.add(k_ff, ridge)
    # ONE solve with the fit's own matrix K + alpha I (symmetric)
    var u = implicit_solve(p, system, dual_bar, m, targets)
    goal_bar = p.reshape(u, call.in_shapes[first + 1].dims())
    # to the fitted rows: through K(X, F), whose transpose is K(F, X), and through K(F, F), whose gradient is -u a^T, at
    # that gradient plus its transpose (a row of F is on both sides)
    var outer = p.matmul(u, weights_turned)
    var gram_bar = p.scale(outer, Float32(-1))
    var gram_turned = p.transpose(gram_bar)
    var both_sides = p.add(gram_bar, gram_turned)
    var through_gram = pair_kernel_pull(p, kernel, both_sides, data, data, k_ff)
    data_bar = through_gram
    if x >= 0:
        var dk_turned = p.transpose(dk)
        var through_rows = pair_kernel_pull(p, kernel, dk_turned, data, asked, k_fx)
        data_bar = p.add(through_rows, through_gram)
    if strength >= 0:
        # (K + alpha I) a = y: da = -(K + alpha I)^-1 a dalpha, so alpha's gradient is -sum(u * a)
        var shared = p.mul(u, weights)
        var over_rows = p.sum(shared, [0])
        var over_all = p.sum(over_rows, [1])
        var negated = p.scale(over_all, Float32(-1))
        set_bar = p.reshape(negated, call.in_shapes[set_at].dims())
    if x >= 0:
        r.give(x, own)
    r.give(first, data_bar)
    r.give(first + 1, goal_bar)
    if set_bar >= 0:
        r.give(set_at, set_bar)
    # the guard: K + alpha I singular to float32 (repeated rows without a penalty)
    ref q = r.guard
    var q_gram = pair_kernel_value(q, kernel, first, first)
    var q_system = q_gram
    if alpha != 0.0:
        var q_eye = q.pattern(m, RULE_EQ)
        var q_ridge = q.scale(q_eye, Float32(alpha))
        if set_at >= 0:
            var q_strength = q.reshape(set_at, [1, 1])
            q_ridge = q.mul(q_ridge, q_strength)
        q_system = q.add(q_gram, q_ridge)
    var lost = 0  # (audit w1100a: a kernel value past float32's range is refused in the guard's words, `implicit_finite`)
    var q_held = implicit_finite(q, q_system, lost)
    var worst_system = implicit_unsolved(q, q_held, m, m)
    var worst_lost = q.worst(lost)
    var flag = q.add(worst_system, worst_lost)
    r.refuse_if(flag, String("the fitted rows' kernel matrix with its penalty is singular to float32's precision (repeated ")
                + "rows without a penalty) or holds a value past float32's range, where the dual coefficients are not "
                + "determined")
    return True


# ---------------------------------------------------------------- support vector machines (audit w1100b)


struct _Machine(Copyable, Movable):
    """What the rule and its guard both read of a fitted machine: values of one program (module note SUPPORT VECTORS)."""
    var rows: Int      # S, the support rows, scaled as the kernel takes its first argument, (s, d)
    var marks: Int     # and as it takes its second
    var beta: Int      # dual_coef_, (1, s)
    var free: Int      # 1.0 where 0 < |beta| < C, (s, 1)
    var gram: Int      # K(S, S)
    var system: Int    # the bordered system, (s + 1, s + 1)
    var picked: Int    # 1.0 where a training row (a row) is a support row (a column), (m, s)

    def __init__(out self):
        self.rows = -1
        self.marks = -1
        self.beta = -1
        self.free = -1
        self.gram = -1
        self.system = -1
        self.picked = -1


def _machine_of(mut p: RuleProgram, kernel: PairKernel, support: Int, beta: Int, places: Int, by: Int, cost: Float32,
                s: Int, m: Int) raises -> _Machine:
    """The bordered system of the free support vectors from values of program `p`: support_vectors_ (s, d), dual_coef_
    (1, s), support_ as numbers (1, s) and the factor of gamma (-1: the linear kernel). One body for the backward and for
    the guard."""
    var t = _Machine()
    t.beta = beta
    t.rows = support if by < 0 else p.mul(support, by)
    t.marks = t.rows if kernel.kind == "rbf" else support
    var size = p.abs(beta)
    var most = p.number(size, cost * (Float32(1) - _HELD))
    var inside = p.compare(RULE_LT, size, most)
    t.free = p.reshape(inside, [s, 1])
    t.gram = pair_kernel_value(p, kernel, t.rows, t.marks)
    var free_row = p.transpose(t.free)
    var both = p.matmul(t.free, free_row)
    var block = p.mul(t.gram, both)
    var one = p.number(t.free, Float32(1))
    var held = p.sub(one, t.free)
    var unit = p.pattern(s, RULE_EQ)
    var kept = p.mul(unit, held)
    var a = p.add(block, kept)
    var top = p.join([a, t.free], 1)
    var corner = p.full([1, 1], Float32(0))
    var bottom = p.join([free_row, corner], 1)
    t.system = p.join([top, bottom], 0)
    t.picked = _picked(p, places, m)
    return t^


def _picked(mut p: RuleProgram, places: Int, m: Int) raises -> Int:
    """1.0 where training row i (a row) is support row j (a column), support_[j] = i: the places counted from 1."""
    var ones = p.full([m, 1], Float32(1))
    var shape = p.shapes[ones]
    var counted = p.node(MR_CUMSUM, [ones], [0, 0, 0], List[Float32](), shape)
    var first = p.number(places, Float32(1))
    var from_one = p.add(places, first)
    return p.compare(RULE_EQ, counted, from_one)


def _machine_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int, regression: Bool) raises -> Bool:
    """SVC.decision_function (two classes) and SVR.predict through their fit (module note SUPPORT VECTORS). The node's
    inputs: the state, X, then the fit's X and its labels or targets. x < 0 (lane w1432): the node is dual_coef_, intercept_ or
    support_vectors_, which read no X. False: no rule for these settings."""
    var first = len(call.in_shapes) - 2
    var s = call.whole("#support_vectors_", 0)
    if state < 0 or first != (2 if x >= 0 else 1) or call.output != 0 or call.complex or s < 1:
        return False
    if x >= 0 and (call.in_ids[x] or call.in_shapes[x].ndim != 2):
        return False
    if call.in_ids[first] or call.in_ids[first + 1] == regression or call.in_shapes[first].ndim != 2:
        return False
    var m = call.in_shapes[first].d[0]
    var d = call.in_shapes[first].d[1]
    var n = call.in_shapes[x].d[0] if x >= 0 else 1
    var of_beta = call.name.endswith(".dual_coef_")
    var of_rows = call.name.endswith(".support_vectors_")
    var count = s if of_beta else s * d if of_rows else n
    if call.in_shapes[first + 1].count() != m or call.out_shape.count() != count:
        return False
    if x >= 0 and call.in_shapes[x].d[1] != d or x < 0 and call.whole("#dual_coef_", 0) != 1:
        return False  # (more than two classes: a row of dual coefficients for each but one)
    if call.at("class_weight") >= 0 or (call.at("kernel") >= 0 and not call.is_text("kernel")):
        return False
    var kernel = PairKernel(call.text("kernel", String("rbf")), 1.0, call.real("coef0", 0.0), 3)
    if kernel.kind == "polynomial":
        kernel.kind = String("poly")
    var degree = call.real("degree", 3.0)
    if kernel.kind == "poly" and (degree < 1.0 or degree != Float64(Int(degree))):
        return False
    kernel.degree = Int(degree)
    if kernel.kind != "linear" and kernel.kind != "rbf" and kernel.kind != "poly" and kernel.kind != "sigmoid":
        return False
    var scaled = kernel.kind != "linear"
    if scaled and (call.at("gamma") < 0 or (call.is_text("gamma") and call.text("gamma", String("scale")) != "auto")):
        return False  # (gamma='scale' is a number of the fitted rows' variance: the kernel itself moves with them)
    var cost = Float32(call.real("C", 1.0))
    if not (cost > Float32(0)):
        return False
    if of_rows:
        # the support rows are rows of the data: each of them gets its own gradient, and a target none
        var taken = member_kept(r, member_whole(r.forward, call, state, String("support_"), [1, s]))
        var of_answer = r.gradient()
        var rows_bar = -1
        ref b = r.backward
        var chosen = _picked(b, taken, m)
        var by_row = b.reshape(of_answer, [s, d])
        rows_bar = b.matmul(chosen, by_row)
        r.give(first, rows_bar)
        if regression:
            r.give_zero(first + 1)
        _machine_guard(call, r, kernel, state, first, regression, cost, s, m, d)
        return True
    # FORWARD: what the backward reads
    var support = member_keep(r, call, state, String("support_vectors_"), [s, d])
    var beta = r.keep_answer() if of_beta else member_keep(r, call, state, String("dual_coef_"), [1, s])
    var places_read = member_whole(r.forward, call, state, String("support_"), [1, s])
    var places = member_kept(r, places_read)
    var by = -1
    if scaled:
        # (kernel_methods/rules_expansions.mojo: K(x, s; g) is K at g = 1 of x sqrt(g) and s sqrt(g), or of x g and s)
        var gamma = member_read(r.forward, call, state, String("_gamma"), [1, 1])
        var factor = r.forward.sqrt(gamma) if kernel.kind == "rbf" else gamma
        by = member_kept(r, factor)
    var asked = -1
    if x >= 0:
        asked = r.keep_input(x)
    var g = r.gradient()
    var own = -1
    var data_bar = -1
    var goal_bar = -1
    ref p = r.backward
    if of_beta:
        beta = p.reshape(beta, [1, s])
    var t = _machine_of(p, kernel, support, beta, places, by, cost, s, m)
    var through_rows = -1
    var beta_bar = -1                                        # the gradient of the dual coefficients, (s, 1)
    var level_bar = -1                                       # and of the intercept
    if x >= 0:
        var dz = p.reshape(g, [n, 1])
        var dk = p.matmul(dz, beta)                          # the gradient of K(X, S), (n, s)
        var points = asked if by < 0 else p.mul(asked, by)
        var own_pull = pair_kernel_pull(p, kernel, dk, points, t.marks, -1)
        own = own_pull if by < 0 else p.mul(own_pull, by)
        var asked_marks = points if kernel.kind == "rbf" else asked
        var k_sx = pair_kernel_value(p, kernel, t.rows, asked_marks)
        beta_bar = p.matmul(k_sx, dz)
        level_bar = p.sum(dz, [0])
        var dk_turned = p.transpose(dk)
        through_rows = pair_kernel_pull(p, kernel, dk_turned, t.rows, asked_marks, k_sx)
    elif of_beta:
        beta_bar = p.reshape(g, [s, 1])
        level_bar = p.full([1, 1], Float32(0))
    else:
        beta_bar = p.full([s, 1], Float32(0))
        level_bar = p.reshape(g, [1, 1])
    var free_bar = p.mul(beta_bar, t.free)
    var right = p.join([free_bar, level_bar], 0)
    # ONE solve with the bordered system (symmetric)
    var solved = implicit_solve(p, t.system, right, s + 1, 1)
    var u = p.narrow(solved, 0, 0, s)                        # 0 at a support vector on its bound
    var outer = p.matmul(u, beta)
    var gram_bar = p.scale(outer, Float32(-1))
    var gram_turned = p.transpose(gram_bar)
    var both_sides = p.add(gram_bar, gram_turned)
    var through_gram = pair_kernel_pull(p, kernel, both_sides, t.rows, t.marks, t.gram)
    var support_bar = through_gram if through_rows < 0 else p.add(through_rows, through_gram)
    if by >= 0:
        support_bar = p.mul(support_bar, by)
    data_bar = p.matmul(t.picked, support_bar)
    if regression:
        var each = p.matmul(t.picked, u)
        goal_bar = p.reshape(each, call.in_shapes[first + 1].dims())
    if x >= 0:
        r.give(x, own)
    r.give(first, data_bar)
    if goal_bar >= 0:
        r.give(first + 1, goal_bar)
    _machine_guard(call, r, kernel, state, first, regression, cost, s, m, d)
    return True


def _machine_guard(call: RuleCall, mut r: RuleBuild, kernel: PairKernel, state: Int, first: Int, regression: Bool,
                   cost: Float32, s: Int, m: Int, d: Int) raises:
    """The rule's condition on the numbers (module note SUPPORT VECTORS): every free support vector on its margin, clear of 0
    and of C, no other row on it, and the bordered system not singular."""
    var support = member_read(r.guard, call, state, String("support_vectors_"), [s, d])
    var beta = member_read(r.guard, call, state, String("dual_coef_"), [1, s])
    var places = member_whole(r.guard, call, state, String("support_"), [1, s])
    var level = member_read(r.guard, call, state, String("intercept_"), [1, 1])
    var by = -1
    if kernel.kind != "linear":
        var gamma = member_read(r.guard, call, state, String("_gamma"), [1, 1])
        by = r.guard.sqrt(gamma) if kernel.kind == "rbf" else gamma
    ref q = r.guard
    var t = _machine_of(q, kernel, support, beta, places, by, cost, s, m)
    var rows = first if by < 0 else q.mul(first, by)
    var k_rows = pair_kernel_value(q, kernel, rows, t.marks)
    var beta_column = q.transpose(beta)
    var expansion = q.matmul(k_rows, beta_column)
    var scores = q.add(expansion, level)                     # f at the training rows, (m, 1)
    var gap = -1                                             # how far each row lies from its margin
    if regression:
        var target = q.reshape(first + 1, [m, 1])
        var left = q.sub(scores, target)
        var length = q.abs(left)
        var tube = q.number(length, Float32(call.real("epsilon", 0.1)))
        var beside = q.sub(length, tube)
        gap = q.abs(beside)
    else:
        var numbers = q.values(first + 1, True)
        var target = q.reshape(numbers, [m, 1])
        var top = q.largest(target, [0])
        var hit = q.compare(RULE_EQ, target, top)            # 1 at classes_[1], whose side is the positive one
        var twice = q.scale(hit, Float32(2))
        var one = q.number(twice, Float32(1))
        var side = q.sub(twice, one)
        var left = q.sub(scores, side)
        gap = q.abs(left)
    var on_margin = q.matmul(t.picked, t.free)               # 1 at a free support vector's row
    var one = q.number(on_margin, Float32(1))
    var others = q.sub(one, on_margin)
    var tolerance = Float32(call.real("tol", 1.0e-3))
    var far = q.number(gap, tolerance * Float32(10))
    var near = q.number(gap, tolerance * Float32(2))
    var astray = q.compare(RULE_GT, gap, far)
    var off_margin = q.mul(astray, on_margin)
    var close = q.compare(RULE_LT, gap, near)
    var at_edge = q.mul(close, others)
    var unsettled = q.add(off_margin, at_edge)
    var size = q.abs(beta)
    var least = q.number(size, cost * _HELD)
    var faint = q.compare(RULE_LT, size, least)              # a support vector whose coefficient is 0 to the last digits
    var worst_faint = q.worst(faint)
    var flags = q.add(unsettled, worst_faint)
    implicit_refuse_unsettled(r, flags, scores, t.system, s + 1, s + 1, String(_MARGIN_WORDS))
