# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A GAUSSIAN PROCESS' MEAN THROUGH ITS FIT, FOR EVERY KERNEL (lane w1120b, 2026-12-30; docs/plans/
SCIENTIFIC_COMPOSITION.md part (f.c)): GaussianProcessRegressor.predict of a process fitted, in the same graph, on
targets that require a gradient, where the kernel is one kernel_methods/rules_process.mojo does not state as session
operations (Matern, ExpSineSquared, a power, a pairwise or a fingerprint kernel, alone or inside sums and products).
The rule of that module needs the kernel's second derivatives in its numbers from the deriver applied twice to a
stated kernel; here they are THE KERNEL'S OWN: `hessian(X)` (lane w1116c) beside `__call__(X, eval_gradient=True)`.

HOW A RULE CALLS A KERNEL'S METHOD (the decision lane w1120 left open: ~/mojolearn-evidence/w1106/mechanism.md). The
kernel is a state nested in the process' state, and a rule's reads take the call's own state. Neither the rule door nor
the process' fit changes: the rule MAKES THE FITTED KERNEL AS AN OBJECT OF ITS OWN PROGRAM, from the kernel's text (the
rule's parameter `kernel`, which holds the fitted numbers and is part of what the rule is bound with), and calls the
object's methods as nodes of that program, exactly as the kernel objects' own rules make and call a kernel
(kernel_methods/rules_kernels.mojo `KernelRead.made`, `value`: one body with the library's callers). The rule lives with
the process; the engine imports nothing and gains no operation; the process' fit computes nothing for it; the object
is made when the node is recorded and in its backward, never per element. ONE OBJECT ANSWERS BOTH CALLS: a method that does
not change its object (the schema's word: neither `__call__` nor `hessian` does) is lent the state its "@state" tensor
names and takes nothing over (autograd/ops_api.mojo `_member_lend`, `_member_take`), and the object's record is freed
with the graph, not after a call, so any number of nodes may name it, as every rule's reads name the call's own state.
The verify test identity.w1120b.gradient-of-a-power-kernel-process-through-its-fit runs both on one object.

THE NUMBERS. An object made from the text has every number free, so its theta is every number of the kernel that is
not a setting (nu, a power's exponent), in the kernel's own order: a pair's first kernel, then its second; a
RationalQuadratic's alpha before its length scales (kernel_methods/kernel_held.mojo, whose codes say which of them the
search moved, left on a bound, or never searched: those are held, as in rules_process.mojo). With R the training rows
(m, d), yn the targets normalized where normalize_y says, K = k(R, R) + alpha I, a = K^-1 yn, K_p and K_pq the kernel's
first and second derivatives in theta, C = k(X, R) and C_p its derivative (the blocks of ONE call on the rows asked and
the training rows together, for eval_gradient takes no second set of rows):

    the answer        Y = C a, times the deviation plus the mean
    the fit's point   g_p = 1/2 sum_t a_t' K_p a_t - t/2 tr(K^-1 K_p) = 0
    its Jacobian      H_pq = 1/2 sum_t a_t' K_pq a_t - sum_t a_t' K_p K^-1 K_q a_t - t/2 (tr(K^-1 K_pq) - tr(K^-1 K_q K^-1 K_p))
    the answer's      dY / dtheta_p = (C_p a - C K^-1 K_p a) times the deviation
    to the targets    the answer's own slope (through a and the normalization), less (dg / dy)' u, H u = (dY / dtheta)' G

H and dY / dtheta are numbers; g is written as session operations of a, which is a solve with the targets, so the
deriver gives (dg / dy)' u in one pass. No second derivative is taken by the deriver.

WHAT IT SERVES: the targets, through the dual coefficients and the kernel's fitted numbers; the rows asked, by the
kernel's own rule in its rows (kernel_methods/rules_kernels.mojo `kernel_pull`: the fitted numbers do not move with the
rows asked). REFUSED IN WORDS: training rows that require a gradient. The fitted numbers move with them through the
kernel's derivative in its rows and its numbers TOGETHER, a mixed second derivative that no kernel method answers; for
a kernel made of RBF, RationalQuadratic, DotProduct, ConstantKernel and WhiteKernel the stated rule gives it.

THE GUARD is rules_process.mojo's (the Newton decrement of the likelihood at the fitted numbers by H, H's singular
values, the stated mean against the answer, finite values), and the kernel's own guard for the rows asked.

IDENTITY: the kernel's own methods, session operations and the library's solve in one order, float32. THE COST: a
recorded predict through such a fit pays, when it is recorded and again in its backward, one kernel call on n + m rows
with its gradient, one hessian(X) of the m training rows (m m F F float32 words), and F^2 products of (m, m) matrices;
the frame refuses a fit whose hessian would pass _MOST_CELLS words. Everything here runs when the rule is bound; the
loops are over the kernel's objects and numbers. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_EQ, RULE_GT, RULE_LE
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.function_rules_build import rule_prune
from autograd.member_rule_kit import member_refuse, member_shaped
from autograd.function_rule_implicit import implicit_clean, implicit_scaled
from autograd.member_rules_series_kit import SeriesMade, series_settled
from autograd.rankn import ShapeN
from kernel_methods.kernel_held import KERNEL_FIXED, KERNEL_FREE, KERNEL_ON_LOWER, KERNEL_ON_UPPER
from kernel_methods.rules_kernels import KernelNode, KernelRead, kernel_guard, kernel_pull, kernel_tree_of, _served
from kernel_methods.rules_process import PROCESS_FIT_WORDS, _opened

#: the stated mean and the answer may differ by this part of the answer's size (rules_process.mojo's)
comptime _LOOSE = Float32(0.01)
comptime _FLOOR = Float32(1.0e-6)
#: rules_process.mojo's: far past where the fit's search stops
comptime _STOP = Float32(1.0e-3)
#: the most float32 words of the kernel's second derivatives at the training rows (m m F F): 64 MiB. From the cost alone
comptime _MOST_CELLS = 16777216


def _code_at(held: List[KernelNode], at: Int, lengths: Bool, which: Int) -> Int:
    """The held code of one number of object `at` (kernel_methods/kernel_held.mojo: the same tree, a code for a number),
    KERNEL_FREE where the state told none."""
    if at >= len(held):
        return KERNEL_FREE
    if lengths:
        return Int(held[at].lengths[which]) if which < len(held[at].lengths) else KERNEL_FREE
    return Int(held[at].numbers[which]) if which < len(held[at].numbers) else KERNEL_FREE


def _theta_codes(tree: List[KernelNode], held: List[KernelNode], at: Int, mut codes: List[Int]):
    """Into `codes`, in the order of the kernel's own theta (module note THE NUMBERS), the held code of every number of
    object `at` and of the kernels inside it. A number that is a setting (a Matern's nu, a power's exponent) has no
    entry."""
    ref k = tree[at]
    if k.name == "RationalQuadratic":
        codes.append(_code_at(held, at, False, 0))  # (alpha before the length scales)
        for i in range(len(k.lengths)):  # small-loop(the length scales: one, or one a column)
            codes.append(_code_at(held, at, True, i))
    else:
        for i in range(len(k.lengths)):  # small-loop(as above)
            codes.append(_code_at(held, at, True, i))
        if k.name != "Matern" and k.name != "Exponentiation":
            for j in range(len(k.numbers)):  # small-loop(an object's other numbers: none or one)
                codes.append(_code_at(held, at, False, j))
    for j in range(len(k.inside)):  # small-loop(the kernels inside: one or two)
        _theta_codes(tree, held, k.inside[j], codes)


def _solve(mut s: RuleStatement, a: Int, b: Int, dims: List[Int]) raises -> Int:
    """solve(a, b) as the deriver's own form (autograd/function_rule_state.mojo `_plain_solve`)."""
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    return s.p.call(String("linalg.solve"), [a, b], members, dims)


def process_numbers_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """The programs of GaussianProcessRegressor.predict through its fit into `r` (module note), for a kernel
    kernel_methods/rules_process.mojo does not state; False: no rule for this call. The node's inputs: the state, X, then
    the fit's X and y."""
    var first_in = len(call.in_shapes) - 2
    if x < 0 or state < 0 or first_in != 2 or call.output != 0 or call.complex:
        return False
    if (call.in_ids[x] or call.in_ids[first_in] or call.in_ids[first_in + 1] or call.in_shapes[x].ndim != 2
            or call.in_shapes[first_in].ndim != 2):
        return False
    var n = call.in_shapes[x].d[0]
    var d = call.in_shapes[x].d[1]
    var m = call.in_shapes[first_in].d[0]
    if n < 1 or m < 1 or d < 1 or call.in_shapes[first_in].d[1] != d or call.in_shapes[first_in + 1].count() % m != 0:
        return False
    var t = call.in_shapes[first_in + 1].count() // m
    if t < 1 or call.out_shape.count() != n * t:
        return False
    var at = call.at("kernel")
    if at < 0:
        return False
    var tree = List[KernelNode]()
    var root = kernel_tree_of(call.values[at].text, tree)
    if root < 0 or not _served(tree, d):
        return False
    if r.wants(first_in):
        member_refuse(r, String("the training rows require a gradient, and the fitted kernel moves with them through its ")
                      + "derivative in its rows and its numbers together, a mixed second derivative that no method of "
                      + "this kernel answers (a kernel made of RBF, RationalQuadratic, DotProduct, ConstantKernel and "
                      + "WhiteKernel by sums and products has the rule): detach the training rows")
        return True
    # which numbers the search moved (kernel_methods/kernel_held.mojo), in the kernel's own theta's order
    var held = List[KernelNode]()
    var record = call.text(String("#held kernel_"), String(""))
    if record.byte_length() > 0 and (kernel_tree_of(record, held) < 0 or len(held) != len(tree)):
        held.clear()
    var codes = List[Int]()
    _theta_codes(tree, held, root, codes)
    var f = len(codes)
    var searched = False
    var restricted = False
    for j in range(f):  # small-loop(the kernel's numbers)
        searched = searched or codes[j] != KERNEL_FIXED
        restricted = restricted or codes[j] != KERNEL_FREE
    var fitted = f > 0 and searched and not (call.named("optimizer") and call.at("optimizer") < 0)
    if fitted and m * m * f * f > _MOST_CELLS:
        member_refuse(r, String("the kernel's second derivatives at the ") + String(m) + " training rows in its "
                      + String(f) + " numbers are " + String(m * m * f * f) + " float32 words, past the "
                      + String(_MOST_CELLS) + " the rule serves")
        return True
    var normalized = call.truth("normalize_y", False)
    var name = tree[root].name.copy()
    var construction = String("{\"@new\": {") + tree[root].members + "}}"
    var total = n + m
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, x, first_in)
        var flags = List[Int]()
        var asked = s.hold(s.given[0])
        var rows = s.hold(s.given[1])
        var goal = s.p.reshape(s.given[2], [m, t])
        # the fitted kernel, an object of this program, called once on the rows asked and the training rows together
        var made = s.p.node(OPS_FUNCTION, List[Int](), fn_node_words(name, construction), List[Float32](),
                            ShapeN.of([1]))
        var stacked = s.p.join([asked, rows], 0)
        var members = String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}")
        if fitted:
            members += ", \"eval_gradient\": true"
        var called = s.p.node(OPS_FUNCTION, [made, stacked], fn_node_words(name + ".__call__", members + "}"),
                              List[Float32](), ShapeN.of([total, total]))
        var lower = s.p.narrow(called, 0, n, m)
        var inner = s.p.narrow(lower, 1, n, m)             # k(R, R), a white kernel's diagonal on it
        var upper = s.p.narrow(called, 0, 0, n)
        var outer = s.p.narrow(upper, 1, n, m)             # k(X, R)
        var targets = goal
        var middle = -1
        var spread = -1
        if normalized:
            var summed = s.p.sum(goal, [0])
            middle = s.p.scale(summed, Float32(1.0 / Float64(m)))
            var off = s.p.sub(goal, middle)
            var squares = s.p.mul(off, off)
            var totals = s.p.sum(squares, [0])
            var variance = s.p.scale(totals, Float32(1.0 / Float64(m)))
            spread = s.p.sqrt(variance)
            targets = s.p.div(off, spread)
        var jitter = s.others[0]
        var unit = s.p.pattern(m, RULE_EQ)
        var ridge = s.p.mul(unit, jitter)
        var system = s.p.add(inner, ridge)
        var right = targets
        if side == 1:
            # (the guard hands a solve no value that is not finite, and the identity for a matrix that held one)
            var before = len(flags)
            system = implicit_clean(s, system, flags)
            right = implicit_clean(s, right, flags)
            var lost = s.p.add(flags[before], flags[before + 1])
            var flag = s.p.reshape(lost, [1, 1])
            system = s.p.pick(flag, unit, system)
        var dual = _solve(s, system, right, [m, t])
        var still_dual = s.hold(dual)
        var mean = s.p.matmul(outer, dual)
        if normalized:
            var scaled = s.p.mul(mean, spread)
            mean = s.p.add(scaled, middle)
        var answer = s.p.reshape(mean, [n, t])
        var one = s.p.full([1, 1], Float32(1))
        var slope = -1     # g, (1, F), a function of the targets
        var hessian = -1   # H by its own scale, `root_of` the roots of its diagonal, (F, 1)
        var root_of = -1
        var keep = -1      # (1, F): 0.0 at a number the search did not move, 1.0 at the others
        var solved = List[Int]()  # K^-1 K_p a, (m, t) each, numbers
        var slopes = -1    # the kernel's gradient in theta at the rows asked and the training rows, (n + m, n + m, F)
        if fitted:
            var answered = s.p.output(called, 1, [total, total, f])
            slopes = member_shaped(s.p, answered, [total, total, f])
            var lower_slopes = s.p.narrow(slopes, 0, n, m)
            var inner_slopes = s.p.narrow(lower_slopes, 1, n, m)   # dK / dtheta, (m, m, F)
            var bent_words = fn_node_words(name + ".hessian", String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
            var bent_node = s.p.node(OPS_FUNCTION, [made, rows], bent_words, List[Float32](), ShapeN.of([m, m, f, f]))
            var curved = member_shaped(s.p, bent_node, [m, m, f, f])
            var inverse = _solve(s, system, unit, [m, m])
            var planes = List[Int]()    # K_p, (m, m)
            var products = List[Int]()  # K^-1 K_p, (m, m)
            var images = List[Int]()    # K_p a, a held: numbers
            var cells = List[Int]()
            for p in range(f):  # small-loop(the kernel's numbers)
                var piece = s.p.narrow(inner_slopes, 2, p, 1)
                var plane = s.p.reshape(piece, [m, m])
                planes.append(plane)
                var image = s.p.matmul(plane, dual)        # (moves with the targets through a)
                var quad = s.total(s.p.mul(dual, image))
                var trace = s.total(s.p.mul(inverse, plane))
                var first_part = s.p.scale(quad, Float32(0.5))
                var second_part = s.p.scale(trace, Float32(0.5 * Float64(t)))
                cells.append(s.p.reshape(s.p.sub(first_part, second_part), [1, 1]))
                var still_image = s.p.matmul(plane, still_dual)
                images.append(still_image)
                solved.append(s.p.matmul(inverse, still_image))
                products.append(s.p.matmul(inverse, plane))
            slope = s.p.join(cells, 1)
            # H, numbers (module note): row p, column q
            var lines = List[Int]()
            for p in range(f):  # small-loop(the kernel's numbers)
                var wide = s.p.narrow(curved, 2, p, 1)
                var turned_p = s.p.transpose(products[p])
                var entries = List[Int]()
                for q in range(f):  # small-loop(as above)
                    var piece = s.p.narrow(wide, 3, q, 1)
                    var second = s.p.reshape(piece, [m, m])
                    var bent = s.total(s.p.mul(still_dual, s.p.matmul(second, still_dual)))
                    var crossed = s.total(s.p.mul(images[p], solved[q]))
                    var first_trace = s.total(s.p.mul(inverse, second))
                    var second_trace = s.total(s.p.mul(products[q], turned_p))
                    var by_data = s.p.sub(s.p.scale(bent, Float32(0.5)), crossed)
                    var by_size = s.p.scale(s.p.sub(first_trace, second_trace), Float32(0.5 * Float64(t)))
                    entries.append(s.p.reshape(s.p.sub(by_data, by_size), [1, 1]))
                lines.append(s.p.join(entries, 1))
            var raw = s.p.join(lines, 0)                   # (F, F)
            if restricted:
                var fixed_cells = List[Int]()
                var mark_cells = List[Int]()
                for j in range(f):  # small-loop(the kernel's numbers)
                    fixed_cells.append(s.p.full([1, 1], Float32(1) if codes[j] == KERNEL_FIXED else Float32(0)))
                    var mark = Float32(0)
                    if codes[j] == KERNEL_ON_LOWER:
                        mark = Float32(1)
                    elif codes[j] == KERNEL_ON_UPPER:
                        mark = Float32(-1)
                    mark_cells.append(s.p.full([1, 1], mark))
                var fixed_row = s.p.join(fixed_cells, 1)
                var mark_row = s.p.join(mark_cells, 1)
                # (the slope is the likelihood's, which the fit MAXIMISES: a number stays on its lower bound where the
                # slope there is not above 0, on its upper bound where it is not below 0: rules_process.mojo's test)
                var inward = s.p.mul(slope, mark_row)
                var level = s.p.number(inward, Float32(0))
                var stays = s.p.compare(RULE_LE, inward, level)
                var marked = s.p.abs(mark_row)
                var held_now = s.p.mul(stays, marked)
                var on_bound = s.p.add(fixed_row, held_now)
                var ones = s.p.full([1, f], Float32(1))
                keep = s.p.sub(ones, on_bound)
                slope = s.p.mul(slope, keep)
                # (a held number's row and column of H are the identity's, so the one solve answers 0 for it)
                var down = s.p.transpose(keep)
                var moving = s.p.mul(down, keep)
                var kept = s.p.mul(raw, moving)
                var own = s.p.mul(s.p.pattern(f, RULE_EQ), on_bound)
                raw = s.p.add(kept, own)
            if side == 1:
                var measure = SeriesMade()
                measure.size = s.p.full([1, 1], Float32(m * t))
                measure.stop = _STOP
                hessian = series_settled(s, raw, slope, measure, 1, f, m, root_of, flags)
            else:
                hessian = implicit_scaled(s, raw, f, root_of)
        var g = s.p.reshape(s.g, [n, t])
        var weights = g
        if normalized:
            weights = s.p.mul(g, spread)
        var by_goal: List[Int] = [s.given[2]]
        var gave = rule_pull(s, answer, g, by_goal)
        var to_goal = gave[0]
        if fitted:
            var upper_slopes = s.p.narrow(slopes, 0, 0, n)
            var outer_slopes = s.p.narrow(upper_slopes, 1, n, m)   # dk(X, R) / dtheta, (n, m, F)
            var cells = List[Int]()
            for p in range(f):  # small-loop(the kernel's numbers)
                var piece = s.p.narrow(outer_slopes, 2, p, 1)
                var cross = s.p.reshape(piece, [n, m])
                var direct = s.p.matmul(cross, still_dual)
                var through = s.p.matmul(outer, solved[p])
                var moved = s.p.sub(direct, through)           # dY / dtheta_p over the deviation, (n, t)
                cells.append(s.p.reshape(s.total(s.p.mul(weights, moved)), [1, 1]))
            var across = s.p.join(cells, 1)
            if keep >= 0:
                across = s.p.mul(across, keep)
            var column = s.p.reshape(across, [f, 1])
            if side == 1:
                column = implicit_clean(s, column, flags)
            var measured = s.p.div(column, root_of)
            var stepped = _solve(s, hessian, measured, [f, 1])
            var u = s.p.div(stepped, root_of)
            var still = s.hold(s.p.reshape(u, [1, f]))
            var along = s.p.sum(s.p.mul(still, slope), [1])
            var mixed = rule_pull(s, along, one, by_goal)[0]
            if mixed >= 0:
                var less = s.p.scale(mixed, Float32(-1))
                to_goal = less if to_goal < 0 else s.p.add(to_goal, less)
        var to_asked = -1
        if r.wants(x):
            # the rows asked: the kernel's own rule in its rows, the fitted numbers held (they do not move with X)
            var reader = KernelRead(s.given[0], s.given[1], False, len(tree))
            if side == 0:
                var w = s.p.matmul(weights, s.p.transpose(still_dual))   # (n, m)
                to_asked = kernel_pull(s.p, tree, root, w, reader)
            else:
                var touch = kernel_guard(s.p, tree, root, reader)
                if touch >= 0:
                    flags.append(s.p.worst(touch))
        if side == 0:
            swap(s.p, r.backward)
            if to_asked >= 0:
                r.give(x, to_asked)
            if to_goal >= 0:
                r.give(first_in + 1, to_goal)
            r.pruned = True
            r.failed = String("a solve with the kernel matrix, or with the likelihood's second derivatives, failed")
            continue
        if to_goal >= 0:
            _ = implicit_clean(s, to_goal, flags)
        # the stated mean is the answer
        var told = s.p.reshape(s.answer, [n, t])
        var gap = s.p.abs(s.p.sub(answer, told))
        var sizes = s.p.abs(told)
        var wide_most = s.p.reshape(s.p.worst(sizes), [1, 1])
        var allowed = s.p.scale(s.p.add(sizes, wide_most), _LOOSE)
        var bound = s.p.add(allowed, s.p.number(allowed, _FLOOR))
        flags.append(s.p.worst(s.p.compare(RULE_GT, gap, bound)))
        swap(s.p, r.guard)
        var bad_answers = r.bad_answer(False)
        flags.append(r.guard.worst(bad_answers))
        var all = r.guard.join(flags, 0)
        r.refuse_if(all, String(PROCESS_FIT_WORDS))
        rule_prune(r.guard.p)
    return True
