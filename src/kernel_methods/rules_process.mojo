# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A GAUSSIAN PROCESS' MEAN THROUGH ITS FIT (lane w1106d, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part (f.c)):
GaussianProcessRegressor.predict of a process fitted, in the same graph, on tensors that require a gradient. The answer
moves with the training rows and targets twice: through the dual coefficients, and through the kernel's hyper-parameters,
which the fit set where the log marginal likelihood's gradient in them is 0. The second way is the implicit function
theorem of tsa/rules_series.mojo (its frame, its guard), and what it needs, the kernels' SECOND derivatives in
their hyper-parameters, no kernel of the library answers: they come from the deriver of autograd/function_rule_state.mojo
applied twice to the kernel STATED here as session operations.

With F the training rows (m, d), y the targets (m, t), normalized where normalize_y says (yn = (y - mean) / deviation, by
column), theta the logarithms of the kernel's numbers, K = k(F, F; theta) + alpha I, a = K^-1 yn, and X the rows asked:

    the answer        Y = k(X, F; theta) a, times the deviation plus the mean
    the fit's point   g(theta) = d LML / d theta = 1/2 sum_t a_t' (dK) a_t - t/2 tr(K^-1 dK) = 0
    g as a value      the deriver's gradient in theta of  1/2 sum_t a^' K a^ - t/2 sum(W^ * K),  a^ and W^ = K^-1 held
                      while that gradient is written and RELEASED after it, so that the second pass reads how a and
                      K^-1 move with theta and with the data (they are solves, a form the deriver has)
    to X, F, y        the frame's: the answer's own slopes, less (dg/d(F, y))' u with H u = (dY/dtheta)' G, H = dg/dtheta

THE KERNELS STATED (`_stated`): RBF (one length or one a column), RationalQuadratic, DotProduct, ConstantKernel,
WhiteKernel, and their sums and products. WHICH of their numbers the search moved is the fit's own record (lane w1106h:
kernel_methods/kernel_held.mojo, the rule's parameter "#held kernel_"): a number the caller fixed by its bounds is a
constant of the fit; one the search left on a bound (its own record, theta_at_bounds_) stays there for
every nearby data where the likelihood falls into the box from it, and is held; the implicit function theorem is taken
in the others, exactly (the Hessian's rows and columns of the held ones are the identity's). A default kernel, every
number fixed, has the dual coefficients' rule alone. Another kernel (Matern, ExpSineSquared, a power, a pairwise or a
fingerprint kernel) is not stated here: kernel_methods/rules_process_numbers.mojo, by the kernel's own hessian (w1120b).

optimizer=None: the fit moves no number, and the rule is the first way alone (the dual coefficients' solve).

THE GUARD (tsa/rules_series.mojo THE GUARD): the Newton decrement of the stated likelihood at the fitted numbers, the
Hessian's singular values, the stated mean against the answer, and finite values; a kernel matrix or targets that hold no
finite number are given to no solve.

IDENTITY: session operations and the library's own solve in one order, float32. THE COST: a recorded predict through such
a fit pays, when it is recorded, 2 k + 3 solves of the (m, m) kernel matrix for k numbers and the kernel's values a few
times; its backward the same. A predict of a process fitted on detached tensors keeps its rule in X
(kernel_methods/rules_kernels.mojo `member_process_rule`) and pays none of this. Everything here runs when the rule is
bound; the loops are over the kernel's objects and numbers. State: none. Unsafe memory operations: none."""
from checks.numerics import identical_log64
from autograd.function_rule_kit import RuleBuild, RuleCall, rule_mark, RULE_EQ, RULE_GT, RULE_LE
from kernel_methods.kernel_held import KERNEL_FIXED, KERNEL_FREE, KERNEL_ON_LOWER, KERNEL_ON_UPPER  # lane w1106h
from autograd.function_rule_state import RuleStatement, rule_pull
from autograd.function_rules_build import rule_prune
from autograd.member_rule_kit import member_kept, member_read
from kernel_methods.rules_kernels import KernelNode, kernel_tree_of
from autograd.function_rule_implicit import implicit_clean as _clean, implicit_hessian as _hessian, implicit_scaled as _scaled
from autograd.member_rules_series_kit import series_settled as _settled
from autograd.member_rules_series_kit import SeriesMade as _Series  # lane w1106h: moved to the kit

#: the stated mean and the answer may differ by this part of the answer's size
comptime _LOOSE = Float32(0.01)
comptime _FLOOR = Float32(1.0e-6)
#: the projected L-BFGS of gaussian_process/gp_optim_items.mojo stops where the likelihood falls by less than 2.2e-9 of
#: its size or its projected gradient is under 1e-5: in float32 that is where the likelihood no longer changes. A decrement
#: of this size is far past either
comptime _STOP = Float32(1.0e-3)

comptime PROCESS_FIT_WORDS = "the process' fit did not end where its log marginal likelihood's gradient in the kernel's numbers is 0 (a search stopped early, or a number on a bound from which the likelihood still rises into the box), or the likelihood's second derivatives are singular there, or the mean is not the one the stated kernel gives, or a value left float32's range: the implicit function theorem gives the fitted kernel no derivative"


def process_fit_serves(text: String) raises -> Bool:
    """Whether the kernel whose construction is `text` is one this module states (module note THE KERNELS STATED)."""
    var tree = List[KernelNode]()
    var root = kernel_tree_of(text, tree)
    return root >= 0 and _stated(tree)


def _stated(tree: List[KernelNode]) -> Bool:
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        ref name = tree[k].name
        if (name != "RBF" and name != "RationalQuadratic" and name != "DotProduct" and name != "ConstantKernel"
                and name != "WhiteKernel" and name != "Sum" and name != "Product"):
            return False
    return True


def _places(tree: List[KernelNode], mut first: List[Int], mut logs: List[Float64]) -> Bool:
    """By object of the tree, where its numbers begin in theta as this module lays it out (the length scales, then the
    other numbers, object after object), and into `logs` each number's logarithm; False where a number is not positive
    (it has no logarithm: no fitted kernel holds one)."""
    for k in range(len(tree)):  # small-loop(a kernel's objects)
        first.append(len(logs))
        for j in range(len(tree[k].lengths)):  # small-loop(the length scales: one, or one a column)
            if not (tree[k].lengths[j] > 0.0):
                return False
            logs.append(identical_log64(tree[k].lengths[j]))
        for j in range(len(tree[k].numbers)):  # small-loop(an object's other numbers: none or one)
            if not (tree[k].numbers[j] > 0.0):
                return False
            logs.append(identical_log64(tree[k].numbers[j]))
    return True


def _held_codes(call: RuleCall, tree: List[KernelNode], k: Int) raises -> List[Int]:
    """For each of the kernel's k numbers, in `_places`' order, how the fit left it (kernel_methods/kernel_held.mojo:
    free, on a bound, fixed), from the rule's parameter "#held kernel_": the same text shape as the kernel's own, parsed
    by the same parser, so the two trees stand object for object. Every number free where the state told nothing, or
    the two trees differ (the guard then judges every number as fitted)."""
    var codes = List[Int](length=k, fill=KERNEL_FREE)
    var text = call.text(String("#held kernel_"), String(""))
    if text.byte_length() == 0:
        return codes^
    var held = List[KernelNode]()
    if kernel_tree_of(text, held) < 0 or len(held) != len(tree):
        return codes^
    var found = List[Int]()
    for j in range(len(tree)):  # small-loop(a kernel's objects)
        if len(held[j].lengths) < len(tree[j].lengths) or len(held[j].numbers) < len(tree[j].numbers):
            return codes^
        for i in range(len(tree[j].lengths)):  # small-loop(the length scales: one, or one a column)
            found.append(Int(held[j].lengths[i]))
        for i in range(len(tree[j].numbers)):  # small-loop(an object's other numbers: none or one)
            found.append(Int(held[j].numbers[i]))
    if len(found) != k:
        return codes^
    return found^


def _square_distances(mut s: RuleStatement, u: Int, v: Int) raises -> Int:
    """|u_i - v_j|^2, (n, m): |u|^2 + |v|^2 - 2 u v', not below 0."""
    var uu = s.p.mul(u, u)
    var u2 = s.p.sum(uu, [1])
    var vv = s.p.mul(v, v)
    var v2 = s.p.sum(vv, [1])
    var across = s.p.transpose(v2)
    var turned = s.p.transpose(v)
    var cross = s.p.matmul(u, turned)
    var twice = s.p.scale(cross, Float32(2))
    var both = s.p.add(u2, across)
    var apart = s.p.sub(both, twice)
    var none = s.p.full([1, 1], Float32(0))
    return s.most_of(apart, none)


def _kernel(mut s: RuleStatement, tree: List[KernelNode], first: List[Int], at: Int, numbers: Int, a: Int, b: Int,
            itself: Bool) raises -> Int:
    """K(a, b) of object `at`, (n, m), as session operations of the rows and of `numbers`, the kernel's numbers (1, k) in
    this module's order. `itself`: b is a, the one case in which a white kernel has a diagonal. The formulas are
    scikit-learn's kernels' (gaussian_process/kernels.py), which the library's own kernels follow."""
    ref k = tree[at]
    var n = s.p.dim(a, 0)
    var m = s.p.dim(b, 0)
    if k.name == "Sum" or k.name == "Product":
        var one = _kernel(s, tree, first, k.inside[0], numbers, a, b, itself)
        var two = _kernel(s, tree, first, k.inside[1], numbers, a, b, itself)
        return s.p.add(one, two) if k.name == "Sum" else s.p.mul(one, two)
    if k.name == "ConstantKernel" or k.name == "WhiteKernel":
        var value = s.p.narrow(numbers, 1, first[at], 1)
        if k.name == "ConstantKernel":
            var ones = s.p.full([n, m], Float32(1))
            return s.p.mul(ones, value)
        if not itself:
            return s.p.full([n, m], Float32(0))
        var unit = s.p.pattern(n, RULE_EQ)
        return s.p.mul(unit, value)
    if k.name == "DotProduct":
        var sigma = s.p.narrow(numbers, 1, first[at], 1)
        var square = s.p.mul(sigma, sigma)
        var turned = s.p.transpose(b)
        var product = s.p.matmul(a, turned)
        return s.p.add(product, square)
    # RBF and RationalQuadratic: the rows over the length scales
    var count = len(k.lengths)
    var lengths = s.p.narrow(numbers, 1, first[at], count)
    var u = s.p.div(a, lengths)
    var v = s.p.div(b, lengths)
    var d2 = _square_distances(s, u, v)
    if k.name == "RBF":
        var half = s.p.scale(d2, Float32(-0.5))
        return s.exp(half)
    # (1 + d^2 / (2 alpha))^-alpha, as exp(-alpha log(1 + d^2 / (2 alpha)))
    var alpha = s.p.narrow(numbers, 1, first[at] + count, 1)
    var doubled = s.p.scale(alpha, Float32(2))
    var over = s.p.div(d2, doubled)
    var unity = s.p.full([1, 1], Float32(1))
    var base = s.p.add(over, unity)
    var logged = s.log(base)
    var times = s.p.mul(alpha, logged)
    var less = s.p.scale(times, Float32(-1))
    return s.exp(less)


def _solve(mut s: RuleStatement, a: Int, b: Int, dims: List[Int]) raises -> Int:
    """solve(a, b) as the deriver's own form (autograd/function_rule_state.mojo `_plain_solve`)."""
    var members = rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1)
    return s.p.call(String("linalg.solve"), [a, b], members, dims)


def process_fit_rule(call: RuleCall, mut r: RuleBuild, x: Int, state: Int) raises -> Bool:
    """The programs of GaussianProcessRegressor.predict through its fit into `r` (module note); False: no rule for this
    call. The node's inputs: the state, X, then the fit's X and y."""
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
    if root < 0 or not _stated(tree):
        return False
    for j in range(len(tree)):  # small-loop(a kernel's objects)
        if len(tree[j].lengths) > 1 and len(tree[j].lengths) != d:
            return False
    var first = List[Int]()
    var logs = List[Float64]()
    if not _places(tree, first, logs):
        return False
    var k = len(logs)
    # (optimizer=None: named, and no value; the default search moves every number that is not fixed by its bounds)
    # lane w1106h: WHICH NUMBERS THE SEARCH MOVED, by the fit's own record (the rule's parameter "#held kernel_",
    # kernel_methods/kernel_held.mojo): a number fixed by its bounds is a constant of the fit; one the search left on
    # a bound is held there where the likelihood falls into the box from it; the implicit function theorem is taken in
    # the others. A default kernel (every number fixed) has none, and its rule is the dual coefficients' alone
    var codes = _held_codes(call, tree, k)
    var searched = False
    var restricted = False
    for j in range(k):  # small-loop(the kernel's numbers)
        searched = searched or codes[j] != KERNEL_FIXED
        restricted = restricted or codes[j] != KERNEL_FREE
    var fitted = k > 0 and searched and not (call.named("optimizer") and call.at("optimizer") < 0)
    var normalized = call.truth("normalize_y", False)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, r, side, state, x, first_in)
        var flags = List[Int]()
        var asked = s.given[0]
        var rows = s.given[1]
        var goal = s.p.reshape(s.given[2], [m, t])
        # theta, the logarithms of the kernel's numbers as fitted, and the numbers themselves
        var theta = -1
        var numbers = -1
        if k > 0:
            var parts = List[Int]()
            for j in range(k):  # small-loop(the kernel's numbers)
                parts.append(s.p.full([1, 1], Float32(logs[j])))
            theta = s.p.join(parts, 1)
            numbers = s.exp(theta)
        var targets = goal
        var middle = -1
        var spread = -1
        if normalized:
            var total = s.p.sum(goal, [0])
            middle = s.p.scale(total, Float32(1.0 / Float64(m)))
            var off = s.p.sub(goal, middle)
            var squares = s.p.mul(off, off)
            var summed = s.p.sum(squares, [0])
            var variance = s.p.scale(summed, Float32(1.0 / Float64(m)))
            spread = s.p.sqrt(variance)
            targets = s.p.div(off, spread)
        var jitter = s.others[0]
        var unit = s.p.pattern(m, RULE_EQ)
        var ridge = s.p.mul(unit, jitter)
        var inner = _kernel(s, tree, first, root, numbers, rows, rows, True)
        var system = s.p.add(inner, ridge)
        var right = targets
        if side == 1:
            # (the guard hands a solve no value that is not finite, and the identity for a matrix that held one)
            var before = len(flags)
            system = _clean(s, system, flags)
            right = _clean(s, right, flags)
            var lost = s.p.add(flags[before], flags[before + 1])
            var flag = s.p.reshape(lost, [1, 1])
            system = s.p.pick(flag, unit, system)
        var dual = _solve(s, system, right, [m, t])
        var outer = _kernel(s, tree, first, root, numbers, asked, rows, False)
        var mean = s.p.matmul(outer, dual)
        if normalized:
            var scaled = s.p.mul(mean, spread)
            mean = s.p.add(scaled, middle)
        var answer = s.p.reshape(mean, [n, t])
        # g = d LML / d theta, by the deriver, with a and K^-1 held while it is written (module note)
        var one = s.p.full([1, 1], Float32(1))
        var slope = -1
        var hessian = -1   # by its own scale, `root_of` the roots of its diagonal, (k, 1) (the kit's `implicit_scaled`)
        var root_of = -1
        var keep = -1      # (1, k): 0.0 at a number the search did not move, 1.0 at the others (lane w1106h)
        var on_bound = -1  # (1, k): 1.0 at those numbers
        if fitted:
            var kept = len(s.held)
            var dual_held = s.hold(dual)
            var inverse = _solve(s, system, unit, [m, m])
            var inverse_held = s.hold(inverse)
            var image = s.p.matmul(system, dual_held)
            var each = s.p.mul(dual_held, image)
            var quad = s.total(each)
            var cells = s.p.mul(inverse_held, system)
            var trace = s.total(cells)
            var first_part = s.p.scale(quad, Float32(0.5))
            var second_part = s.p.scale(trace, Float32(0.5 * Float64(t)))
            var psi = s.p.sub(first_part, second_part)
            var value = s.p.reshape(psi, [1, 1])
            var by_fit: List[Int] = [theta]
            slope = rule_pull(s, value, one, by_fit)[0]
            while len(s.held) > kept:  # small-loop(the two values held above: released for the second pass)
                _ = s.held.pop()
            if slope < 0:
                return False
            if restricted:
                var fixed_cells = List[Int]()
                var mark_cells = List[Int]()
                for j in range(k):  # small-loop(the kernel's numbers)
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
                # slope there is not above 0, on its upper bound where it is not below 0)
                var inward = s.p.mul(slope, mark_row)
                var level = s.p.number(inward, Float32(0))
                var stays = s.p.compare(RULE_LE, inward, level)
                var marked = s.p.abs(mark_row)
                var held_now = s.p.mul(stays, marked)
                on_bound = s.p.add(fixed_row, held_now)
                var ones = s.p.full([1, k], Float32(1))
                keep = s.p.sub(ones, on_bound)
                slope = s.p.mul(slope, keep)
            hessian = _hessian(s, slope, theta, 1, k, on_bound, keep)
            if side == 1:
                var measure = _Series()
                measure.size = s.p.full([1, 1], Float32(m * t))
                measure.stop = _STOP
                hessian = _settled(s, hessian, slope, measure, 1, k, m, root_of, flags)
            else:
                hessian = _scaled(s, hessian, k, root_of)
        var g = s.p.reshape(s.g, [n, t])
        var both: List[Int] = [asked, rows, s.given[2]]
        if fitted:
            both.append(theta)
        var gave = rule_pull(s, answer, g, both)
        var to_asked = gave[0]
        var to_rows = gave[1]
        var to_goal = gave[2]
        if fitted and gave[3] >= 0:
            var across = gave[3]
            if keep >= 0:
                across = s.p.mul(across, keep)
            var column = s.p.reshape(across, [k, 1])
            if side == 1:
                column = _clean(s, column, flags)
            var measured = s.p.div(column, root_of)
            var answered = _solve(s, hessian, measured, [k, 1])
            var u = s.p.div(answered, root_of)
            var shaped = s.p.reshape(u, [1, k])
            var still = s.hold(shaped)
            var weighted = s.p.mul(still, slope)
            var along = s.p.sum(weighted, [1])
            var by_data: List[Int] = [rows, s.given[2]]
            var mixed = rule_pull(s, along, one, by_data)
            if mixed[0] >= 0:
                var less = s.p.scale(mixed[0], Float32(-1))
                to_rows = less if to_rows < 0 else s.p.add(to_rows, less)
            if mixed[1] >= 0:
                var less = s.p.scale(mixed[1], Float32(-1))
                to_goal = less if to_goal < 0 else s.p.add(to_goal, less)
        if side == 0:
            swap(s.p, r.backward)
            if to_asked >= 0:
                r.give(x, to_asked)
            if to_rows >= 0:
                r.give(first_in, to_rows)
            if to_goal >= 0:
                r.give(first_in + 1, to_goal)
            r.pruned = True
            r.failed = String("a solve with the kernel matrix, or with the likelihood's second derivatives, failed")
            continue
        if to_asked >= 0:
            _ = _clean(s, to_asked, flags)
        if to_rows >= 0:
            _ = _clean(s, to_rows, flags)
        if to_goal >= 0:
            _ = _clean(s, to_goal, flags)
        # the stated mean is the answer
        var told = s.p.reshape(s.answer, [n, t])
        var apart = s.p.sub(answer, told)
        var gap = s.p.abs(apart)
        var sizes = s.p.abs(told)
        var most = s.p.worst(sizes)
        var wide = s.p.reshape(most, [1, 1])
        var beside = s.p.add(sizes, wide)
        var allowed = s.p.scale(beside, _LOOSE)
        var least_gap = s.p.number(allowed, _FLOOR)
        var bound = s.p.add(allowed, least_gap)
        var differs = s.p.compare(RULE_GT, gap, bound)
        flags.append(s.p.worst(differs))
        swap(s.p, r.guard)
        var bad_answers = r.bad_answer(False)
        flags.append(r.guard.worst(bad_answers))
        var all = r.guard.join(flags, 0)
        r.refuse_if(all, String(PROCESS_FIT_WORDS))
        rule_prune(r.guard.p)
    return True


def _opened(call: RuleCall, mut r: RuleBuild, side: Int, state: Int, x: Int, first_in: Int) raises -> RuleStatement:
    """The statement of the backward (`side` 0) or of the guard (1): its arrays are the rows asked, the fit's rows and
    the fit's targets, in that order; `others[0]` is what the fit added to the kernel's diagonal (the state's
    alpha_used_), (1, 1)."""
    var keys: List[String] = [String("X"), String("@fit_X"), String("@fit_y")]
    var inputs: List[Int] = [x, first_in, first_in + 1]
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0, False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var s = RuleStatement(own, side)
    for j in range(3):  # small-loop(the statement's arrays)
        s.needs.append(r.wants(inputs[j]))
    if side == 0:
        for j in range(3):  # small-loop(as above)
            s.given.append(r.keep_input(inputs[j]))
        s.answer = r.keep_answer()
        var held = member_read(r.forward, call, state, String("alpha_used_"), [1, 1])
        s.others.append(member_kept(r, held))
        s.g = r.gradient()
        swap(s.p, r.backward)
        return s^
    for j in range(3):  # small-loop(as above)
        s.given.append(inputs[j])
    s.answer = r.n
    s.others.append(member_read(r.guard, call, state, String("alpha_used_"), [1, 1]))
    swap(s.p, r.guard)
    s.g = s.p.full(call.out_shape.dims(), Float32(1))
    return s^
