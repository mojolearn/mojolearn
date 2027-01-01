# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF mojolearn.tensor (lane w1362, 2026-12-31) inside a recorded program, each its function's own formula
(autograd/function_rule_state.mojo), with the rows of the family for the rule door.

  the products and the reconstructions   the function itself: axes, matrix products and elementwise ones
  hosvd, tucker, partial_tucker          the leading eigenvectors of S = W W': dU = V (F o V' dS U), F_ji = 1 / (l_i - l_j), 0 for the pair
                                         itself (`_leading`). hosvd: W is X's unfolding. The iterated ones: W is the unfolding of X times
                                         the other factors' transposes, which move too. That is linear, dU_n = rhs_n + sum_m T_nm dU_m, so
                                         (1 - T) dU = rhs at the point where the iteration stands still. The core is X times the factors
  tensor_train, tensor_train_matrix      a split is U of C and R = U' C, one after another
  tensor_ring                            the same from `mode` on and round; the first split's U has the ranks on both sides of its mode
  symmetric_parafac_power_iteration      a bordered system a component (`_symmetric`), each in the tensor the ones before it leave
  non_negative_tucker                    the implicit function theorem at the least squared error over what is not 0 (`_nonnegative`)
  parafac, non_negative_parafac(_hals)   g_n(A) = A_n (V_n + l2) - X_(n) Z_n = 0 for every factor: the Hessian of the squared error, its
                                         curvature term with the residual in it, solved for the change that dX asks for (the implicit
                                         function theorem). A component's size may move between its factors without a change of the tensor:
                                         those directions are added to the matrix, and the answer, unit columns and a weight, does not
                                         see them. A nonnegative factor's zeros stay zero. With mask, or parafac's sparse tensor, over the
                                         numbers that are fitted alone; with sparsity_coefficients `_penalized`
  parafac2                               (lane w1419) the implicit function theorem at the least of sum_i |X_i - P_i B diag(a_i) C'|^2 / 2
                                         over A, B and C, each P_i being the orthonormal columns nearest to Z_i = X_i C diag(a_i) B'
                                         (`_polar`). At that P_i the error's slope in P_i is across the orthonormal matrices, so the slope
                                         F in (A, B, C) with the P_i held, read at the P_i that move with the factors and the slices, IS
                                         the slope of the error the P_i are taken out of, for every (A, B, C); its derivative in them is
                                         the deriver's, a row a number (autograd/function_rule_implicit.mojo). What fits as well is taken
                                         away by three sums that are 0 at the answer: the columns of A, B and C of one length each (the
                                         sizes' freedom; parafac's sizes), and B with nothing below its diagonal (P_i Q' and Q B fit as
                                         P_i and B do). Z = P S with S symmetric gives dP = P W + (dZ - P P' dZ) S^-1, W S + S W =
                                         P' dZ - dZ' P: in S's eigenvectors V, W = V ((V' (P' dZ - dZ' P) V) / (l_i + l_j)) V'

REFUSED in words: two equal singular values, one of them kept (the vectors are then not determined); a fit that has not come to rest;
factors held fixed, and tucker's missing values; a system of an order past _MOST_SYSTEM, which the words name; slices that do not determine their
factors (one slice of more than one component; too few slices for the rank).
THE STEPS THEMSELVES (lane w1432): randomised_parafac, whose every sweep fits other drawn rows, and robust_pca, whose growing weight ends the
iteration at no equation of the tensor's own: the gradient is that of the steps made, by the functions randomised_parafac_vjp and
robust_pca_vjp (tensordec/unrolled.mojo), which make the fit again, a start by singular vectors of the tensor too (tensordec/leading_back.mojo).
CARE: once per node, output and set of shapes; the loops are over the modes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RULE_EQ, RULE_GE, RULE_GT, RULE_NE, rule_mark
from autograd.function_rule_implicit import implicit_clean, implicit_hessian, implicit_scaled, implicit_solve, implicit_unsolved
from autograd.function_rule_state import RuleStatement, rule_pull, stated_beside
from autograd.rule_door import RuleAsk, RuleMade
from autograd.rule_family import RuleFamily, rule_rows_of
from autograd.rule_text import rule_value_text

comptime TENSOR_FIRST = 22940
comptime _FOLDS = TENSOR_FIRST
comptime _MODE_DOT = TENSOR_FIRST + 1
comptime _LISTED = TENSOR_FIRST + 2
comptime _INNER = TENSOR_FIRST + 3
comptime _OUTER = TENSOR_FIRST + 4
comptime _MTTKRP = TENSOR_FIRST + 5
comptime _CP_TENSOR = TENSOR_FIRST + 6
comptime _TUCKER_TENSOR = TENSOR_FIRST + 7
comptime _TT_TENSOR = TENSOR_FIRST + 8
comptime _PARAFAC = TENSOR_FIRST + 9
comptime _TUCKER = TENSOR_FIRST + 10
comptime _TRAIN = TENSOR_FIRST + 11
comptime _SYMMETRIC = TENSOR_FIRST + 12
comptime _NONNEGATIVE = TENSOR_FIRST + 13
comptime _SLICES = TENSOR_FIRST + 14
#: the two written as programs (module note THE STEPS THEMSELVES)
comptime _SAMPLED = TENSOR_FIRST + 15
comptime _ROBUST = TENSOR_FIRST + 16
#: the largest order of a fit's own system (a matrix of 64 MiB), and of one the deriver writes a row a number: both are in `words`
comptime _MOST_SYSTEM = 4096
comptime _MOST_FREE = 64
#: the numbers of a model's change with its factors, which a fit of some of the tensor's numbers alone is differentiated by: 512 MiB
comptime _MOST_DESIGN = 1 << 27


# ---------------------------------------------------------------- axes and products


def _mode_of(call: RuleCall, name: String, default: Int, n: Int) -> Int:
    var mode = call.whole(name, default)
    return mode + n if mode < 0 else mode


def _count(dims: List[Int]) -> Int:
    var n = 1
    for k in range(len(dims)):  # small-loop(a tensor's axes)
        n *= dims[k]
    return n


def _front(mut s: RuleStatement, t: Int, mode: Int) raises -> Int:
    """Mode `mode`'s unfolding of t."""
    var order: List[Int] = [mode]
    for k in range(s.p.rank(t)):  # small-loop(the axes)
        if k != mode:
            order.append(k)
    var wide = s.p.dim(t, mode)
    var turned = s.p.permute(t, order)
    return s.p.reshape(turned, [wide, _count(s.p.dims(turned)) // wide])


def _back(mut s: RuleStatement, m: Int, dims: List[Int], mode: Int) raises -> Int:
    """The tensor of extents `dims` whose unfolding is m."""
    var turned: List[Int] = [dims[mode]]
    var order = List[Int]()
    var next = 1
    for k in range(len(dims)):  # small-loop(the axes)
        if k == mode:
            order.append(0)
        else:
            turned.append(dims[k])
            order.append(next)
            next += 1
    var folded = s.p.reshape(m, turned)
    return s.p.permute(folded, order)


def _along(mut s: RuleStatement, t: Int, mode: Int, m: Int, turned: Bool) raises -> Int:
    """t times the matrix m (J, I) along its mode, or (turned) times m' of an m (I, J)."""
    var dims = s.p.dims(t)
    var left = s.p.transpose(m) if turned else m
    var flat = _front(s, t, mode)
    var made = s.p.matmul(left, flat)
    dims[mode] = s.p.dim(left, 0)
    return _back(s, made, dims, mode)


def _along_all(mut s: RuleStatement, t: Int, factors: List[Int], modes: List[Int], skip: Int, other: Int, turned: Bool) raises -> Int:
    """t times every factor along its mode but those numbered `skip` and `other`."""
    var made = t
    for k in range(len(factors)):  # small-loop(the modes)
        if k != skip and k != other:
            made = _along(s, made, modes[k], factors[k], turned)
    return made


def _dotted(call: RuleCall, mut s: RuleStatement, t: Int, parts: List[Int], modes: List[Int], turned: Bool) raises -> Int:
    """mode_dot's and its kin's answer: matrices and vectors along their modes."""
    var made = t
    for k in range(len(parts)):  # small-loop(the matrices)
        if s.p.rank(parts[k]) == 1:
            var row = s.p.reshape(parts[k], [1, s.p.dim(parts[k], 0)])
            made = _along(s, made, modes[k], row, False)
        else:
            made = _along(s, made, modes[k], parts[k], turned)
    return s.p.reshape(made, call.out_shape.dims())


def _chained(mut s: RuleStatement, parts: List[Int]) raises -> Int:
    """The Khatri-Rao product of matrices of as many columns."""
    var t = parts[0]
    var rank = s.p.dim(t, 1)
    for k in range(1, len(parts)):  # small-loop(the matrices)
        var p = s.p.dim(t, 0)
        var wide = s.p.dim(parts[k], 0)
        var slow = s.p.reshape(t, [p, 1, rank])
        var fast = s.p.reshape(parts[k], [1, wide, rank])
        var each = s.p.mul(slow, fast)
        t = s.p.reshape(each, [p * wide, rank])
    return t


def _without(parts: List[Int], skip: Int) -> List[Int]:
    var left = List[Int]()
    for k in range(len(parts)):  # small-loop(the matrices)
        if k != skip:
            left.append(parts[k])
    return left^


def _products(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    if rule == _FOLDS:
        if call.name == "tensor.unfold":
            var x = s.arg(String("tensor"))
            if x < 0:
                return -1
            return _front(s, x, _mode_of(call, String("mode"), 0, s.p.rank(x)))
        var m = s.arg(String("unfolded_tensor"))
        if m < 0:
            return -1
        var dims = call.out_shape.dims()
        return _back(s, m, dims, _mode_of(call, String("mode"), 0, len(dims)))
    if rule == _MODE_DOT:
        var x = s.arg(String("tensor"))
        if x < 0:
            return -1
        var turned = call.truth(String("transpose"), False)
        var n = s.p.rank(x)
        if call.name == "tensor.mode_dot":
            var part = s.arg(String("matrix_or_vector"))
            if part < 0:
                return -1
            return _dotted(call, s, x, [part], [_mode_of(call, String("mode"), 0, n)], turned)
        var parts = s.items(String("matrix_or_vec_list"))
        var modes = call.whole_list(String("modes"))
        for k in range(len(parts)):  # small-loop(the matrices)
            if k >= len(modes):
                modes.append(k)
            elif modes[k] < 0:
                modes[k] += n
        if call.at(String("skip")) >= 0:
            var skip = _mode_of(call, String("skip"), 0, len(parts))
            modes = _without(modes, skip)
            var gone = s.total(s.p.scale(parts[skip], Float32(0)))  # (its gradient is 0, and is said to be)
            parts = _without(parts, skip)
            var made = _dotted(call, s, x, parts, modes, turned)
            return s.p.add(made, s.p.reshape(gone, List[Int](length=s.p.rank(made), fill=1)))
        return _dotted(call, s, x, parts, modes, turned)
    if rule == _INNER:
        var x = s.arg(String("tensor1"))
        var y = s.arg(String("tensor2"))
        if x < 0 or y < 0:
            return -1
        if call.at(String("n_modes")) < 0:
            return s.total(s.p.mul(x, y))
        var n = call.whole(String("n_modes"), 1)
        var middle = 1
        for k in range(n):  # small-loop(the modes)
            middle *= s.p.dim(y, k)
        var one = s.p.reshape(x, [_count(s.p.dims(x)) // middle, middle])
        var two = s.p.reshape(y, [middle, _count(s.p.dims(y)) // middle])
        return s.p.matmul(one, two)
    if rule == _OUTER:
        var parts = s.items(String("tensors"))
        var t = s.p.reshape(parts[0], [_count(s.p.dims(parts[0])), 1])
        for k in range(1, len(parts)):  # small-loop(the tensors)
            var row = s.p.reshape(parts[k], [1, _count(s.p.dims(parts[k]))])
            var made = s.p.matmul(t, row)
            t = s.p.reshape(made, [_count(s.p.dims(made)), 1])
        return t
    # kronecker and khatri_rao
    var parts = s.items(String("matrices"))
    var gone = -1
    if call.at(String("skip_matrix")) >= 0:
        var skip = _mode_of(call, String("skip_matrix"), 0, len(parts))
        gone = s.total(s.p.scale(parts[skip], Float32(0)))
        parts = _without(parts, skip)
    if call.truth(String("reverse"), False):
        parts.reverse()
    var made = parts[0]
    if call.name == "tensor.kronecker":
        for k in range(1, len(parts)):  # small-loop(the matrices)
            var rows = s.p.dim(made, 0)
            var cols = s.p.dim(made, 1)
            var m = s.p.dim(parts[k], 0)
            var n = s.p.dim(parts[k], 1)
            var slow = s.p.reshape(made, [rows, 1, cols, 1])
            var fast = s.p.reshape(parts[k], [1, m, 1, n])
            var each = s.p.mul(slow, fast)
            made = s.p.reshape(each, [rows * m, cols * n])
    else:
        var w = s.arg(String("weights"))
        if w >= 0:
            parts[0] = s.p.mul(parts[0], s.p.reshape(w, [1, s.p.dim(w, 0)]))
        made = _chained(s, parts)
        var mask = s.arg(String("mask"))
        if mask >= 0:
            made = s.p.mul(made, s.p.reshape(mask, [s.p.dim(made, 0), 1]))
    if gone >= 0:
        made = s.p.add(made, s.p.reshape(gone, [1, 1]))
    return made


# ---------------------------------------------------------------- the tensor of a decomposition


def _rebuilt(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
    var parts = s.items(String("factors"))
    if len(parts) < 1:
        return -1
    if rule == _TUCKER_TENSOR:
        var core = s.arg(String("core"))
        if core < 0:
            return -1
        var modes = List[Int]()
        for k in range(len(parts)):  # small-loop(the modes)
            modes.append(k)
        var gone = -1
        if call.at(String("skip_factor")) >= 0:
            var skip = _mode_of(call, String("skip_factor"), 0, len(parts))
            gone = s.total(s.p.scale(parts[skip], Float32(0)))
            parts = _without(parts, skip)
            modes = _without(modes, skip)
        var made = _along_all(s, core, parts, modes, -1, -1, call.truth(String("transpose_factors"), False))
        if gone >= 0:
            made = s.p.add(made, s.p.reshape(gone, List[Int](length=s.p.rank(made), fill=1)))
        return made
    if rule == _TT_TENSOR:
        return _train_whole(call, s, parts)
    var w = s.arg(String("weights"))
    var rank = s.p.dim(parts[0], 1)
    if rule == _MTTKRP:
        var x = s.arg(String("tensor"))
        if x < 0:
            return -1
        var mode = _mode_of(call, String("mode"), 0, s.p.rank(x))
        var unfolded = _front(s, x, mode)
        var made = s.p.matmul(unfolded, _chained(s, _without(parts, mode)))
        if w >= 0:
            made = s.p.mul(made, s.p.reshape(w, [1, rank]))
        # (the mode's own factor is not read: its gradient is 0, and is said to be)
        var still = s.total(s.p.scale(parts[mode], Float32(0)))
        return s.p.add(made, s.p.reshape(still, [1, 1]))
    if w >= 0:
        parts[0] = s.p.mul(parts[0], s.p.reshape(w, [1, rank]))
    var made: Int
    if len(parts) == 1:
        made = s.p.sum(parts[0], [1])
    else:
        var rest = List[Int]()
        for k in range(1, len(parts)):  # small-loop(the modes)
            rest.append(parts[k])
        made = s.p.matmul(parts[0], s.p.transpose(_chained(s, rest)))
    made = s.p.reshape(made, call.out_shape.dims())
    var mask = s.arg(String("mask"))
    if mask >= 0:
        made = s.p.mul(made, mask)
    return made


def _train_whole(call: RuleCall, mut s: RuleStatement, cores: List[Int]) raises -> Int:
    var n = len(cores)
    var axes = s.p.rank(cores[0])
    var r0 = s.p.dim(cores[0], 0)
    var t = s.p.reshape(cores[0], [_count(s.p.dims(cores[0])) // s.p.dim(cores[0], axes - 1), s.p.dim(cores[0], axes - 1)])
    for k in range(1, n):  # small-loop(the modes)
        var r = s.p.dim(cores[k], 0)
        var last = s.p.dim(cores[k], axes - 1)
        var wide = s.p.reshape(cores[k], [r, _count(s.p.dims(cores[k])) // r])
        var made = s.p.matmul(t, wide)
        t = s.p.reshape(made, [_count(s.p.dims(made)) // last, last])
    if r0 > 1:
        # the trace over the ring's ends
        var middle = s.p.dim(t, 0) // r0
        var ends = s.p.reshape(t, [r0, middle, r0])
        var eye = s.p.reshape(s.p.pattern(r0, RULE_EQ), [r0, 1, r0])
        t = s.p.sum(s.p.mul(ends, eye), [0, 2])
    if axes == 3:
        return t
    var dims = List[Int]()
    var order = List[Int]()
    for k in range(n):  # small-loop(the cores)
        dims.append(s.p.dim(cores[k], 1))
        dims.append(s.p.dim(cores[k], 2))
        order.append(2 * k)
    for k in range(n):  # small-loop(the cores)
        order.append(2 * k + 1)
    return s.p.permute(s.p.reshape(t, dims), order)


# ---------------------------------------------------------------- leading singular vectors


def _answers_of(name: String) -> Int:
    """How many outputs a fit's schema names, which the numbers of a list's parts are counted by (`_item_of`): hosvd makes no sweeps and has no
    errors; parafac has its sparse_component behind them (lane w1436)."""
    if name == "tensor.hosvd":
        return 2
    return 4 if name == "tensor.parafac" else 3


def _item_of(call: RuleCall) -> Int:
    """Which factor of a fit the output asked for is: part j of output 1 of n is number 1 + n (j + 1) (autograd/function_node.mojo THE
    NUMBERS)."""
    return (call.output - 1) // _answers_of(call.name) - 1


struct _Turn(Copyable, Movable):
    """`_leading`'s answer: U with its derivative, all eigenvectors V (I, I), F (I, k)."""
    var live: Int
    var v: Int
    var f: Int

    def __init__(out self, live: Int, v: Int, f: Int):
        self.live = live
        self.v = v
        self.f = f


def _leading(mut s: RuleStatement, w: Int, u: Int) raises -> _Turn:
    """The k leading left singular vectors of w (I, ..), known to be u (I, k), a number, with their derivative in w (module note)."""
    var wide = s.p.dim(u, 0)
    var k = s.p.dim(u, 1)
    var square = s.p.matmul(w, s.p.transpose(w))
    var still = s.hold(square)
    var values = s.p.call(String("linalg.eigh"), [still], rule_mark(String("a"), 0), [wide])
    var v = s.p.output(values, 1, [wide, wide])
    var falling = s.p.flip(values, [0])
    var top = s.p.reshape(s.p.narrow(falling, 0, 0, k), [1, k])
    var own = s.p.narrow(s.p.flip(s.p.pattern(wide, RULE_EQ), [1]), 1, 0, k)  # 1 where eigenvector j is u's column i
    var apart = s.p.sub(top, s.p.reshape(values, [wide, 1]))
    var divisor = s.p.add(apart, own)
    var f = s.p.div(s.p.sub(s.p.number(own, Float32(1)), own), divisor)
    # refused where two are equal, one of them kept, or a kept one is 0
    var gaps = s.p.add(apart, s.p.mul(own, top))
    var most = s.p.reshape(s.p.worst(values), [1, 1])
    var near = s.formula(String("le(abs(d),0.00001*m)"), [String("d"), String("m")], [gaps, most])
    s.refuse(near, String("two singular values of an unfolding are equal, or a kept one is 0: its singular vectors are not determined"))
    var met = s.p.sub(s.p.abs(s.p.matmul(s.p.transpose(v), u)), own)
    var away = s.formula(String("1-le(abs(d),0.01)"), [String("d")], [met])
    s.refuse(away, String("the factors have not come to rest: take more sweeps (n_iter_max) or a smaller tol"))
    var step = s.p.sub(square, still)
    var seen = s.p.matmul(s.p.transpose(v), s.p.matmul(step, u))
    var moved = s.p.matmul(v, s.p.mul(f, seen))
    return _Turn(s.p.add(u, moved), v, f)


def _tucker(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("tensor"))
    if x < 0 or call.array(String("mask")) >= 0 or len(call.whole_list(String("fixed_factors"))) > 0:
        return -1
    var n = s.p.rank(x)
    var modes = call.whole_list(String("modes"))
    for k in range(len(modes)):  # small-loop(the modes)
        if modes[k] < 0:
            modes[k] += n
    if len(modes) == 0:
        for k in range(n):  # small-loop(the modes)
            modes.append(k)
    var count = len(modes)
    if len(s.others) != count:
        return -1
    var u = s.others.copy()
    var iterated = call.name != "tensor.hosvd" and call.whole(String("n_iter_max"), 100) > 0 and count > 1
    var size = 0
    for k in range(count):  # small-loop(the modes)
        size += _count(s.p.dims(u[k]))
    if iterated and size > _MOST_SYSTEM:
        return -1
    var live = List[Int]()
    var turns = List[_Turn]()
    for k in range(count):  # small-loop(the modes)
        var source = _along_all(s, x, u, modes, k, -1, True) if iterated else x
        var turn = _leading(s, _front(s, source, modes[k]), u[k])
        live.append(turn.live)
        turns.append(turn^)
    if iterated:
        _at_rest(s, s.hold(x), u, modes, turns, live)
    if call.output == 0:
        return _along_all(s, x, live, modes, -1, -1, True)
    var item = _item_of(call)
    return live[item] if item >= 0 and item < count else -1


def _at_rest(mut s: RuleStatement, x: Int, u: List[Int], modes: List[Int], turns: List[_Turn], mut live: List[Int]) raises:
    """The factors' changes where each is found from the others': (1 - T) dU = rhs (module note). `live` holds U + rhs, and then U + dU."""
    var count = len(u)
    var size = 0
    var starts = List[Int]()
    for k in range(count):  # small-loop(the modes)
        starts.append(size)
        size += s.p.dim(u[k], 0) * s.p.dim(u[k], 1)
    var rows = List[Int]()
    var right = List[Int]()
    for n in range(count):  # small-loop(the modes)
        var wide = s.p.dim(u[n], 0)
        var kept = s.p.dim(u[n], 1)
        right.append(s.p.reshape(s.p.sub(live[n], u[n]), [wide * kept, 1]))
        var blocks = List[Int]()
        for m in range(count):  # small-loop(the modes)
            var across = s.p.dim(u[m], 0)
            var columns = s.p.dim(u[m], 1)
            if m == n:
                blocks.append(s.p.full([wide * kept, across * columns], Float32(0)))
                continue
            # Z: x times the transposes of every factor but these two; V'Z, U'Z, V'W and the core C
            var z = _along_all(s, x, u, modes, n, m, True)
            var vz = _along(s, z, modes[n], turns[n].v, True)
            var uz = _along(s, z, modes[n], u[n], True)
            var vw = _along(s, vz, modes[m], u[m], True)
            var c = _along(s, uz, modes[m], u[m], True)
            # dW W' U and W dW' U, by the places (j, i, b, c) of V' .. U and dU_m
            var one = s.p.matmul(_paired(s, vz, modes[n], modes[m]), s.p.transpose(_paired(s, c, modes[n], modes[m])))
            var first = s.p.permute(s.p.reshape(one, [wide, across, kept, columns]), [0, 2, 1, 3])
            var two = s.p.matmul(_paired(s, vw, modes[n], modes[m]), s.p.transpose(_paired(s, uz, modes[n], modes[m])))
            var second = s.p.permute(s.p.reshape(two, [wide, columns, kept, across]), [0, 2, 3, 1])
            var both = s.p.mul(s.p.add(first, second), s.p.reshape(turns[n].f, [wide, kept, 1, 1]))
            var turned = s.p.matmul(turns[n].v, s.p.reshape(both, [wide, kept * across * columns]))
            blocks.append(s.p.reshape(turned, [wide * kept, across * columns]))
        rows.append(s.p.join(blocks, 1))
    var system = s.hold(s.p.sub(s.p.pattern(size, RULE_EQ), s.p.join(rows, 0)))
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [system, s.p.join(right, 0)], [size, 1])
    for n in range(count):  # small-loop(the modes)
        var part = s.p.narrow(solved, 0, starts[n], s.p.dim(u[n], 0) * s.p.dim(u[n], 1))
        live[n] = s.p.add(u[n], s.p.reshape(part, s.p.dims(u[n])))


def _paired(mut s: RuleStatement, t: Int, n: Int, m: Int) raises -> Int:
    """t with its modes n and m in front, those two as the rows of a matrix."""
    var order: List[Int] = [n, m]
    for k in range(s.p.rank(t)):  # small-loop(the axes)
        if k != n and k != m:
            order.append(k)
    var rows = s.p.dim(t, n) * s.p.dim(t, m)
    var turned = s.p.permute(t, order)
    return s.p.reshape(turned, [rows, _count(s.p.dims(turned)) // rows])


def _first_mode(call: RuleCall, n: Int) -> Int:
    """The mode that is split first: a ring's `mode`; of a train 0."""
    return _mode_of(call, String("mode"), 0, n) if call.name == "tensor.tensor_ring" else 0


def _taken(name: String) -> String:
    """The argument that holds a decomposition's tensor: TensorLy's name, `input_tensor` in tensor_train and tensor_ring alone."""
    return String("input_tensor") if name == "tensor.tensor_train" or name == "tensor.tensor_ring" else String("tensor")


def _splits(call: RuleCall) raises -> List[List[Int]]:
    """The shape of every core of a train or a ring, in the order they are split: (r, I, r'), or (r, I, J, r') of a matrix' one."""
    var x = call.array(_taken(call.name))
    var made = List[List[Int]]()
    if x < 0:
        return made^
    var dims = call.in_shapes[x].dims()
    var paired = call.name == "tensor.tensor_train_matrix"
    var ring = call.name == "tensor.tensor_ring"
    var n = len(dims) // 2 if paired else len(dims)
    var ranks = call.whole_list(String("rank"))
    if len(ranks) != 1 and len(ranks) != n + 1:
        return made^
    var turn = _first_mode(call, n)
    var end = 1
    var left = _count(dims)
    var r = 1
    if ring:
        # the first split makes both ranks beside its mode, and the one in front goes round behind the last core
        end = ranks[0] if len(ranks) == 1 else ranks[turn]
        r = ranks[0] if len(ranks) == 1 else ranks[turn + 1]
        made.append([end, dims[turn], r])
        left = end * r * (left // dims[turn])
    for k in range(len(made), n):  # small-loop(the modes)
        var at = (turn + k) % n
        var own = dims[at] * dims[n + at] if paired else dims[at]
        var next = end
        if k < n - 1:
            next = min(ranks[0] if len(ranks) == 1 else ranks[at + 1], min(r * own, left // (r * own)))
        var shape: List[Int] = [r, dims[at]]
        if paired:
            shape.append(dims[n + at])
        shape.append(next)
        made.append(shape^)
        left = next * (left // (r * own))
        r = next
    return made^


def _train(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var shapes = _splits(call)
    var x = s.arg(_taken(call.name))
    var n = len(shapes)
    if x < 0 or call.output < 1 or call.output > n:
        return -1
    var turn = _first_mode(call, n)
    var item = (call.output - 1 - turn + n) % n  # (the one output's part j is number j + 1)
    if len(s.others) != min(item + 1, n - 1):
        return -1
    if call.name != "tensor.tensor_train":
        var order = List[Int]()
        for k in range(n):  # small-loop(the cores)
            order.append((turn + k) % n)
            if call.name == "tensor.tensor_train_matrix":
                order.append(n + k)
        x = s.p.permute(x, order)
    var left = s.p.line(x)
    var first = 0
    if call.name == "tensor.tensor_ring":
        # U (I, r0 r1) is the core with its mode in front; R (r0 r1, rest) goes on as (r1, rest, r0)
        first = 1
        var front = shapes[0][0]
        var wide = shapes[0][1]
        var behind = shapes[0][2]
        var rest = s.p.dim(left, 0) // wide
        var c = s.p.reshape(left, [wide, rest])
        var u = s.p.reshape(s.p.permute(s.others[0], [1, 0, 2]), [wide, front * behind])
        var split = _leading(s, c, u)
        if item == 0:
            return s.p.permute(s.p.reshape(split.live, [wide, front, behind]), [1, 0, 2])
        var r = s.p.reshape(s.p.matmul(s.p.transpose(split.live), c), [front, behind, rest])
        left = s.p.line(s.p.permute(r, [1, 2, 0]))
    for k in range(first, item + 1):  # small-loop(the modes up to the core asked for)
        ref shape = shapes[k]
        var next = shape[len(shape) - 1]
        var rows = _count(shape) // next
        var c = s.p.reshape(left, [rows, _count(s.p.dims(left)) // rows])
        if k == len(shapes) - 1:
            return c
        var u = s.p.reshape(s.others[k], [rows, next])
        var turn = _leading(s, c, u)
        if k == item:
            return turn.live
        left = s.p.matmul(s.p.transpose(turn.live), c)
    return -1


# ---------------------------------------------------------------- the canonical polyadic decomposition


def _against(mut s: RuleStatement, t: Int, factor: Int, axis: Int) raises -> Int:
    """t (I_1, .., I_N, R or 1) summed over `axis` against the factor, component by component; the axis stays, of extent 1."""
    var dims = List[Int](length=s.p.rank(t), fill=1)
    dims[axis] = s.p.dim(factor, 0)
    dims[len(dims) - 1] = s.p.dim(factor, 1)
    var line = s.p.reshape(factor, dims)
    return s.p.sum(s.p.mul(t, line), [axis])


def _whole(mut s: RuleStatement, factors: List[Int], dims: List[Int]) raises -> Int:
    var rest = List[Int]()
    for k in range(1, len(factors)):  # small-loop(the modes)
        rest.append(factors[k])
    return s.p.reshape(s.p.matmul(factors[0], s.p.transpose(_chained(s, rest))), dims)


def _numbers_of(call: RuleCall, name: String, count: Int) -> List[Float64]:
    """A setting that is a number a mode, or one for all of them; none: not given, or another count."""
    var found = List[Float64]()
    var at = call.at(name)
    if at < 0:
        return found^
    ref value = call.values[at]
    for k in range(count):  # small-loop(the modes)
        if len(value.numbers) == 0:
            found.append(Float64(value.number))
        elif len(value.numbers) == 1 or len(value.numbers) == count:
            found.append(Float64(value.numbers[k if len(value.numbers) == count else 0]))
    return found^


def _signless(call: RuleCall, count: Int, default: Bool) -> List[Bool]:
    """By mode whether nn_modes holds its factor nowhere negative; `default` where it is not given, or is the word 'all'."""
    var name = String("nn_modes")
    if call.at(name) < 0 or call.is_text(name):
        return List[Bool](length=count, fill=default)
    var found = List[Bool](length=count, fill=False)
    var named = call.whole_list(name)
    for k in range(len(named)):  # small-loop(the modes named)
        var mode = named[k] if named[k] >= 0 else named[k] + count
        if mode >= 0 and mode < count:
            found[mode] = True
    return found^


def _standing(mut s: RuleStatement, factors: List[Int], signless: List[Bool]) raises -> Int:
    """One line over every factor's numbers: 1 where one may move, 0 at a zero of a factor that is nowhere negative, which stays."""
    var flat = List[Int]()
    for k in range(len(factors)):  # small-loop(the modes)
        var line = s.p.line(factors[k])
        flat.append(s.p.compare(RULE_GT, line, s.p.number(line, Float32(0))) if signless[k] else s.p.number(line, Float32(1)))
    return s.p.join(flat, 0)


def _design(mut s: RuleStatement, a: List[Int], dims: List[Int], rank: Int) raises -> Int:
    """The change of every number of the model with every number of every factor, (numbers, size): column (i, r) of mode n holds the product of the other
    factors' columns r where index n is i."""
    var wide = len(dims)
    var all = _count(dims)
    var columns = List[Int]()
    for n in range(wide):  # small-loop(the modes)
        var product = -1
        for k in range(wide):  # small-loop(the modes)
            if k == n:
                continue
            var shape = List[Int](length=wide + 2, fill=1)
            shape[k] = dims[k]
            shape[wide + 1] = rank
            var part = s.p.reshape(a[k], shape)
            product = part if product < 0 else s.p.mul(product, part)
        var placed = List[Int](length=wide + 2, fill=1)
        placed[n] = dims[n]
        placed[wide] = dims[n]
        var own = s.p.mul(product, s.p.reshape(s.p.pattern(dims[n], RULE_EQ), placed))
        columns.append(s.p.reshape(own, [all, dims[n] * rank]))
    return s.p.join(columns, 1)


def _turned_rest(mut s: RuleStatement, rest: Int, a: List[Int], dims: List[Int], rank: Int, n: Int, m: Int) raises -> Int:
    """By the places (i, s, j, r) of modes n and m: the residual summed against the other factors where r is s, else 0."""
    var left = rest
    for k in range(len(a)):  # small-loop(the modes)
        if k != n and k != m:
            left = _against(s, left, a[k], k)
    if len(a) == 2:
        left = s.p.mul(left, s.p.full([1, 1, rank], Float32(1)))
    var small = s.p.reshape(left, [dims[min(n, m)], dims[max(n, m)], rank])
    var placed = s.p.permute(small, [0, 2, 1]) if n < m else s.p.permute(small, [1, 2, 0])
    return s.p.mul(s.p.reshape(placed, [dims[n], rank, dims[m], 1]), s.p.reshape(s.p.pattern(rank, RULE_EQ), [1, rank, 1, rank]))


def _penalized(call: RuleCall, mut s: RuleStatement, x: Int, penalties: List[Float64], signless: List[Bool]) raises -> Int:
    """non_negative_parafac_hals with sparsity_coefficients l. Each factor is found beside the others' UNIT columns U, with the components' sizes in it: with
    B_n that factor, M_n the tensor summed against the others' columns and V_n the product of their Gram matrices, the fit rests where

        M_n(U) - B_n V_n(U) - l_n = 0 over what is not 0 of a nonnegative B_n,      U_n = B_n / |B_n|,

    for every n: the B_n have one length each, not one for all, since a penalty takes its own share; the answer's sizes are those of the last mode, the
    last one found. The lengths of the others follow from their own equations, summed against U_n: (the product of all Gram matrices) w_n = sum U_n o (M_n - l_n).
    Nothing of a component's size is free here. dU_n is dB_n across U_n, over its length."""
    var dims = s.p.dims(x)
    var count = len(dims)
    var rank = s.p.dim(s.others[1], 1)
    var size = 0
    var starts = List[Int]()
    var u = List[Int]()
    var grams = List[Int]()
    var empty = List[Int]()
    for k in range(count):  # small-loop(the modes)
        var factor = s.p.reshape(s.others[k + 1], [dims[k], rank])
        var long = s.p.sqrt(s.p.sum(s.p.mul(factor, factor), [0]))
        empty.append(s.p.worst(s.p.compare(RULE_EQ, long, s.p.number(long, Float32(0)))))
        u.append(s.hold(s.p.div(factor, long)))
        grams.append(s.p.matmul(s.p.transpose(u[k]), u[k]))
        starts.append(size)
        size += dims[k] * rank
    if size > _MOST_SYSTEM:
        return -1
    s.refuse(s.p.join(empty, 0), String("a component has come to 0 under sparsity_coefficients, and its columns have no direction: take a smaller rank"))
    var deep = dims.copy()
    deep.append(1)
    var still = s.hold(x)
    var step = s.p.reshape(s.p.sub(x, still), deep)
    var whole = s.p.reshape(still, deep)
    var every = s.hold(_gammas(s, grams, -1, -1, rank))
    var b = List[Int]()
    var long = List[Int]()
    var right = List[Int]()
    var slopes = List[Int]()
    for n in range(count):  # small-loop(the modes)
        var seen = whole
        var asked = step
        for k in range(count):  # small-loop(the modes)
            if k != n:
                seen = _against(s, seen, u[k], k)
                asked = _against(s, asked, u[k], k)
        right.append(s.p.reshape(asked, [dims[n] * rank, 1]))
        var less = s.p.reshape(seen, [dims[n], rank])
        less = s.p.sub(less, s.p.number(less, Float32(penalties[n])))
        var sums = s.p.transpose(s.p.sum(s.p.mul(u[n], less), [0]))
        var sizes = s.hold(s.call(String("linalg.solve"), [String("a"), String("b")], [every, s.hold(sums)], [rank, 1]))
        long.append(s.p.transpose(sizes))
        b.append(s.hold(s.p.mul(u[n], long[n])))
        slopes.append(s.p.line(s.p.sub(less, s.p.matmul(b[n], _gammas(s, grams, n, -1, rank)))))
    var rows = List[Int]()
    for n in range(count):  # small-loop(the modes)
        var beside = u.copy()
        beside[n] = b[n]
        var rest = s.hold(s.p.reshape(s.p.sub(still, _whole(s, beside, dims)), deep))
        var blocks = List[Int]()
        for m in range(count):  # small-loop(the modes)
            if m == n:
                var v = _gammas(s, grams, n, -1, rank)
                var each = s.p.mul(s.p.reshape(s.p.pattern(dims[n], RULE_EQ), [dims[n], 1, dims[n], 1]), s.p.reshape(v, [1, rank, 1, rank]))
                blocks.append(s.p.reshape(each, [dims[n] * rank, dims[n] * rank]))
                continue
            # by the places (i, s, j, r), in U_m: B_n[i, r] G[r, s] U_m[j, s], less the residual's part; then across U_m, over B_m's lengths
            var g = _gammas(s, grams, n, m, rank)
            var one = s.p.mul(s.p.reshape(b[n], [dims[n], 1, 1, rank]), s.p.reshape(s.p.transpose(u[m]), [1, rank, dims[m], 1]))
            one = s.p.mul(one, s.p.reshape(s.p.transpose(g), [1, rank, 1, rank]))
            one = s.p.sub(one, _turned_rest(s, rest, u, dims, rank, n, m))
            var own = s.p.reshape(u[m], [1, 1, dims[m], rank])
            var along = s.p.sum(s.p.mul(one, own), [2])
            one = s.p.div(s.p.sub(one, s.p.mul(along, own)), s.p.reshape(long[m], [1, 1, 1, rank]))
            blocks.append(s.p.reshape(one, [dims[n] * rank, dims[m] * rank]))
        rows.append(s.p.join(blocks, 1))
    var on = _standing(s, b, signless)
    var column = s.p.reshape(on, [size, 1])
    var system = s.p.mul(s.p.mul(s.p.join(rows, 0), column), s.p.reshape(on, [1, size]))
    system = s.p.add(system, s.p.mul(s.p.pattern(size, RULE_EQ), s.p.sub(s.p.number(column, Float32(1)), column)))
    var slack = s.p.worst(s.p.abs(s.p.mul(s.p.join(slopes, 0), on)))
    var line = s.p.line(still)
    var reach = s.p.sqrt(s.p.sum(s.p.mul(line, line), [0]))
    s.refuse(s.formula(String("1-le(abs(d),0.002*m)"), [String("d"), String("m")], [slack, reach]),
             String("the sweeps have not come to rest: take more of them (n_iter_max) or a smaller tol"))
    var goal = s.p.mul(s.p.join(right, 0), column)
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(system), goal], [size, 1])
    var item = 0 if call.output == 0 else _item_of(call)
    if item < 0 or item >= count:
        return -1
    var last = s.p.add(b[count - 1], s.p.reshape(s.p.narrow(solved, 0, starts[count - 1], dims[count - 1] * rank), [dims[count - 1], rank]))
    var weight = s.p.sqrt(s.p.sum(s.p.mul(last, last), [0]))
    if call.output == 0:
        return s.p.reshape(weight, [rank])
    var moved = s.p.add(b[item], s.p.reshape(s.p.narrow(solved, 0, starts[item], dims[item] * rank), [dims[item], rank]))
    var unit = s.p.div(moved, s.p.sqrt(s.p.sum(s.p.mul(moved, moved), [0])))
    if call.truth(String("normalize_factors"), False):
        return unit
    return s.p.mul(unit, s.p.power(weight, Float32(1.0 / Float64(count))))


def _parafac(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("tensor"))
    var parted = call.name == "tensor.parafac" and call.at(String("sparsity")) >= 0  # (the sparse tensor is the last of the outputs read)
    var count = len(s.others) - (2 if parted else 1)
    if x < 0 or count < 2 or count > 7 or call.output == 2 or (call.output == 3 and not parted) or len(call.whole_list(String("fixed_modes"))) > 0:
        return -1
    var mask = s.arg(String("mask"))
    if mask < 0 and call.at(String("mask")) >= 0:
        return -1  # (written into the call, where no backward finds it)
    var partly = parted or mask >= 0  # a fit of some of the tensor's numbers alone
    if partly and count > 6:
        return -1
    if call.output == 0 and not call.truth(String("normalize_factors"), False):
        return stated_beside(s, s.hold(s.answer))  # (ones, whatever the tensor is)
    var dims = s.p.dims(x)
    var rank = s.p.dim(s.others[1], 1)
    var l2 = Float32(call.real(String("l2_reg"), 0.0))
    var nonnegative = call.name != "tensor.parafac"
    var signless = _signless(call, count, nonnegative)
    if call.at(String("sparsity_coefficients")) >= 0:
        var penalties = _numbers_of(call, String("sparsity_coefficients"), count)
        if len(penalties) != count:
            return -1
        var some = False
        for k in range(count):  # small-loop(the modes)
            if not signless[k]:
                penalties[k] = 0.0  # (a factor found by plain least squares has none)
            some = some or penalties[k] != 0.0
        if some:
            return _penalized(call, s, x, penalties, signless)
    # every factor with the N-th part of its component's size, the point where the gradients g_n are 0
    var share = s.hold(s.p.power(s.p.reshape(s.others[0], [1, rank]), Float32(1.0 / Float64(count))))
    var a = List[Int]()
    var size = 0
    var starts = List[Int]()
    for k in range(count):  # small-loop(the modes)
        a.append(s.hold(s.p.mul(s.others[k + 1], share)))
        starts.append(size)
        size += dims[k] * rank
    if size > _MOST_SYSTEM or (partly and size > _MOST_DESIGN // _count(dims)):
        return -1
    var deep = dims.copy()
    deep.append(1)
    var still = s.hold(x)
    var step = s.p.reshape(s.p.sub(x, still), deep)
    var rest = s.hold(s.p.reshape(s.p.sub(still, _whole(s, a, dims)), deep))
    # THE NUMBERS FITTED, 1, and the others, 0: one that mask says is missing is filled from the model, and one the sparse tensor holds is the model and it
    # together, so at rest neither pulls at a factor. Of such a fit V_n is another matrix for every row: J' J of the numbers fitted
    var gauss = -1
    if partly:
        var fitted = s.p.full(deep, Float32(1))
        if mask >= 0:
            fitted = s.p.reshape(s.hold(mask), deep)
        if parted:
            var beside = s.p.reshape(s.hold(s.others[count + 1]), deep)
            fitted = s.p.mul(fitted, s.p.compare(RULE_EQ, beside, s.p.number(beside, Float32(0))))
        fitted = s.hold(fitted)
        step = s.p.mul(step, fitted)
        rest = s.hold(s.p.mul(rest, fitted))
        var design = _design(s, a, dims, rank)
        gauss = s.hold(s.p.matmul(s.p.transpose(design), s.p.mul(design, s.p.reshape(fitted, [_count(dims), 1]))))
    var grams = List[Int]()
    for k in range(count):  # small-loop(the modes)
        grams.append(s.p.matmul(s.p.transpose(a[k]), a[k]))
    var rows = List[Int]()
    var right = List[Int]()
    var slopes = List[Int]()
    for n in range(count):  # small-loop(the modes)
        var asked = step
        var slope = rest
        for k in range(count):  # small-loop(the modes)
            if k != n:
                asked = _against(s, asked, a[k], k)
                slope = _against(s, slope, a[k], k)
        right.append(s.p.reshape(asked, [dims[n] * rank, 1]))
        var pulled = s.p.reshape(slope, [dims[n], rank])
        if l2 > Float32(0):
            pulled = s.p.sub(pulled, s.p.scale(a[n], l2))
        slopes.append(s.p.line(pulled))
        var blocks = List[Int]()
        for m in range(count):  # small-loop(the modes)
            if partly:
                var part = s.p.narrow(s.p.narrow(gauss, 0, starts[n], dims[n] * rank), 1, starts[m], dims[m] * rank)
                if m != n:
                    part = s.p.sub(part, s.p.reshape(_turned_rest(s, rest, a, dims, rank, n, m), [dims[n] * rank, dims[m] * rank]))
                elif l2 > Float32(0):
                    part = s.p.add(part, s.p.scale(s.p.pattern(dims[n] * rank, RULE_EQ), l2))
                blocks.append(part)
                continue
            if m == n:
                # (V_n + l2) for every row
                var v = _gammas(s, grams, n, -1, rank)
                if l2 > Float32(0):
                    v = s.p.add(v, s.p.scale(s.p.pattern(rank, RULE_EQ), l2))
                var each = s.p.mul(s.p.reshape(s.p.pattern(dims[n], RULE_EQ), [dims[n], 1, dims[n], 1]), s.p.reshape(v, [1, rank, 1, rank]))
                blocks.append(s.p.reshape(each, [dims[n] * rank, dims[n] * rank]))
                continue
            # by the places (i, s, j, r): A_n[i, r] G[r, s] A_m[j, s], less the residual summed against the other factors where r is s
            var g = _gammas(s, grams, n, m, rank)
            var one = s.p.mul(s.p.reshape(a[n], [dims[n], 1, 1, rank]), s.p.reshape(s.p.transpose(a[m]), [1, rank, dims[m], 1]))
            one = s.p.mul(one, s.p.reshape(s.p.transpose(g), [1, rank, 1, rank]))
            var two = _turned_rest(s, rest, a, dims, rank, n, m)
            blocks.append(s.p.reshape(s.p.sub(one, two), [dims[n] * rank, dims[m] * rank]))
        rows.append(s.p.join(blocks, 1))
    var system = s.p.join(rows, 0)
    if l2 == Float32(0):
        var free = _sizes_moved(s, a, dims, rank)
        system = s.p.add(system, s.p.matmul(free, s.p.transpose(free)))
    var goal = s.p.join(right, 0)
    var slack = s.p.join(slopes, 0)
    if nonnegative:
        # the zeros stay: their rows and columns are the identity's
        var on = _standing(s, a, signless)
        var column = s.p.reshape(on, [size, 1])
        system = s.p.mul(s.p.mul(system, column), s.p.reshape(on, [1, size]))
        var held = s.p.sub(s.p.number(column, Float32(1)), column)
        system = s.p.add(system, s.p.mul(s.p.pattern(size, RULE_EQ), held))
        goal = s.p.mul(goal, column)
        slack = s.p.mul(slack, on)
    # a fit that has not come to rest is no function of the tensor alone: its gradient is not 0 beside the tensor's own pull
    var scale = s.p.add(s.p.worst(s.p.abs(still)), s.p.full([1], Float32(1e-30)))
    var numbers = List[Int]()
    for k in range(count):  # small-loop(the modes)
        numbers.append(s.p.line(a[k]))
    var reach = s.p.worst(s.p.abs(s.p.join(numbers, 0)))
    # (the largest number of a Khatri-Rao product, by the factors' largest one, and at least 1)
    var most = s.most_of(s.p.whole_power(reach, count - 1), s.p.full([1], Float32(1)))
    var off = s.formula(String("1-le(abs(d),0.002*m*a)"), [String("d"), String("m"), String("a")], [s.p.worst(s.p.abs(slack)), scale, most])
    s.refuse(off, String("the sweeps have not come to rest: take more of them (n_iter_max) or a smaller tol"))
    var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [s.hold(system), goal], [size, 1])
    var live = List[Int]()
    var lengths = List[Int]()
    var weight = -1
    for k in range(count):  # small-loop(the modes)
        var part = s.p.reshape(s.p.narrow(solved, 0, starts[k], dims[k] * rank), [dims[k], rank])
        var moved = s.p.add(a[k], part)
        var long = s.p.sqrt(s.p.sum(s.p.mul(moved, moved), [0]))
        live.append(moved)
        lengths.append(long)
        weight = long if weight < 0 else s.p.mul(weight, long)
    if call.output == 0:
        return s.p.reshape(weight, [rank])
    if call.output == 3:
        # the sparse tensor: what the tensor has beside the model, where it stands
        var stands = s.p.compare(RULE_NE, s.hold(s.answer), s.p.number(s.answer, Float32(0)))
        return s.p.mul(s.p.sub(x, _whole(s, live, dims)), stands)
    var item = _item_of(call)
    if item < 0 or item >= count:
        return -1
    var unit = s.p.div(live[item], lengths[item])
    if call.truth(String("normalize_factors"), False):
        return unit
    return s.p.mul(unit, s.p.power(weight, Float32(1.0 / Float64(count))))


def _gammas(mut s: RuleStatement, grams: List[Int], n: Int, m: Int, rank: Int) raises -> Int:
    """The element by element product of the Gram matrices but those of modes n and m."""
    var made = -1
    for k in range(len(grams)):  # small-loop(the modes)
        if k != n and k != m:
            made = grams[k] if made < 0 else s.p.mul(made, grams[k])
    return s.p.full([rank, rank], Float32(1)) if made < 0 else made


def _sizes_moved(mut s: RuleStatement, a: List[Int], dims: List[Int], rank: Int) raises -> Int:
    """The directions that change no component: a part of factor 0's column r, less the same part of factor m's, a column each."""
    var columns = List[Int]()
    for m in range(1, len(a)):  # small-loop(the modes)
        var parts = List[Int]()
        for k in range(len(a)):  # small-loop(the modes)
            if k != 0 and k != m:
                parts.append(s.p.full([dims[k] * rank, rank], Float32(0)))
                continue
            var wide = s.p.mul(s.p.reshape(a[k], [dims[k], rank, 1]), s.p.reshape(s.p.pattern(rank, RULE_EQ), [1, rank, rank]))
            var flat = s.p.reshape(wide, [dims[k] * rank, rank])
            parts.append(flat if k == 0 else s.p.scale(flat, Float32(-1)))
        columns.append(s.p.join(parts, 0))
    return s.p.join(columns, 1)


# ---------------------------------------------------------------- the components of a symmetric tensor


def _pressed(mut s: RuleStatement, t: Int, v: Int, keep: Int) raises -> Int:
    """t (I, .., I) times the column v along its last axes, until `keep` of them are left."""
    var dims = s.p.dims(t)
    var made = t
    while len(dims) > keep:  # small-loop(the tensor's axes)
        var wide = dims.pop()
        var flat = s.p.reshape(made, [_count(dims), wide])
        made = s.p.reshape(s.p.matmul(flat, v), dims)
    return made


def _symmetric(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """Component after component: X(I, v, .., v) = w v with |v| = 1, X what the components before it leave. So
    ((n - 1) X(I, I, v, ..) - w) dv - v dw = -dX(I, v, .., v) and v' dv = 0, a system of order I + 1."""
    var x = s.arg(String("tensor"))
    if x < 0 or len(s.others) != 2:
        return -1
    var n = s.p.rank(x)
    var dims = s.p.dims(x)
    var wide = dims[0]
    var rank = s.p.dim(s.others[1], 1)
    var weights = s.p.reshape(s.others[0], [1, rank])
    var left = x
    var made = List[Int]()
    for r in range(rank):  # small-loop(the components)
        var v = s.p.narrow(s.others[1], 1, r, 1)
        var w = s.p.narrow(weights, 1, r, 1)
        var still = s.hold(left)
        var moved = s.p.reshape(_pressed(s, left, v, 1), [wide, 1])
        var rest = s.p.reshape(_pressed(s, still, v, 1), [wide, 1])
        var off = s.formula(String("1-le(abs(d),0.002*abs(w))"), [String("d"), String("w")], [s.p.sub(rest, s.p.mul(v, w)), w])
        s.refuse(off, String("a component has not come to rest: take more steps (n_iteration)"))
        var bent = s.p.scale(_pressed(s, still, v, 2), Float32(n - 1))
        var top = s.p.sub(bent, s.p.mul(s.p.pattern(wide, RULE_EQ), w))
        var above = s.p.join([top, s.p.scale(v, Float32(-1))], 1)
        var none = s.p.full([1, 1], Float32(0))
        var below = s.p.join([s.p.transpose(v), none], 1)
        var system = s.p.join([above, below], 0)
        var right = s.p.join([s.p.sub(rest, moved), none], 0)
        system = s.hold(system)
        var solved = implicit_solve(s.p, system, right, wide + 1, 1)
        var live = s.p.add(v, s.p.narrow(solved, 0, 0, wide))
        var size = s.p.add(w, s.p.narrow(solved, 0, wide, 1))
        made.append(size if call.output == 0 else live)
        if r < rank - 1:
            var part = s.p.mul(live, size)
            for _ in range(n - 1):  # small-loop(the tensor's axes)
                var column = s.p.reshape(part, [_count(s.p.dims(part)), 1])
                part = s.p.matmul(column, s.p.transpose(live))
            left = s.p.sub(left, s.p.reshape(part, dims))
    return s.p.join(made, 1)


# ---------------------------------------------------------------- a nonnegative core and factors


def _nonnegative(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The implicit function theorem at the least of |X - G x U|^2 / 2 + sum (|u|^2 - 1)^2 / 2 over the numbers that are not 0: the second
    sum, over the factors' columns u, is 0 at an answer with normalize_factors and takes the sizes' freedom away. Its slope and the
    slope's derivative are the deriver's (autograd/function_rule_implicit.mojo)."""
    var x = s.arg(String("tensor"))
    if x < 0 or call.array(String("mask")) >= 0 or not call.truth(String("normalize_factors"), False):
        return -1
    var n = s.p.rank(x)
    if len(s.others) != n + 1:
        return -1
    var lines = List[Int]()
    var starts = List[Int]()
    var size = 0
    for k in range(n + 1):  # small-loop(the core and the factors)
        starts.append(size)
        size += _count(s.p.dims(s.others[k]))
        lines.append(s.p.line(s.others[k]))
    if size > _MOST_FREE:
        return -1
    var free = s.hold(s.p.reshape(s.p.join(lines, 0), [1, size]))
    var parts = List[Int]()
    for k in range(n + 1):  # small-loop(the core and the factors)
        var some = s.p.narrow(free, 1, starts[k], _count(s.p.dims(s.others[k])))
        parts.append(s.p.reshape(some, s.p.dims(s.others[k])))
    var model = parts[0]
    var goal = -1
    for k in range(n):  # small-loop(the modes)
        ref u = parts[k + 1]
        model = _along(s, model, k, u, False)
        var squares = s.p.sum(s.p.mul(u, u), [0])
        var over = s.p.sub(squares, s.p.number(squares, Float32(1)))
        var bound = s.total(s.p.mul(over, over))
        goal = bound if goal < 0 else s.p.add(goal, bound)
    var apart = s.p.sub(x, model)
    goal = s.p.scale(s.p.add(goal, s.total(s.p.mul(apart, apart))), Float32(0.5))
    var by: List[Int] = [free]
    var one = s.p.full([1], Float32(1))
    var slope = rule_pull(s, goal, one, by)[0]
    var system = implicit_hessian(s, slope, free, 1, size, -1, -1)
    # the zeros stay: their rows and columns are the identity's
    var on = s.hold(s.p.compare(RULE_GT, free, s.p.number(free, Float32(0))))
    var column = s.p.reshape(on, [size, 1])
    var unit = s.p.pattern(size, RULE_EQ)
    system = s.p.mul(s.p.mul(system, column), on)
    system = s.p.add(system, s.p.mul(unit, s.p.sub(s.p.number(column, Float32(1)), column)))
    var still = s.hold(slope)
    var scale = s.p.worst(s.p.abs(s.hold(x)))
    var most = s.most_of(s.p.worst(s.p.abs(free)), s.p.full([1], Float32(1)))
    var off = s.formula(String("1-le(abs(d),0.002*m*a)"), [String("d"), String("m"), String("a")],
                        [s.p.worst(s.p.abs(s.p.mul(still, on))), scale, most])
    s.refuse(off, String("the sweeps have not come to rest: take more of them (n_iter_max) or a smaller tol"))
    var lost = List[Int]()
    var root = 0
    system = s.hold(system)
    var finite = implicit_clean(s, system, lost)
    var even = implicit_scaled(s, finite, size, root)
    var unsolved = implicit_unsolved(s.p, even, size, size)
    s.refuse(unsolved, String("the tensor does not determine the core and the factors: other ones fit as well"))
    s.refuse(lost[0], String("the fit's own equations are no finite numbers"))
    var safe = s.hold(s.p.pick(s.p.reshape(unsolved, [1, 1]), unit, even))
    var held = s.hold(root)
    var right = s.p.reshape(s.p.mul(s.p.sub(still, slope), on), [size, 1])
    var even_right = s.p.div(right, held)
    var turned = implicit_solve(s.p, safe, even_right, size, 1)
    var solved = s.p.div(turned, held)
    var item = 0 if call.output == 0 else _item_of(call) + 1
    if item < 0 or item > n:
        return -1
    var moved = s.p.narrow(solved, 0, starts[item], _count(s.p.dims(s.others[item])))
    return s.p.add(s.others[item], s.p.reshape(moved, s.p.dims(s.others[item])))


# ---------------------------------------------------------------- slices of one Gram matrix (PARAFAC2)


def _polar(mut s: RuleStatement, z: Int, p: Int, mut lopsided: List[Int], mut thin: List[Int]) raises -> Int:
    """The orthonormal columns nearest to z (J, R), known to be p, a number, with their derivative in z (module note). Into `lopsided`
    and `thin` (the guard's program alone) one value each that is not 0 where p' z is not symmetric, so that p is not those columns,
    and where p' z has a value that is not above 0, so that they are not determined."""
    var rank = s.p.dim(p, 1)
    var still = s.hold(z)
    var turned = s.p.transpose(p)
    var both = s.p.matmul(turned, still)
    var even = s.hold(s.p.scale(s.p.add(both, s.p.transpose(both)), Float32(0.5)))
    var values = s.p.call(String("linalg.eigh"), [even], rule_mark(String("a"), 0), [rank])
    var v = s.p.output(values, 1, [rank, rank])
    var row = s.p.reshape(values, [1, rank])
    var sums = s.p.add(row, s.p.reshape(values, [rank, 1]))
    if s.side == 1:
        var most = s.p.reshape(s.p.worst(s.p.abs(both)), [1, 1])
        var uneven = s.p.sub(both, s.p.transpose(both))
        var off = s.formula(String("1-le(abs(d),0.002*m)"), [String("d"), String("m")], [uneven, most])
        lopsided.append(s.p.worst(off))
        var near = s.formula(String("le(d,0.00001*m)"), [String("d"), String("m")], [row, most])
        thin.append(s.p.worst(near))
    var step = s.p.sub(z, still)
    var seen = s.p.matmul(turned, step)
    var skew = s.p.sub(seen, s.p.transpose(seen))
    var inside = s.p.matmul(s.p.transpose(v), s.p.matmul(skew, v))
    var spun = s.p.matmul(v, s.p.matmul(s.p.div(inside, sums), s.p.transpose(v)))
    var inverse = s.p.matmul(s.p.div(v, row), s.p.transpose(v))
    var across = s.p.sub(step, s.p.matmul(p, seen))
    var moved = s.p.add(s.p.matmul(p, spun), s.p.matmul(across, inverse))
    return s.p.add(p, moved)


def _slice_side(mut s: RuleStatement, parts: List[Int], i: Int) raises -> Int:
    """C diag(a_i) B', (K, R): what slice i's projection stands before, transposed. `parts`: A, B and C."""
    var row = s.p.narrow(parts[0], 0, i, 1)
    return s.p.matmul(s.p.mul(parts[2], row), s.p.transpose(parts[1]))


def _parted(mut s: RuleStatement, flat: Int, starts: List[Int], rows: List[Int], rank: Int, axis: Int) raises -> List[Int]:
    """The matrices (rows[k], rank) that lie one after another along `axis` of `flat`, from starts[k] on."""
    var parts = List[Int]()
    for k in range(len(rows)):  # small-loop(the modes)
        parts.append(s.p.reshape(s.p.narrow(flat, axis, starts[k], rows[k] * rank), [rows[k], rank]))
    return parts^


def _slices(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """parafac2's weights, factors and projections in the slices (module note). `s.others`: the weights, A, B, C, then a P_i a slice."""
    var x = s.items(String("tensor_slices"))
    var count = len(x)
    if count < 1 or len(s.others) != 4 + count or call.output == 3:
        return -1
    var rank = s.p.dim(s.others[1], 1)
    var wide = s.p.dim(s.others[3], 0)
    var size = (count + rank + wide) * rank
    if size > _MOST_FREE:
        return -1
    var normalized = call.truth(String("normalize_factors"), False)
    if call.output == 0 and not normalized:
        return stated_beside(s, s.hold(s.answer))  # (ones, whatever the slices are)
    # every factor with the third part of its component's size: the point where the three sums of the module note are 0
    var third = Float32(1.0 / 3.0)
    var share = s.p.power(s.p.reshape(s.others[0], [1, rank]), third)
    var rows: List[Int] = [count, rank, wide]
    var lines = List[Int]()
    var starts = List[Int]()
    var filled = 0
    for k in range(3):  # small-loop(the modes)
        starts.append(filled)
        filled += rows[k] * rank
        lines.append(s.p.line(s.p.mul(s.others[k + 1], share)))
    var free = s.hold(s.p.reshape(s.p.join(lines, 0), [1, size]))
    var parts = _parted(s, free, starts, rows, rank, 1)
    var lopsided = List[Int]()
    var thin = List[Int]()
    var by: List[Int] = [free]
    var goal = -1
    var scale = -1
    for i in range(count):  # small-loop(the slices)
        var side = _slice_side(s, parts, i)
        var p = _polar(s, s.p.matmul(x[i], side), s.others[4 + i], lopsided, thin)
        var apart = s.p.sub(x[i], s.p.matmul(p, s.p.transpose(side)))
        var far = s.total(s.p.mul(apart, apart))
        goal = far if goal < 0 else s.p.add(goal, far)
        by.append(p)  # (held where the slope in the factors is taken, and moving where that slope is read: module note)
        var greatest = s.p.worst(s.p.abs(s.hold(x[i])))
        scale = greatest if scale < 0 else s.most_of(scale, greatest)
    var squares = List[Int]()
    for k in range(3):  # small-loop(the modes)
        squares.append(s.p.sum(s.p.mul(parts[k], parts[k]), [0]))
    var first_apart = s.p.sub(squares[0], squares[1])
    var second_apart = s.p.sub(squares[1], squares[2])
    var under = s.p.mul(parts[1], s.p.sub(s.p.pattern(rank, RULE_GE), s.p.pattern(rank, RULE_EQ)))
    goal = s.p.add(goal, s.total(s.p.mul(first_apart, first_apart)))
    goal = s.p.add(goal, s.total(s.p.mul(second_apart, second_apart)))
    goal = s.p.add(goal, s.total(s.p.mul(under, under)))
    goal = s.p.scale(goal, Float32(0.5))
    var one = s.p.full([1], Float32(1))
    var slope = rule_pull(s, goal, one, by)[0]
    if slope < 0:
        return -1
    var system = s.hold(implicit_hessian(s, slope, free, 1, size, -1, -1))
    if call.at(String("nn_modes")) >= 0:
        # the zeros of a factor that is nowhere negative stay: their rows and columns are the identity's (module note, as parafac's)
        var still = List[Int]()
        for k in range(3):  # small-loop(the modes)
            still.append(s.hold(parts[k]))
        var on = s.hold(_standing(s, still, _signless(call, 3, False)))
        system = s.p.mul(s.p.mul(system, s.p.reshape(on, [size, 1])), s.p.reshape(on, [1, size]))
        system = s.hold(s.p.add(system, s.p.mul(s.p.pattern(size, RULE_EQ), s.p.reshape(s.p.sub(s.p.number(on, Float32(1)), on), [size, 1]))))
        slope = s.p.mul(slope, s.p.reshape(on, s.p.dims(slope)))
    # a fit that has not come to rest is no function of the slices alone
    var rested = s.hold(slope)
    var reach = s.most_of(s.p.worst(s.p.abs(free)), s.p.full([1], Float32(1)))
    var unrested = s.formula(String("1-le(abs(d),0.002*m*a*a)"), [String("d"), String("m"), String("a")],
                             [s.p.worst(s.p.abs(rested)), scale, reach])
    s.refuse(unrested, String("the sweeps have not come to rest: take more of them (n_iter_max) or a smaller tol"))
    if s.side == 1:
        s.refuse(s.p.join(lopsided, 0), String("a projection is not the orthonormal columns nearest to its slice times the factors: "
                                               + "take more sweeps (n_iter_max)"))
        s.refuse(s.p.join(thin, 0), String("a slice times the factors has fewer independent columns than the rank: its projection is "
                                           + "not determined"))
    var lost = List[Int]()
    var root = 0
    var finite = implicit_clean(s, system, lost)
    var even = implicit_scaled(s, finite, size, root)
    var unsolved = implicit_unsolved(s.p, even, size, size)
    s.refuse(unsolved, String("the slices do not determine the factors: other ones fit as well"))
    s.refuse(lost[0], String("the fit's own equations are no finite numbers"))
    var unit = s.p.pattern(size, RULE_EQ)
    var safe = s.hold(s.p.pick(s.p.reshape(unsolved, [1, 1]), unit, even))
    var held = s.hold(root)
    var right = s.p.reshape(s.p.sub(rested, slope), [size, 1])
    var even_right = s.p.div(right, held)
    var turned = implicit_solve(s.p, safe, even_right, size, 1)
    var solved = s.p.div(turned, held)
    var changes = _parted(s, solved, starts, rows, rank, 0)
    var live = List[Int]()
    var lengths = List[Int]()
    var weight = -1
    for k in range(3):  # small-loop(the modes)
        var now = s.p.add(parts[k], changes[k])
        var long = s.p.sqrt(s.p.sum(s.p.mul(now, now), [0]))
        live.append(now)
        lengths.append(long)
        weight = long if weight < 0 else s.p.mul(weight, long)
    if call.output == 0:
        return s.p.reshape(weight, [rank])
    # (part j of output k of the four is number k + 4 (j + 1): autograd/function_node.mojo THE NUMBERS)
    var which = call.output % 4
    var item = call.output // 4 - 1
    if which == 1 and item >= 0 and item < 3:
        var columns = s.p.div(live[item], lengths[item])
        if normalized:
            return columns
        return s.p.mul(columns, s.p.power(weight, third))
    if which == 2 and item >= 0 and item < count:
        var unread = List[Int]()
        var unasked = List[Int]()
        return _polar(s, s.p.matmul(x[item], _slice_side(s, live, item)), s.others[4 + item], unread, unasked)
    return -1


# ---------------------------------------------------------------- the steps themselves


def _settings(call: RuleCall, names: List[String]) raises -> String:
    """The call's own named values `names`, as members behind others."""
    var members = String("")
    for k in range(len(names)):  # small-loop(the function's settings)
        var at = call.at(names[k])
        if at >= 0:
            var fine = True
            members += String(", \"") + names[k] + "\": " + rule_value_text(call.values[at], fine)
    return members


def _marks(name: String, first: Int, count: Int) -> String:
    """The member that hands the values first, first + 1, .. to a list of arrays."""
    var text = String("\"") + name + "\": {\"@input\": ["
    for k in range(count):  # small-loop(the modes)
        text += String(", " if k > 0 else "") + String(first + k)
    return text + "]}"


def _sampled(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """weights or a factor of randomised_parafac in the tensor: tensor.randomised_parafac_vjp, the draws the call's own."""
    var x = call.array(String("tensor"))
    if x < 0 or call.output == 2:
        return False
    var normalized = call.truth(String("normalize_factors"), False)
    var dims = call.in_shapes[x].dims()
    var n = len(dims)
    var rank = call.whole(String("rank"), 1)
    var item = (call.output - 1) // 3 - 1  # (`_item_of`)
    if call.output > 0 and ((call.output - 1) % 3 != 0 or item < 0 or item >= n):
        return False
    var started = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
        if call.array_keys[k] == "init_factors":
            started.append(call.array_inputs[k])
    if call.output == 0 and not normalized:
        r.give_zero(x)  # (ones, whatever the tensor is)
        return True
    var given = List[Int]()
    given.append(r.keep_input(x))
    for k in range(len(started)):  # small-loop(the modes)
        given.append(r.keep_input(started[k]))
    var g = r.gradient()
    var members = rule_mark(String("tensor"), 0)
    if len(started) > 0:
        members += String(", ") + _marks(String("init_factors"), 1, len(started))
    members += String(", ") + rule_mark(String("grad_weights"), len(given))
    given.append(g if call.output == 0 else r.backward.full([rank], Float32(0)))
    members += String(", ") + _marks(String("grad_factors"), len(given), n)
    for k in range(n):  # small-loop(the modes)
        given.append(g if call.output > 0 and k == item else r.backward.full([dims[k], rank], Float32(0)))
    members += _settings(call, [String("rank"), String("n_samples"), String("n_iter_max"), String("init"), String("svd"), String("tol"),
                                String("max_stagnation"), String("random_state"), String("normalize_factors")])
    var made = r.backward.call(String("tensor.randomised_parafac_vjp"), given, members, dims)
    r.give(x, made)
    return True


def _parts(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """low_rank or sparse of robust_pca in X: tensor.robust_pca_vjp."""
    var x = call.array(String("X"))
    var mask = call.array(String("mask"))
    if x < 0 or call.output > 1 or (mask < 0 and call.at(String("mask")) >= 0):
        return False
    var dims = call.in_shapes[x].dims()
    var given = List[Int]()
    given.append(r.keep_input(x))
    var members = rule_mark(String("X"), 0)
    if mask >= 0:
        given.append(r.keep_input(mask))
        members += String(", ") + rule_mark(String("mask"), 1)
    var g = r.gradient()
    var none = r.backward.full(dims, Float32(0))
    members += String(", ") + rule_mark(String("grad_low_rank"), len(given))
    given.append(g if call.output == 0 else none)
    members += String(", ") + rule_mark(String("grad_sparse"), len(given))
    given.append(none if call.output == 0 else g)
    members += _settings(call, [String("tol"), String("reg_E"), String("reg_J"), String("mu_init"), String("mu_max"), String("learning_rate"),
                                String("n_iter_max")])
    var made = r.backward.call(String("tensor.robust_pca_vjp"), given, members, dims)
    r.give(x, made)
    return True


# ---------------------------------------------------------------- the family


struct TensorRules(RuleFamily):
    @staticmethod
    def find(name: String) raises -> Int:
        if not name.startswith("tensor."):
            return -1
        if name == "tensor.unfold" or name == "tensor.fold":
            return _FOLDS
        if name == "tensor.mode_dot" or name == "tensor.multi_mode_dot":
            return _MODE_DOT
        if name == "tensor.kronecker" or name == "tensor.khatri_rao":
            return _LISTED
        if name == "tensor.inner":
            return _INNER
        if name == "tensor.outer":
            return _OUTER
        if name == "tensor.unfolding_dot_khatri_rao":
            return _MTTKRP
        if name == "tensor.cp_to_tensor":
            return _CP_TENSOR
        if name == "tensor.tucker_to_tensor":
            return _TUCKER_TENSOR
        if name == "tensor.tt_to_tensor" or name == "tensor.tr_to_tensor" or name == "tensor.tt_matrix_to_tensor":
            return _TT_TENSOR
        if name == "tensor.parafac" or name == "tensor.non_negative_parafac" or name == "tensor.non_negative_parafac_hals":
            return _PARAFAC
        if name == "tensor.hosvd" or name == "tensor.tucker" or name == "tensor.partial_tucker":
            return _TUCKER
        if name == "tensor.tensor_train" or name == "tensor.tensor_train_matrix" or name == "tensor.tensor_ring":
            return _TRAIN
        if name == "tensor.symmetric_parafac_power_iteration":
            return _SYMMETRIC
        if name == "tensor.non_negative_tucker":
            return _NONNEGATIVE
        if name == "tensor.parafac2":
            return _SLICES
        if name == "tensor.randomised_parafac":
            return _SAMPLED
        if name == "tensor.robust_pca":
            return _ROBUST
        return -1

    @staticmethod
    def holds(rule: Int) -> Bool:
        return rule >= _FOLDS and rule <= _ROBUST

    @staticmethod
    def words(name: String) raises -> String:
        # (tools/ops/rule_readers.py reads the arguments a rule serves out of these sentences)
        if not name.startswith("tensor."):
            return String("")
        if name == "tensor.parafac" or name == "tensor.non_negative_parafac" or name == "tensor.non_negative_parafac_hals":
            return String(". Its rule serves weights and factors in tensor, and parafac's sparse_component, where the sweeps have come to rest, without "
                          + "fixed_modes, and where rank times the sum of the tensor's extents is at most 4096 (it solves a system of that order); "
                          + "with mask or sparsity of at most 6 modes, and where that order times the tensor's numbers is at most 2^27; errors has none")
        if name == "tensor.tucker" or name == "tensor.partial_tucker" or name == "tensor.hosvd":
            return String(". Its rule serves core and factors in tensor, where the kept singular values of every unfolding differ from all "
                          + "others, without mask and fixed_factors, and, of an iterated fit, where the factors hold at most 4096 numbers "
                          + "(it solves a system of that order); errors has none")
        if name == "tensor.tensor_train" or name == "tensor.tensor_ring":
            return String(". Its rule serves factors in input_tensor, where the kept singular values of every split differ from all others")
        if name == "tensor.tensor_train_matrix":
            return String(". Its rule serves factors in tensor, where the kept singular values of every split differ from all others")
        if name == "tensor.symmetric_parafac_power_iteration":
            return String(". Its rule serves weights and factor in tensor, where the steps of every component have come to rest")
        if name == "tensor.non_negative_tucker":
            return String(". Its rule serves core and factors in tensor, with normalize_factors (else the sizes are where the sweeps left "
                          + "them), without mask, where the sweeps have come to rest at a fit that the tensor determines, of at most 64 "
                          + "numbers in the core and the factors together; errors has none")
        if name == "tensor.parafac2":
            return String(". Its rule serves weights, factors and projections in tensor_slices, where the sweeps have come to rest at "
                          + "factors that the slices determine (one slice determines one component alone, and more components want "
                          + "more slices), of at most 64 numbers in the three factors together; errors has none")
        if name == "tensor.randomised_parafac":
            return String(". Its rule serves weights and factors in tensor, with the drawn numbers held; errors has none")
        if name == "tensor.robust_pca":
            return String(". Its rule serves low_rank and sparse in X, as the iterations made answer them; errors has none")
        if name.endswith("_vjp"):
            return String("")
        return String(". Its rule serves the arrays of numbers; whole numbers have no derivative")

    @staticmethod
    def constants(call: RuleCall) raises -> List[String]:
        # (where a fit begins does not move where it comes to rest)
        var names = List[String]()
        if call.array(String("init_factors")) >= 0 and call.name != "tensor.randomised_parafac":  # (that fit ends where its steps do)
            names.append(String("init_factors"))
        return names^

    @staticmethod
    def inlines(rule: Int) -> Bool:
        return rule <= _TT_TENSOR

    @staticmethod
    def stated(rule: Int) -> Bool:
        return rule <= _SLICES

    @staticmethod
    def written(rule: Int, call: RuleCall, mut r: RuleBuild, arguments: String, extent: Int) raises -> Bool:
        return _sampled(call, r) if rule == _SAMPLED else _parts(call, r)

    @staticmethod
    def outputs(rule: Int, call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
        if rule == _SLICES:
            # the weights, the three factors (parts of output 1 of the four) and a projection a slice (parts of output 2)
            var rank = call.whole(String("rank"), 1)
            var tall = List[Int]()
            var wide = 0
            for k in range(len(call.array_keys)):  # small-loop(the node's array arguments)
                if call.array_keys[k] == "tensor_slices":
                    var sliced = call.in_shapes[call.array_inputs[k]].dims()
                    if len(sliced) != 2:
                        return
                    tall.append(sliced[0])
                    wide = sliced[1]
            if len(tall) == 0:
                return
            outputs.append(0)
            dims.append([rank])
            var sides: List[Int] = [len(tall), rank, wide]
            for k in range(3):  # small-loop(the modes)
                outputs.append(1 + 4 * (k + 1))
                dims.append([sides[k], rank])
            for i in range(len(tall)):  # small-loop(the slices)
                outputs.append(2 + 4 * (i + 1))
                dims.append([tall[i], rank])
            return
        var x = call.array(_taken(call.name))
        if x < 0:
            return
        var extents = call.in_shapes[x].dims()
        if rule == _PARAFAC:
            var rank = call.whole(String("rank"), 1)
            outputs.append(0)
            dims.append([rank])
            for k in range(len(extents)):  # small-loop(the modes)
                outputs.append(1 + _answers_of(call.name) * (k + 1))
                dims.append([extents[k], rank])
            if call.name == "tensor.parafac" and call.at(String("sparsity")) >= 0:
                outputs.append(3)
                dims.append(extents.copy())
        elif rule == _TUCKER or rule == _NONNEGATIVE:
            var modes = call.whole_list(String("modes"))
            if len(modes) == 0:
                for k in range(len(extents)):  # small-loop(the modes)
                    modes.append(k)
            var ranks = call.whole_list(String("rank"))
            if len(ranks) != 1 and len(ranks) != len(modes):
                return
            if call.name == "tensor.non_negative_tucker":
                outputs.append(0)
                dims.append(List[Int](length=len(extents), fill=ranks[0]) if len(ranks) == 1 else ranks.copy())
            for k in range(len(modes)):  # small-loop(the modes)
                var mode = modes[k] if modes[k] >= 0 else modes[k] + len(extents)
                outputs.append(1 + _answers_of(call.name) * (k + 1))
                dims.append([extents[mode], ranks[0] if len(ranks) == 1 else ranks[k]])
        elif rule == _TRAIN:
            var shapes = _splits(call)
            var n = len(shapes)
            if n == 0 or call.output < 1:
                return
            var turn = _first_mode(call, n)
            var item = (call.output - 1 - turn + n) % n
            for k in range(min(item + 1, n - 1)):  # small-loop(the cores split before the one asked for, and it)
                outputs.append((turn + k) % n + 1)
                dims.append(shapes[k].copy())
        elif rule == _SYMMETRIC:
            var rank = call.whole(String("rank"), 1)
            outputs.append(0)
            dims.append([rank])
            outputs.append(1)
            dims.append([extents[0], rank])

    @staticmethod
    def state(rule: Int, call: RuleCall, mut s: RuleStatement) raises -> Int:
        if rule <= _OUTER:
            return _products(rule, call, s)
        if rule <= _TT_TENSOR:
            return _rebuilt(rule, call, s)
        if rule == _PARAFAC:
            return _parafac(call, s)
        if rule == _TUCKER:
            return _tucker(call, s)
        if rule == _SYMMETRIC:
            return _symmetric(call, s)
        if rule == _NONNEGATIVE:
            return _nonnegative(call, s)
        if rule == _SLICES:
            return _slices(call, s)
        return _train(call, s)


def rule_rows_tensordec(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of mojolearn.tensor's rules to one question of the rule door (module note)."""
    return rule_rows_of[TensorRules](operation, ask, made)
