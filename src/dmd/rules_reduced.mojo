# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF THE REDUCED MODELS of mojolearn.dmd (lane S20, 2027-01-01), each its function's own formula (dmd/reduced.mojo), with the
steps of dmd/rule_parts.mojo. ' is the transpose, o the product element by element.

  pod                 Y = X | sqrt(w) o X | C X with W = C' C (linalg.cholesky), X less its mean where asked. The basis is U1, U1 over sqrt(w),
                      or C^-1 U1, of the first r singular vectors of Y, which move by `_subspace`'s part and WITHIN their span, where a
                      basis' own columns matter, by U1 K: K[i, j] = (P[i, j] s_j + s_i P[j, i]) / (s_j^2 - s_i^2), P = U1' dY V1, 0 on the
                      diagonal. s by u_i' dY v_i; the energy the kept squares' part of |Y|^2. The method makes the same basis
  pod_project, pod_reconstruct        B' W (X - mean), B Z + mean
  galerkin_operators  with L the test basis, V the basis, x0 the mean: L' c + L' A x0 + H[x0, x0], L' A V + H[x0, V] + H[V, x0], H[V, V] by
                      pairs and L' B, where H[a, b] = sum over the entries of L[row] value a[i] b[j]
  operator_inference  the least squares solution of the data and the penalty's rows, moving with both (`_least`), the states and the inputs
                      taken over their largest number and the columns made even, as the function does
  deim                U (U[rows])^-1, the rows held: they are an order, constant between its jumps

REFUSED in words: a linear operator for A; two equal singular values among those kept (pod's basis). CARE: once per node, output and set
of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_GT, RULE_LT, RULE_NE, rule_mark
from autograd.function_rule_state import RuleStatement, STATED_WHOLE
from autograd.function_rule_steps import _counting, _index
from dmd.rule_parts import _as_pairs, _at, _least, _step, _subspace, _svd

comptime _FLOOR = 58  # the session's floor (autograd/function_rule_state.mojo)


def reduced_named(name: String) -> Bool:
    """Whether the function is one of this module's."""
    return (name == "dmd.pod" or name == "dmd.pod_project" or name == "dmd.pod_reconstruct" or name == "dmd.galerkin_operators"
            or name == "dmd.operator_inference" or name == "dmd.deim")


def reduced_words(name: String) -> String:
    """What a refusal adds."""
    if name == "dmd.pod":
        return String(". Its rule serves basis, s, mean and energy in X and weight, at the rank the call chose, where no two singular values "
                      + "kept are equal")
    if name == "dmd.pod_project":
        return String(". Its rule serves Z in X, basis, mean and weight")
    if name == "dmd.pod_reconstruct":
        return String(". Its rule serves X in Z, basis and mean")
    if name == "dmd.galerkin_operators":
        return String(". Its rule serves c, A, H and B in basis, A, H, B, c, mean and test_basis, where A is a matrix; H_index are whole numbers")
    if name == "dmd.operator_inference":
        return String(". Its rule serves c, A, H and B in states, ddts and inputs, where the data determine the operators")
    return String(". Its rule serves interpolator in U, the rows held; indices are whole numbers")


def reduced_constants(call: RuleCall) -> List[String]:
    """The arguments the asked answer does not move with."""
    var names = List[String]()
    if call.name == "dmd.pod" and call.output == 2:
        names.append(String("weight"))
        if not call.truth(String("center"), False):
            names.append(String("X"))
    if call.name == "dmd.galerkin_operators":
        _still_of_galerkin(call, names)
    return names^


def _still_of_galerkin(call: RuleCall, mut names: List[String]):
    """Of c = L' c + L' A x0 + H[x0, x0], A = L' A V + H[x0, V] + H[V, x0], H = H[V, V] and B = L' B what the asked one does not hold."""
    var mean = call.array(String("mean")) >= 0
    var tested = call.array(String("test_basis")) >= 0
    var linear = call.array(String("A")) >= 0
    var quadratic = call.array(String("H")) >= 0
    if call.output != 3:
        names.append(String("B"))
    if call.output != 0:
        names.append(String("c"))
    if call.output >= 2 or (call.output == 0 and not mean):
        names.append(String("A"))
    if call.output == 3 or (call.output < 2 and not mean):
        names.append(String("H"))
    if call.output >= 2 or (not quadratic and (call.output == 1 or not linear)):
        names.append(String("mean"))
    # the basis is L too where no test basis is given
    var by_basis = call.output == 2 or (call.output == 1 and (linear or (quadratic and mean)))
    if tested and not by_basis:
        names.append(String("basis"))


def reduced_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other answers a formula reads."""
    if call.name == "dmd.deim" and call.output == 1:
        outputs.append(STATED_WHOLE)
        dims.append([call.out_shape.d[1]])


# ---------------------------------------------------------------- the basis


def _real(mut s: RuleStatement, x: Int) raises -> Int:
    return s.p.pair_part(x, 0)


def _weighted(mut s: RuleStatement, x: Int, m: Int) raises -> Int:
    """The snapshots in the inner product's own measure: Y of the module note."""
    if not _at(s, String("weight")):
        return x
    var w = s.arg(String("weight"))
    if s.p.rank(w) == 1:
        return s.p.mul(x, s.p.sqrt(s.p.reshape(w, [m, 1])))
    return s.p.matmul(_root(s, w, m), x)


def _root(mut s: RuleStatement, w: Int, m: Int) raises -> Int:
    """C, upper, with C' C = W."""
    return s.call(String("linalg.cholesky"), [String("a")], [w], [m, m])


def _inside(mut s: RuleStatement, y: Int, r: Int) raises -> Int:
    """The first r left singular vectors (m, r) of the real y, with their whole derivative."""
    var pairs = _as_pairs(s, y)
    var f = _subspace(s, pairs, r, True)
    var u = _real(s, f.u)
    var moved = s.p.add(u, _real(s, f.du))
    if r == 1:
        return moved
    var line = s.p.reciprocal(f.s_back)
    var along = s.p.reshape(line, [1, r])
    var down = s.p.reshape(line, [r, 1])
    var p = s.p.matmul(s.p.transpose(u), s.p.matmul(_step(s, y), _real(s, f.v)))
    var top = s.p.add(s.p.mul(p, along), s.p.mul(down, s.p.transpose(p)))
    var gap = s.p.sub(s.p.mul(along, along), s.p.mul(down, down))
    var on = s.p.pattern(r, RULE_EQ)
    var most = s.p.reshape(s.p.worst(s.p.mul(line, line)), [1, 1])
    var close = s.formula(String("d*le(abs(g),1e-6*m)"), [String("d"), String("g"), String("m")], [s.p.pattern(r, RULE_NE), gap, most])
    s.refuse(close, String("two of the singular values kept are equal to float32's precision, and the basis' columns have no derivative there"))
    var k = s.p.mul(s.p.div(top, s.p.add(gap, on)), s.p.pattern(r, RULE_NE))
    return s.p.add(moved, s.p.matmul(u, k))


def _pod(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    if x < 0 or s.p.rank(x) != 2:
        return -1
    var m = s.p.dim(x, 0)
    var center = call.truth(String("center"), False)
    if call.output == 2:
        return s.p.reshape(s.mean(x, [1]), [m]) if center else s.hold(s.answer)
    if center:
        x = s.p.sub(x, s.mean(x, [1]))
    var y = _weighted(s, x, m)
    if call.output == 0:
        var r = call.out_shape.d[1]
        var made = _inside(s, y, r)
        if _at(s, String("weight")):
            var w = s.arg(String("weight"))
            if s.p.rank(w) == 1:
                made = s.p.div(made, s.p.sqrt(s.p.reshape(w, [m, 1])))
            else:
                made = s.p.call(String("linalg.solve"), [_root(s, w, m), made], rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1), [m, r])
        # each column with the sign it was answered with
        var signs = s.hold(s.p.sign(s.p.sum(s.p.mul(made, s.answer), [0])))
        return s.p.mul(made, signs)
    # u_i' dY v_i, a number a singular value
    var still = s.hold(_as_pairs(s, y))
    var f = _svd(s, still, True)
    var seen = s.p.matmul(_step(s, y), _real(s, f.v))
    var each = s.p.reshape(s.p.sum(s.p.mul(_real(s, f.u), seen), [0]), [f.k])
    if call.output == 1:
        return s.p.add(s.hold(s.answer), s.p.narrow(each, 0, 0, call.out_shape.d[0]))
    # the values kept are the first ones whose squares are the answered part: those with less than it before them
    var squares = s.p.mul(f.values, f.values)
    var before = s.p.reshape(s.p.matmul(s.p.pattern(f.k, RULE_GT), s.p.reshape(squares, [f.k, 1])), [f.k])
    var asked = s.p.mul(s.p.reshape(s.hold(s.answer), [1]), s.p.reshape(s.p.sum(squares, [0]), [1]))
    var kept = s.hold(s.p.compare(RULE_LT, before, s.p.scale(asked, Float32(0.99999))))
    var held = s.total(s.p.mul(kept, s.p.mul(f.values, s.p.add(f.values, s.p.scale(each, Float32(2))))))
    return s.p.reshape(s.p.div(held, s.total(s.p.mul(y, y))), List[Int]())


# ---------------------------------------------------------------- snapshots and operators in a basis


def _project(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(s, String("X")) or not _at(s, String("basis")):
        return -1
    var basis = s.arg(String("basis"))
    var m = s.p.dim(basis, 0)
    var given = s.arg(String("X"))
    var x = s.p.reshape(given, [m, s.p.dim(given, 1) if s.p.rank(given) == 2 else 1])
    if _at(s, String("mean")):
        x = s.p.sub(x, s.p.reshape(s.arg(String("mean")), [m, 1]))
    if _at(s, String("weight")):
        var w = s.arg(String("weight"))
        basis = s.p.mul(basis, s.p.reshape(w, [m, 1])) if s.p.rank(w) == 1 else s.p.matmul(w, basis)
    return s.p.reshape(s.p.matmul(s.p.transpose(basis), x), call.out_shape.dims())


def _reconstruct(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(s, String("Z")) or not _at(s, String("basis")):
        return -1
    var basis = s.arg(String("basis"))
    var given = s.arg(String("Z"))
    var z = s.p.reshape(given, [s.p.dim(basis, 1), s.p.dim(given, 1) if s.p.rank(given) == 2 else 1])
    var made = s.p.matmul(basis, z)
    if _at(s, String("mean")):
        made = s.p.add(made, s.p.reshape(s.arg(String("mean")), [s.p.dim(basis, 0), 1]))
    return s.p.reshape(made, call.out_shape.dims())


def _first_of_pairs(mut s: RuleStatement, r: Int) raises -> Int:
    """i of the pairs i >= j of r numbers in their order, as values no gradient passes: of pair k = i (i + 1) / 2 + j the whole part of
    (sqrt(8 k + 1) - 1) / 2, a root that float32 takes exactly where it is whole."""
    var count = r * (r + 1) // 2
    var ones = s.p.full([count], Float32(1))
    var root = s.p.sqrt(s.p.add(s.p.scale(_counting(s.p, count), Float32(8)), ones))
    return s.p._unary(_FLOOR, s.p.scale(s.p.sub(root, ones), Float32(0.5)))


def _second_of_pairs(mut s: RuleStatement, first: Int) raises -> Int:
    """Their j, k - i (i + 1) / 2."""
    var count = s.p.dim(first, 0)
    var ones = s.p.full([count], Float32(1))
    var before = s.p.scale(s.p.mul(first, s.p.add(first, ones)), Float32(0.5))
    return s.p.sub(_counting(s.p, count), before)


def _rows(mut s: RuleStatement, x: Int, places: Int) raises -> Int:
    """Rows `places` (count,) of the matrix x."""
    return _index(s.p, x, [places], [s.p.dim(places, 0)])


def _galerkin(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(s, String("basis")):
        return -1
    var v = s.arg(String("basis"))
    var m = s.p.dim(v, 0)
    var r = s.p.dim(v, 1)
    var l = s.arg(String("test_basis")) if _at(s, String("test_basis")) else v
    var turned = s.p.transpose(l)
    var has_mean = _at(s, String("mean"))
    var mean = s.p.reshape(s.arg(String("mean")), [m, 1]) if has_mean else -1
    var a = s.arg(String("A"))
    if a >= 0 and s.p.rank(a) != 2 and (call.output == 1 or (call.output == 0 and has_mean)):  # (a linear operator's words)
        return -1
    var total = -1
    if call.output == 3:
        return s.p.matmul(turned, s.arg(String("B"))) if _at(s, String("B")) else -1
    if call.output == 0 and _at(s, String("c")):
        total = s.p.matmul(turned, s.p.reshape(s.arg(String("c")), [m, 1]))
    if a >= 0 and call.output == 1:
        total = s.p.matmul(turned, s.p.matmul(a, v))
    elif a >= 0 and call.output == 0 and has_mean:
        var moved = s.p.matmul(turned, s.p.matmul(a, mean))
        total = moved if total < 0 else s.p.add(total, moved)
    if _at(s, String("H")) and (call.output == 2 or has_mean):
        if not _at(s, String("H_index")):
            return -1
        var values = s.arg(String("H"))
        var count = s.p.dim(values, 0)
        var index = s.arg(String("H_index"))
        var at = List[Int]()
        for k in range(3):  # small-loop(the row, i and j of the entries)
            at.append(s.p.reshape(s.p.narrow(index, 0, k, 1), [count]))
        var tests = s.p.transpose(s.p.mul(_rows(s, l, at[0]), s.p.reshape(values, [count, 1])))
        var part: Int
        if call.output == 2:
            var i = _first_of_pairs(s, r)
            var j = _second_of_pairs(s, i)
            var one = s.p.transpose(_rows(s, v, at[1]))  # (a row a mode)
            var two = s.p.transpose(_rows(s, v, at[2]))
            var straight = s.p.mul(_rows(s, one, i), _rows(s, two, j))
            var other = s.p.mul(_rows(s, one, j), _rows(s, two, i))
            # (the entry of the other order, where the two are not one)
            var apart = s.p.reshape(s.p.compare(RULE_NE, i, j), [s.p.dim(i, 0), 1])
            var products = s.p.add(straight, s.p.mul(other, apart))
            part = s.p.matmul(tests, s.p.transpose(products))
        elif call.output == 1:
            var one = s.p.mul(_rows(s, mean, at[1]), _rows(s, v, at[2]))
            var two = s.p.mul(_rows(s, v, at[1]), _rows(s, mean, at[2]))
            part = s.p.matmul(tests, s.p.add(one, two))
        else:
            part = s.p.matmul(tests, s.p.mul(_rows(s, mean, at[1]), _rows(s, mean, at[2])))
        total = part if total < 0 else s.p.add(total, part)
    if total < 0:  # (0, which nothing moves)
        return s.hold(s.answer)
    return s.p.reshape(total, call.out_shape.dims())


# ---------------------------------------------------------------- operators fitted to data


def _over_largest(mut s: RuleStatement, x: Int) raises -> Int:
    """One over the largest number of the matrix x, (1, 1), which no gradient passes; 1 where every number is 0."""
    var most = s.p.reshape(s.p.worst(s.p.abs(s.hold(x))), [1, 1])
    var none = s.p.compare(RULE_EQ, most, s.p.number(most, Float32(0)))
    return s.hold(s.p.reciprocal(s.p.add(most, none)))


def _inference(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if not _at(s, String("states")) or not _at(s, String("ddts")):
        return -1
    var states = s.arg(String("states"))
    var r = s.p.dim(states, 0)
    var n = s.p.dim(states, 1)
    var form = call.text(String("modelform"), String("cAH"))
    var by: List[Int] = [-1, -1]  # one over the largest number of the states, and of the inputs, where a block reads them
    var names: List[String] = [String("c"), String("A"), String("H"), String("B")]
    var blocks = List[Int]()
    var weights = List[Int]()
    var first = 0
    var width = 0
    var p = 0
    for k in range(len(names)):  # small-loop(the four operators)
        if form.find(names[k]) < 0:
            continue
        var block: Int
        var over = 1 if k == 3 else 0
        if k == 3 and not _at(s, String("inputs")):
            return -1
        var given = s.arg(String("inputs")) if k == 3 else states
        if k > 0 and by[over] < 0:
            by[over] = _over_largest(s, given)
        if k == 0:
            block = s.p.full([n, 1], Float32(1))
        else:
            var z = s.p.mul(given, by[over])
            if k == 2:
                var i = _first_of_pairs(s, r)
                var j = _second_of_pairs(s, i)
                z = s.p.mul(_rows(s, z, i), _rows(s, z, j))
            block = s.p.transpose(z)
        var wide = s.p.dim(block, 1)
        if k == call.output:
            first = p
            width = wide
        p += wide
        blocks.append(block)
        var weight = s.p.full([wide], Float32(call.real(String("regularizer_") + names[k], 0.0)))
        for _ in range(k if k < 3 else 1):  # small-loop(the numbers of a product)
            weight = s.p.mul(weight, s.p.reshape(by[over], [1]))
        weights.append(weight)
    if width == 0:
        return -1
    # the penalty's rows are always written: rows of 0 change nothing
    var line = s.p.reshape(s.p.join(weights, 0), [1, p])
    var d = s.p.join([s.p.join(blocks, 1), s.p.mul(s.p.pattern(p, RULE_EQ), line)], 0)
    var right = s.p.join([s.p.transpose(s.arg(String("ddts"))), s.p.full([p, r], Float32(0))], 0)
    var still = s.hold(d)
    var sizes = s.p.sqrt(s.p.sum(s.p.mul(still, still), [0]))  # (1, p)
    var even = s.p.div(d, sizes)
    var known = s.hold(even)
    var found = s.p.call(String("linalg.lstsq"), [known, s.hold(right)], rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1), [p, r])
    var b = _as_pairs(s, s.hold(found))
    var moved = _real(s, _least(s, _as_pairs(s, known), _as_pairs(s, s.p.sub(even, known)), _as_pairs(s, right), b))
    var whole = s.p.div(moved, s.p.reshape(sizes, [p, 1]))
    var block = s.p.transpose(s.p.narrow(whole, 0, first, width))
    for _ in range(call.output if call.output < 3 else 1):  # small-loop(as above)
        block = s.p.mul(block, by[1 if call.output == 3 else 0])
    return s.p.add(s.hold(s.answer), _step(s, s.p.reshape(block, call.out_shape.dims())))


def _deim(call: RuleCall, mut s: RuleStatement) raises -> Int:
    if call.output != 1 or not _at(s, String("U")) or len(s.others) != 1:
        return -1
    var u = s.arg(String("U"))
    var k = s.p.dim(u, 1)
    var inside = s.p.transpose(_rows(s, u, s.others[0]))
    var made = s.p.call(String("linalg.solve"), [inside, s.p.transpose(u)], rule_mark(String("a"), 0) + ", " + rule_mark(String("b"), 1),
                        [k, s.p.dim(u, 0)])
    return s.p.transpose(made)


def reduced_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The formula of a function of this module; -1: none for these arguments."""
    if call.name == "dmd.pod":
        return _pod(call, s)
    if call.name == "dmd.pod_project":
        return _project(call, s)
    if call.name == "dmd.pod_reconstruct":
        return _reconstruct(call, s)
    if call.name == "dmd.galerkin_operators":
        return _galerkin(call, s)
    if call.name == "dmd.operator_inference":
        return _inference(call, s)
    return _deim(call, s)
