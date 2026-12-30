# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PENALIZED PATHS OF THE LINEAR MODELS BY THEIR OPTIMALITY CONDITIONS (lane w1106g, 2026-12-30; docs/plans/SCIENTIFIC_COMPOSITION.md part
(d), T4; beside the functions since lane w1110d, answered by x_linear/rule_rows_linear.mojo), over autograd/
function_rule_state.mojo: one linear system of the problem's size, the solver's iterations unread.

  linear_model.lasso_path, enet_path on the coefficients that are not 0: X'(y - X w) = n a r sign(w) + n a (1 - r) w, a the path's own
  linear_model.lars_path, _gram      at a step of the path the correlations of the columns in it, and of the one that enters or leaves
                                     there, are equal: that gives the coefficients and the correlation together
  svm.l1_min_c                       its formula

WHICH COEFFICIENTS ARE IN: the solvers write exact zeros. REFUSED in words: two columns that enter a path at one step.

CARE: once per node, output and set of shapes. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ
from autograd.function_rule_parts import FITS_FIRST
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_support import _in, _moving, _solve

comptime PATHS_OF_FITS = FITS_FIRST + 1

comptime _MOST_VALUES = 67108864


def fit_paths_find(name: String) -> Int:
    """The rule of function `name`, -1 for a function without one here."""
    var found = (name == "linear_model.lasso_path" or name == "linear_model.enet_path" or name == "linear_model.lars_path"
                 or name == "linear_model.lars_path_gram" or name == "svm.l1_min_c")
    return PATHS_OF_FITS if found else -1


def fit_paths_words(name: String) -> String:
    """What the refusal of an argument without a rule adds. Error path only."""
    if fit_paths_find(name) < 0:
        return String("")
    if name == "svm.l1_min_c":
        return String(". Its rule serves the data; the settings are constants")
    return String(". Its rule serves the alphas and the coefficients of one dense target, the whole path")


def fit_paths_outputs(call: RuleCall, mut outputs: List[Int], mut dims: List[List[Int]]) raises:
    """The other output a path's statement reads: the coefficients for the alphas, the alphas for the coefficients."""
    if call.name == "svm.l1_min_c" or call.output > 1:
        return
    var x = call.array("X")
    if x < 0:
        x = call.array("Gram")
    if x < 0 or call.in_shapes[x].ndim != 2:
        return
    var d = call.in_shapes[x].d[1]
    if call.output == 0 and call.out_shape.ndim == 1:
        outputs = [1]
        dims = [[d, call.out_shape.d[0]]]
    elif call.output == 1 and call.out_shape.ndim == 2:
        outputs = [0]
        dims = [[call.out_shape.d[1]]]


def fit_paths_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """The function's formula for the output asked for, -1 where these arguments have none here."""
    if call.complex:
        return -1
    if call.name == "svm.l1_min_c":
        return _least_c(call, s)
    return _angles(call, s) if call.name.startswith("linear_model.lars_") else _shrunk(call, s)


# ================================================================================================ penalized least squares
def _shrunk(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or len(s.others) != 1 or s.p.rank(x) != 2 or s.p.shapes[y].count() != s.p.dim(x, 0) or call.output > 1:
        return -1
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var known = s.p.line(s.answer if call.output == 0 else s.others[0])  # the alphas
    var count = s.p.dim(known, 0)
    if count * d * d > _MOST_VALUES:
        return -1
    var share = call.real("l1_ratio", 0.5) if call.name.endswith("enet_path") else 1.0
    var column = s.p.reshape(y, [n, 1])
    var turned = s.p.transpose(x)
    var products = s.p.matmul(turned, column)  # (d, 1)
    var alphas = known
    var at = call.at("alphas")
    var own = s.arg(String("alphas"))
    if own >= 0:
        if s.p.shapes[own].count() != count:
            return -1
        # (the function takes them from the greatest down, whatever the order they were given in)
        var falling = s.p.flip(s.sorted(s.p.reshape(own, [1, count])), [1])
        alphas = s.p.add(known, _moving(s, s.p.line(falling)))
    elif at < 0 or (len(call.values[at].numbers) == 0):
        # the grid falls from the least alpha that leaves no coefficient, the greatest |X'y| / (n r), by fixed ratios
        if share <= 0.0 or s.arg(String("Xy")) >= 0:
            return -1
        # (of coefficients that are not below 0, the greatest X'y itself)
        var most = s.p.worst(products if call.truth("positive", False) else s.p.abs(products))
        s.refuse(s.formula(String("1-le(abs(m/k-a),0.002*a)"), [String("m"), String("k"), String("a")],
                           [s.hold(most), s.constant(Float64(n) * share), s.p.narrow(known, 0, 0, 1)]),
                 String("the grid does not begin at the least alpha that leaves no coefficient"))
        alphas = s.p.mul(known, s.p.div(most, s.hold(most)))
    if call.output == 0:
        return s.p.scale(alphas, Float32(1))
    var code = s.p.transpose(s.p.reshape(s.answer, [d, count]))  # (count, d)
    var inside = _in(s, code)
    var level = s.p.reshape(alphas, [count, 1])
    # what is 0 on the coefficients that are in: X'y - X'X w - n a (r sign(w) + (1 - r) w)
    var gram = s.p.matmul(turned, x)
    var pull = s.p.add(s.p.scale(s.p.sign(code), Float32(Float64(n) * share)), s.p.scale(code, Float32(Float64(n) * (1.0 - share))))
    var short = s.p.sub(s.p.sub(s.p.transpose(products), s.p.matmul(code, gram)), s.p.mul(level, pull))
    s.refuse(s.formula(String("i*(1-le(abs(r),0.02*l*k+0.001*m))"), [String("i"), String("r"), String("l"), String("k"), String("m")],
                       [inside, s.hold(short), s.hold(level), s.p.full([1, 1], Float32(n)),
                        s.hold(s.p.reshape(s.p.worst(s.p.abs(products)), [1, 1]))]),
             String("the solver stopped before a solution"))
    var step = s.p.mul(inside, _moving(s, short))
    var both = s.p.mul(s.p.reshape(inside, [count, d, 1]), s.p.reshape(inside, [count, 1, d]))
    var held_out = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var ridge = s.p.add(s.p.mul(s.p.scale(level, Float32(Float64(n) * (1.0 - share))), inside), held_out)
    var unit = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, d, d])
    var system = s.hold(s.p.add(s.p.mul(s.p.reshape(gram, [1, d, d]), both), s.p.mul(unit, s.p.reshape(ridge, [count, d, 1]))))
    var moved = _solve(s, system, s.p.reshape(step, [count, d, 1]))
    return s.p.transpose(s.p.add(code, s.p.reshape(moved, [count, d])))


def _angles(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """At step k of a least-angle path the columns in it, and the one that enters or leaves there, have one correlation C with the
    residual: G_i w + s_i C = b_i for each of them, w_i = 0 for the others. At the last step C is what the path was stopped at."""
    var by_gram = call.name.endswith("_gram")
    var gram: Int
    var products: Int
    var n: Int
    if by_gram:
        gram = s.arg(String("Gram"))
        products = s.arg(String("Xy"))
        n = call.whole("n_samples", 0)
        if gram < 0 or products < 0 or s.p.rank(gram) != 2 or n < 1:
            return -1
    else:
        var x = s.arg(String("X"))
        var y = s.arg(String("y"))
        if x < 0 or y < 0 or s.p.rank(x) != 2 or s.arg(String("Gram")) >= 0 or s.arg(String("Xy")) >= 0:
            return -1
        n = s.p.dim(x, 0)
        if s.p.shapes[y].count() != n:
            return -1
        gram = s.p.matmul(s.p.transpose(x), x)
        products = s.p.matmul(s.p.transpose(x), s.p.reshape(y, [n, 1]))
    if len(s.others) != 1 or call.output > 1:
        return -1
    var d = s.p.dim(gram, 0)
    var alphas = s.p.line(s.answer if call.output == 0 else s.others[0])
    var steps = s.p.dim(alphas, 0)
    if s.p.shapes[products].count() != d or steps < 2 or steps * (d + 1) * (d + 1) > _MOST_VALUES:
        return -1
    var coefs = s.p.transpose(s.p.reshape(s.others[0] if call.output == 0 else s.answer, [d, steps]))  # (steps, d)
    var inside = _in(s, coefs)
    var signs = s.p.sign(coefs)
    var next_signs = s.p.pad(s.p.narrow(signs, 0, 1, steps - 1), 0, 0, 1)
    var last_signs = s.p.pad(s.p.narrow(signs, 0, 0, steps - 1), 0, 1, 0)
    # the column at the edge: out at this step and in at the one after, or in at the one before
    var out_of = s.p.sub(s.p.number(inside, Float32(1)), inside)
    var other = s.formula(String("where(eq(a,0),b,a)"), [String("a"), String("b")], [next_signs, last_signs])
    var edge = s.hold(s.p.mul(out_of, other))  # (steps, d): its sign
    var ends = s.p.pad(s.p.full([1, 1], Float32(1)), 0, steps - 1, 0)  # 1 at the last step
    var found = s.p.sum(s.p.abs(edge), [1])
    s.refuse(s.formula(String("where(l,0,where(eq(f,1),0,1))"), [String("l"), String("f")], [ends, found]),
             String("two columns enter or leave the path at one step, and which comes first is a choice"))
    # (the last step's correlation does not move only where the path reached alpha_min: cut by max_iter it is the next column's)
    s.refuse(s.formula(String("1-le(abs(l-m),0.00001*(f+abs(m)))"), [String("l"), String("m"), String("f")],
                       [s.p.narrow(alphas, 0, steps - 1, 1), s.constant(call.real("alpha_min", 0.0)), s.p.narrow(alphas, 0, 0, 1)]),
             String("max_iter cut the path before alpha_min, and which column would be next is not told"))
    edge = s.p.mul(edge, s.p.sub(s.p.number(ends, Float32(1)), ends))
    # the system of each step, of d + 1 unknowns
    var unit = s.p.reshape(s.p.pattern(d, RULE_EQ), [1, d, d])
    var held_gram = s.p.reshape(s.hold(gram), [1, d, d])
    var above = s.p.add(s.p.mul(held_gram, s.p.reshape(inside, [steps, d, 1])), s.p.mul(unit, s.p.reshape(out_of, [steps, d, 1])))
    var side = s.p.reshape(signs, [steps, d, 1])
    var at_edge = s.p.reshape(s.p.matmul(s.p.abs(edge), s.hold(gram)), [steps, 1, d])
    var corner = s.p.reshape(s.p.add(s.p.sum(edge, [1]), ends), [steps, 1, 1])
    var system = s.hold(s.p.join([s.p.join([above, side], 2), s.p.join([at_edge, corner], 2)], 1))
    # b - G w - s C, w and C held: how the data moves each equation
    var level = s.p.scale(s.p.reshape(alphas, [steps, 1]), Float32(n))
    var short = s.p.sub(s.p.reshape(products, [1, d]), s.p.matmul(coefs, gram))  # (steps, d)
    var moves = _moving(s, short)
    var first = s.p.reshape(s.p.mul(moves, inside), [steps, d, 1])
    var second = s.p.reshape(s.p.sum(s.p.mul(moves, s.p.abs(edge)), [1]), [steps, 1, 1])
    var moved = s.p.reshape(_solve(s, system, s.p.join([first, second], 1)), [steps, d + 1])
    if call.output == 0:
        return s.p.line(s.p.scale(s.p.add(level, s.p.narrow(moved, 1, d, 1)), Float32(1.0 / Float64(n))))
    return s.p.transpose(s.p.add(coefs, s.p.narrow(moved, 1, 0, d)))


# ================================================================================================ a bound
def _least_c(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """1/2 (squared hinge) or 2 (log) over the greatest |sum of the rows of a class less those of the others|, by column."""
    var x = s.arg(String("X"))
    var y = s.arg(String("y"))
    if x < 0 or y < 0 or s.p.rank(x) != 2 or s.p.shapes[y].count() != s.p.dim(x, 0) or call.output != 0 or s.wants(String("y")):
        return -1
    var n = s.p.dim(x, 0)
    if n > 8192:
        return -1
    var same = s.p.compare(RULE_EQ, s.p.reshape(y, [n, 1]), s.p.reshape(y, [1, n]))
    var signs = s.hold(s.p.sub(s.p.scale(same, Float32(2)), s.p.number(same, Float32(1))))
    var most = s.p.worst(s.p.abs(s.p.matmul(signs, x)))
    if call.truth("fit_intercept", True):
        var level = s.p.worst(s.p.abs(s.p.scale(s.p.sum(signs, [1]), Float32(call.real("intercept_scaling", 1.0)))))
        most = s.most_of(most, s.hold(level))
    var above = 2.0 if call.text("loss", String("squared_hinge")) == "log" else 0.5
    var made = s.p.div(s.constant(above), most)
    stated_checked(s, made, s.answer, "0.0001")
    return made
