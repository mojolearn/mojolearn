# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DERIVATIVE RULE OF AN ESTIMATOR READS (lane w887, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)):
the fitted state's own attributes, and its own methods, as estimator nodes of the rule's programs
(autograd/member_node.mojo), so a rule holds no second reader of a state. Used by autograd/member_family.mojo (the forms every
family of classes has) and by the families' own rules, all over autograd/function_rule_kit.mojo. Part of the kit a rule is
written with: it imports no family.

CARE: built once per binding; an attribute read is one call of the library, of the attribute's size, when a recorded call
of a ruled method runs. State: none. Unsafe memory operations: none."""
from autograd.function_node_words import OPS_FUNCTION, fn_node_words
from autograd.function_rule_kit import RuleProgram, RuleCall, RuleBuild, rule_mark, RULE_EPS
from autograd.function_rule_kit import RULE_GT as _RULE_GT, RULE_LT as _RULE_LT  # lane w1100 (`member_link_pull`)
from autograd.function_rule_kit import RULE_EQ as _RULE_EQ, RULE_NE as _RULE_NE
from autograd.rankn import ShapeN
from autograd.rule_door import RULE_FIT_INPUT, RULE_FIT_NAMED, RULE_FIT_VALUE
from autograd.rule_op_words import OPS_ROW_ADJOINT, ROW_ADJOINT_LOG_SOFTMAX, ROW_ADJOINT_SOFTMAX  # lane w1110

#: the session operations the kit has no method for (autograd/ops_api.mojo OPS_*)
comptime MR_RELU = 6
comptime MR_SIGMOID = 7
comptime MR_TANH = 8
comptime MR_EXP = 9
comptime MR_LOG = 10
comptime _RESHAPE = 33
comptime _SOFTMAX = 42
comptime MR_FLOOR = 58
comptime MR_SIN = 61
comptime MR_CUMSUM = 75

#: the step at which a fitted affine map is asked for its matrix (`member_matrix`): a power of two, so that dividing by it
#: is exact, and large beside the offsets a map subtracts
comptime _STEP = Float32(1024)


def member_path(call: RuleCall, member: String) raises -> String:
    """"PCA.transform" and "components_" -> "PCA.components_"."""
    var dot = call.name.rfind(".")
    return String(call.name[byte=:dot]) + "." + member


def member_shaped(mut p: RuleProgram, value: Int, dims: List[Int]) raises -> Int:
    """`value` laid out as `dims`, by an operation of the program: a class presents a vector where there is one target, a
    matrix where there are more, so the extents the program states for the read are made true here."""
    var ints: List[Int] = [0]
    for k in range(len(dims)):  # small-loop(one to three axes)
        ints.append(dims[k])
    return p.node(_RESHAPE, [value], ints, List[Float32](), ShapeN.of(dims))


def member_read(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """Fitted attribute (or the answer of a method without arguments) `name` of the call's state (value `state` of
    program `p`), laid out as `dims`."""
    var words = fn_node_words(member_path(call, name), String("{\"@state\": {\"@input\": 0}}"))
    var held = p.node(OPS_FUNCTION, [state], words, List[Float32](), ShapeN.of(dims))
    return member_shaped(p, held, dims)


def member_keep(mut r: RuleBuild, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """`member_read` of the forward program, kept for the backward."""
    var v = member_read(r.forward, call, state, name, dims)
    return member_kept(r, v)


def member_whole(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """An attribute of whole numbers as float32 values (the session's `where` of a condition that holds everywhere reads
    integer words as their values: autograd/function_rules_linalg.mojo `rule_values`)."""
    var held = member_read(p, call, state, name, dims)
    var ones = p.full(dims, Float32(1))
    var zeros = p.full(dims, Float32(0))
    return p.pick(ones, held, zeros)


def member_kept(mut r: RuleBuild, v: Int) -> Int:
    """Value `v` of the forward program, for the backward."""
    r.forward.answer(v)
    r.saved.append(len(r.forward.p.outs) - 1)
    return r.backward.input(r.forward.shapes[v], False)


def member_over(call: RuleCall) -> Bool:
    """Whether every value of the fitted attribute that the rule's "#over limit name" names is above the limit; False
    where it was not read. One such name a rule."""
    for k in range(len(call.keys)):  # small-loop(a rule's parameters: one to four)
        if call.keys[k].startswith("#over "):
            return call.values[k].number != 0.0
    return False


def member_refuse(mut r: RuleBuild, words: String) raises:
    """The rule has no derivative for this state, whatever X is: a guard of one constant, so that a backward is refused in
    `words` (autograd/function_rule_kit.mojo, THE GUARD). A state that has one carries no guard for it."""
    var one = r.guard.full([1], Float32(1))
    r.refuse_if(one, words)


def member_finite(mut p: RuleProgram, v: Int, mut lost: Int) raises -> Int:
    """Value `v` with 0 where it holds an infinity or a NaN, and into `lost` the flag of those places (1.0 there): what a
    guard hands a factorization that raises on such a value, so that the refusal is the guard's words and never that
    error (audit w1100a). x - x is 0 for every finite x and a NaN for the others."""
    var none = p.number(v, Float32(0))
    var itself = p.sub(v, v)
    lost = p.compare(_RULE_NE, itself, none)
    return p.pick(lost, none, v)


def member_refuse_unsettled(mut r: RuleBuild, unsettled: Int, whole: Int, a: Int, size: Int, m: Int, words: String) raises:
    """The guard's one value and its `words`, for a rule by the implicit function theorem at a fit (glm/
    rules_implicit_fit.mojo, kernel_methods/rules_kernel_fits.mojo), from values of the guard's program: `unsettled`
    (1.0 where the condition does not hold), the condition itself `whole`, and the Hessian `a`, (size, size)."""
    ref q = r.guard
    # (audit w1100a) a value that left float32's range (exp of a large eta in a log link's slope) makes the Hessian or the
    # condition an infinity or a NaN: no comparison above holds for a NaN, and the library's svdvals raises on one. Such a
    # fit is refused in the guard's words: the places are found, and the factorization is given zeros there
    var lost_system = 0
    var held = member_finite(q, a, lost_system)
    var lost_point = 0
    _ = member_finite(q, whole, lost_point)
    var values = q.call(String("linalg.svdvals"), [held], rule_mark(String("a"), 0), [size])
    var largest = q.largest(values, [0])
    var least = q.scale(largest, RULE_EPS * Float32(max(m, size)))
    var singular = q.compare(_RULE_LT, values, least)
    var none = q.number(values, Float32(0))
    var empty = q.compare(_RULE_EQ, values, none)           # (a matrix of zeros: its largest value is 0 too)
    var worst_point = q.worst(unsettled)
    var worst_system = q.worst(singular)
    var worst_empty = q.worst(empty)
    var worst_lost = q.worst(lost_system)
    var worst_left = q.worst(lost_point)
    var partly = q.add(worst_point, worst_system)
    var mostly = q.add(partly, worst_empty)
    var nearly = q.add(mostly, worst_lost)
    var flagged = q.add(nearly, worst_left)
    r.refuse_if(flagged, words)


#: the name of the theta a kernel was cloned with among the settings a state depends on (autograd/ops_api.mojo `_member_take`):
#: no construction has a parameter of this name (a copula's own setting is "theta")
comptime MEMBER_FIT_THETA = "@theta"


def member_fit_named(call: RuleCall) -> Bool:
    """Whether the call's state was fitted on tensors that the node names one by one (autograd/rule_door.mojo RULE_FIT_NAMED)."""
    return call.whole("@fit", 0) == RULE_FIT_NAMED


def member_fit_input(call: RuleCall, name: String) -> Int:
    """The node's input that holds argument `name` of the state's fit, -1 where the fit was given none: the fit's tensors are the
    node's last inputs, in the order the values "@fit:.." count them."""
    var count = 0
    var place = -1
    for k in range(len(call.keys)):  # small-loop(the node's named values)
        if call.keys[k].startswith(RULE_FIT_INPUT):
            count += 1
            if String(call.keys[k][byte=5:]) == name:
                place = Int(call.values[k].integer)
    return len(call.in_shapes) - count + place if place >= 0 else -1


def member_fit_value(call: RuleCall, name: String) -> Int:
    """The place in the node's values of the other value `name` the state's fit was called with ("@fit=.."), -1: none."""
    return call.at(String(RULE_FIT_VALUE) + name)


def member_setting_refuse(call: RuleCall, mut r: RuleBuild) raises -> Bool:
    """The rule of a call whose state depends on settings given as tensors that no rule reads (autograd/member_node.mojo A
    SETTING THAT IS A TENSOR): the refusal, naming them, where the call says which they are; then True, and nothing is given,
    so a backward is refused in these words before any gradient is written (autograd/function_rules.mojo `_built`). False:
    the state depends on something else, and the class's own words hold."""
    var at = call.at("@fit")
    if at < 0 or call.values[at].text.byte_length() == 0:
        return False
    member_refuse(r, String("the estimator was made with ") + call.values[at].text + " given as a tensor that requires a "
                  + "gradient, and no rule gives its derivative: detach it, or give it as a number")
    return True


def member_items(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[List[Int]]) raises -> List[Int]:
    """The items of a LIST attribute (coefs_, rotations_, bsplines_), one read: item j laid out as dims[j]."""
    var words = fn_node_words(member_path(call, name), String("{\"@state\": {\"@input\": 0}}"))
    var first = p.node(OPS_FUNCTION, [state], words, List[Float32](), ShapeN.of(dims[0]))
    var items = List[Int]()
    for j in range(len(dims)):  # small-loop(a list attribute's items: layers, classes or columns)
        var one = first if j == 0 else p.output(first, j + 1, dims[j])  # (item j is output j + 1 of the one read)
        items.append(member_shaped(p, one, dims[j]))
    return items^


def member_method_one_on(mut p: RuleProgram, call: RuleCall, state: Int, x: Int, y: Int, name: String, dims: List[Int]) raises -> Int:
    """The estimator's own method `name` of the matrix `x` and the labels `y` + 1: beside its answer at y, the slope of an answer that
    is affine in the labels (lane w1249)."""
    var beyond = p.add(y, p.number(y, Float32(1)))
    var words = fn_node_words(member_path(call, name),
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"y\": {\"@input\": 2}}"))
    return member_shaped(p, p.node(OPS_FUNCTION, [state, x, beyond], words, List[Float32](), ShapeN.of(dims)), dims)


def member_method_of_fit(mut p: RuleProgram, call: RuleCall, state: Int, x: Int, y: Int, w: Int, name: String, dims: List[Int]) raises -> Int:
    """The estimator's own method `name` of what its state was fitted on: the rows `x`, the targets `y`, the sample weights `w` (-1:
    none), laid out as `dims`. Audit w1249a."""
    var members = String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}, \"y\": {\"@input\": 2}")
    var given: List[Int] = [state, x, y]
    if w >= 0:
        given.append(w)
        members += ", \"sample_weight\": {\"@input\": 3}"
    return member_shaped(p, p.node(OPS_FUNCTION, given, fn_node_words(member_path(call, name), members + "}"), List[Float32](),
                                   ShapeN.of(dims)), dims)


def member_method(mut p: RuleProgram, call: RuleCall, state: Int, x: Int, name: String, dims: List[Int]) raises -> Int:
    """The estimator's own method `name` of the matrix `x`, laid out as `dims`."""
    var words = fn_node_words(member_path(call, name),
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
    var y = p.node(OPS_FUNCTION, [state, x], words, List[Float32](), ShapeN.of(dims))
    return member_shaped(p, y, dims)


def member_method_output(mut p: RuleProgram, call: RuleCall, state: Int, x: Int, name: String, k: Int, dims: List[Int]) raises -> Int:
    """Visible output `k` of the estimator's own method `name` of the matrix `x` (kneighbors: 1, the rows' numbers), laid out as
    `dims`, as its first output is. Lane w1249."""
    var words = fn_node_words(member_path(call, name),
                              String("{\"@state\": {\"@input\": 0}, \"X\": {\"@input\": 1}}"))
    var y = p.node(OPS_FUNCTION, [state, x], words, List[Float32](), ShapeN.of(dims))
    var one = p.output(y, k, dims)
    return member_shaped(p, one, dims)


def member_matrix(mut p: RuleProgram, call: RuleCall, state: Int, name: String, d: Int, c: Int) raises -> Int:
    """The (d, c) matrix A of the fitted map Y = X A + b that method `name` is: its answers at s e_i less its answer at 0,
    over s. One call of d + 1 rows. Only for a map that is affine by its definition, on all of R^d."""
    var one = p.pattern(d, 0)
    var steps = p.scale(one, _STEP)
    var none = p.full([1, d], Float32(0))
    var rows = p.join([steps, none], 0)
    var y = member_method(p, call, state, rows, name, [d + 1, c])
    var at_steps = p.narrow(y, 0, 0, d)
    var at_none = p.narrow(y, 0, d, 1)
    var rise = p.sub(at_steps, at_none)
    return p.scale(rise, Float32(1) / _STEP)


def member_softmax(mut p: RuleProgram, a: Int) -> Int:
    """The softmax of a matrix's rows."""
    var shape = p.shapes[a]
    return p.node(_SOFTMAX, [a], [1], List[Float32](), shape)


def member_class_pull(mut p: RuleProgram, g: Int, y: Int, logs: Bool) raises -> Int:
    """The gradient of the scores Z (n, k) under Y = softmax(Z) a row, or its logarithm (`logs`): the session's own
    derivative of its softmax and log_softmax (autograd/row_adjoint.mojo), one launch over the rows."""
    var words: List[Int] = [ROW_ADJOINT_LOG_SOFTMAX if logs else ROW_ADJOINT_SOFTMAX, 1]
    var shape = p.shapes[y]
    return p.node(OPS_ROW_ADJOINT, [y, g], words, List[Float32](), shape)


struct MemberLink(Copyable, Movable):
    """How a linear model's answer Y = h(Z), Z = X W^T + b, depends on Z (lane w1100), one body for the rule of the method
    (autograd/member_family.mojo `_linear`) and the rule through the method's fit (glm/rules_implicit_fit.mojo): whether a rule serves these arguments, how many columns Z has,
    and which form h' takes."""
    var served: Bool
    var targets: Int
    var classes: Bool
    var logs: Bool
    var mean: Bool
    var sigmoid: Bool
    var bounds: Int
    var k: Int

    def __init__(out self):
        self.served = False
        self.targets = 1
        self.classes = False
        self.logs = False
        self.mean = False
        self.sigmoid = False
        self.bounds = -1
        self.k = 1

    def reads_answer(self) -> Bool:
        """Whether h' is written with the answer Y itself (kept by the forward)."""
        return self.classes or self.mean or self.sigmoid


def member_link_of(call: RuleCall, link: String) -> MemberLink:
    """The link of a linear model's method (the fifth column of its line), read once per binding; `served` False where
    `_linear` had no rule: one class's probability, a loss of SGDClassifier that is not the logistic one, clip_bounds
    that are no pair."""
    var form = MemberLink()
    form.k = call.out_shape.d[1] if call.out_shape.ndim == 2 else 1
    form.classes = link == "logistic" or link == "log_logistic"
    form.logs = link == "log_logistic"
    if form.classes and form.k < 2:
        return form^
    if call.named("loss") and (call.text("loss", String("hinge")) != "log_loss" or form.k != 2):
        return form^  # (more classes: each one's sigmoid over their sum; another loss: a piecewise map)
    form.targets = 1 if form.classes and form.k == 2 else form.k
    form.mean = link == "exp"
    if link == "tweedie":
        var word = call.text("link", String("auto"))
        form.mean = word == "log" or (word == "auto" and call.real("power", 0.0) > 0.0)
    form.sigmoid = link == "sigmoid"
    form.bounds = call.at("clip_bounds")  # (a propensity on a bound is the bound, a constant)
    if call.named("clip_bounds") and (form.bounds < 0 or len(call.values[form.bounds].numbers) != 2):
        return form^
    form.served = True
    return form^


def member_link_pull(mut p: RuleProgram, call: RuleCall, form: MemberLink, g: Int, y: Int) raises -> Int:
    """The gradient of Z under Y = h(Z): `g` the gradient of Y, `y` the kept answer (-1 where the link reads none). The
    statements `_linear` made, in their order."""
    var dz = g
    if form.sigmoid:
        var one = p.number(y, Float32(1))
        var rest = p.sub(one, y)
        var slope = p.mul(y, rest)
        dz = p.mul(g, slope)
        if form.bounds >= 0:
            var least = p.number(y, Float32(call.values[form.bounds].numbers[0]))
            var most = p.number(y, Float32(call.values[form.bounds].numbers[1]))
            var above = p.compare(_RULE_GT, y, least)
            var below = p.compare(_RULE_LT, y, most)
            var free = p.mul(above, below)
            dz = p.mul(dz, free)
    elif form.mean:
        dz = p.mul(g, y)
    elif form.classes:
        dz = member_pair_pull(p, g, y, form.logs) if form.k == 2 else member_class_pull(p, g, y, form.logs)
    return dz


def member_pair_pull(mut p: RuleProgram, g: Int, y: Int, logs: Bool) raises -> Int:
    """The gradient (n, 1) of the one score z of two classes under Y = (1 - s, s), s = 1 / (1 + e^-z), or its logarithm
    (`logs`): (G1 - G0) Y0 Y1, or G1 P0 - G0 P1 with P = e^Y. ONE BODY of the linear, kernel and network classifiers."""
    var g0 = p.narrow(g, 1, 0, 1)
    var g1 = p.narrow(g, 1, 1, 1)
    var y0 = p.narrow(y, 1, 0, 1)
    var y1 = p.narrow(y, 1, 1, 1)
    if logs:
        var p0 = p._unary(MR_EXP, y0)
        var p1 = p._unary(MR_EXP, y1)
        var up = p.mul(g1, p0)
        var down = p.mul(g0, p1)
        return p.sub(up, down)
    var apart = p.sub(g1, g0)
    var both = p.mul(y0, y1)
    return p.mul(apart, both)
