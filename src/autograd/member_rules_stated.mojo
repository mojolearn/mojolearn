# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ESTIMATORS' METHODS AS THEIR OWN FORMULAS (lane w1106, 2026-12-29; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)): the frame of
autograd/function_rule_state.mojo around a method whose answer is a formula of its own arrays, of the arrays its state was fitted on
and of the state's attributes. One line of MEMBER_RULES a method, form `stated`, its last column the statement's word:

  scores       PCA, ClassicalMDS (Euclidean) .fit_transform: Fc V, V the leading eigenvectors of Fc'Fc, F the rows and Fc the
               centred ones; for no more rows than columns U sqrt(w), U and w of Fc Fc'. Whitened: over the deviations. Each
               component in the sign answered
  chosen       a selector's fit_transform: the columns it kept, read from the answer: column k of X is answer j where they are
               equal bit for bit in every row (equal columns share). Which columns are kept is constant
  robust       RobustScaler.fit_transform: x_prep/rules_columns.mojo's formula of preprocessing.robust_scale
  centred      KernelCenterer.fit_transform: K less its columns' means, less its rows' means, plus the mean of all
  forecast     VAR.forecast in the observations it starts from: y_t = sum of A_i y_(t - i), the terms of time and the intercept
               being constants of the fit
  covariance, precision   covariance_, and get_precision and precision_, of EmpiricalCovariance, ShrunkCovariance, LedoitWolf and
               OAS THROUGH THE FIT, in the rows they were fitted on
  the methods whose slope the answer and the fitted numbers tell: autograd/member_rules_answers.mojo
  new rows placed by a fitted factorization, topic model, embedding or site model: autograd/member_rules_placed.mojo

WHICH ARRAYS. The call's own by their names, and "@fit_X" for the rows a state was fitted on (the node's last input, autograd/
ops_api.mojo `_member_graph`). The state itself is no array of the statement: its attributes are read by the forward program and kept
(`names`, `dims`), and again by the guard's.

REFUSED in words, by the class's or here: randomized components, a state made with a setting that is a tensor, equal eigenvalues.
CARE: once per node, set of shapes and of parameters; the loops are over steps of a forecast and lags. State: none. Unsafe memory
operations: none."""
from autograd.function_rule_kit import RuleBuild, RuleCall, RuleProgram, RULE_EQ
from autograd.function_rule_state import RuleStatement, STATED_NO_RULE, stated_close
from covariance.rules_covariance import tables_shrunk
from x_prep.rules_columns import tables_robust
from autograd.member_rule_kit import member_kept, member_method, member_read, member_setting_refuse
from autograd.member_rules_answers import ANSWERS_OF_X, answers_reads, answers_serves, answers_state
from autograd.member_rules_series import member_series_rule, series_serves  # lane w1106d
from autograd.member_rules_placed import placed_reads, placed_serves, placed_state
# (its number in the table of rules is its line's: autograd/member_rules.mojo)

comptime _FIT_ROWS = "@fit_X"
comptime _MOST_COMPARED = 67108864


def member_stated_rule(call: RuleCall, mut r: RuleBuild, word: String, state: Int, given: Int) raises -> Bool:
    """The programs of the method's statement `word` into `r`; False: no rule for this call. `given`: what the state was fitted on
    ("@fit": 1 for rows alone), 0 for a state that depends on no tensor."""
    if series_serves(word):  # lane w1106d: a forecast through its fit's optimum (autograd/member_rules_series.mojo)
        return member_series_rule(call, r, word, state, given)
    if state < 0 or call.output != 0 or call.complex:
        return False
    var through = word == "covariance" or word == "precision"
    if through != (given == 1):
        return member_setting_refuse(call, r)
    # the call without its state, and with the rows of the fit by a name of their own
    var keys = List[String]()
    var inputs = List[Int]()
    for k in range(len(call.array_keys)):  # small-loop(the call's arrays)
        if call.array_inputs[k] != state:
            keys.append(call.array_keys[k].copy())
            inputs.append(call.array_inputs[k])
    if through:
        keys.append(String(_FIT_ROWS))
        inputs.append(len(call.in_shapes) - 1)
    for k in range(len(inputs)):  # small-loop(as above)
        if call.in_ids[inputs[k]] and keys[k] != "y":  # (labels a selector was given are names: no part of the formula)
            return False
    var own = RuleCall(call.name, call.keys, call.values, keys, inputs, call.in_shapes, call.in_ids, call.out_shape, 0, False)
    own.door = call.door  # lane w1110 (autograd/rule_door.mojo THE DOOR IS AN ADDRESS)
    var names = List[String]()
    var dims = List[List[Int]]()
    var told = answers_serves(word)
    var placed = placed_serves(word)
    if told:
        if not answers_reads(call, word, names, dims):
            return False
    elif placed:
        if not placed_reads(call, word, names, dims):
            return False
    else:
        _attributes(call, word, names, dims)
    for side in range(2):  # small-loop(the backward's program, then the guard's)
        var s = _opened(call, own, r, side, state, names, dims)
        var y: Int
        if told:
            y = answers_state(own, s, word)
        elif placed:
            y = placed_state(own, s, word)
        else:
            y = _state(own, s, word)
        if y < 0:
            return False
        try:
            stated_close(own, r, s, y)
        except e:
            if String(e).startswith(STATED_NO_RULE):
                return False
            raise e^
    return True


def _opened(call: RuleCall, own: RuleCall, mut r: RuleBuild, side: Int, state: Int, names: List[String],
            dims: List[List[Int]]) raises -> RuleStatement:
    """`stated_open` (autograd/function_rule_state.mojo) with the state's attributes `names` for the function's other outputs."""
    var s = RuleStatement(own, side)
    for k in range(len(own.array_keys)):  # small-loop(the statement's arrays)
        s.needs.append(r.wants(own.array_inputs[k]))
    if side == 0:
        for k in range(len(own.array_keys)):  # small-loop(as above)
            s.given.append(r.keep_input(own.array_inputs[k]))
        s.answer = r.keep_answer()
        for k in range(len(names)):  # small-loop(the attributes: none or one)
            var held = _read_of(r.forward, call, state, names[k], dims[k])
            s.others.append(member_kept(r, held))
        s.g = r.gradient()
        swap(s.p, r.backward)
        return s^
    for k in range(len(own.array_keys)):  # small-loop(as above)
        s.given.append(own.array_inputs[k])
    s.answer = r.n
    for k in range(len(names)):  # small-loop(as above)
        s.others.append(_read_of(r.guard, call, state, names[k], dims[k]))
    swap(s.p, r.guard)
    s.g = s.p.full(own.out_shape.dims(), Float32(1))
    return s^


def _read_of(mut p: RuleProgram, call: RuleCall, state: Int, name: String, dims: List[Int]) raises -> Int:
    """One thing a statement reads of the state: an attribute, or, marked ANSWERS_OF_X, the state's method of that name on the
    call's X (a program whose inputs are the node's: the forward's and the guard's)."""
    if not name.startswith(ANSWERS_OF_X):
        return member_read(p, call, state, name, dims)
    return member_method(p, call, state, call.array("X"), String(name[byte=ANSWERS_OF_X.byte_length():]), dims)


def _attributes(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]):
    """The state's attributes the statement `word` reads, and their extents."""
    if word == "forecast" and call.out_shape.ndim == 2:
        names.append(String("coefs"))
        dims.append([call.whole("#coefs", 0), call.out_shape.d[1]])


def _state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    if word == "forecast":
        return _forecast(call, s)
    var x = s.arg(String(_FIT_ROWS))
    if x < 0:
        x = s.arg(String("X"))
    if x < 0:
        x = s.arg(String("K"))
    if x < 0 or s.p.rank(x) != 2 or call.out_shape.ndim != 2:
        return -1
    if word == "scores":
        return _scores(call, s, x)
    if word == "chosen":
        return _chosen(call, s, x)
    if word == "robust":
        return tables_robust(call, s, x)
    if word == "centred":
        var by_column = s.p.sub(x, s.mean(x, [0]))
        return s.p.sub(by_column, s.mean(by_column, [1]))
    var made = tables_shrunk(call, s, x, _shrinkage_of(call.name), call.real("shrinkage", 0.1), 0)
    if made < 0 or word == "covariance":
        return made
    return s.call(String("linalg.inv"), [String("a")], [made], s.p.dims(made))


def _shrinkage_of(name: String) -> String:
    """How the class shrinks: covariance/rules_covariance.mojo `tables_shrunk`'s word."""
    if name.startswith("LedoitWolf."):
        return String("ledoit_wolf")
    if name.startswith("OAS."):
        return String("oas")
    return String("given") if name.startswith("ShrunkCovariance.") else String("none")


# ================================================================================================ the statements
def _scores(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    if call.out_shape.d[0] != n or c > min(n, d) or call.truth("whiten", False) and n < 2:
        return -1
    var solver = call.text("svd_solver", String("auto"))
    if solver == "randomized" or solver == "arpack" or call.text("metric", String("euclidean")) != "euclidean":
        return -1
    var rows = s.p.sub(x, s.mean(x, [0]))
    var turned = s.p.transpose(rows)
    var dual = n <= d
    var m = n if dual else d
    var square = s.p.matmul(rows, turned) if dual else s.p.matmul(turned, rows)
    var values = s.call(String("linalg.eigh"), [String("a")], [square], [m])
    var vectors = s.part(values, 1, [m, m])
    # (ascending there: the leading ones from the last back)
    var leading = s.p.narrow(s.p.flip(vectors, [1]), 1, 0, c)
    var sizes = s.p.reshape(s.p.narrow(s.p.flip(values, [0]), 0, 0, c), [1, c])
    var made: Int
    if dual:
        made = leading if call.truth("whiten", False) else s.p.mul(leading, s.p.sqrt(sizes))
    else:
        made = s.p.matmul(rows, leading)
        if call.truth("whiten", False):
            made = s.p.div(made, s.p.sqrt(sizes))
    if call.truth("whiten", False):
        made = s.p.mul(made, s.p.reshape(s.p.sqrt(s.constant(Float64(n - 1))), [1, 1]))
    # a component's sign is a choice of the fit, and constant
    var answered = s.hold(s.p.reshape(s.answer, [n, c]))
    var along = s.p.sum(s.p.mul(answered, s.hold(made)), [0])
    return s.p.mul(made, s.p.sign(along))


def _chosen(call: RuleCall, mut s: RuleStatement, x: Int) raises -> Int:
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var c = call.out_shape.d[1]
    if call.out_shape.d[0] != n or c < 1 or n * d * c > _MOST_COMPARED:
        return -1
    var still = s.p.reshape(s.hold(x), [n, d, 1])
    var kept = s.p.reshape(s.hold(s.p.reshape(s.answer, [n, c])), [n, 1, c])
    var differ = s.p.sum(s.p.sub(s.p.full([n, d, c], Float32(1)), s.p.compare(RULE_EQ, still, kept)), [0])
    var apart = s.p.reshape(differ, [d, c])
    var same = s.hold(s.p.compare(RULE_EQ, apart, s.p.number(apart, Float32(0))))
    # (a column with a missing value equals none: 0 / 0, which the guard refuses)
    return s.p.div(s.p.matmul(x, same), s.p.sum(same, [0]))


def _forecast(call: RuleCall, mut s: RuleStatement) raises -> Int:
    """VAR's recursion from the last observations given."""
    var y = s.arg(String("X"))
    if y < 0:
        y = s.arg(String("y"))
    if y < 0 or s.p.rank(y) != 2 or call.out_shape.ndim != 2 or len(s.others) != 1:
        return -1
    var steps = call.out_shape.d[0]
    var width = call.out_shape.d[1]
    var lags = s.p.dim(s.others[0], 0) // max(width, 1)
    var n = s.p.dim(y, 0)
    if s.p.dim(y, 1) != width or lags < 1 or lags > n:
        return -1
    var held = s.others[0]
    var coefs = s.hold(held)
    var lines = List[Int]()  # the last `lags` observations, then the forecasts, each (1, width)
    for k in range(lags):  # small-loop(the lags)
        lines.append(s.p.narrow(y, 0, n - lags + k, 1))
    for _ in range(steps):  # driver-loop: over the forecast's steps, each of which reads the ones before it
        var made = -1
        for i in range(lags):  # small-loop(the lags)
            var a = s.p.transpose(s.p.narrow(coefs, 0, i * width, width))
            var term = s.p.matmul(lines[len(lines) - 1 - i], a)
            made = term if made < 0 else s.p.add(made, term)
        lines.append(made)
    var answers = List[Int]()
    for k in range(steps):  # small-loop(the forecast's steps)
        answers.append(lines[lags + k])
    return s.p.join(answers, 0)
