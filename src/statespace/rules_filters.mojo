# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KALMAN FILTERS' ANSWERS IN THE OBSERVATIONS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)), answered by
tsa/rule_rows_forecasters.mojo: filter, smooth and loglikelihood of KalmanFilter, ExtendedKalmanFilter and UnscentedKalmanFilter are the
recursion of statespace/kalman.mojo and statespace/nonlinear.mojo, written again step by step, with the model's matrices read from the
state. x a row, P the covariance, Q and R the noises:

  predict    linear        x F' + b,  F P F' + Q
             extended      f(x),  J P J' + Q, J the Jacobian of f at x
             unscented     Y = f(points of (x, P)): w Y,  (Y - w Y)' c (Y - w Y) + Q
  update     v = z - h(x),  S = H P H' + R,  W = S^-1 H P:  x + v W,  P - (H P)' W    (extended: H the Jacobian of h at x)
             unscented     Z = h(points): S and the cross-covariance from the points' deviations
  likelihood -1/2 (m log 2 pi + log det S + v S^-1 v) a step
  smooth     C' = P_p^-1 F P:  x + (x_next - x_p) C',  P + C (P_next - P_p) C'

f and h are the built-in models (constant_velocity, constant_turn; position, range_bearing), and a bearing's difference is wrapped, which
moves it by whole turns, held constant. The square-root forms answer the same numbers and have the same derivative.
THE CALLER'S OWN f and h (transition_functions, observation_functions: the paths of two saved programs of the state) are asked of the library at the
states of each step, and their Jacobians too, as they move (optimize/rule_program_at.mojo): one evaluation at all the points of a step for the unscented
filter, and for the extended one an evaluation of a derived program a number of a Jacobian. What a program holds inside is a constant.
REFUSED, in words: a missing observation (NaN), matrices that change with time, more than 128 steps or a state of more than 12 numbers, and an extended
filter over programs whose Jacobians hold more than _MOST_SLOPES numbers over its steps (statespace.ensemble_kalman_filter takes the same programs).

CARE: once per node, output and set of shapes; the loop is over the steps, each of which starts from the one before it. State: none.
Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_EQ, RULE_NE
from autograd.function_rule_state import RuleStatement, stated_checked
from core.member_schema_types import SCHEMA_VALUE_BOOL, SchemaValue
from optimize.program_slopes import ProgramSlopes
from optimize.rule_arguments import rule_quoted
from optimize.rule_program_at import ProgramAt

comptime _MOST_STEPS = 128
comptime _MOST_STATE = 12
#: the numbers of the programs' Jacobians one rule writes out, over its steps: each is an evaluation of a derived program
comptime _MOST_SLOPES = 1024
comptime _LOG_2PI = 1.8378770664093453

comptime _LINEAR = 0
comptime _EXTENDED = 1
comptime _UNSCENTED = 2

#: a turn's two lengths at the rate w over the time t, by their series below |w t| = 0.25 (statespace/nonlinear.mojo `_ct_coef`)
comptime _TURN: StaticString = "u=w*t; v=u*u; n=lt(abs(u),0.25); d=where(n,1,w); "
comptime _ALONG: StaticString = "where(n,t*(1+v*(v*(1/120-v/5040)-1/6)),sin(u)/d)"
comptime _ACROSS: StaticString = "where(n,t*u*(1/2+v*(v*(1/720-v/40320)-1/24)),(1-cos(u))/d)"


def filters_serve(word: String) -> Bool:
    """Whether `word` is one of the statements here."""
    return word == "filtered" or word == "smoothed" or word == "likelihood"


struct FilterModel(Movable):
    """What a filter's state was made with, as values of the statement."""
    var kind: Int
    var k: Int
    var m: Int
    var turns: Bool
    var bears: Bool
    #: the caller's own f and h, each the JSON of its program's path ("": the built-in models)
    var moves: String
    var sees: String
    var step: Int
    var sensor: List[Float64]
    var f: Int
    var h: Int
    var b: Int
    var d: Int
    var q: Int
    var r: Int
    #: the unscented points: how far they stand, the weights of a mean and of a covariance, each a column
    var reach: Float64
    var means: Int
    var spreads: Int

    def __init__(out self, kind: Int, k: Int, m: Int):
        self.kind = kind
        self.k = k
        self.m = m
        self.turns = False
        self.bears = False
        self.moves = String("")
        self.sees = String("")
        self.step = -1
        self.sensor = [0.0, 0.0]
        self.f = -1
        self.h = -1
        self.b = -1
        self.d = -1
        self.q = -1
        self.r = -1
        self.reach = 0.0
        self.means = -1
        self.spreads = -1


def _held(call: RuleCall, mut s: RuleStatement, name: String, rows: Int, cols: Int, unit: Bool) raises -> Int:
    """(rows, cols): setting `name` of the state as numbers; where it is None the unit matrix (`unit`) or 0. -1: another extent."""
    var at = call.at(name)
    if at < 0:
        return s.p.pattern(rows, RULE_EQ) if unit and rows == cols else s.p.full([rows, cols], Float32(0))
    ref numbers = call.values[at].numbers
    if len(numbers) != rows * cols:
        if len(numbers) == 0 and rows * cols == 1:
            return s.p.full([1, 1], Float32(call.values[at].number))
        return -1
    var parts = List[Int]()
    for i in range(rows * cols):  # small-loop(a model's matrix: at most 144 numbers, once per binding)
        parts.append(s.constant(numbers[i]))
    return s.p.reshape(s.p.join(parts, 0) if len(parts) > 1 else parts[0], [rows, cols])


def _root_of(n: Int) -> Int:
    """The k of n = k * k, 0 for no square."""
    for k in range(1, _MOST_STATE + 1):  # small-loop(the states' sizes)
        if k * k == n:
            return k
    return 0


def _own_models(call: RuleCall, mut made: FilterModel, steps: Int) raises -> Int:
    """The state's numbers of a filter over the caller's own programs, which `made` then names; 0: no rule for these."""
    made.moves = rule_quoted(call.text("transition_functions", String("")))
    made.sees = rule_quoted(call.text("observation_functions", String("")))
    try:
        var moves = ProgramSlopes(made.moves)
        var sees = ProgramSlopes(made.sees)
        var k = moves.numbers
        if moves.values != k or sees.numbers != k or sees.values != made.m or k > _MOST_STATE:
            return 0
        if moves.called.byte_length() > 0 or sees.called.byte_length() > 0:
            return 0  # (the filter itself takes no program that calls functions of the library)
        if made.kind == _EXTENDED and steps * k * (k + made.m) > _MOST_SLOPES:
            return 0
        # (every program the rule asks is derived once here: one that has no reverse form is refused when a backward needs it, by this rule's
        # words, and the call that records the filter goes on)
        var of_moves = moves.slopes(0, 0, k)
        var of_sees = sees.slopes(0, 0, k)
        if made.kind == _EXTENDED:
            _ = ProgramSlopes(of_moves).slopes(0, 0, k)
            _ = ProgramSlopes(of_sees).slopes(0, 0, k)
        return k
    except:
        return 0


def _model_of(call: RuleCall, mut s: RuleStatement, m: Int, steps: Int) raises -> FilterModel:
    """The state's model; `k` 0: none that has a rule."""
    var kind = _LINEAR
    if call.name.startswith("Extended"):
        kind = _EXTENDED
    elif call.name.startswith("Unscented"):
        kind = _UNSCENTED
    var made = FilterModel(kind, 0, m)
    var k = 0
    if kind != _LINEAR and call.text("transition_functions", String("")).byte_length() > 0:
        k = _own_models(call, made, steps)
        if k < 1:
            return made^
    elif kind != _LINEAR:
        made.turns = call.text("transition_model", String("constant_velocity")) == "constant_turn"
        made.bears = call.text("observation_model", String("position")) == "range_bearing"
        k = 5 if made.turns else 4
        if m != 2:
            return made^
        made.step = s.constant(call.real("dt", 1.0))
        var at = call.at("sensor_position")
        if at >= 0 and len(call.values[at].numbers) == 2:
            made.sensor = call.values[at].numbers.copy()
    else:
        k = call.whole("n_dim_state", 0)
        var told: List[String] = [String("transition_matrices"), String("transition_covariance"), String("initial_state_covariance")]
        for i in range(len(told)):  # small-loop(the square matrices of the state's size)
            var at = call.at(told[i])
            if k == 0 and at >= 0:
                k = _root_of(max(len(call.values[at].numbers), 1))
        if k == 0:
            var at = call.at("initial_state_mean")
            k = len(call.values[at].numbers) if at >= 0 else 1
        if k < 1 or k > _MOST_STATE:
            return made^
        made.f = _held(call, s, String("transition_matrices"), k, k, True)
        made.h = _held(call, s, String("observation_matrices"), m, k, m == k)
        made.b = _held(call, s, String("transition_offsets"), 1, k, False)
        made.d = _held(call, s, String("observation_offsets"), 1, m, False)
        if made.f < 0 or made.h < 0 or made.b < 0 or made.d < 0:
            return made^
        made.f = s.p.transpose(made.f)
    made.q = _held(call, s, String("transition_covariance"), k, k, True)
    made.r = _held(call, s, String("observation_covariance"), m, m, True)
    if made.q < 0 or made.r < 0:
        return made^
    if kind == _UNSCENTED:
        var alpha = call.real("alpha", 1.0)  # (the class's own default)
        var whole = alpha * alpha * (Float64(k) + call.real("kappa", 0.0))  # n + lambda
        if not whole > 0.0:
            return made^
        made.reach = whole
        var first = (whole - Float64(k)) / whole
        var each = s.p.full([2 * k], Float32(0.5 / whole))
        made.means = s.p.reshape(s.p.join([s.constant(first), each], 0), [2 * k + 1, 1])
        var other = first + 1.0 - alpha * alpha + call.real("beta", 2.0)
        made.spreads = s.p.reshape(s.p.join([s.constant(other), each], 0), [2 * k + 1, 1])
    made.k = k
    return made^


# ================================================================================================ the models
def _column_of(mut s: RuleStatement, x: Int, i: Int) raises -> Int:
    return s.p.narrow(x, 1, i, 1)


def _angle(mut s: RuleStatement, e: Int, d: Int) raises -> Int:
    """atan2(e, d): 2 atan(e / (r + d)), the arc tangent from the distribution function of Cauchy's law; its slopes d / r^2, -e / r^2."""
    var names: List[String] = [String("e"), String("d")]
    var still: List[Int] = [s.hold(e), s.hold(d)]
    var made = s.hold(s.formula(String("6.283185307179586*(cauchy.cdf[x](e/(sqrt(d*d+e*e)+d))-0.5)"), names, still))
    made = s.along(made, e, s.formula(String("d/(d*d+e*e)"), names, still))
    return s.along(made, d, s.formula(String("0-e/(d*d+e*e)"), names, still))


def _wrapped(mut s: RuleStatement, v: Int) raises -> Int:
    """The two columns of v, the second less whole turns, into [-pi, pi)."""
    var bearing = _column_of(s, v, 1)
    var turns = s.hold(s.formula(String("6.283185307179586*floor((b+3.141592653589793)/6.283185307179586)"), [String("b")], [s.hold(bearing)]))
    return s.p.join([_column_of(s, v, 0), s.p.sub(bearing, turns)], 1)


def _moved(m: FilterModel, mut s: RuleStatement, x: Int) raises -> Int:
    """f of each row of x."""
    if m.moves.byte_length() > 0:
        return ProgramAt(s, m.moves, x, -1).values(s)
    var px = _column_of(s, x, 0)
    var py = _column_of(s, x, 1)
    var vx = _column_of(s, x, 2)
    var vy = _column_of(s, x, 3)
    if not m.turns:
        return s.p.join([s.p.add(px, s.p.mul(vx, m.step)), s.p.add(py, s.p.mul(vy, m.step)), vx, vy], 1)
    var names: List[String] = [String("x"), String("y"), String("t"), String("w")]
    var w = _column_of(s, x, 4)
    var values: List[Int] = [vx, vy, m.step, w]
    var first = s.p.add(px, s.formula(String(_TURN) + String(_ALONG) + "*x-" + String(_ACROSS) + "*y", names, values))
    var second = s.p.add(py, s.formula(String(_TURN) + String(_ACROSS) + "*x+" + String(_ALONG) + "*y", names, values))
    var third = s.formula(String("cos(w*t)*x-sin(w*t)*y"), names, values)
    var fourth = s.formula(String("sin(w*t)*x+cos(w*t)*y"), names, values)
    return s.p.join([first, second, third, fourth, w], 1)


def _slopes(m: FilterModel, mut s: RuleStatement, x: Int) raises -> Int:
    """(k, k): the transposed Jacobian of f at the one row x, column i the slopes of f_i."""
    if m.moves.byte_length() > 0:
        return s.p.transpose(ProgramAt(s, m.moves, x, -1).jacobian(s, m.k))
    var zero = s.p.full([1, 1], Float32(0))
    var one = s.p.full([1, 1], Float32(1))
    var t = s.p.reshape(m.step, [1, 1])
    if not m.turns:
        return s.p.reshape(s.p.join([one, zero, zero, zero, zero, one, zero, zero, t, zero, one, zero, zero, t, zero, one], 1), [4, 4])
    var names: List[String] = [String("x"), String("y"), String("t"), String("w")]
    var values: List[Int] = [_column_of(s, x, 2), _column_of(s, x, 3), m.step, _column_of(s, x, 4)]
    var own: List[String] = [String("t"), String("w")]
    var pace: List[Int] = [m.step, values[3]]
    var a = s.formula(String(_TURN) + String(_ALONG), own, pace)
    var b = s.formula(String(_TURN) + String(_ACROSS), own, pace)
    var cosine = s.formula(String("cos(w*t)"), own, pace)
    var sine = s.formula(String("sin(w*t)"), own, pace)
    # (the lengths' own slopes in the rate, by their series below the threshold: the module of the filter)
    var da = String("where(n,t*t*u*(v*(1/30-v*(1/840-v/45360))-1/3),(t*cos(u)-sin(u)/d)/d)")
    var db = String("where(n,t*t*(1/2+v*(v*(1/144-v/5760)-1/8)),(t*sin(u)-(1-cos(u))/d)/d)")
    var turn_x = s.formula(String(_TURN) + da + "*x-" + db + "*y", names, values)
    var turn_y = s.formula(String(_TURN) + db + "*x+" + da + "*y", names, values)
    var turn_vx = s.formula(String("0-t*(sin(w*t)*x+cos(w*t)*y)"), names, values)
    var turn_vy = s.formula(String("t*(cos(w*t)*x-sin(w*t)*y)"), names, values)
    var less_b = s.p.scale(b, Float32(-1))
    var less_sine = s.p.scale(sine, Float32(-1))
    var cells: List[Int] = [
        one, zero, zero, zero, zero,
        zero, one, zero, zero, zero,
        a, b, cosine, sine, zero,
        less_b, a, less_sine, cosine, zero,
        turn_x, turn_y, turn_vx, turn_vy, one,
    ]
    return s.p.reshape(s.p.join(cells, 1), [5, 5])


def _seen(m: FilterModel, mut s: RuleStatement, x: Int) raises -> Int:
    """h of each row of x."""
    if m.sees.byte_length() > 0:
        return ProgramAt(s, m.sees, x, -1).values(s)
    if not m.bears:
        return s.p.narrow(x, 1, 0, 2)
    var dx = s.p.sub(_column_of(s, x, 0), s.constant(m.sensor[0]))
    var dy = s.p.sub(_column_of(s, x, 1), s.constant(m.sensor[1]))
    var far = s.formula(String("sqrt(d*d+e*e)"), [String("e"), String("d")], [dy, dx])
    return s.p.join([far, _angle(s, dy, dx)], 1)


def _sights(m: FilterModel, mut s: RuleStatement, x: Int) raises -> Int:
    """(m, k): the Jacobian of h at the one row x."""
    if m.sees.byte_length() > 0:
        return ProgramAt(s, m.sees, x, -1).jacobian(s, m.k)
    var zero = s.p.full([1, 1], Float32(0))
    var none = s.p.full([1, m.k - 2], Float32(0))
    if not m.bears:
        var one = s.p.full([1, 1], Float32(1))
        return s.p.join([s.p.join([one, zero, none], 1), s.p.join([zero, one, none], 1)], 0)
    var names: List[String] = [String("e"), String("d")]
    var values: List[Int] = [s.p.sub(_column_of(s, x, 1), s.constant(m.sensor[1])), s.p.sub(_column_of(s, x, 0), s.constant(m.sensor[0]))]
    var near = s.p.join([s.formula(String("d/sqrt(d*d+e*e)"), names, values), s.formula(String("e/sqrt(d*d+e*e)"), names, values), none], 1)
    var turned = s.p.join([s.formula(String("0-e/(d*d+e*e)"), names, values), s.formula(String("d/(d*d+e*e)"), names, values), none], 1)
    return s.p.join([near, turned], 0)


def _points(m: FilterModel, mut s: RuleStatement, x: Int, cov: Int) raises -> Int:
    """(2 k + 1, k): the unscented points of the row x and the covariance."""
    var lower = SchemaValue(SCHEMA_VALUE_BOOL, 1.0, String(""))
    var factor = s.call_with(String("linalg.cholesky"), [String("a")], [cov], [String("lower")], [lower.copy()], [m.k, m.k])
    var steps = s.p.mul(s.p.transpose(factor), s.p.sqrt(s.p.full([1, 1], Float32(m.reach))))
    return s.p.join([x, s.p.add(x, steps), s.p.sub(x, steps)], 0)


# ================================================================================================ the recursion
def filters_state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
    """The answer as the filter's recursion (module note), -1 where these arguments have none."""
    var z = s.arg(String("X"))
    if z < 0 or s.p.rank(z) > 2 or s.p.dim(z, 0) < 1 or s.p.dim(z, 0) > _MOST_STEPS:
        return -1
    var n = s.p.dim(z, 0)
    z = s.p.reshape(z, [n, s.p.shapes[z].count() // n])
    var m = _model_of(call, s, s.p.dim(z, 1), n)
    if m.k < 1 or m.m < 1 or m.m > _MOST_STATE:
        return -1
    if word != "likelihood" and call.output > (1 if word == "smoothed" else 7):
        return -1
    var given = s.hold(z)
    s.refuse(s.p.compare(RULE_NE, given, given), String("an observation is missing"))
    var x = _held(call, s, String("initial_state_mean"), 1, m.k, False)
    var cov = _held(call, s, String("initial_state_covariance"), m.k, m.k, True)
    if x < 0 or cov < 0:
        return -1
    var means = List[Int]()  # by step: filtered, then predicted, and their covariances
    var covs = List[Int]()
    var means_before = List[Int]()
    var covs_before = List[Int]()
    var rows = List[Int]()  # what is answered, a row a step
    var total = -1
    var after = word == "filtered" and (call.output == 5 or call.output == 6)  # (one prediction past the data)
    for t in range(n + (1 if after else 0)):  # driver-loop: over the steps, each of which starts from the one before it
        if t > 0:
            _predict(m, s, x, cov)
        means_before.append(x)
        covs_before.append(cov)
        if t == n:
            break
        var v = -1
        var spread = -1
        var gain = -1  # (m, k): S^-1 H P
        _weigh(m, s, x, cov, s.p.narrow(z, 0, t, 1), v, spread, gain)
        if word == "likelihood" or (word == "filtered" and call.output == 7):
            var volume = s.call(String("linalg.slogdet"), [String("a")], [spread], List[Int]())
            var log_volume = s.p.reshape(s.part(volume, 1, List[Int]()), [1])
            var solved = s.call(String("linalg.solve"), [String("a"), String("b")], [spread, s.p.transpose(v)], [m.m, 1])
            var sum = s.p.add(s.p.add(s.total(s.p.mul(solved, s.p.transpose(v))), log_volume), s.constant(Float64(m.m) * _LOG_2PI))
            var term = s.p.scale(sum, Float32(-0.5))
            total = term if total < 0 else s.p.add(total, term)
            rows.append(term)
        elif word == "filtered" and call.output == 2:
            rows.append(v)
        elif word == "filtered" and call.output == 3:
            rows.append(s.p.reshape(spread, [1, m.m * m.m]))
        elif word == "filtered" and call.output == 4:
            # (the linear filter's gain carries an innovation into the next prediction)
            var turned = s.p.matmul(gain, m.f) if m.kind == _LINEAR else gain
            rows.append(s.p.reshape(s.p.transpose(turned), [1, m.k * m.m]))
        x = s.p.add(x, s.p.matmul(v, gain))
        # (P - P H' S^-1 H P, by the gain on both sides: symmetric as it stands)
        cov = s.p.sub(cov, s.p.matmul(s.p.transpose(gain), s.p.matmul(spread, gain)))
        means.append(x)
        covs.append(cov)
    if word == "likelihood":
        rows = [total]
    elif word == "smoothed":
        _smoothed(m, s, means, covs, means_before, covs_before)
        for t in range(n):  # small-loop(the steps)
            rows.append(means[t] if call.output == 0 else s.p.reshape(covs[t], [1, m.k * m.k]))
    elif call.output < 2:
        for t in range(n):  # small-loop(the steps)
            rows.append(means[t] if call.output == 0 else s.p.reshape(covs[t], [1, m.k * m.k]))
    elif call.output == 5 or call.output == 6:
        for t in range(n + 1):  # small-loop(the steps)
            rows.append(means_before[t] if call.output == 5 else s.p.reshape(covs_before[t], [1, m.k * m.k]))
    var made = s.p.join(rows, 0) if len(rows) > 1 else rows[0]
    if s.p.shapes[made].count() != call.out_shape.count():
        return -1
    stated_checked(s, made, s.answer)
    return made


def _predict(m: FilterModel, mut s: RuleStatement, mut x: Int, mut cov: Int) raises:
    """The state and its covariance a step on."""
    if m.kind == _UNSCENTED:
        var y = _moved(m, s, _points(m, s, x, cov))
        x = s.p.matmul(s.p.transpose(m.means), y)
        var off = s.p.sub(y, x)
        cov = s.p.add(s.p.matmul(s.p.transpose(off), s.p.mul(off, m.spreads)), m.q)
        return
    var turned = m.f if m.kind == _LINEAR else _slopes(m, s, x)  # (F')
    x = s.p.add(s.p.matmul(x, m.f), m.b) if m.kind == _LINEAR else _moved(m, s, x)
    cov = s.p.add(s.p.matmul(s.p.matmul(s.p.transpose(turned), cov), turned), m.q)


def _weigh(m: FilterModel, mut s: RuleStatement, x: Int, cov: Int, z: Int, mut v: Int, mut spread: Int, mut gain: Int) raises:
    """The innovation (1, m), its covariance (m, m) and S^-1 H P (m, k)."""
    var crossed: Int  # (m, k): H P
    if m.kind == _UNSCENTED:
        var at = _points(m, s, x, cov)
        var seen = _seen(m, s, at)
        var middle = s.p.matmul(s.p.transpose(m.means), seen)
        if m.bears:
            var bearing = _column_of(s, seen, 1)
            var up = s.p.matmul(s.p.transpose(m.means), s.sin(bearing))
            var along = s.p.matmul(s.p.transpose(m.means), s.cos(bearing))
            middle = s.p.join([_column_of(s, middle, 0), _angle(s, up, along)], 1)
        var off = s.p.sub(seen, middle)
        v = s.p.sub(z, middle)
        if m.bears:
            off = _wrapped(s, off)
            v = _wrapped(s, v)
        spread = s.p.add(s.p.matmul(s.p.transpose(off), s.p.mul(off, m.spreads)), m.r)
        crossed = s.p.matmul(s.p.transpose(off), s.p.mul(s.p.sub(at, x), m.spreads))
    else:
        var h = m.h if m.kind == _LINEAR else _sights(m, s, x)
        v = s.p.sub(z, s.p.add(s.p.matmul(x, s.p.transpose(h)), m.d) if m.kind == _LINEAR else _seen(m, s, x))
        if m.bears:
            v = _wrapped(s, v)
        crossed = s.p.matmul(h, cov)
        spread = s.p.add(s.p.matmul(crossed, s.p.transpose(h)), m.r)
    gain = s.call(String("linalg.solve"), [String("a"), String("b")], [spread, crossed], [m.m, m.k])


def _smoothed(m: FilterModel, mut s: RuleStatement, mut means: List[Int], mut covs: List[Int], before: List[Int],
              covs_before: List[Int]) raises:
    """The filtered states given every observation, from the last step back (Rauch, Tung and Striebel)."""
    for back in range(1, len(means)):  # driver-loop: over the steps from the last, each of which reads the one after it
        var t = len(means) - 1 - back
        var turned = s.call(String("linalg.solve"), [String("a"), String("b")],
                            [covs_before[t + 1], s.p.matmul(s.p.transpose(m.f), covs[t])], [m.k, m.k])  # (C')
        means[t] = s.p.add(means[t], s.p.matmul(s.p.sub(means[t + 1], before[t + 1]), turned))
        var more = s.p.sub(covs[t + 1], covs_before[t + 1])
        covs[t] = s.p.add(covs[t], s.p.matmul(s.p.matmul(s.p.transpose(turned), more), turned))
