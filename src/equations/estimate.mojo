# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NAMED MODEL AND OBSERVATIONS OF IT: its numbers estimated, whether the observations determine them, and which observations would. No estimator, no
analysis and no criterion is written here: each is a public function of the library, called by its name through the C interface as a caller calls it, over the
programs of the free numbers that equations/named.mojo writes.

  a fit              integrate.multiple_shooting (an ordinary equation), or optimize.least_squares over the residuals' program (any)
  the sensitivities  integrate.multiple_shooting with one segment, asked once at the numbers (an ordinary equation): one integration of them all; else
                     sensitivity.evaluate of the predictions' program with its slopes
  how sure           sensitivity.fisher_information, confidence_region, sensitivity_rank; identifiability over the residuals' program
  a design           sensitivity.design.select over the sensitivities of the candidates; expected_information_gain over the predictions at the samples

THE PREDICTIONS' PROGRAM (`PredictionFile`) takes the free numbers and answers what is observed, in the rows' units over their errors, or the residuals:
integrate.solve_ivp (dae.solve_dae where the system keeps algebraic equations) and sensitivity.evaluate of the observed expressions at its answers, in a
session's graph. A program that calls the library is run from its file, so it is one, in the temporary directory ($TMPDIR, else /tmp), removed on every way out.

THE FIRST GUESS OF THE SEGMENTS (`_guessed`): on the line between the observations of a state nearest in time, as integrate.multiple_shooting's own where its
observations are its states; here they are an observed program's, and the state z is not y (named.mojo), so they are handed to it.

THE TIME OF THE START may lie before the first observation: one more time without an observation then stands in front.

WHERE IT RUNS. The observations, their times and errors are read on the host, once a call: the guess of a handful of states needs the nearest ones, and which
were made decides the program's rows. Every integration, every step of a fit, every sum over the observations and every search runs on the library's own
device, in the functions above. Serial here: a few calls, one after another, each of which needs the answer before.

State: none. Files: one a `PredictionFile`. Unsafe memory operations: the addresses of the lists a call lends, which `Ask` owns past the call."""
from std.ffi import c_int, external_call
from std.os import getenv, remove
from core.c_array_block import CArrayBlock
from core.d64_words import dsqrt64
from core.float_text import schema_infinity
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR, SchemaValue
from core.native_json_value import json_float_text
from core.result_store import result_at, result_field
from core.verify_c import verify_c_free, verify_c_function_call, verify_c_function_find, verify_c_new, verify_c_result_free
from equations.asked import _home
from equations.compiled import FORM_MASS, FORM_ODE, Model, PART_EQUATIONS, single_of
from equations.expr import no_number, number_text
from equations.named import Chosen, Observed, free_program
from optimize.rule_arguments import rule_objective, rule_quoted
from sindy.session_calls import ASK_MUL, ASK_SUB, SessionCalls, array_text, real_value, record_text, text_value, truth_value, whole_value
from usermodel.lower import UmRecord
from usermodel.record_value import um_record_tree

#: the segments of a fit whose call names none: integrate.multiple_shooting's
comptime _SEGMENTS = 8
#: an entry of a direction below this part of its largest one is not said
comptime _SAID = 1e-3


# ---------------------------------------------------------------- a call of another family


struct Objective(Movable):
    """A UserObjective over a program, or over a program's file; `close` frees it."""

    var family: Int
    var state: Int

    def __init__(out self, record: UmRecord) raises:
        var values = List[SchemaValue]()
        values.append(um_record_tree(record))
        var family = 0
        self.state = verify_c_new(String("UserObjective"), [String("program")], values, family)
        self.family = family

    def __init__(out self, path: String) raises:
        var values = List[SchemaValue]()
        values.append(text_value(path.copy()))
        var family = 0
        self.state = verify_c_new(String("UserObjective"), [String("program")], values, family)
        self.family = family

    def close(self):
        """Never raises (a release path)."""
        try:
            verify_c_free(self.family, self.state)
        except:
            pass


struct Ask(Movable):
    """The arguments of one call, its arrays among them."""

    var keys: List[String]
    var values: List[SchemaValue]
    var block: CArrayBlock
    var singles: List[List[Float32]]
    var doubles: List[List[Float64]]

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.block = CArrayBlock()
        self.singles = List[List[Float32]]()
        self.doubles = List[List[Float64]]()

    def say(mut self, var key: String, var value: SchemaValue):
        self.keys.append(key^)
        self.values.append(value^)

    def over(mut self, var key: String, objective: Objective):
        self.say(key^, SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, Int64(objective.state), String("")))

    def give32(mut self, key: String, var values: List[Float32], dims: List[Int]):
        self.singles.append(values^)  # (a list's numbers do not move when the list that holds it grows)
        self.block.add(key, Int(self.singles[len(self.singles) - 1].unsafe_ptr()), MEMBER_F32, dims)

    def give64(mut self, key: String, var values: List[Float64], dims: List[Int]):
        self.doubles.append(values^)
        self.block.add(key, Int(self.doubles[len(self.doubles) - 1].unsafe_ptr()), MEMBER_F64, dims)

    def call(self, name: String) raises -> Int:
        """The RESULT of the function `name`, which the caller frees."""
        var handle = verify_c_function_call(verify_c_function_find(name), self.keys, self.values, self.block.keys, self.block.datas, self.block.ranks,
                                            self.block.shapes, self.block.dtypes, 0, 0)
        _ = len(self.block.extents)  # read through their addresses during the call
        _ = len(self.singles)
        _ = len(self.doubles)
        return handle


def _every[D: DType](handle: Int, name: String) raises -> List[Scalar[D]]:
    """All the numbers of an answer's field."""
    var kept = result_at(handle)
    var count = kept[].arrays[result_field(kept, name)].count()
    return _home[D](handle, name, count)


def _wide(values: List[Float32]) -> List[Float64]:
    var made = List[Float64](capacity=len(values))
    for k in range(len(values)):  # admission: a few numbers
        made.append(Float64(values[k]))
    return made^


def _texts(handle: Int, name: String) raises -> List[String]:
    """The texts of an answer's field."""
    var kept = result_at(handle)
    ref made = kept[].arrays[result_field(kept, name)]
    var found = List[String]()
    var bytes = List[UInt8]()
    for b in range(len(made.data)):  # small-loop(a verdict, a message: each ended by a NUL)
        if made.data[b] != UInt8(0):
            bytes.append(made.data[b])
            continue
        found.append(String(from_utf8=Span(bytes)))
        bytes.clear()
    return found^


# ---------------------------------------------------------------- what is asked


struct Settings(Movable):
    """How a call integrates, fits and judges."""

    var method: String       # "": the integrator's own
    var rtol: Float64
    var atol: Float64
    var segments: Int        # -1: none was named
    var most: Int            # max_nfev, -1: none
    var conf_level: Float64
    var rank_tol: Float64
    var absolute: Bool       # absolute_sigma
    var num: Int             # a profile's points
    var reach: Float64       # below 0: none was named
    var maxiter: Int

    def __init__(out self, var method: String, rtol: Float64, atol: Float64):
        self.method = method^
        self.rtol = rtol
        self.atol = atol
        self.segments = -1
        self.most = -1
        self.conf_level = 0.95
        self.rank_tol = 1e-4
        self.absolute = False
        self.num = 21
        self.reach = -1.0
        self.maxiter = 200


struct Trial(Movable):
    """A model over its free numbers, and its observations: `rows` of them at each of `times`, the time of the start first."""

    var where: String
    var form: Int
    var n: Int
    var free: Int
    var rows: Int
    var times: List[Float64]
    var lead: Int              # 1 where the start lies before the first observation
    var y: List[Float32]       # (rows, times), NaN for none
    var sigma: List[Float32]   # of that shape; empty: 1 each
    var right: UmRecord        # of z and the free numbers
    var seen: UmRecord
    var began: List[Float32]   # z at the start
    var mass: List[Float64]    # of form 1, (n, n)

    def __init__(out self, mut m: Model, c: Chosen, o: Observed, times: List[Float64], t0: Float64, y: List[Float32], sigma: List[Float32],
                 sigma_dims: List[Int], where: String) raises:
        """`y`: (rows, times), or empty where only predictions are asked: then every one counts as observed. `sigma`: none, one number, one a row, or one
        an observation."""
        self.where = where.copy()
        self.form = m.form
        self.n = len(m.states)
        self.free = len(c.free)
        self.rows = len(o.roots)
        self.lead = 0
        self.times = List[Float64]()
        self.y = List[Float32]()
        self.sigma = List[Float32]()
        self.began = List[Float32]()
        self.mass = List[Float64]()
        var equations = m.rows[m.which(PART_EQUATIONS)].copy()
        var rated = m.form > FORM_MASS
        self.right = free_program(m, c, equations, rated, where)
        self.seen = free_program(m, c, o.roots, False, where)
        var count = len(times)
        if count == 0 or not (abs(t0) < schema_infinity()):
            raise Error("ValueError: " + where + ": give the times of the observations in t, and a finite t0")
        for j in range(count):  # admission: the times
            if not (abs(times[j]) < schema_infinity()) or (j > 0 and not (times[j] > times[j - 1])):
                raise Error("ValueError: " + where + ": the times of t must be finite and rise")
        if times[0] < t0:
            raise Error("ValueError: " + where + ": the first time of t, " + number_text(times[0]) + ", lies before the start of the model, t0 = "
                        + number_text(t0))
        if times[0] > t0:
            self.lead = 1
            self.times.append(t0)
        for j in range(count):  # admission: the times
            self.times.append(times[j])
        if len(self.times) < 2:
            raise Error("ValueError: " + where + ": one time of t at least must lie behind t0")
        if len(y) != 0 and len(y) != self.rows * count:
            raise Error("ValueError: " + where + ": y holds " + String(len(y)) + " numbers; it is (rows, times), a row for each entry of observed, "
                        + String(self.rows) + ", and a column for each time of t, " + String(count))
        var errors = len(sigma)
        var each = errors == self.rows * count and len(sigma_dims) == 2
        if errors != 0 and errors != 1 and not each and not (errors == self.rows and len(sigma_dims) == 1) and errors != self.rows * count:
            raise Error("ValueError: " + where + ": sigma is one number, one for each entry of observed, or one for each observation, of y's shape")
        for k in range(errors):  # admission: the observations' errors
            if not (sigma[k] > Float32(0) and sigma[k] < Float32(schema_infinity())):
                raise Error("ValueError: " + where + ": sigma must be finite and above 0")
        var some = 0
        for i in range(self.rows):  # admission: the observations
            if self.lead == 1:
                self.y.append(Float32(no_number()))
                if errors > 0:
                    self.sigma.append(Float32(1))
            for j in range(count):  # admission: a row of them
                var at = i * count + j
                var value = y[at] if len(y) > 0 else Float32(0)
                if value == value:
                    some += 1
                    if not (abs(value) < Float32(schema_infinity())):
                        raise Error("ValueError: " + where + ": y must be finite, or NaN where there is no observation")
                self.y.append(value)
                if errors > 0:
                    self.sigma.append(sigma[0] if errors == 1 else (sigma[i] if errors == self.rows and not each else sigma[at]))
        if some == 0:
            raise Error("ValueError: " + where + ": y holds no observation")
        var start = c.began(self.n)
        for k in range(self.n):  # small-loop(the states)
            self.began.append(single_of(start[k], "the value of '" + m.states[k] + "' at the start", where))
        if m.form == FORM_MASS:
            self.mass = List[Float64](length=self.n * self.n, fill=0.0)
            for k in range(self.n):  # small-loop(the diagonal)
                self.mass[k * self.n + k] = 1.0 if m.solved[k] else 0.0

    def wide(self) -> Int:
        return len(self.times)

    def observed(self) -> Int:
        """How many observations were made."""
        var some = 0
        for k in range(len(self.y)):  # admission: the observations
            some += 1 if self.y[k] == self.y[k] else 0
        return some

    def without_lead(self, values: List[Float32], each: Int) -> List[Float32]:
        """(rows, times, each) without the time in front that the caller did not give."""
        var made = List[Float32](capacity=len(values))
        for i in range(self.rows):  # admission: the observations
            for j in range(self.lead, self.wide()):  # admission: a row of them
                for e in range(each):  # small-loop(the free numbers)
                    made.append(values[(i * self.wide() + j) * each + e])
        return made^


# ---------------------------------------------------------------- the calls


def _narrow(values: List[Float64]) -> List[Float32]:
    var made = List[Float32](capacity=len(values))
    for k in range(len(values)):  # small-loop(the free numbers, the times)
        made.append(Float32(values[k]))
    return made^


def _guessed(t: Trial, c: Chosen, o: Observed, segments: Int) -> List[Float32]:
    """Where z begins in each segment, (segments, n) (module note); each segment begins at a time of the observations, as
    integrate.multiple_shooting cuts them."""
    var m = t.wide()
    var made = List[Float32](capacity=segments * t.n)
    for k in range(segments):  # admission: the segments
        var at = (k * (m - 1)) // segments
        for x in range(t.n):  # small-loop(the states)
            var moved = 0.0  # what the free numbers add to z
            for j in range(t.free):  # small-loop(the free numbers)
                if c.free[j] == x:
                    moved = c.start[j] * c.scale[j]
            var guess = Float64(t.began[x]) + moved
            for i in range(t.rows):  # small-loop(the rows)
                if o.states[i] != x:
                    continue
                var before = at
                while before >= 0 and t.y[i * m + before] != t.y[i * m + before]:  # admission: back to an observation
                    before -= 1
                var behind = at
                while behind < m and t.y[i * m + behind] != t.y[i * m + behind]:  # admission: on to one
                    behind += 1
                if before < 0 and behind == m:
                    continue
                var first = before if before >= 0 else behind
                var last = behind if behind < m else before
                var value = Float64(t.y[i * m + first])
                if last > first:
                    value += (Float64(t.y[i * m + last]) - value) * (t.times[at] - t.times[first]) / (t.times[last] - t.times[first])
                guess = value * o.scale[i]
                break
            made.append(Float32(guess - moved))
    return made^


def _shot(t: Trial, c: Chosen, o: Observed, s: Settings, values: List[Float64], fits: Bool, grad: List[Float32], held: List[Float32]) raises -> Int:
    """integrate.multiple_shooting over the free numbers: a fit from `values`; or, not `fits`, one evaluation there of one segment, with the derivative of the
    residuals, and with `grad` the solution of the second derivative's system for it, the numbers `held` standing still."""
    var right = Objective(t.right)
    var handle = 0
    try:
        var seen = Objective(t.seen)
        try:
            var a = Ask()
            a.over(String("fun"), right)
            a.over(String("observe"), seen)
            a.say(String("fit_y0"), truth_value(False))
            a.say(String("rtol"), real_value(s.rtol))
            a.say(String("atol"), real_value(s.atol))
            if s.method.byte_length() > 0:
                a.say(String("method"), text_value(s.method.copy()))
            a.give64(String("t"), t.times.copy(), [t.wide()])
            a.give32(String("y"), t.y.copy(), [t.rows, t.wide()])
            a.give32(String("y0"), t.began.copy(), [t.n])
            a.give32(String("args"), _narrow(values), [t.free])
            if len(t.sigma) > 0:
                a.give32(String("sigma"), t.sigma.copy(), [t.rows, t.wide()])
            var segments = 1
            if fits:
                segments = s.segments if s.segments > 0 else min(_SEGMENTS, t.wide() - 1)
                if segments > t.wide() - 1:
                    raise Error("ValueError: " + t.where + ": n_segments must be below the number of times, the start's among them, " + String(t.wide())
                                + "; got " + String(segments))
                if segments > 1:
                    a.say(String("continuity"), text_value(String("constraint")))
                    a.give32(String("states0"), _guessed(t, c, o, segments), [segments, t.n])
                if s.most > 0:
                    a.say(String("max_nfev"), whole_value(s.most))
                if c.bounded():
                    a.give32(String("args_lower"), _narrow(c.lower), [t.free])
                    a.give32(String("args_upper"), _narrow(c.upper), [t.free])
            else:
                a.say(String("max_nfev"), whole_value(1))
                if len(grad) > 0:
                    a.give32(String("hess_rhs"), grad.copy(), [t.free])
                    a.give32(String("hess_held"), held.copy(), [t.free])
                else:
                    a.say(String("return_jac"), truth_value(True))
            a.say(String("n_segments"), whole_value(segments))
            handle = a.call(String("integrate.multiple_shooting"))
        finally:
            seen.close()
    finally:
        right.close()
    return handle


struct PredictionFile(Movable):
    """The predictions' program as a file (module note), open until `close`, which removes it: the session that wrote it stays, so that no other call of
    this process takes its name."""

    var session: SessionCalls
    var path: String

    def __init__(out self, t: Trial, s: Settings, values: List[Float64], residuals: Bool) raises:
        """`residuals`: what is predicted less what was observed, of the observations that were made; else every prediction, a row behind another. Both over
        the errors. Captured at `values`."""
        self.session = SessionCalls(False)
        var folder = String(getenv("TMPDIR", "/tmp"))
        if not folder.endswith("/"):
            folder += "/"
        self.path = folder + "mojolearn-named-" + String(Int(external_call["getpid", c_int]())) + "-" + String(self.session.state) + ".prog"
        try:
            self._write(t, s, values, residuals)
        except problem:
            self.close()
            raise problem^

    def _write(mut self, t: Trial, s: Settings, values: List[Float64], residuals: Bool) raises:
        ref c = self.session
        var given = c.tensor(_narrow(values), [t.free], False)
        var start = c.tensor(t.began, [t.n], False)
        var m = t.wide()
        var text = ("{\"fun\": " + rule_objective("", record_text(t.right)) + ", \"t_span\": " + array_text([t.times[0], t.times[m - 1]])
                    + ", \"t_eval\": " + array_text(t.times) + ", \"rtol\": " + json_float_text(s.rtol) + ", \"atol\": " + json_float_text(s.atol)
                    + ", \"y0\": {\"@input\": 0}, \"args\": {\"@input\": 1}")
        if s.method.byte_length() > 0:
            text += ", \"method\": \"" + s.method + "\""
        if t.form == FORM_MASS:
            text += ", \"mass\": {\"@array\": ["
            for k in range(len(t.mass)):  # small-loop(a small matrix)
                text += (", " if k > 0 else "") + json_float_text(t.mass[k])
            text += "], \"@dtype\": 0, \"@shape\": [" + String(t.n) + ", " + String(t.n) + "]}"
        var solver = String("integrate.solve_ivp") if t.form == FORM_ODE else String("dae.solve_dae")
        var solved = c.function(solver, text + "}", [start, given]).at(String("y"))
        # what is observed at each time: the observed program at the rows (time, state, free numbers)
        var clock = c.tensor(_narrow(t.times), [m, 1], False)
        var ones = c.tensor(List[Float32](length=m, fill=Float32(1)), [m, 1], False)
        var numbers = c.two("matmul", ones, c.reshape(given, [1, t.free]))
        var states = c.permute(c.reshape(solved, [t.n, m]), [1, 0])
        var points = c.joined([clock, states, numbers], 1)
        var seen = c.function(String("sensitivity.evaluate"), "{\"func\": " + rule_objective("", record_text(t.seen)) + ", \"X\": {\"@input\": 0}}",
                              [points]).at(String("Y"))
        var flat = c.reshape(c.permute(c.reshape(seen, [m, t.rows]), [1, 0]), [t.rows * m])
        var places = List[Int]()
        var data = List[Float32]()
        var weights = List[Float32]()
        for i in range(t.rows):  # admission: the observations
            for j in range(t.lead, m):  # admission: a row of them
                var at = i * m + j
                if residuals and t.y[at] != t.y[at]:
                    continue
                places.append(at)
                data.append(t.y[at])
                weights.append(Float32(1) / t.sigma[at] if len(t.sigma) > 0 else Float32(1))
        var made = c.picked(flat, 0, places)
        if residuals:
            made = c.two(ASK_SUB, made, c.tensor(data, [len(data)], False))
        if len(t.sigma) > 0:
            made = c.two(ASK_MUL, made, c.tensor(weights, [len(weights)], False))
        c.capture(given, made)
        c.save(self.path)

    def objective(self) raises -> Objective:
        return Objective(self.path)

    def close(mut self):
        """Never raises (a release path)."""
        try:
            remove(self.path)
        except:  # (it was never written)
            pass
        self.session.close()


struct Slopes(Movable):
    """What the model predicts at some numbers, and how that moves with them: both over the errors, a row an observation or a candidate, as the caller's y
    lies, those that were not made too."""

    var seen: List[Float32]    # (rows times)
    var jac: List[Float64]     # (rows times, free)
    var count: Int

    def __init__(out self, t: Trial, c: Chosen, o: Observed, s: Settings, values: List[Float64]) raises:
        self.seen = List[Float32]()
        self.jac = List[Float64]()
        self.count = t.rows * (t.wide() - t.lead)
        var handle = 0
        try:
            if t.form == FORM_ODE:
                handle = _shot(t, c, o, s, values, False, List[Float32](), List[Float32]())
                self.jac = _wide(t.without_lead(_every[DType.float32](handle, String("jac")), t.free))
                self.seen = t.without_lead(_every[DType.float32](handle, String("y")), 1)
                if len(t.sigma) > 0:
                    var errors = t.without_lead(t.sigma, 1)
                    for k in range(self.count):  # admission: the observations
                        self.seen[k] = self.seen[k] / errors[k]
            else:
                var file = PredictionFile(t, s, values, False)
                try:
                    var func = file.objective()
                    try:
                        var a = Ask()
                        a.over(String("func"), func)
                        a.say(String("gradient"), truth_value(True))
                        a.give64(String("X"), values.copy(), [1, t.free])
                        handle = a.call(String("sensitivity.evaluate"))
                    finally:
                        func.close()
                finally:
                    file.close()
                self.jac = _every[DType.float64](handle, String("dYdX"))
                self.seen = _narrow(_every[DType.float64](handle, String("Y")))
                var y = t.without_lead(t.y, 1)
                for k in range(self.count):  # admission: the observations
                    if y[k] != y[k]:
                        for e in range(t.free):  # small-loop(the free numbers)
                            self.jac[k * t.free + e] = 0.0
        finally:
            verify_c_result_free(handle)


struct Surety(Movable):
    """What the observations say of each free number by the curvature at a fit."""

    var fisher: List[Float64]
    var standard_errors: List[Float64]
    var covariance: List[Float64]
    var conf_low: List[Float64]
    var conf_high: List[Float64]
    var singular_values: List[Float64]
    var directions: List[Float64]
    var null_share: List[Float64]
    var rank: Int

    def __init__(out self, slopes: Slopes, fisher: List[Float64], free: Int, values: List[Float64], s: Settings, deviation: Float64) raises:
        """`fisher`: the information, (free, free), or none: that of the slopes. `deviation`: what the errors' scale is times the one that was given."""
        self.fisher = fisher.copy()
        self.standard_errors = List[Float64]()
        self.covariance = List[Float64]()
        self.conf_low = List[Float64]()
        self.conf_high = List[Float64]()
        self.singular_values = List[Float64]()
        self.directions = List[Float64]()
        self.null_share = List[Float64]()
        self.rank = 0
        if len(self.fisher) == 0:
            var a = Ask()
            a.give64(String("jac"), slopes.jac.copy(), [slopes.count, free])
            var handle = a.call(String("sensitivity.fisher_information"))
            try:
                self.fisher = _every[DType.float64](handle, String("fisher"))
            finally:
                verify_c_result_free(handle)
        var b = Ask()
        b.say(String("conf_level"), real_value(s.conf_level))
        b.say(String("rtol"), real_value(s.rank_tol))
        b.give64(String("fisher"), self.fisher.copy(), [free, free])
        b.give64(String("x"), values.copy(), [free])
        var region = b.call(String("sensitivity.confidence_region"))
        try:
            self.standard_errors = _every[DType.float64](region, String("standard_errors"))
            self.covariance = _every[DType.float64](region, String("covariance"))
            self.conf_low = _every[DType.float64](region, String("conf_low"))
            self.conf_high = _every[DType.float64](region, String("conf_high"))
        finally:
            verify_c_result_free(region)
        if deviation != 1.0:
            for j in range(free):  # small-loop(the free numbers)
                self.standard_errors[j] = _times(self.standard_errors[j], deviation)
                self.conf_low[j] = values[j] - _times(values[j] - self.conf_low[j], deviation)
                self.conf_high[j] = values[j] + _times(self.conf_high[j] - values[j], deviation)
                for e in range(free):  # small-loop(the free numbers)
                    self.covariance[j * free + e] = _times(_times(self.covariance[j * free + e], deviation), deviation)

    def combined(mut self, slopes: Slopes, free: Int, values: List[Float64], s: Settings) raises:
        """Which combinations of the free numbers the observations see, each number in units of its own size."""
        var sizes = List[Float64](capacity=free)
        for j in range(free):  # small-loop(the free numbers)
            sizes.append(abs(values[j]) if values[j] != 0.0 else 1.0)
        var a = Ask()
        a.say(String("rtol"), real_value(s.rank_tol))
        a.give64(String("jac"), slopes.jac.copy(), [slopes.count, free])
        a.give64(String("x_scale"), sizes^, [free])
        var handle = a.call(String("sensitivity.sensitivity_rank"))
        try:
            self.singular_values = _every[DType.float64](handle, String("singular_values"))
            self.directions = _every[DType.float64](handle, String("Vh"))
            self.null_share = _every[DType.float64](handle, String("null_share"))
            self.rank = Int(_every[DType.int64](handle, String("rank"))[0])
        finally:
            verify_c_result_free(handle)


def _times(value: Float64, factor: Float64) -> Float64:
    """A product in which an infinite one stays so, and 0 times it is 0 of nothing that is known: infinite."""
    if abs(value) == schema_infinity():
        return value
    return 0.0 if value == 0.0 else value * factor


def directions_said(s: Surety, names: List[String], seen: Bool) -> List[String]:
    """The combinations of the free numbers that the observations see (`seen`), or do not, a text each: '0.7071 a - 0.7071 b', the largest singular value
    first. Their numbers are changes in units of each number's size."""
    var free = len(names)
    var made = List[String]()
    var split = max(s.rank, 0)
    for r in range(0 if seen else split, split if seen else free):  # small-loop(the directions)
        var largest = 0.0
        for j in range(free):  # small-loop(the free numbers)
            largest = max(largest, abs(s.directions[r * free + j]))
        var said = String("")
        for j in range(free):  # small-loop(the free numbers)
            var part = s.directions[r * free + j]
            if not (abs(part) > _SAID * largest):
                continue
            if said.byte_length() > 0:
                said += " - " if part < 0.0 else " + "
            elif part < 0.0:
                said += "-"
            said += number_text(Float64(Int(abs(part) * 1e4 + 0.5)) / 1e4) + " " + names[j]
        made.append(said^)
    return made^


# ---------------------------------------------------------------- the fit


struct Fitted(Movable):
    """Where a fit ended."""

    var values: List[Float64]
    var cost: Float64
    var status: Int
    var nfev: Int
    var success: Bool
    var message: String

    def __init__(out self, t: Trial, c: Chosen, o: Observed, s: Settings, shooting: Bool) raises:
        """By integrate.multiple_shooting (`shooting`), or by optimize.least_squares over the residuals' program."""
        self.values = List[Float64]()
        self.cost = 0.0
        self.status = 0
        self.nfev = 0
        self.success = False
        self.message = String("")
        var handle = 0
        try:
            if shooting:
                handle = _shot(t, c, o, s, c.start, True, List[Float32](), List[Float32]())
                self.values = _wide(_every[DType.float32](handle, String("args")))
            else:
                var file = PredictionFile(t, s, c.start, True)
                try:
                    var fun = file.objective()
                    try:
                        var a = Ask()
                        a.over(String("fun"), fun)
                        a.give32(String("x0"), _narrow(c.start), [t.free])
                        if s.most > 0:
                            a.say(String("max_nfev"), whole_value(s.most))
                        if c.bounded():
                            a.give32(String("bounds_lower"), _narrow(c.lower), [t.free])
                            a.give32(String("bounds_upper"), _narrow(c.upper), [t.free])
                        handle = a.call(String("optimize.least_squares"))
                    finally:
                        fun.close()
                finally:
                    file.close()
                self.values = _wide(_every[DType.float32](handle, String("x")))
            for j in range(t.free):  # small-loop(the free numbers: one on its bound is the bound, not the float32 number nearest to it)
                self.values[j] = min(max(self.values[j], c.lower[j]), c.upper[j])
            self.cost = Float64(_every[DType.float32](handle, String("cost"))[0])
            self.status = Int(_every[DType.int32](handle, String("status"))[0])
            self.nfev = Int(_every[DType.int32](handle, String("nfev"))[0])
            self.success = _every[DType.uint8](handle, String("success"))[0] != UInt8(0)
            var said = _texts(handle, String("message"))
            if len(said) > 0:
                self.message = said[0].copy()
        finally:
            verify_c_result_free(handle)


def deviation_of(t: Trial, slopes: Slopes, s: Settings) -> Float64:
    """What the observations' errors are times the sigma that was given: 1 where that is their scale, else the root of the residuals' sum of squares over the
    observations more than there are free numbers, as optimize.curve_fit has it; infinite where there are no more."""
    if s.absolute:
        return 1.0
    var y = t.without_lead(t.y, 1)
    var errors = t.without_lead(t.sigma, 1) if len(t.sigma) > 0 else List[Float32]()
    var total = 0.0
    var some = 0
    for k in range(len(y)):  # admission: the observations
        if y[k] == y[k]:
            var apart = Float64(slopes.seen[k]) - Float64(y[k]) / (Float64(errors[k]) if len(errors) > 0 else 1.0)
            total += apart * apart
            some += 1
    return schema_infinity() if some <= t.free else dsqrt64(total / Float64(some - t.free))


struct Examined(Movable):
    """sensitivity.identifiability's answers of the free numbers."""

    var conf_low: List[Float64]
    var conf_high: List[Float64]
    var partner: List[Int]
    var correlation: List[Float64]
    var verdict: List[String]
    var reason: List[String]

    def __init__(out self, t: Trial, c: Chosen, s: Settings, values: List[Float64]) raises:
        self.conf_low = List[Float64]()
        self.conf_high = List[Float64]()
        self.partner = List[Int]()
        self.correlation = List[Float64]()
        self.verdict = List[String]()
        self.reason = List[String]()
        var handle = 0
        var file = PredictionFile(t, s, values, True)
        try:
            var func = file.objective()
            try:
                var a = Ask()
                a.over(String("func"), func)
                a.say(String("num"), whole_value(s.num))
                a.say(String("conf_level"), real_value(s.conf_level))
                a.say(String("absolute_sigma"), truth_value(s.absolute))
                a.say(String("rtol"), real_value(s.rank_tol))
                a.say(String("maxiter"), whole_value(s.maxiter))
                if s.reach > 0.0:
                    a.say(String("reach"), real_value(s.reach))
                a.give64(String("x"), values.copy(), [t.free])
                if c.bounded():
                    a.give64(String("bounds_lower"), c.lower.copy(), [t.free])
                    a.give64(String("bounds_upper"), c.upper.copy(), [t.free])
                handle = a.call(String("sensitivity.identifiability"))
            finally:
                func.close()
            self.conf_low = _every[DType.float64](handle, String("conf_low"))
            self.conf_high = _every[DType.float64](handle, String("conf_high"))
            self.correlation = _every[DType.float64](handle, String("partner_correlation"))
            var partner = _every[DType.int64](handle, String("partner"))
            for j in range(len(partner)):  # small-loop(the free numbers)
                self.partner.append(Int(partner[j]))
            self.verdict = _texts(handle, String("verdict"))
            var reasons = _texts(handle, String("reason"))
            for j in range(len(reasons)):  # small-loop(the free numbers)
                # (what the analysis calls x[k] is the k-th free number)
                var said = reasons[j].copy()
                if self.partner[j] >= 0:
                    said = said.replace("x[" + String(self.partner[j]) + "]", c.names[self.partner[j]])
                self.reason.append(said^)
        finally:
            file.close()
            verify_c_result_free(handle)


# ---------------------------------------------------------------- the gradient of a fit


def fit_pulled(t: Trial, c: Chosen, o: Observed, s: Settings, values: List[Float64], grad: List[Float64], mut y_bar: List[Float32],
               mut sigma_bar: List[Float32]) raises:
    """The gradient, in the observations and their errors, of a number whose gradient in the fitted `values` is `grad`, by the implicit function theorem at
    the fit: with H the cost's second derivative there, J the residuals' derivative r the residuals, and v = H^-1 grad, it is J v / sigma in y and
    2 r J v / sigma in sigma (optimize/rules_shooting.mojo has the derivation). A number that ended on its bound stays there."""
    var held = List[Float32](capacity=t.free)
    for j in range(t.free):  # small-loop(the free numbers)
        held.append(Float32(1) if values[j] <= c.lower[j] or values[j] >= c.upper[j] else Float32(0))
    var handle = _shot(t, c, o, s, values, False, _narrow(grad), held)
    try:
        var along = t.without_lead(_every[DType.float32](handle, String("jac_product")), 1)
        var apart = t.without_lead(_every[DType.float32](handle, String("fun")), 1)
        var errors = t.without_lead(t.sigma, 1) if len(t.sigma) > 0 else List[Float32]()
        for k in range(len(along)):  # admission: the observations
            var each = along[k] / errors[k] if len(errors) > 0 else along[k]
            y_bar.append(each)
            if len(errors) > 0:
                sigma_bar.append(Float32(2) * apart[k] * each)
    finally:
        verify_c_result_free(handle)


# ---------------------------------------------------------------- a design


struct Design(Movable):
    """The candidates a design takes, and what they tell."""

    var indices: List[Int]
    var value: Float64
    var fisher: List[Float64]
    var exchanges: Int
    var converged: Int
    var lower: List[Float64]   # of each candidate alone the bounds of its expected gain
    var upper: List[Float64]

    def __init__(out self):
        self.indices = List[Int]()
        self.value = 0.0
        self.fisher = List[Float64]()
        self.exchanges = 0
        self.converged = 1
        self.lower = List[Float64]()
        self.upper = List[Float64]()


def design_selected(t: Trial, slopes: Slopes, k: Int, criterion: String, apart: Bool, replace: Bool, maxiter: Int, prior: List[Float64]) raises -> Design:
    """sensitivity.design.select over the candidates: the times, or (`apart`) each row at each time."""
    var made = Design()
    var times = t.wide() - t.lead
    var a = Ask()
    a.say(String("k"), whole_value(k))
    a.say(String("criterion"), text_value(criterion.copy()))
    a.say(String("replace"), truth_value(replace))
    a.say(String("maxiter"), whole_value(maxiter))
    if apart:
        a.give64(String("jac"), slopes.jac.copy(), [slopes.count, t.free])
    else:
        a.say(String("axis"), whole_value(2))
        a.say(String("candidate_axis"), whole_value(1))
        a.give64(String("jac"), slopes.jac.copy(), [t.rows, times, t.free])
    if len(prior) > 0:
        a.give64(String("prior"), prior.copy(), [t.free, t.free])
    var handle = a.call(String("sensitivity.design.select"))
    try:
        var taken = _every[DType.int64](handle, String("indices"))
        for e in range(len(taken)):  # small-loop(the candidates taken)
            made.indices.append(Int(taken[e]))
        made.value = _every[DType.float64](handle, String("value"))[0]
        made.fisher = _every[DType.float64](handle, String("fisher"))
        made.exchanges = Int(_every[DType.int64](handle, String("exchanges"))[0])
        made.converged = Int(_every[DType.int64](handle, String("converged"))[0])
    finally:
        verify_c_result_free(handle)
    return made^


def design_informed(t: Trial, s: Settings, values: List[Float64], samples: List[Float64], k: Int, apart: Bool, replace: Bool, num_draws: Int,
                    seed: Int, log_weights: List[Float64]) raises -> Design:
    """The `k` candidates that together are expected to tell the most of the free numbers, whose prior is the rows of `samples`: one after another, each the
    one beside those taken whose set has the largest expected gain, its lower bound by sensitivity.design.expected_information_gain. All the
    candidates of a round are one call."""
    var made = Design()
    var count = len(samples) // t.free
    var times = t.wide() - t.lead
    var candidates = t.rows * times if apart else times
    var file = PredictionFile(t, s, values, False)
    try:
        ref c = file.session
        var drawn = c.tensor(_narrow(samples), [count, t.free], False)
        var seen = c.function(String("sensitivity.evaluate"), "{\"func\": " + rule_objective("", rule_quoted(file.path)) + ", \"X\": {\"@input\": 0}}",
                              [drawn]).at(String("Y"))
        var table: Int  # (candidates, samples, what one of them observes)
        if apart:
            table = c.permute(c.reshape(seen, [count, candidates, 1]), [1, 0, 2])
        else:
            table = c.permute(c.reshape(seen, [count, t.rows, times]), [2, 0, 1])
        var text = String("{\"Y\": {\"@input\": 0}, \"num_draws\": ") + String(num_draws)
        if seed >= 0:
            text += ", \"seed\": " + String(seed)
        if len(log_weights) > 0:
            text += ", \"log_weights\": " + array_text(log_weights)
        var taken = 0
        for turn in range(k):  # driver-loop: over the measurements taken
            var sets = table
            if turn > 0:
                sets = c.joined([c.picked(taken, 0, List[Int](length=candidates, fill=0)), table], 2)
            var gains = c.function(String("sensitivity.design.expected_information_gain"), text + "}", [sets])
            var lower = _wide(c.numbers(gains.at(String("lower"))))
            if turn == 0:
                made.lower = lower.copy()
                made.upper = _wide(c.numbers(gains.at(String("upper"))))
            var best = -1
            for e in range(candidates):  # small-loop(the candidates)
                var free = replace or e not in made.indices
                if free and lower[e] == lower[e] and (best < 0 or lower[e] > lower[best]):
                    best = e
            if best < 0:
                raise Error("ValueError: " + t.where + ": no candidate has a finite expected gain: the model has no finite solution at the samples")
            made.indices.append(best)
            made.value = lower[best]
            var one = c.picked(table, 0, [best])
            taken = one if turn == 0 else c.joined([taken, one], 2)
    finally:
        file.close()
    return made^
