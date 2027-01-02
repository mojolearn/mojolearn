# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A NAMED MODEL AND OBSERVATIONS OF IT: its numbers estimated, whether the observations determine them, and which observations would. No estimator, no
analysis and no criterion is written here: each is a public function of the library, called by its name through the C interface as a caller calls it, over the
programs of the free numbers that equations/named.mojo writes.

  a fit              integrate.multiple_shooting (`Trial.shoots`: an ordinary equation whose steps are not projected), or optimize.least_squares over the
                     residuals' program (any)
  the sensitivities  integrate.multiple_shooting with one segment, asked once at the numbers (the same systems): one integration of them all; else
                     sensitivity.evaluate of the predictions' program with its slopes
  how sure           sensitivity.fisher_information, confidence_region, sensitivity_rank; identifiability over the residuals' program
  a fit's gradient   the second derivative of integrate.multiple_shooting; of a fit by least squares, least_squares' Jacobian, fisher_information and
                     minimize's Hessian of the residuals weighed by themselves, and linalg.solve (`_by_squares`)
  a design           sensitivity.design.select over the sensitivities of the candidates; expected_information_gain over the predictions at the samples

THE PREDICTIONS' PROGRAM (`PredictionFile`) takes the free numbers and answers what is observed, in the rows' units over their errors, or the residuals:
integrate.solve_ivp (dae.solve_dae where the system keeps algebraic equations) and sensitivity.evaluate of the observed expressions at its answers, in a
session's graph. A program that calls the library is run from its file, so it is one, in the temporary directory ($TMPDIR, else /tmp), removed on every way out.
A system compiled for projection is taken back to its constraints at the end of every step, by the solver's `reset` with `reset_steps`.

THE FIRST GUESS OF THE SEGMENTS (`_guessed`): on the line between the observations of a state nearest in time, by integrate.multiple_shooting's own cell
(equations/observations.mojo). That function cannot make it here, for its observations are a program's, and the state z is not y (named.mojo).

THE TIME OF THE START may lie before the first observation: one more time without an observation then stands in front.

WHERE IT RUNS. Every integration, every step of a fit, every sum over the observations and every search runs on the library's own device, in the functions
above. A fit by multiple shooting reads y, and sigma where it is one an observation, where they lie: lent on the device they are handed on, and only the
guesses, a count and the prediction that is answered come home. Everywhere else they are read on the host, once a call: the residuals' program holds them as
its numbers and a row for each that was made, and the function that takes that program takes no observations. Serial here: a few calls, one after another,
each of which needs the answer before.

State: none. Files: one a `PredictionFile`. Unsafe memory operations: the addresses of the lists a call lends, which `Ask` owns past the call, and of the
answers and lent arrays handed on, whose owners (`Slopes`, `Trial`, the caller) outlive it."""
from std.ffi import c_int, external_call
from std.os import getenv, remove
from max.gpu.host import DeviceBuffer
from core.c_array_block import CArrayBlock
from core.d64_words import dsqrt64
from core.device_array_rule import device_lend_record, device_lend_word
from core.float_text import schema_infinity
from core.fn_f5_shared import f5_shape_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.member_schema_types import SCHEMA_VALUE_ESTIMATOR, SchemaValue
from core.native_json_value import json_float_text
from core.result_store import result_at, result_field
from core.verify_c import verify_c_free, verify_c_function_call, verify_c_function_find, verify_c_new, verify_c_result_free
from equations.asked import _home
from equations.compiled import FORM_MASS, FORM_ODE, Model, PART_EQUATIONS, PART_PROJECTION, single_of
from equations.expr import no_number, number_text
from equations.named import Chosen, Observed, free_program, free_projection
from equations.observations import nearest_observations, observed_count, with_start
from optimize.rule_arguments import rule_objective, rule_quoted
from sindy.session_calls import ASK_MUL, ASK_SUB, ASK_SUM, SessionCalls, array_text, real_value, record_text, text_value, truth_value, whole_value
from usermodel.lower import UmRecord
from usermodel.record_value import um_record_tree

#: the segments of a fit whose call names none: integrate.multiple_shooting's
comptime _SEGMENTS = 8
#: an entry of a direction below this part of its largest one is not said
comptime _SAID = 1e-3
#: a bound is near a number within this share of 1 + its size, and a multiplier up to this share of |J_i| |r| is 0: optimize/rules_solvers.mojo's ACTIVE and
#: DEGENERATE, the square root of float32's spacing (module note BOUNDS there says what a bound holds)
comptime _ACTIVE = 3.4526698e-4
#: a system scaled to a diagonal of ones whose solution is this many times its right side has two digits of float32 left or fewer: it counts as without an inverse
comptime _MOST_GROWTH = Float32(1e5)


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

    def lend32(mut self, key: String, address: Int, there: Bool, dims: List[Int]):
        """float32 numbers that another owner keeps past the call, `there` the device's."""
        if there:
            self.block.add_described(key, device_lend_record(address, MEMBER_F32, dims), device_lend_word(MEMBER_F32), dims)
        else:
            self.block.add(key, address, MEMBER_F32, dims)

    def call(self, name: String) raises -> Int:
        """The RESULT of the function `name`, which the caller frees."""
        var handle = verify_c_function_call(verify_c_function_find(name), self.keys, self.values, self.block.keys, self.block.datas, self.block.ranks,
                                            self.block.shapes, self.block.dtypes, 0, 0)
        _ = len(self.block.extents)  # read through their addresses during the call
        _ = len(self.block.descs)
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


struct Told(Movable):
    """y and sigma as a call gives them: the numbers of an array on the host, the address of one that stays on the device (0: none does)."""

    var y: List[Float32]
    var y_at: Int
    var y_dims: List[Int]
    var sigma: List[Float32]
    var sigma_at: Int
    var sigma_dims: List[Int]

    def __init__(out self):
        self.y = List[Float32]()
        self.y_at = 0
        self.y_dims = List[Int]()
        self.sigma = List[Float32]()
        self.sigma_at = 0
        self.sigma_dims = List[Int]()


def _product(dims: List[Int]) -> Int:
    var count = 1
    for k in range(len(dims)):  # small-loop(an array's axes)
        count *= dims[k]
    return count


struct Trial(Movable):
    """A model over its free numbers, and its observations: `rows` of them at each of `times`, the time of the start first."""

    var where: String
    var form: Int
    var n: Int
    var free: Int
    var rows: Int
    var times: List[Float64]
    var lead: Int              # 1 where the start lies before the first observation
    var y: List[Float32]       # (rows, times), NaN for none; empty where they lie on the device
    var y_at: Int              # their address there, 0 for none
    var some: Int              # how many there are
    var weighed: Bool          # whether sigma was given
    var sigma: List[Float32]   # one number, one a row, or one an observation, as `sigma_dims` says; empty where they lie on the device
    var sigma_at: Int
    var sigma_dims: List[Int]  # (), (rows,) or (rows, times)
    var held: List[DeviceBuffer[DType.float32]]  # what is this value's own of the two on the device
    var right: UmRecord        # of z and the free numbers
    var seen: UmRecord
    var back: List[UmRecord]   # what takes z back to the constraints at the end of a step, one or none
    var began: List[Float32]   # z at the start
    var mass: List[Float64]    # of form 1, (n, n)

    def __init__(out self, mut m: Model, c: Chosen, o: Observed, times: List[Float64], t0: Float64, told: Told, where: String) raises:
        """`told.y`: (rows, times), of one row (times,) too; of no number where only predictions are asked: then every one counts as observed."""
        self.where = where.copy()
        self.form = m.form
        self.n = len(m.states)
        self.free = len(c.free)
        self.rows = len(o.roots)
        self.lead = 0
        self.times = List[Float64]()
        self.y = List[Float32]()
        self.y_at = told.y_at
        self.some = 0
        self.weighed = len(told.sigma) > 0 or told.sigma_at != 0
        self.sigma = List[Float32]()
        self.sigma_at = told.sigma_at
        self.sigma_dims = List[Int]()
        self.held = List[DeviceBuffer[DType.float32]]()
        self.began = List[Float32]()
        self.mass = List[Float64]()
        self.back = List[UmRecord]()
        var equations = m.rows[m.which(PART_EQUATIONS)].copy()
        var rated = m.form > FORM_MASS
        self.right = free_program(m, c, equations, rated, where)
        self.seen = free_program(m, c, o.roots, False, where)
        var projection = m.which(PART_PROJECTION)
        if projection >= 0:
            var onto = m.rows[projection].copy()
            self.back.append(free_projection(m, c, onto, where))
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
        var given = len(told.y) > 0 or told.y_at != 0
        if given and not self._whole(told.y_dims, count):
            raise Error("ValueError: " + where + ": y has shape " + f5_shape_text(told.y_dims) + "; it is (rows, times), a row for each entry of observed, "
                        + String(self.rows) + ", and a column for each time of t, " + String(count))
        if self.weighed and _product(told.sigma_dims) != 1:
            if self._whole(told.sigma_dims, count):
                self.sigma_dims = [self.rows, self.wide()]
            elif len(told.sigma_dims) == 1 and told.sigma_dims[0] == self.rows:
                self.sigma_dims = [self.rows]
            else:
                raise Error("ValueError: " + where + ": sigma is one number, one for each entry of observed, or one for each observation, of y's shape; got "
                            + "shape " + f5_shape_text(told.sigma_dims))
        for k in range(len(told.sigma)):  # admission: the observations' errors
            if not (told.sigma[k] > Float32(0) and told.sigma[k] < Float32(schema_infinity())):
                raise Error("ValueError: " + where + ": sigma must be finite and above 0")
        if len(self.sigma_dims) < 2:
            self.sigma = told.sigma.copy()
        elif told.sigma_at != 0:
            if self.lead == 1:
                self.sigma_at = with_start(told.sigma_at, self.rows, count, Float32(1), self.held)
        else:
            self.sigma = self._behind_start(told.sigma, count, Float32(1))
        if told.y_at != 0:
            self.some = observed_count(told.y_at, self.rows * count)
            if self.lead == 1:
                self.y_at = with_start(told.y_at, self.rows, count, Float32(no_number()), self.held)
        else:
            if given:
                self.y = self._behind_start(told.y, count, Float32(no_number()))
            else:
                self.y = self._behind_start(List[Float32](length=self.rows * count, fill=Float32(0)), count, Float32(no_number()))
            for k in range(len(self.y)):  # admission: the observations
                if self.y[k] == self.y[k]:
                    self.some += 1
                    if not (abs(self.y[k]) < Float32(schema_infinity())):
                        raise Error("ValueError: " + where + ": y must be finite, or NaN where there is no observation")
        if self.some == 0:
            raise Error("ValueError: " + where + ": y holds no observation")
        var start = c.began(self.n)
        for k in range(self.n):  # small-loop(the states)
            self.began.append(single_of(start[k], "the value of '" + m.states[k] + "' at the start", where))
        if m.form == FORM_MASS:
            self.mass = List[Float64](length=self.n * self.n, fill=0.0)
            for k in range(self.n):  # small-loop(the diagonal)
                self.mass[k * self.n + k] = 1.0 if m.solved[k] else 0.0

    def _whole(self, dims: List[Int], count: Int) -> Bool:
        """Whether an array has a number for each observation: (rows, times), of one row (times,) too."""
        if len(dims) == 2:
            return dims[0] == self.rows and dims[1] == count
        return len(dims) == 1 and self.rows == 1 and dims[0] == count

    def _behind_start(self, values: List[Float32], count: Int, front: Float32) -> List[Float32]:
        """(rows, count) numbers behind a column of `front` where the start's time stands in front."""
        if self.lead == 0:
            return values.copy()
        var made = List[Float32](capacity=self.rows * (count + 1))
        for i in range(self.rows):  # admission: the rows
            made.append(front)
            for j in range(count):  # admission: a row of them
                made.append(values[i * count + j])
        return made^

    def shoots(self) -> Bool:
        """Whether integrate.multiple_shooting integrates it: an ordinary equation whose steps are not projected."""
        return self.form == FORM_ODE and len(self.back) == 0

    def wide(self) -> Int:
        return len(self.times)

    def error(self, i: Int, j: Int) -> Float32:
        """sigma of row i at time j, read on the host."""
        if not self.weighed:
            return Float32(1)
        return self.sigma[0 if len(self.sigma_dims) == 0 else (i if len(self.sigma_dims) == 1 else i * self.wide() + j)]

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


def _guessed(t: Trial, c: Chosen, o: Observed, segments: Int) raises -> List[Float32]:
    """Where z begins in each segment, (segments, n) (module note)."""
    var nearest = nearest_observations(t.y_at if t.y_at != 0 else Int(t.y.unsafe_ptr()), t.y_at != 0, t.rows, t.times, segments)
    _ = len(t.y)  # read through its address above
    var made = List[Float32](capacity=segments * t.n)
    for k in range(segments):  # admission: the segments
        for x in range(t.n):  # small-loop(the states)
            var moved = 0.0  # what the free numbers add to z
            for j in range(t.free):  # small-loop(the free numbers)
                if c.free[j] == x:
                    moved = c.start[j] * c.scale[j]
            var guess = Float64(t.began[x]) + moved
            for i in range(t.rows):  # small-loop(the rows)
                var value = nearest[k * t.rows + i]
                if o.states[i] == x and value == value:
                    guess = Float64(value) * o.scale[i]
                    break
            made.append(Float32(guess - moved))
    return made^


def _shot(t: Trial, c: Chosen, o: Observed, s: Settings, values: List[Float64], fits: Bool, grad: List[Float32], held: List[Float32]) raises -> Int:
    """integrate.multiple_shooting over the free numbers: a fit from `values`; or, not `fits`, one evaluation there of one segment, with the derivative of the
    residuals; or with `grad` the solution of the second derivative's system for it, the numbers `held` standing still; or with `held` alone the cost's gradient
    and the lengths of the derivative's columns."""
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
            a.lend32(String("y"), t.y_at if t.y_at != 0 else Int(t.y.unsafe_ptr()), t.y_at != 0, [t.rows, t.wide()])
            a.give32(String("y0"), t.began.copy(), [t.n])
            a.give32(String("args"), _narrow(values), [t.free])
            if t.weighed:
                a.lend32(String("sigma"), t.sigma_at if t.sigma_at != 0 else Int(t.sigma.unsafe_ptr()), t.sigma_at != 0, t.sigma_dims)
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
                elif len(held) > 0:
                    a.say(String("return_grad"), truth_value(True))
                else:
                    a.say(String("return_jac"), truth_value(True))
            a.say(String("n_segments"), whole_value(segments))
            handle = a.call(String("integrate.multiple_shooting"))
            _ = len(t.y)  # read through their addresses during the call
            _ = len(t.sigma)
            _ = len(t.held)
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

    def __init__(out self, t: Trial, s: Settings, values: List[Float64], residuals: Bool, by: List[Float32]) raises:
        """`residuals`: what is predicted less what was observed, of the observations that were made; else every prediction, a row behind another. Both over
        the errors. `by`, where it holds any: a number for each of them, and the program answers the sum of the products alone. Captured at `values`."""
        self.session = SessionCalls(False)
        var folder = String(getenv("TMPDIR", "/tmp"))
        if not folder.endswith("/"):
            folder += "/"
        self.path = folder + "mojolearn-named-" + String(Int(external_call["getpid", c_int]())) + "-" + String(self.session.state) + ".prog"
        try:
            self._write(t, s, values, residuals, by)
        except problem:
            self.close()
            raise problem^

    def _write(mut self, t: Trial, s: Settings, values: List[Float64], residuals: Bool, by: List[Float32]) raises:
        ref c = self.session
        var given = c.tensor(_narrow(values), [t.free], False)
        var start = c.tensor(t.began, [t.n], False)
        var m = t.wide()
        var text = ("{\"fun\": " + rule_objective("", record_text(t.right)) + ", \"t_span\": " + array_text([t.times[0], t.times[m - 1]])
                    + ", \"t_eval\": " + array_text(t.times) + ", \"rtol\": " + json_float_text(s.rtol) + ", \"atol\": " + json_float_text(s.atol)
                    + ", \"y0\": {\"@input\": 0}, \"args\": {\"@input\": 1}")
        if s.method.byte_length() > 0:
            text += ", \"method\": " + rule_quoted(s.method)
        if t.form == FORM_MASS:
            text += ", \"mass\": {\"@array\": ["
            for k in range(len(t.mass)):  # small-loop(a small matrix)
                text += (", " if k > 0 else "") + json_float_text(t.mass[k])
            text += "], \"@dtype\": 0, \"@shape\": [" + String(t.n) + ", " + String(t.n) + "]}"
        if len(t.back) > 0:
            text += ", \"reset\": " + rule_objective("", record_text(t.back[0])) + ", \"reset_steps\": true"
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
                weights.append(Float32(1) / t.error(i, j))
        var made = c.picked(flat, 0, places)
        if residuals:
            made = c.two(ASK_SUB, made, c.tensor(data, [len(data)], False))
        if t.weighed:
            made = c.two(ASK_MUL, made, c.tensor(weights, [len(weights)], False))
        if len(by) > 0:
            made = c.one(ASK_SUM, c.two(ASK_MUL, made, c.tensor(by, [len(by)], False)))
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
    """What the model predicts at some numbers, in the rows' units, and how that, over the errors, moves with them: a row an observation or a candidate, as the
    caller's y lies, those that were not made too."""

    var seen: List[Float32]    # (rows times)
    var squares: Float64       # the sum of the squared residuals over the errors
    var jac: List[Float64]     # (rows times, free); none where `kept` has them
    var kept: Int              # the answer of one evaluation of the segments, 0 for none, whose `jac` has a row for the time in front too, of zeros
    var count: Int

    def __init__(out self, t: Trial, c: Chosen, o: Observed, s: Settings, values: List[Float64]) raises:
        self.seen = List[Float32]()
        self.squares = 0.0
        self.jac = List[Float64]()
        self.kept = 0
        self.count = t.rows * (t.wide() - t.lead)
        if t.shoots():
            self.kept = _shot(t, c, o, s, values, False, List[Float32](), List[Float32]())
            try:
                self.seen = t.without_lead(_every[DType.float32](self.kept, String("y")), 1)
                self.squares = 2.0 * Float64(_every[DType.float32](self.kept, String("cost"))[0])
            except problem:
                verify_c_result_free(self.kept)
                raise problem^
            return
        var handle = 0
        try:
            var file = PredictionFile(t, s, values, False, List[Float32]())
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
        finally:
            verify_c_result_free(handle)
        var k = 0
        for i in range(t.rows):  # admission: the observations
            for j in range(t.lead, t.wide()):  # admission: a row of them
                var own = t.y[i * t.wide() + j]
                var error = t.error(i, j)
                if own == own:
                    var apart = Float64(self.seen[k]) - Float64(own) / Float64(error)
                    self.squares += apart * apart
                else:
                    for e in range(t.free):  # small-loop(the free numbers)
                        self.jac[k * t.free + e] = 0.0
                self.seen[k] = self.seen[k] * error
                k += 1

    def __deinit__(deinit self):
        verify_c_result_free(self.kept)  # (never raises)

    def derivatives(self, mut a: Ask, free: Int) raises:
        """The derivatives as the array `jac` of a call, where they lie; this value is named again after it."""
        if self.kept == 0:
            a.give64(String("jac"), self.jac.copy(), [self.count, free])
            return
        var kept = result_at(self.kept)
        ref made = kept[].arrays[result_field(kept, String("jac"))]
        var on = made.on_device()
        a.lend32(String("jac"), made.device_word(0) if on else Int(made.data.unsafe_ptr()), on, [made.count() // free, free])

    def home(self, t: Trial) raises -> List[Float64]:
        """(rows times, free) on the host."""
        if self.kept == 0:
            return self.jac.copy()
        return _wide(t.without_lead(_every[DType.float32](self.kept, String("jac")), t.free))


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
            slopes.derivatives(a, free)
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
        slopes.derivatives(a, free)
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
    """value times factor (0 or above), where an infinite value stays infinite and a 0 stays 0, whatever the factor."""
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
                var file = PredictionFile(t, s, c.start, True, List[Float32]())
                try:
                    var fun = file.objective()
                    try:
                        var a = Ask()
                        a.over(String("fun"), fun)
                        a.say(String("x_scale"), text_value(String("jac")))  # (numbers of any size, as integrate.multiple_shooting scales them)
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
    return schema_infinity() if t.some <= t.free else dsqrt64(slopes.squares / Float64(t.some - t.free))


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
        var file = PredictionFile(t, s, values, True, List[Float32]())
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


def _presses(room: Float64, push: Float64, curve: Float64, floor: Float64, size: Float64, mut missed: Bool) -> Bool:
    """Whether a bound `room` away holds a number of this `size`: it is near, and a step of the number alone under the cost's `push` toward it would use half
    the room or more (optimize/rules_solvers.mojo `_one_side`). `missed`: such a step crosses a bound that is not near."""
    if room == schema_infinity():
        return False
    var crosses = push >= (-floor if room <= 0.0 else 0.5 * curve * room)
    var near = room <= _ACTIVE * (1.0 + size)
    missed = missed or (crosses and not near)
    return crosses and near


def _held(c: Chosen, values: List[Float64], gradient: List[Float64], curve: List[Float64], squares: Float64, where: String) raises -> List[Float32]:
    """1 for each free number that a bound holds at the fit, else 0, from the cost's gradient there, the squared lengths of the residuals' derivatives
    (`curve`) and the residuals' sum of squares. A search inside bounds ends beside one, not on it, so the number alone does not say. Refused where it is not
    certain: the gradient then has two sides."""
    var held = List[Float32](capacity=len(values))
    var certain = True
    for j in range(len(values)):  # small-loop(the free numbers)
        var floor = _ACTIVE * dsqrt64(curve[j] * squares)
        var missed = False
        var low = _presses(values[j] - c.lower[j], gradient[j], curve[j], floor, abs(values[j]), missed)
        var high = _presses(c.upper[j] - values[j], -gradient[j], curve[j], floor, abs(values[j]), missed)
        certain = certain and not missed and not ((low or high) and abs(gradient[j]) <= floor)
        held.append(Float32(1) if low or high else Float32(0))
    if not certain:
        raise Error("ValueError: " + where + ": a fitted number is on its bound and the cost does not press it there, or the fit did not converge: the solution "
                    + "has no two-sided derivative")
    return held^


def _by_squares(t: Trial, c: Chosen, s: Settings, values: List[Float64], grad: List[Float64], mut along: List[Float32],
                mut apart: List[Float32]) raises:
    """Of a fit by optimize.least_squares: J v into `along` and r into `apart`, (rows, times), 0 where there is no observation (`fit_pulled`). H is J' J, by
    sensitivity.fisher_information, and the second derivative of sum_k r_k residual_k with the numbers r standing still, which optimize.minimize answers at
    its start: what is left of the residuals is never left out. H is scaled to a diagonal of ones, so that the sizes of the numbers decide nothing."""
    var p = t.free
    var left = List[Float32]()    # r and J, of the observations that were made
    var jac = List[Float32]()
    var handle = 0
    var file = PredictionFile(t, s, values, True, List[Float32]())
    try:
        var fun = file.objective()
        try:
            var a = Ask()
            a.over(String("fun"), fun)
            a.say(String("max_nfev"), whole_value(1))
            a.give32(String("x0"), _narrow(values), [p])
            handle = a.call(String("optimize.least_squares"))
        finally:
            fun.close()
        left = _every[DType.float32](handle, String("fun"))
        jac = _every[DType.float32](handle, String("jac"))
    finally:
        file.close()
        verify_c_result_free(handle)
    var rows = len(left)
    handle = 0
    var system = List[Float64]()
    try:
        var b = Ask()
        b.give32(String("jac"), jac.copy(), [rows, p])
        handle = b.call(String("sensitivity.fisher_information"))
        system = _every[DType.float64](handle, String("fisher"))
    finally:
        verify_c_result_free(handle)
    handle = 0
    var bends = List[Float32]()
    var gradient = List[Float64]()
    var weighed = PredictionFile(t, s, values, True, left)
    try:
        var whole = weighed.objective()
        try:
            var d = Ask()
            d.over(String("fun"), whole)
            d.say(String("method"), text_value(String("trust-exact")))
            d.say(String("tol"), real_value(1e30))  # (met at the start: no step is made)
            d.give32(String("x0"), _narrow(values), [p])
            handle = d.call(String("optimize.minimize"))
        finally:
            whole.close()
        bends = _every[DType.float32](handle, String("hess"))
        gradient = _wide(_every[DType.float32](handle, String("jac")))
    finally:
        weighed.close()
        verify_c_result_free(handle)
    var curve = List[Float64](capacity=p)
    for j in range(p):  # small-loop(the free numbers)
        curve.append(system[j * p + j])
    var held = List[Float32](length=p, fill=Float32(0))
    if c.bounded():
        var squares = 0.0
        for k in range(rows):  # admission: the observations
            squares += Float64(left[k]) * Float64(left[k])
        held = _held(c, values, gradient, curve, squares, t.where)
    var sizes = List[Float64](capacity=p)
    for j in range(p):  # small-loop(the free numbers)
        var own = system[j * p + j] + Float64(bends[j * p + j])
        if held[j] == Float32(0) and not (own > 0.0):
            raise _undetermined(t.where)
        sizes.append(dsqrt64(own) if held[j] == Float32(0) else 1.0)
    var scaled = List[Float32](capacity=p * p)
    var right = List[Float32](capacity=p)
    for i in range(p):  # small-loop(the free numbers)
        right.append(Float32(grad[i] / sizes[i]) if held[i] == Float32(0) else Float32(0))
        for j in range(p):  # small-loop(as above)
            if held[i] != Float32(0) or held[j] != Float32(0):
                scaled.append(Float32(1) if i == j else Float32(0))
            else:
                scaled.append(Float32((system[i * p + j] + Float64(bends[i * p + j])) / (sizes[i] * sizes[j])))
    var largest = Float32(0)
    for i in range(p):  # small-loop(the free numbers)
        largest = max(largest, abs(right[i]))
    handle = 0
    var v = List[Float32]()
    try:
        var e = Ask()
        e.give32(String("a"), scaled^, [p, p])
        e.give32(String("b"), right^, [p])
        handle = e.call(String("linalg.solve"))
        v = _every[DType.float32](handle, String("x"))
    except:  # (a matrix without an inverse)
        verify_c_result_free(handle)
        raise _undetermined(t.where)
    verify_c_result_free(handle)
    for j in range(p):  # small-loop(the free numbers)
        if not (abs(v[j]) <= _MOST_GROWTH * largest):
            raise _undetermined(t.where)
        v[j] = Float32(Float64(v[j]) / sizes[j])
    var q = SessionCalls(False)
    var product = List[Float32]()
    try:
        product = q.numbers(q.two("matmul", q.tensor(jac, [rows, p], False), q.tensor(v, [p, 1], False)))
    finally:
        q.close()
    var next = 0
    for i in range(t.rows):  # admission: the observations
        for j in range(t.lead, t.wide()):  # admission: a row of them
            var own = t.y[i * t.wide() + j]
            along.append(product[next] if own == own else Float32(0))
            apart.append(left[next] if own == own else Float32(0))
            next += 1 if own == own else 0


def _undetermined(where: String) -> Error:
    return Error("ValueError: " + where + ": the cost's second derivative at the fit has no inverse: the observations do not determine every number that was fitted")


def fit_pulled(t: Trial, c: Chosen, o: Observed, s: Settings, shooting: Bool, values: List[Float64], grad: List[Float64], mut y_bar: List[Float32],
               mut sigma_bar: List[Float32]) raises:
    """The gradient, in the observations and their errors, of a number whose gradient in the fitted `values` is `grad`, by the implicit function theorem at
    the fit: with H the cost's second derivative there, J the residuals' derivative, r the residuals, and v = H^-1 grad, it is J v / sigma in y and
    2 r J v / sigma in sigma (optimize/rules_shooting.mojo has the derivation). A number that a bound holds stays there."""
    var along = List[Float32]()
    var apart = List[Float32]()
    if shooting:
        var held = List[Float32](length=t.free, fill=Float32(0))
        if c.bounded():
            var judged = _shot(t, c, o, s, values, False, List[Float32](), held)
            try:
                var curve = _wide(_every[DType.float32](judged, String("jac_norms")))
                for j in range(t.free):  # small-loop(the free numbers)
                    curve[j] *= curve[j]
                var squares = 2.0 * Float64(_every[DType.float32](judged, String("cost"))[0])
                held = _held(c, values, _wide(_every[DType.float32](judged, String("grad"))), curve, squares, t.where)
            finally:
                verify_c_result_free(judged)
        var handle = _shot(t, c, o, s, values, False, _narrow(grad), held)
        try:
            along = t.without_lead(_every[DType.float32](handle, String("jac_product")), 1)
            apart = t.without_lead(_every[DType.float32](handle, String("fun")), 1)
        finally:
            verify_c_result_free(handle)
    else:
        _by_squares(t, c, s, values, grad, along, apart)
    var k = 0
    for i in range(t.rows):  # admission: the observations
        for j in range(t.lead, t.wide()):  # admission: a row of them
            if not (abs(along[k]) < Float32(schema_infinity())):
                raise _undetermined(t.where)
            var each = along[k] / t.error(i, j)
            y_bar.append(each)
            if t.weighed:
                sigma_bar.append(Float32(2) * apart[k] * each)
            k += 1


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
        a.give64(String("jac"), slopes.home(t), [slopes.count, t.free])
    else:
        a.say(String("axis"), whole_value(2))
        a.say(String("candidate_axis"), whole_value(1))
        a.give64(String("jac"), slopes.home(t), [t.rows, times, t.free])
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
    var file = PredictionFile(t, s, values, False, List[Float32]())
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
