# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The ensemble Kalman methods of mojolearn.statespace behind the C interface: the table "mojolearn.statespace.ensemble.v1"
(core/schema/functions/statespace.json).

  0 ensemble_kalman_filter       1 ensemble_kalman_smoother       2 ensemble_kalman_filter_vjp (QE_SMOOTH: of the smoother)
  3 ensemble_kalman_inversion    4 ensemble_kalman_inversion_vjp  5 gaspari_cohn

THE REQUEST. Array k has address k, its rank at int 10 k, its extents behind it, its dtype word at int 10 k + 9:
  0 X, y or distances    1 initial_ensemble    2 observation_covariance    3 transition_covariance    4 args    5 localization_distances
  6 the gradient given in the ensembles
The whole numbers and the settings: QE_* and FE_* below. The transition and the observation (an inversion's model) are UserObjectives over saved
mojolearn.ops programs of the state and, where they take them, args; no function of the caller's language is called.
The work is float64 on every column. A float32 or int32 array on the device is widened there (core/lent_wide.mojo); of a call that was lent an array on the
device the answers stay there. Python-free; no state; each function of this file once per call."""
from assimilation.cells import EnsembleDevice, EnsembleHost
from assimilation.pull import EnsemblePull
from assimilation.run import EnsembleRun, EnsembleTask, ensemble_invert, ensemble_last
from assimilation.words import EC_GASPARI_COHN, ENSEMBLE_MOST_STEPS
from core.d64_words import dw
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_marks
from core.device_write import on_device
from core.fn_entry_kit import field_i64
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_rank_shape, f5_shape_text
from core.host_finite_scan import host_all_finite_f64
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.lent_wide import LentWide
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.seed_none import SEED_NONE_SOLVER, seed_of_none
from core.session_context import sequence_ctx
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordAnswers, WordGiven

comptime ENSEMBLE_FN_ABI = "mojolearn.statespace.ensemble.v1"
comptime ENSEMBLE_FN_OPERATION_COUNT = 6
comptime ENSEMBLE_FN_OPERATIONS = "0 ensemble_kalman_filter -;1 ensemble_kalman_smoother -;2 ensemble_kalman_filter_vjp -;3 ensemble_kalman_inversion -;4 ensemble_kalman_inversion_vjp -;5 gaspari_cohn -"
comptime ENSEMBLE_FN_ADDRESSES = 7
comptime ENSEMBLE_FN_INTS = 78
comptime ENSEMBLE_FN_FLOATS = 4

# ---- the arrays
comptime AE_SEEN = 0
comptime AE_FIRST = 1
comptime AE_NOISE = 2
comptime AE_PUSH = 3
comptime AE_ARGS = 4
comptime AE_DISTANCES = 5
comptime AE_GIVEN = 6
# ---- the whole numbers
comptime QE_MOVE = 70        # the programs' handles; 0: none
comptime QE_SIGHT = 71
comptime QE_METHOD = 72
comptime QE_SEED = 73        # -1: none
comptime QE_SMOOTH = 74
comptime QE_ITERATIONS = 75
comptime QE_STEPPED = 76     # 1 where step_size is given
comptime QE_NEAR = 77        # 1 where localization_radius is given
# ---- the settings
comptime FE_INFLATION = 0
comptime FE_RADIUS = 1
comptime FE_STEP = 2
comptime FE_TOL = 3

comptime _MOST = 2147483647
comptime _where_root = "mojolearn.statespace."


def _shape(q: F5IntPtr, k: Int) raises -> List[Int]:
    return f5_rank_shape(q, 10 * k, 10 * k + 1)


def _array(a: F5IntPtr, q: F5IntPtr, k: Int) -> WordGiven:
    """Array k where it lies, float64 words."""
    return WordGiven(a[unsafe_offset=k], True, a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=10 * k + 9]))


def _finite(x: WordGiven, count: Int, name: String, gaps: Bool, where: String) raises:
    """An array holds finite numbers, or (`gaps`) a NaN where one is missing: one scan where it lies."""
    if count < 1:
        return
    var wrong = LENT_INFINITE if gaps else (LENT_NAN | LENT_INFINITE)
    var found = False
    var there = False
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if x.there:
            there = True
            found = (lent_marks[DType.uint64](sequence_ctx(), x.address, count) & wrong) != 0
    if not there:
        found = _marked(x.address, count, gaps)
    if found:
        raise Error("ValueError: " + where + ": " + name + (" holds an infinity (a NaN marks a missing observation; infinities are refused)" if gaps
                                                            else " must hold finite numbers"))


def _required(a: F5IntPtr, k: Int, name: String, where: String) raises:
    if a[unsafe_offset=k] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")


def _same(x: List[Int], y: List[Int]) -> Bool:
    if len(x) != len(y):
        return False
    for k in range(len(x)):  # small-loop(the axes)
        if x[k] != y[k]:
            return False
    return True


def _covariance(a: F5IntPtr, q: F5IntPtr, k: Int, name: String, size: Int, of: String, where: String) raises -> Bool:
    """Whether a covariance was given as a matrix; else as variances."""
    var shape = _shape(q, k)
    if _same(shape, [size, size]):
        _finite(_array(a, q, k), size * size, name, False, where)
        return True
    if not _same(shape, [size]) and not (len(shape) == 0 and size == 1):
        raise Error("ValueError: " + where + ": " + name + " must be a covariance matrix, (" + String(size) + ", " + String(size) + "), or a variance for "
                    + "each number of " + of + ", (" + String(size) + ",), got shape " + f5_shape_text(shape))
    _finite(_array(a, q, k), size, name, False, where)
    return False


# ---------------------------------------------------------------- the admission


struct _Call(Movable):
    """A call read: its task, and what its answers' shapes need."""

    var task: EnsembleTask
    var batched: Bool
    var there: Bool

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, inverts: Bool, pulls: Bool, smooth: Bool, where: String) raises:
        self.task = EnsembleTask(where)
        self.batched = False
        self.there = False
        for k in range(ENSEMBLE_FN_ADDRESSES):  # small-loop(the call's arrays)
            self.there = self.there or (a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=10 * k + 9]))
        self.task.inverts = inverts
        self.task.pulls = pulls
        self.task.smooth = smooth
        self.task.method = q[unsafe_offset=QE_METHOD]
        var seen_name = String("y") if inverts else String("X")
        _required(a, AE_SEEN, seen_name, where)
        _required(a, AE_FIRST, String("initial_ensemble"), where)
        _required(a, AE_NOISE, String("observation_covariance"), where)
        var seen = _shape(q, AE_SEEN)
        if inverts:
            if len(seen) != 1 or seen[0] < 1:
                raise Error("ValueError: " + where + ": y must hold the observations, (m,), got shape " + f5_shape_text(seen))
            self.task.m = seen[0]
            self.task.steps = q[unsafe_offset=QE_ITERATIONS]
            if self.task.steps < 1 or self.task.steps > ENSEMBLE_MOST_STEPS:
                raise Error("ValueError: " + where + ": max_iter must be from 1 to " + String(ENSEMBLE_MOST_STEPS) + ", got " + String(self.task.steps))
        else:
            if len(seen) < 1 or len(seen) > 3 or f5_count(seen) < 1:
                raise Error("ValueError: " + where + ": X must hold an observation a step, (n_timesteps, n_dim_obs), or (n_filters, n_timesteps, n_dim_obs), "
                            + "got shape " + f5_shape_text(seen))
            self.batched = len(seen) == 3
            self.task.batch = seen[0] if self.batched else 1
            self.task.steps = seen[len(seen) - 2] if len(seen) > 1 else seen[0]
            self.task.m = seen[len(seen) - 1] if len(seen) > 1 else 1
            if self.task.steps > ENSEMBLE_MOST_STEPS:
                raise Error("ValueError: " + where + ": X holds more than " + String(ENSEMBLE_MOST_STEPS) + " steps")
        self.task.x = _array(a, q, AE_SEEN)
        _finite(self.task.x, f5_count(seen), seen_name, not inverts, where)
        var first = _shape(q, AE_FIRST)
        if len(first) != 2 and not (len(first) == 3 and self.batched and first[0] == self.task.batch):
            raise Error("ValueError: " + where + ": initial_ensemble must hold a member a row, (members, n)" + (", or (n_filters, members, n) with X's filters"
                        if self.batched else "") + ", got shape " + f5_shape_text(first))
        self.task.shared = len(first) == 2
        self.task.size = first[len(first) - 2]
        self.task.n = first[len(first) - 1]
        if self.task.size < 2 or self.task.n < 1:
            raise Error("ValueError: " + where + ": initial_ensemble must have at least two members of at least one number, got shape " + f5_shape_text(first))
        self.task.first = _array(a, q, AE_FIRST)
        _finite(self.task.first, f5_count(first), String("initial_ensemble"), False, where)
        if f5_count(seen) > _MOST or self.task.size * self.task.size > _MOST or self.task.batch * self.task.size > _MOST // max(self.task.n, self.task.m):
            raise Error("ValueError: " + where + ": a step holds more than 2147483647 numbers: take fewer members, or a call for each filter")
        self._noises(a, q, where)
        self._arguments(a, q, where)
        self._programs(q, inverts, where)
        self._settings(a, q, f, where)

    def _noises(mut self, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        self.task.r = _array(a, q, AE_NOISE)
        self.task.r_wide = _covariance(a, q, AE_NOISE, String("observation_covariance"), self.task.m, String("an observation"), where)
        if a[unsafe_offset=AE_PUSH] != 0:
            self.task.q = _array(a, q, AE_PUSH)
            self.task.q_wide = _covariance(a, q, AE_PUSH, String("transition_covariance"), self.task.n, String("the state"), where)

    def _arguments(mut self, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        if a[unsafe_offset=AE_ARGS] == 0:
            return
        var shape = _shape(q, AE_ARGS)
        if len(shape) < 1 or len(shape) > 2 or f5_count(shape) < 1 or (len(shape) == 2 and self.task.inverts):
            raise Error("ValueError: " + where + ": args must be numbers the programs take beside the state, (k,)" + ("" if self.task.inverts
                        else ", or a row a step, (steps, k)") + ", got shape " + f5_shape_text(shape))
        self.task.args_rows = shape[0] if len(shape) == 2 else 1
        self.task.args_count = shape[len(shape) - 1]
        self.task.args = _array(a, q, AE_ARGS)
        _finite(self.task.args, f5_count(shape), String("args"), False, where)

    def _programs(mut self, q: F5IntPtr, inverts: Bool, where: String) raises:
        var name = String("forward") if inverts else String("observation_functions")
        if q[unsafe_offset=QE_SIGHT] == 0:
            raise Error("TypeError: " + where + ": " + name + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the state")
        self.task.sight.read(q[unsafe_offset=QE_SIGHT], name, self.task.n, self.task.args_count, where)
        if self.task.sight.outputs != self.task.m:
            raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(self.task.sight.outputs) + " numbers and "
                        + ("y holds " if inverts else "a row of X holds ") + String(self.task.m))
        if q[unsafe_offset=QE_MOVE] == 0:
            return
        self.task.move.read(q[unsafe_offset=QE_MOVE], String("transition_functions"), self.task.n, self.task.args_count, where)
        if self.task.move.outputs != self.task.n:
            raise Error("ValueError: " + where + ": the program of transition_functions answers " + String(self.task.move.outputs)
                        + " numbers; the next state has " + String(self.task.n))

    def _settings(mut self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.task.inflation = f[unsafe_offset=FE_INFLATION]
        if not (self.task.inflation >= 1.0 and self.task.inflation <= 1.0e6):
            raise Error("ValueError: " + where + ": inflation must be from 1 to 1000000, got " + String(self.task.inflation))
        var seed = q[unsafe_offset=QE_SEED]
        if seed == -1:
            self.task.seed = seed_of_none(SEED_NONE_SOLVER, where)
        elif seed < 0:
            raise Error("ValueError: " + where + ": random_state must not be negative, got " + String(seed))
        else:
            self.task.seed = UInt64(seed)
        var near = q[unsafe_offset=QE_NEAR] != 0
        if near != (a[unsafe_offset=AE_DISTANCES] != 0):
            raise Error("ValueError: " + where + ": give localization_distances and localization_radius together, or neither")
        if near:
            var shape = _shape(q, AE_DISTANCES)
            if not _same(shape, [self.task.n, self.task.m]):
                raise Error("ValueError: " + where + ": localization_distances must hold the distance from each number of the state to each observation, ("
                            + String(self.task.n) + ", " + String(self.task.m) + "), got shape " + f5_shape_text(shape))
            if self.task.r_wide and self.task.m > 1:
                raise Error("ValueError: " + where + ": with localization the observations' errors are independent: give observation_covariance as variances, ("
                            + String(self.task.m) + ",)")
            self.task.radius = f[unsafe_offset=FE_RADIUS]
            if not (self.task.radius > 0.0 and self.task.radius <= 1.0e300):
                raise Error("ValueError: " + where + ": localization_radius must be a positive finite number, got " + String(self.task.radius))
            self.task.local = True
            self.task.distances = _array(a, q, AE_DISTANCES)
            _finite(self.task.distances, self.task.n * self.task.m, String("localization_distances"), False, where)
        if not self.task.inverts:
            return
        self.task.tol = f[unsafe_offset=FE_TOL]
        if not (self.task.tol >= 0.0 and self.task.tol <= 1.0e300):
            raise Error("ValueError: " + where + ": tol must be a number of at least 0, got " + String(self.task.tol))
        self.task.step_size = -1.0
        if q[unsafe_offset=QE_STEPPED] != 0:
            self.task.step_size = f[unsafe_offset=FE_STEP]
            if not (self.task.step_size > 0.0 and self.task.step_size <= 1.0e300):
                raise Error("ValueError: " + where + ": step_size must be a positive finite number or None, got " + String(self.task.step_size))

    def ensembles(self, of_steps: Bool) -> List[Int]:
        """(n_filters, steps, members, n), without what there is one of by nature."""
        var made = List[Int]()
        if self.batched:
            made.append(self.task.batch)
        if of_steps:
            made.append(self.task.steps)
        made.append(self.task.size)
        made.append(self.task.n)
        return made^

    def means(self) -> List[Int]:
        var made = List[Int]()
        if self.batched:
            made.append(self.task.batch)
        made.append(self.task.steps)
        made.append(self.task.n)
        return made^


def _marked(address: Int, count: Int, gaps: Bool) -> Bool:
    """Whether a host array holds an infinity, or (not `gaps`) a NaN: split over the cores."""
    if host_all_finite_f64(f5_floats(address), count):
        return False
    if not gaps:
        return True
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var found = List[Int32](length=tasks, fill=Int32(0))
    var marks = found.unsafe_ptr()
    var x = f5_floats(address)

    def task(t: Int) {imm marks, imm x, imm count, imm chunk}:
        for e in range(t * chunk, min((t + 1) * chunk, count)):  # native data loop (this task's numbers)
            var v = x[unsafe_offset=e]
            if v == v and not (v - v == 0.0):
                marks[unsafe_offset=t] = Int32(1)
                break

    host_parallelize(task, tasks)
    var any = False
    for t in range(tasks):  # small-loop(the tasks)
        any = any or found[t] != Int32(0)
    return any


# ---------------------------------------------------------------- the functions


def _filter[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, smooth: Bool, result: Int) raises:
    var where = String(_where_root) + ("ensemble_kalman_smoother" if smooth else "ensemble_kalman_filter")
    var call = _Call(a, q, f, False, False, smooth, where)
    var answers = WordAnswers(call.there)
    var word = String("smoothed_state_") if smooth else String("filtered_state_")
    var to_means = answers.add(word + "means", call.means(), MEMBER_F64)
    var to = answers.add(word + "ensembles", call.ensembles(True), MEMBER_F64)
    var steps = call.task.batch * call.task.steps
    var run = EnsembleRun(_taken(call.task))
    var c = C(run.words(), 1)
    try:
        run.begin[C](c)
        run.filter[C](c)
        if smooth:
            run.look_back[C](c)
        c.give(run.means, steps * run.task.n, to_means.address, True, to_means.there)
        c.give(run.smoothed if smooth else run.history, steps * run.task.size * run.task.n, to.address, True, to.there)
        c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


def _taken(mut task: EnsembleTask) -> EnsembleTask:
    """The task out of a call, which keeps an empty one."""
    var own = EnsembleTask(task.where)
    swap(own, task)
    return own^


def _filter_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "ensemble_kalman_filter_vjp"
    var call = _Call(a, q, f, False, True, q[unsafe_offset=QE_SMOOTH] != 0, where)
    _pulled[C](a, q, call, String("grad_ensembles"), call.ensembles(True), String("grad_X"), where, result)


def _inversion_vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "ensemble_kalman_inversion_vjp"
    var call = _Call(a, q, f, True, True, False, where)
    if call.task.step_size < 0.0 or call.task.tol > 0.0:
        raise Error("ValueError: " + where + ": a gradient is that of max_iter steps of a length that is given: give step_size, and tol 0. The steps the "
                    + "misfit chooses, and where it ends them, move with the data")
    _pulled[C](a, q, call, String("grad_ensemble"), call.ensembles(False), String("grad_y"), where, result)


def _pulled[C: WordColumn](a: F5IntPtr, q: F5IntPtr, mut call: _Call, name: String, shape: List[Int], seen: String, where: String, result: Int) raises:
    """The gradients of a number whose gradient in the ensembles is given."""
    _required(a, AE_GIVEN, name, where)
    var own = _shape(q, AE_GIVEN)
    if not _same(own, shape):
        raise Error("ValueError: " + where + ": " + name + " has the shape of the ensembles answered, " + f5_shape_text(shape) + ", got " + f5_shape_text(own))
    var given = _array(a, q, AE_GIVEN)
    _finite(given, f5_count(shape), name, False, where)
    var answers = WordAnswers(call.there)
    var seen_shape = _shape(q, AE_SEEN)
    var first_shape = _shape(q, AE_FIRST)
    var r_shape = _shape(q, AE_NOISE)
    var to_seen = answers.add(seen, seen_shape, MEMBER_F64)
    var to_first = answers.add("grad_initial_ensemble", first_shape, MEMBER_F64)
    var to_r = answers.add("grad_observation_covariance", r_shape, MEMBER_F64)
    var to_q = WordGiven()
    var to_args = WordGiven()
    var q_count = 0
    var args_count = 0
    if a[unsafe_offset=AE_PUSH] != 0:
        var q_shape = _shape(q, AE_PUSH)
        q_count = f5_count(q_shape)
        to_q = answers.add("grad_transition_covariance", q_shape, MEMBER_F64)
    if a[unsafe_offset=AE_ARGS] != 0:
        var args_shape = _shape(q, AE_ARGS)
        args_count = f5_count(args_shape)
        to_args = answers.add("grad_args", args_shape, MEMBER_F64)
    var run = EnsembleRun(_taken(call.task))
    var pull = EnsemblePull(run)
    var c = C(run.words(), 1)
    try:
        run.begin[C](c)
        if run.task.inverts:
            run.table.run(c, pull.t_clear)  # (the steps before the last are given nothing)
            c.load(pull.given + run.slot(run.task.steps - 1), given.address, f5_count(shape), True, given.there)
            _ = ensemble_invert[C](run, c)
        else:
            c.load(pull.given, given.address, f5_count(shape), True, given.there)
            run.filter[C](c)
            if run.task.smooth:
                run.look_back[C](c)
        pull.back[C](c, run)
        c.give(pull.seen, f5_count(seen_shape), to_seen.address, True, to_seen.there)
        c.give(pull.first, f5_count(first_shape), to_first.address, True, to_first.there)
        c.give(pull.cov_r, f5_count(r_shape), to_r.address, True, to_r.there)
        c.give(pull.cov_q, q_count, to_q.address, True, to_q.there)
        c.give(pull.args, args_count, to_args.address, True, to_args.there)
        c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


def _inversion[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "ensemble_kalman_inversion"
    var call = _Call(a, q, f, True, False, False, where)
    var answers = WordAnswers(call.there)
    var to_mean = answers.add("x", [call.task.n], MEMBER_F64)
    var to = answers.add("ensemble", call.ensembles(False), MEMBER_F64)
    var run = EnsembleRun(_taken(call.task))
    var c = C(run.words(), 1)
    try:
        run.begin[C](c)
        var made = ensemble_invert[C](run, c)
        var last = ensemble_last(run, made.steps)
        run.table.run(c, run.t_last, sa=last - run.history)
        c.give(run.means, run.task.n, to_mean.address, True, to_mean.there)
        c.give(last, run.task.size * run.task.n, to.address, True, to.there)
        c.finish()
        # (what the host chose the steps by, which it has)
        var misfit = f5_field(String("misfit"), MEMBER_F64, [len(made.misfits)], False)
        var numbers = f5_floats(f5_addr(misfit))
        for k in range(len(made.misfits)):  # PACK: the iterations
            numbers[unsafe_offset=k] = made.misfits[k]
        answers.put(misfit^)
        var time = f5_field(String("time"), MEMBER_F64, List[Int](), False)
        f5_floats(f5_addr(time))[unsafe_offset=0] = made.time
        answers.put(time^)
        answers.put(field_i64(String("nit"), made.steps))
        answers.put(field_i64(String("status"), made.status))
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


def _taper[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "gaspari_cohn"
    _required(a, AE_SEEN, String("distances"), where)
    var radius = f[unsafe_offset=FE_RADIUS]
    if not (radius > 0.0 and radius <= 1.0e300):
        raise Error("ValueError: " + where + ": radius must be a positive finite number, got " + String(radius))
    var shape = _shape(q, AE_SEEN)
    var count = f5_count(shape)
    var x = _array(a, q, AE_SEEN)
    var answers = WordAnswers(x.there)
    var to = answers.add("weights", shape, MEMBER_F64)
    var c = C(2 * count + 1, 1)
    c.put(2 * count, List[UInt64](length=1, fill=dw(radius)))
    c.load(0, x.address, count, True, x.there)
    c.run[EC_GASPARI_COHN](count, 0, 0, 24, QuadArgs(0, 2 * count, count))
    c.give(count, count, to.address, True, to.there)
    c.finish()
    answers.mint(result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 0 or operation == 1:
        _filter[C](a, q, f, operation == 1, result)
    elif operation == 2:
        _filter_vjp[C](a, q, f, result)
    elif operation == 3:
        _inversion[C](a, q, f, result)
    elif operation == 4:
        _inversion_vjp[C](a, q, f, result)
    elif operation == 5:
        _taper[C](a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn ensemble entry: unknown operation " + String(operation))


def ensemble_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                         sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.statespace.ensemble.v1" (module note)."""
    try:
        if na != ENSEMBLE_FN_ADDRESSES or np != ENSEMBLE_FN_INTS or nf != ENSEMBLE_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn ensemble entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 and int32 numbers on the device widened there)
        for k in range(ENSEMBLE_FN_ADDRESSES):  # small-loop(the arrays)
            wide.ranked(k, 10 * k + 9, 10 * k)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[EnsembleHost](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        else:
            _run[EnsembleDevice](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
