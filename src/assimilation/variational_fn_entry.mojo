# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Variational data assimilation of mojolearn.statespace behind the C interface: the table "mojolearn.statespace.variational.v1"
(core/schema/functions/statespace_variational.json).

  0 three_d_var       1 four_d_var       2 four_d_var_vjp (of both)       3 four_d_var_cost

THE REQUEST. Array k has address k, its rank at int 10 k, its extents behind it, its dtype word at int 10 k + 9:
  0 X, or y    1 initial_state_mean    2 observation_covariance    3 initial_state_covariance    4 transition_covariance    5 args
  6 initial_ensemble    7 localization_distances    8 covariance_directions    9 grad_states, or the control
The whole numbers and the settings: QV_* and FV_* below. The programs are UserObjectives over saved mojolearn.ops programs; no function of the caller's
language is called. The work is float64 on every column, and of a call that was lent an array on the device the answers stay there, but for the counts.
Python-free; no state; each function of this file once per call."""
from assimilation.ensemble_fn_entry import _array, _covariance, _finite, _required, _same, _shape
from assimilation.programs import EnsembleProgram
from assimilation.variational_cells import VariationalDevice, VariationalHost
from assimilation.variational_run import VariationalRun
from assimilation.variational_sweep import VariationalTask
from assimilation.variational_words import WS_COST, WS_INNER, WS_LEN, WS_PRIOR, WS_STATUS, WS_STEPS
from assimilation.words import ENSEMBLE_MOST_STEPS
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_floats, f5_ints, f5_shape_text
from core.lent_wide import LentWide
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from optimize.word_column import WordColumn
from optimize.word_given import WordAnswers, WordGiven

comptime VARIATIONAL_FN_ABI = "mojolearn.statespace.variational.v1"
comptime VARIATIONAL_FN_OPERATION_COUNT = 4
comptime VARIATIONAL_FN_OPERATIONS = "0 three_d_var -;1 four_d_var -;2 four_d_var_vjp -;3 four_d_var_cost -"
comptime VARIATIONAL_FN_ADDRESSES = 10
comptime VARIATIONAL_FN_INTS = 113
comptime VARIATIONAL_FN_FLOATS = 4

# ---- the arrays
comptime AV_SEEN = 0
comptime AV_MEAN = 1
comptime AV_NOISE = 2
comptime AV_BACKGROUND = 3
comptime AV_PUSH = 4
comptime AV_ARGS = 5
comptime AV_ENSEMBLE = 6
comptime AV_DISTANCES = 7
comptime AV_DIRECTIONS = 8
comptime AV_GIVEN = 9
# ---- the whole numbers
comptime QV_MOVE = 100        # the programs' handles; 0: none
comptime QV_SIGHT = 101
comptime QV_ROOT = 102
comptime QV_WHITENING = 103
comptime QV_METHOD = 104
comptime QV_MOST = 105
comptime QV_INNER = 106
comptime QV_SEGMENTS = 107    # 0: not given (the schema refuses a 0 that is)
comptime QV_WINDOW = 108      # 0: not given
comptime QV_TRANSFORM = 109
comptime QV_NEAR = 110        # 1 where localization_radius is given
comptime QV_WEIGHED = 111     # 1 where ensemble_weight is given
comptime QV_JAC = 112
# ---- the settings
comptime FV_TOL = 0
comptime FV_INNER = 1
comptime FV_RADIUS = 2
comptime FV_WEIGHT = 3

comptime _MOST = 2147483647
comptime _where_root = "mojolearn.statespace."


struct _Call(Movable):
    """A call read: its task, and what its answers' shapes need."""

    var task: VariationalTask
    var batched: Bool
    var cut: Bool          # window was given: an axis of windows one behind another
    var there: Bool
    var fixed: Int
    var width: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, single: Bool, pulls: Bool, solves: Bool, where: String) raises:
        """`single`: 3D-Var, whose observations are y; `solves`: the call looks for the least cost, and has the settings of that."""
        # (a nested field self.task.<name> cannot be replaced in place: the task is made as a local and moved in whole)
        var task = VariationalTask(where)
        var batched = False
        var fixed = 0
        self.cut = False
        self.there = False
        for k in range(VARIATIONAL_FN_ADDRESSES):  # small-loop(the call's arrays)
            self.there = self.there or (a[unsafe_offset=k] != 0 and on_device(q[unsafe_offset=10 * k + 9]))
        task.pulls = pulls
        task.solves = solves
        self.cut = Self._observations(task, batched, a, q, single, where)
        Self._state(task, batched, a, q, where)
        Self._arguments(task, a, q, single, where)
        var width = Self._programs(task, fixed, q, where)
        Self._noises(task, a, q, where)
        Self._background(task, fixed, batched, a, q, f, where)
        Self._segments(task, a, q, where)
        if solves:
            Self._settings(task, q, f, where)
        # (what the steps of the longest array hold)
        var side = max(max(task.n, task.m), max(width, fixed + task.size * (task.n if task.distances.address != 0 else 1) + len(task.starts) * task.n))
        if task.windows * task.cycles * task.steps > _MOST // max(side, 1):
            raise Error("ValueError: " + where + ": a window holds more than 2147483647 numbers: take fewer windows, or a call each")
        self.batched = batched
        self.fixed = fixed
        self.width = width
        self.task = task^

    @staticmethod
    def _observations(mut task: VariationalTask, mut batched: Bool, a: F5IntPtr, q: F5IntPtr, single: Bool, where: String) raises -> Bool:
        """The observations and their windows; answers whether `window` was given."""
        var name = String("y") if single else String("X")
        _required(a, AV_SEEN, name, where)
        var seen = _shape(q, AV_SEEN)
        if single:
            if len(seen) < 1 or len(seen) > 2 or f5_count(seen) < 1:
                raise Error("ValueError: " + where + ": y must hold the observations, (m,), or a row for each analysis, (n_windows, m), got shape "
                            + f5_shape_text(seen))
            batched = len(seen) == 2
            task.windows = seen[0] if batched else 1
            task.m = seen[len(seen) - 1]
        else:
            if len(seen) < 1 or len(seen) > 3 or f5_count(seen) < 1:
                raise Error("ValueError: " + where + ": X must hold an observation a step, (n_timesteps, n_dim_obs), or (n_windows, n_timesteps, n_dim_obs), "
                            + "got shape " + f5_shape_text(seen))
            batched = len(seen) == 3
            task.windows = seen[0] if batched else 1
            task.steps = seen[len(seen) - 2] if len(seen) > 1 else seen[0]
            task.m = seen[len(seen) - 1] if len(seen) > 1 else 1
        if task.steps > ENSEMBLE_MOST_STEPS:
            raise Error("ValueError: " + where + ": X holds more than " + String(ENSEMBLE_MOST_STEPS) + " steps")
        task.x = _array(a, q, AV_SEEN)
        _finite(task.x, f5_count(seen), name, True, where)
        var window = q[unsafe_offset=QV_WINDOW]
        if window != 0:
            if window < 0 or task.steps % window != 0:
                raise Error("ValueError: " + where + ": window must cut the " + String(task.steps) + " steps of X into whole windows, got " + String(window))
            task.cycles = task.steps // window
            task.steps = window
        return window != 0

    @staticmethod
    def _state(mut task: VariationalTask, batched: Bool, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        _required(a, AV_MEAN, String("initial_state_mean"), where)
        var mean = _shape(q, AV_MEAN)
        if (len(mean) != 1 and not (len(mean) == 2 and batched and mean[0] == task.windows)) or f5_count(mean) < 1:
            raise Error("ValueError: " + where + ": initial_state_mean must be a state, (n,)" + (", or a state for each window, (n_windows, n)"
                        if batched else "") + ", got shape " + f5_shape_text(mean))
        task.mean_shared = len(mean) == 1
        task.n = mean[len(mean) - 1]
        task.mean = _array(a, q, AV_MEAN)
        _finite(task.mean, f5_count(mean), String("initial_state_mean"), False, where)

    @staticmethod
    def _arguments(mut task: VariationalTask, a: F5IntPtr, q: F5IntPtr, single: Bool, where: String) raises:
        if a[unsafe_offset=AV_ARGS] == 0:
            return
        var shape = _shape(q, AV_ARGS)
        if len(shape) < 1 or len(shape) > 2 or f5_count(shape) < 1 or (len(shape) == 2 and single):
            raise Error("ValueError: " + where + ": args must be numbers the programs take beside the state, (k,)" + ("" if single
                        else ", or a row a step, (steps, k)") + ", got shape " + f5_shape_text(shape))
        task.args_rows = shape[0] if len(shape) == 2 else 1
        task.args_count = shape[len(shape) - 1]
        task.args = _array(a, q, AV_ARGS)
        _finite(task.args, f5_count(shape), String("args"), False, where)

    @staticmethod
    def _programs(mut task: VariationalTask, mut fixed: Int, q: F5IntPtr, where: String) raises -> Int:
        """The programs' sizes, each sweep reads its own; answers the whitened numbers of an observation."""
        task.move = q[unsafe_offset=QV_MOVE]
        task.sight = q[unsafe_offset=QV_SIGHT]
        task.root = q[unsafe_offset=QV_ROOT]
        task.whitening = q[unsafe_offset=QV_WHITENING]
        if task.sight == 0:
            raise Error("TypeError: " + where + ": observation_functions must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of the state")
        var sight = EnsembleProgram()
        sight.read(task.sight, String("observation_functions"), task.n, task.args_count, where)
        if sight.outputs != task.m:
            raise Error("ValueError: " + where + ": the program of observation_functions answers " + String(sight.outputs) + " numbers and an observation holds "
                        + String(task.m))
        if task.move != 0:
            var move = EnsembleProgram()
            move.read(task.move, String("transition_functions"), task.n, task.args_count, where)
            if move.outputs != task.n:
                raise Error("ValueError: " + where + ": the program of transition_functions answers " + String(move.outputs) + " numbers; the next state has "
                            + String(task.n))
        var width = task.m
        if task.whitening != 0:
            var whitening = EnsembleProgram()
            whitening.read(task.whitening, String("observation_whitening"), task.m, 0, where)
            width = whitening.outputs
        if task.root != 0:
            var root = EnsembleProgram()
            root.read(task.root, String("background_root"), -1, 0, where)
            if root.outputs != task.n:
                raise Error("ValueError: " + where + ": the program of background_root answers " + String(root.outputs) + " numbers; the state has "
                            + String(task.n))
            fixed = root.n
        return width

    @staticmethod
    def _noises(mut task: VariationalTask, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        if (a[unsafe_offset=AV_NOISE] != 0) == (task.whitening != 0):
            raise Error("ValueError: " + where + ": give the observations' errors as observation_covariance or as observation_whitening, one of the two")
        if a[unsafe_offset=AV_NOISE] != 0:
            task.r = _array(a, q, AV_NOISE)
            task.r_wide = _covariance(a, q, AV_NOISE, String("observation_covariance"), task.m, String("an observation"), where)

    @staticmethod
    def _background(mut task: VariationalTask, mut fixed: Int, batched: Bool, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        var matrix = a[unsafe_offset=AV_BACKGROUND] != 0
        var ensemble = a[unsafe_offset=AV_ENSEMBLE] != 0
        if matrix and task.root != 0:
            raise Error("ValueError: " + where + ": give the background's covariance as initial_state_covariance or by background_root, not both")
        if not matrix and task.root == 0 and not ensemble:
            raise Error("TypeError: " + where + ": the background's errors are required: initial_state_covariance, background_root or initial_ensemble")
        if matrix:
            task.b = _array(a, q, AV_BACKGROUND)
            task.b_wide = _covariance(a, q, AV_BACKGROUND, String("initial_state_covariance"), task.n, String("the state"), where)
            fixed = task.n
        task.transform = q[unsafe_offset=QV_TRANSFORM] != 0
        if not task.transform and (not matrix or ensemble):
            raise Error("ValueError: " + where + ": control_variable_transform=False needs the inverse of the background's covariance: give "
                        + "initial_state_covariance alone")
        var near = q[unsafe_offset=QV_NEAR] != 0
        if near != (a[unsafe_offset=AV_DISTANCES] != 0):
            raise Error("ValueError: " + where + ": give localization_distances and localization_radius together, or neither")
        if not ensemble:
            if near or q[unsafe_offset=QV_WEIGHED] != 0:
                raise Error("ValueError: " + where + ": localization_distances, localization_radius and ensemble_weight go with initial_ensemble")
            return
        var shape = _shape(q, AV_ENSEMBLE)
        var placed = len(shape) == 2 or (len(shape) == 3 and batched and shape[0] == task.windows)
        if not placed or shape[len(shape) - 1] != task.n or shape[len(shape) - 2] < 2:
            raise Error("ValueError: " + where + ": initial_ensemble must hold a member a row, two at least, (members, " + String(task.n) + ")"
                        + (", or (n_windows, members, " + String(task.n) + ")" if batched else "") + ", got shape " + f5_shape_text(shape))
        task.ensemble_shared = len(shape) == 2
        task.size = shape[len(shape) - 2]
        task.ensemble = _array(a, q, AV_ENSEMBLE)
        _finite(task.ensemble, f5_count(shape), String("initial_ensemble"), False, where)
        var both = matrix or task.root != 0  # (the ensemble beside a covariance)
        task.weight = 0.5 if both else 1.0
        if q[unsafe_offset=QV_WEIGHED] != 0:
            task.weight = f[unsafe_offset=FV_WEIGHT]
            if not (task.weight > 0.0 and task.weight <= 1.0):
                raise Error("ValueError: " + where + ": ensemble_weight must be over 0 and at most 1, got " + String(task.weight))
            if not both and task.weight != 1.0:
                raise Error("ValueError: " + where + ": ensemble_weight weighs initial_ensemble against initial_state_covariance or background_root: give one")
        if near:
            var apart = _shape(q, AV_DISTANCES)
            if not _same(apart, [task.n, task.n]):
                raise Error("ValueError: " + where + ": localization_distances must hold the distance between every two numbers of the state, ("
                            + String(task.n) + ", " + String(task.n) + "), got shape " + f5_shape_text(apart))
            task.radius = f[unsafe_offset=FV_RADIUS]
            if not (task.radius > 0.0 and task.radius <= 1.0e300):
                raise Error("ValueError: " + where + ": localization_radius must be a positive finite number, got " + String(task.radius))
            task.distances = _array(a, q, AV_DISTANCES)
            _finite(task.distances, task.n * task.n, String("localization_distances"), False, where)

    @staticmethod
    def _segments(mut task: VariationalTask, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        """The steps where the model's errors enter."""
        var segments = q[unsafe_offset=QV_SEGMENTS]
        if a[unsafe_offset=AV_PUSH] == 0:
            if segments != 0:
                raise Error("ValueError: " + where + ": n_segments says where the model's errors enter: give their covariance, transition_covariance")
            return
        if segments == 0:
            segments = task.steps
        if segments < 1 or segments > task.steps:
            raise Error("ValueError: " + where + ": n_segments must be from 1 to the steps of a window, " + String(task.steps) + ", got " + String(segments))
        task.q_wide = _covariance(a, q, AV_PUSH, String("transition_covariance"), task.n, String("the state"), where)
        task.q = _array(a, q, AV_PUSH)
        for k in range(1, segments):  # small-loop(the segments behind the first)
            task.starts.append(k * task.steps // segments)

    @staticmethod
    def _settings(mut task: VariationalTask, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        task.method = q[unsafe_offset=QV_METHOD]
        task.most = q[unsafe_offset=QV_MOST]
        task.inner = q[unsafe_offset=QV_INNER]
        if task.most < 1 or task.most > ENSEMBLE_MOST_STEPS or task.inner < 1 or task.inner > ENSEMBLE_MOST_STEPS:
            raise Error("ValueError: " + where + ": max_iter and inner_max_iter must be from 1 to " + String(ENSEMBLE_MOST_STEPS) + ", got "
                        + String(task.most) + " and " + String(task.inner))
        task.tol = f[unsafe_offset=FV_TOL]
        task.inner_tol = f[unsafe_offset=FV_INNER]
        if not (task.tol >= 0.0 and task.tol < 1.0) or not (task.inner_tol >= 0.0 and task.inner_tol < 1.0):
            raise Error("ValueError: " + where + ": tol and inner_tol must be at least 0 and under 1, got " + String(task.tol) + " and "
                        + String(task.inner_tol))

    # ---------------------------------------------------------------- the shapes of the answers
    def lead(self, by_window: Bool) -> List[Int]:
        """The axis of the windows side by side, where there is one, and (`by_window`) that of those one behind another."""
        var made = List[Int]()
        if self.batched:
            made.append(self.task.windows)
        if by_window and self.cut:
            made.append(self.task.cycles)
        return made^

    def states(self) -> List[Int]:
        var made = self.lead(False)
        made.append(self.task.cycles * self.task.steps)
        made.append(self.task.n)
        return made^


def _taken(mut task: VariationalTask) -> VariationalTask:
    """The task out of a call, which keeps an empty one."""
    var own = VariationalTask(task.where)
    swap(own, task)
    return own^


def _counts(mut answers: WordAnswers, name: String, shape: List[Int], numbers: List[Float64], windows: Int, cycles: Int, which: Int) raises:
    """One whole number of every window's record as an int64 answer: the cycles of a window one behind another."""
    var values = List[Int64](capacity=windows * cycles)
    for w in range(windows):  # PACK: the windows
        for k in range(cycles):  # PACK: the cycles
            values.append(Int64(Int(numbers[(k * windows + w) * WS_LEN + which])))
    var field = f5_field(name.copy(), MEMBER_I64, shape, False)
    f5_fill(field, values)
    answers.put(field^)


def _costs(mut answers: WordAnswers, name: String, shape: List[Int], numbers: List[Float64], windows: Int, cycles: Int, which: Int) raises:
    """`_counts` of a float64 number."""
    var values = List[Float64](capacity=windows * cycles)
    for w in range(windows):  # PACK: the windows
        for k in range(cycles):  # PACK: the cycles
            values.append(numbers[(k * windows + w) * WS_LEN + which])
    var field = f5_field(name.copy(), MEMBER_F64, shape, False)
    f5_fill(field, values)
    answers.put(field^)


def _analysis[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, single: Bool, result: Int) raises:
    var where = String(_where_root) + ("three_d_var" if single else "four_d_var")
    var call = _Call(a, q, f, single, False, True, where)
    var W = call.task.windows
    var cycles = call.task.cycles
    var n = call.task.n
    var count = 0
    var directions = WordGiven()
    if a[unsafe_offset=AV_DIRECTIONS] != 0:
        var shape = _shape(q, AV_DIRECTIONS)
        if len(shape) != 2 or shape[1] != n or shape[0] < 1:
            raise Error("ValueError: " + where + ": covariance_directions must hold a direction a row, (k, " + String(n) + "), got shape " + f5_shape_text(shape))
        if call.cut:
            raise Error("ValueError: " + where + ": covariance_directions are of one window: give them without window")
        count = shape[0]
        directions = _array(a, q, AV_DIRECTIONS)
        _finite(directions, f5_count(shape), String("covariance_directions"), False, where)
    var segments = len(call.task.starts)
    var answers = WordAnswers(call.there)
    var lead = call.lead(True)
    var starts = lead.copy()
    starts.append(n)
    var to_x = answers.add("x", starts, MEMBER_F64)
    var to_states = WordGiven()
    var to_errors = WordGiven()
    var to_products = WordGiven()
    if not single:
        to_states = answers.add("states", call.states(), MEMBER_F64)
        if segments > 0:
            var shape = lead.copy()
            shape.append(segments)
            shape.append(n)
            to_errors = answers.add("model_errors", shape, MEMBER_F64)
    if count > 0:
        var shape = lead.copy()
        shape.append(count)
        shape.append(n)
        to_products = answers.add("covariance_products", shape, MEMBER_F64)
    var steps = call.task.steps
    var task = _taken(call.task)
    task.count = count
    task.directions = directions
    var run = VariationalRun(task^, call.fixed, call.width)
    try:
        var c = C(run.words(), 1)
        run.begin[C](c)
        run.forward[C](c)
        if count > 0:
            run.covariance[C](c)
            c.give(run.spread[0].dx, W * count * n, to_products.address, True, to_products.there)
        run.ground.table.run(c, run.t_firsts)
        c.give(run.firsts, W * cycles * n, to_x.address, True, to_x.there)
        c.give(run.states, W * cycles * steps * n, to_states.address, True, to_states.there)
        c.give(run.errors, W * cycles * segments * n, to_errors.address, True, to_errors.there)
        var numbers = run.records[C](c)
        c.finish()
        _costs(answers, String("cost"), lead, numbers, W, cycles, WS_COST)
        _costs(answers, String("cost_background"), lead, numbers, W, cycles, WS_PRIOR)
        _counts(answers, String("nit"), lead, numbers, W, cycles, WS_STEPS)
        _counts(answers, String("inner_nit"), lead, numbers, W, cycles, WS_INNER)
        _counts(answers, String("status"), lead, numbers, W, cycles, WS_STATUS)
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


def _vjp[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "four_d_var_vjp"
    var call = _Call(a, q, f, False, True, True, where)
    _required(a, AV_GIVEN, String("grad_states"), where)
    var shape = call.states()
    var own = _shape(q, AV_GIVEN)
    if not _same(own, shape):
        raise Error("ValueError: " + where + ": grad_states has the shape of the states answered, " + f5_shape_text(shape) + ", got " + f5_shape_text(own))
    var given = _array(a, q, AV_GIVEN)
    _finite(given, f5_count(shape), String("grad_states"), False, where)
    # the arguments that have a gradient, in the answers' order
    var which: List[Int] = [AV_SEEN, AV_MEAN, AV_NOISE, AV_BACKGROUND, AV_PUSH, AV_ENSEMBLE, AV_ARGS]
    var names: List[String] = [String("grad_X"), String("grad_initial_state_mean"), String("grad_observation_covariance"), String("grad_initial_state_covariance"),
                               String("grad_transition_covariance"), String("grad_initial_ensemble"), String("grad_args")]
    var answers = WordAnswers(call.there)
    var to = List[WordGiven]()
    var counts = List[Int]()
    for k in range(len(which)):  # small-loop(the seven)
        if a[unsafe_offset=which[k]] == 0:
            to.append(WordGiven())
            counts.append(0)
            continue
        var of = _shape(q, which[k])
        to.append(answers.add(names[k], of, MEMBER_F64))
        counts.append(f5_count(of))
    var run = VariationalRun(_taken(call.task), call.fixed, call.width)
    try:
        var c = C(run.words(), 1)
        run.begin[C](c)
        c.load(run.given, given.address, f5_count(shape), True, given.there)
        run.forward[C](c)
        run.backward[C](c)
        var places: List[Int] = [run.grad_seen, run.grad_mean, run.grad_r, run.grad_b, run.grad_q, run.grad_members, run.grad_args]
        for k in range(len(which)):  # small-loop(the seven)
            c.give(places[k], counts[k], to[k].address, True, to[k].there)
        c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


def _cost[C: WordColumn](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String(_where_root) + "four_d_var_cost"
    var call = _Call(a, q, f, False, False, False, where)
    _required(a, AV_GIVEN, String("control"), where)
    var W = call.task.windows
    var K = call.fixed + call.task.size * (call.task.n if call.task.distances.address != 0 else 1) + len(call.task.starts) * call.task.n
    var shape = call.lead(False)
    shape.append(K)
    var own = _shape(q, AV_GIVEN)
    if not _same(own, shape):
        raise Error("ValueError: " + where + ": control holds " + String(K) + " numbers a window, " + f5_shape_text(shape) + ": the background's " + String(call.fixed)
                    + ", the ensemble's and the model errors'; got shape " + f5_shape_text(own))
    var control = _array(a, q, AV_GIVEN)
    _finite(control, f5_count(shape), String("control"), False, where)
    var slopes = q[unsafe_offset=QV_JAC] != 0
    var answers = WordAnswers(call.there)
    var to_cost = answers.add("cost", call.lead(False), MEMBER_F64)
    var to_gradient = answers.add("gradient", shape, MEMBER_F64) if slopes else WordGiven()
    var to_states = answers.add("states", call.states(), MEMBER_F64)
    var count = f5_count(call.states())
    var run = VariationalRun(_taken(call.task), call.fixed, call.width)
    try:
        var c = C(run.words(), 1)
        run.begin[C](c)
        c.load(run.z, control.address, W * K, True, control.there)
        run.observe[C](c, 0)
        run.evaluate[C](c, 0, run.z)
        run.ground.table.run(c, run.t_costs)
        run.ground.table.run(c, run.t_states)
        if slopes:
            run.gradient[C](c, run.z)
            c.give(run.g, W * K, to_gradient.address, True, to_gradient.there)
        c.give(run.costs, W, to_cost.address, True, to_cost.there)
        c.give(run.states, count, to_states.address, True, to_states.there)
        c.finish()
    except failed:
        run.close()
        raise failed^
    run.close()
    answers.mint(result)


# ---------------------------------------------------------------- the entry


def _run[C: WordColumn](operation: Int, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    if operation == 0 or operation == 1:
        _analysis[C](a, q, f, operation == 0, result)
    elif operation == 2:
        _vjp[C](a, q, f, result)
    elif operation == 3:
        _cost[C](a, q, f, result)
    else:
        raise Error("RuntimeError: mojolearn variational entry: unknown operation " + String(operation))


def variational_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                            sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.statespace.variational.v1" (module note)."""
    try:
        if na != VARIATIONAL_FN_ADDRESSES or np != VARIATIONAL_FN_INTS or nf != VARIATIONAL_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn variational entry: the request layout differs")
        var wide = LentWide(aa, na, pp, np)  # (float32 and int32 numbers on the device widened there)
        for k in range(VARIATIONAL_FN_ADDRESSES):  # small-loop(the arrays)
            wide.ranked(k, 10 * k + 9, 10 * k)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _run[VariationalHost](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        else:
            _run[VariationalDevice](operation, f5_ints(wide.aa), f5_ints(wide.pp), f5_floats(ff), result)
        wide.keep()  # (its words are read by the run above)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
