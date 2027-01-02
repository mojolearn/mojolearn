# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN EQUATION LEARNED FROM OBSERVATIONS OF ITS SOLUTION (sindy/equation.mojo has the equation). Nothing is integrated, differentiated or stepped
here: a fit is a composition of the library's own calls, in a session of operations (sindy/session_calls.mojo).

THE LOSS. L = sum of w (h(y(t)) - d)^2 over the observations that were made, over the sum of w = 1 / sigma^2. y(t) is the solver's answer as one
node of the graph: integrate.solve_ivp, dde.solve_dde, or the mean over the paths of sde.sdeint, whose Brownian paths are those of one seed at every
step; h an observation program, asked at every time of every trajectory by sindy.library_transform. An observation that was not made (NaN) has w 0.

  'adjoint'             L captured as a program and trained by Program.fit: the optimizer's step on dL/d(numbers), which each solver's own
                        adjoint gives, whatever the count of the numbers
  'multiple_shooting'   of an ordinary equation integrate.multiple_shooting over the numbers that are free, its trajectories and its program
                        of what is observed with it; of a stochastic or a delay equation, which least squares takes not, the same
                        optimizer on the loss of its segments (sindy/segments.mojo): L with the states read from the segments, and
                        continuity_weight times the squared gaps over the same sum of w, of paths their mean. So both forms weigh a gap
                        alike: integrate.multiple_shooting's cost is that loss times sum(w) / 2

THE GRADIENT OF A FIT is the implicit function theorem's, which asks that the loss's gradient be 0 where the fit ended. Least squares say so
themselves. A fit by the optimizer does where its own stopping test says it: `tol` was given, and the loss stopped falling by it before the
epochs ran out. Its solution is then that of integrate.multiple_shooting over one segment, which is asked from there, and the two losses have to
agree within tol (`universal_fitted_back`).

NUMBERS HELD AND BOUNDED. Multiple shooting takes the bounds itself, and the held numbers are no inputs of its program (`freed_record`). An
optimizer takes neither, so it moves u, and the numbers are
      c                                       held
      u                                       free
      low + (high - low) / (1 + exp(-u))      between two bounds
      low + log(1 + exp(u)), high - log(1 + exp(u))      with one
which stay inside, and reach a bound only in the limit. u begins where the given numbers are.

WHERE: the observations go up once, and the numbers come home once, at the end; between two steps nothing crosses but what the solver's node says.
CARE: once a fit; the loop over the steps is Program.fit's. State: none (a session a call, freed on every way out)."""
from autograd.program_literals import ProgramLiterals
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub, identical_exp, identical_log
from core.c_array_block import CArrayBlock
from core.device_lent import lent_home
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_field, f5_fill, f5_lent, f5_lent_text, f5_mint, f5_shape_text
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64, MEMBER_U32, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_ESTIMATOR
from core.native_json_value import json_float_text
from core.result_store import ResultArray, result_at, result_field
from core.verify_c import verify_c_free, verify_c_function_call, verify_c_function_find, verify_c_new, verify_c_result_free
from optimize.fn_shared import opt_objective_record
from optimize.quad_words import QuadArgs
from optimize.rule_arguments import rule_objective
from optimize.word_column import WordColumn
from sindy.admit import (
    A_COEF, A_GRAD, A_GRID, A_INPUTS, A_LENGTHS, A_LIBRARY, A_RULE_LHS, A_RULE_RHS, A_T, A_TENSOR, A_THETA, A_U, A_X, A_X0, I_FUNCTIONS, I_PATH,
    I_SEED, T_FUNCTIONS, T_PATH, coefficients_admitted, library_of, program_words, shape_of, there,
)
from sindy.answers import SindyAnswers, numbers_field
from sindy.asked import _lend
from sindy.column import SindyDevice, SindyHost
from sindy.equation import (
    Equation, KIND_DDE, KIND_ODE, KIND_SDE, PART_ALL, PART_DIFFUSION, PART_NETWORK, PART_PHYSICS, equation_read, equation_words, freed_record, history_added,
    network_added, noise_added, observed_record, part_record, record_answers, record_inputs, right_added,
)
from sindy.program import CONTROL_HELD, CONTROL_NONE, model_record, record_text
from sindy.segments import Segments, segments_cut, starts_guessed
from sindy.session_calls import (
    ASK_ADD, ASK_EQ, ASK_MEAN, ASK_MSE, ASK_MUL, ASK_OPTIMIZER, ASK_RECIPROCAL, ASK_SIGMOID, ASK_SOFTPLUS, ASK_SQUARE, ASK_SUB, ASK_SUM, ASK_WHERE,
    SessionCalls, real_value, text_value, whole_value,
)
from sindy.words import SC_TURN
from usermodel.lower import UmRecord
from usermodel.record_save import um_record_answer
from usermodel.record_value import um_record_tree

# ---- the ints of these calls (sindy/admit.mojo THE REQUEST: an int is its operation's own)
#   universal_equation
comptime U_STATES = 190       # -1: as the physical term says
comptime U_NOISE_TYPE = 191
comptime U_SDE_TYPE = 192
comptime U_ACTIVATION = 193
comptime U_PHYSICS = 197      # the three programs' handles
comptime U_DIFFUSION = 198
comptime U_HISTORY = 199
#   universal_fit, universal_predict and their gradients
comptime U_TRAINING = 190
comptime U_OPTIMIZER = 191
comptime U_EPOCHS = 192
comptime U_FIT_Y0 = 193
comptime U_SEGMENTS = 194     # -1: None
comptime U_CONTINUITY = 195
comptime U_MAX_NFEV = 196     # -1: None
comptime U_OBSERVE = 197
comptime U_PATHS = 200
comptime U_PATIENCE = 201
comptime U_PART = 190         # universal_program
# ---- the floats
comptime UF_RATE = 0
comptime UF_RTOL = 1
comptime UF_ATOL = 2
comptime UF_DT = 3
comptime UF_WEIGHT = 4
comptime UF_TOL = 5           # -1: None

comptime _SHOOTING = 1
comptime _MOST_EPOCHS = 1 << 24
#: sde.sdeint's noise types as an equation's array counts them (sindy/equation.mojo EQ_NOISE_TYPE)
comptime _NOISE_ADDITIVE = 2
comptime _NOISE_COMMUTATIVE = 3


def _wrong(where: String, words: String) -> Error:
    return Error("ValueError: " + where + ": " + words)


def _program_of_handle(handle: Int, name: String, where: String) raises -> UmRecord:
    """The record of a UserObjective argument, one the solvers evaluate themselves."""
    return opt_objective_record(handle, where, name + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program")


def _wholes(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Int]:
    """An int64 array argument, or one number, as a list; none: empty."""
    var made = List[Int]()
    if a[unsafe_offset=k] == 0:
        return made^
    var given = f5_lent[DType.int64](a[unsafe_offset=k], f5_count(shape_of(q, k)))
    for e in range(len(given)):  # small-loop(the layers, the places)
        made.append(Int(given[e]))
    return made^


def _singles(a: F5IntPtr, q: F5IntPtr, k: Int) raises -> List[Float32]:
    """A float32 argument on the host."""
    var count = f5_count(shape_of(q, k))
    return lent_home(a[unsafe_offset=k], count) if there(a, q, k) else f5_lent[DType.float32](a[unsafe_offset=k], count)


def _finite(values: List[Float32], name: String, where: String) raises:
    for k in range(len(values)):  # admission: a few numbers
        if not (abs(values[k]) < _nd_inf()):
            raise _wrong(where, name + " must be finite")


def _array_text(values: List[Float64]) -> String:
    """A list of numbers as the JSON of an array argument."""
    var text = String("{\"@array\": [")
    for k in range(len(values)):  # small-loop(a solver's times, a bound a number)
        text += (", " if k > 0 else "") + json_float_text(values[k])
    return text + "]}"


def _words_text(words: List[UInt32]) -> String:
    """A packed object as the JSON of an array argument."""
    var text = String("{\"@array\": [")
    for k in range(len(words)):  # driver-loop: over a library's words
        text += (", " if k > 0 else "") + String(Int(words[k]))
    return text + "], \"@dtype\": 9, \"@shape\": [" + String(len(words)) + "]}"


# ---------------------------------------------------------------- universal_equation, universal_program


def universal_made(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """universal_equation: the equation as one array, and the network's first numbers."""
    var where = String("mojolearn.integrate.universal_equation")
    var delayed = a[unsafe_offset=A_GRID] != 0
    var noisy = q[unsafe_offset=U_DIFFUSION] != 0
    if delayed and noisy:
        raise Error("NotImplementedError: " + where + ": an equation has delays or diffusion, not both: no solver here takes the two")
    if delayed != (q[unsafe_offset=U_HISTORY] != 0):
        raise _wrong(where, "a delay equation takes delays and history, the program of the state before the first time")
    var n = q[unsafe_offset=U_STATES]
    var right = List[UmRecord]()
    if q[unsafe_offset=U_PHYSICS] != 0:
        right.append(_program_of_handle(q[unsafe_offset=U_PHYSICS], String("physics"), where))
        var own = record_answers(right[0])
        if n >= 0 and n != own:
            raise _wrong(where, "n_states is " + String(n) + ", and the program of physics answers " + String(own) + " numbers")
        n = own
    if n < 1:
        raise _wrong(where, "give physics, a program that answers dy/dt, or n_states, the numbers of the state")
    var networked = q[unsafe_offset=10 * A_INPUTS + 1] >= 0  # (the rank word is -1 where no array was given; an empty one is a linear layer)
    if len(right) == 0 and not networked:
        raise _wrong(where, "the equation has neither physics nor a network: give hidden_layer_sizes, [] for one linear layer")
    var eq = Equation(KIND_DDE if delayed else (KIND_SDE if noisy else KIND_ODE), n)
    if delayed:
        eq.lags = f5_lent[DType.float64](a[unsafe_offset=A_GRID], f5_count(shape_of(q, A_GRID)))
        for k in range(len(eq.lags)):  # small-loop(the delays)
            if not (eq.lags[k] > 0.0) or not (eq.lags[k] < 1.0e300):
                raise _wrong(where, "delays must be positive and finite")
        eq.lag_inputs.append(n * len(eq.lags))  # (one input of all, unless the physical term takes one each)
    if len(right) > 0:
        right_added(eq, right.pop(), where)
    if noisy:
        eq.noise_type = q[unsafe_offset=U_NOISE_TYPE]
        eq.sde_type = q[unsafe_offset=U_SDE_TYPE]
        noise_added(eq, _program_of_handle(q[unsafe_offset=U_DIFFUSION], String("diffusion"), where), where)
    if delayed:
        history_added(eq, _program_of_handle(q[unsafe_offset=U_HISTORY], String("history"), where), where)
    if networked:
        network_added(eq, _wholes(a, q, A_INPUTS), q[unsafe_offset=U_ACTIVATION], _wholes(a, q, A_TENSOR), _wholes(a, q, A_LENGTHS), where)
    elif a[unsafe_offset=A_TENSOR] != 0 or a[unsafe_offset=A_LENGTHS] != 0:
        raise _wrong(where, "network_inputs and network_outputs are a network's: give hidden_layer_sizes")
    var rounded = ProgramLiterals()
    _ = part_record(eq, PART_ALL, where).lowered(List[Int](), rounded)  # (refused here, where it is given, in the lowering's words)
    var seed = q[unsafe_offset=I_SEED]
    if seed < 0:
        raise _wrong(where, "random_state must be None or a nonnegative int")
    var weights = eq.first_weights(UInt64(seed))
    var words = equation_words(eq)
    var more = List[ResultArray]()
    more.append(_words_field(String("equation"), words))
    var physical = eq.physical_numbers()
    var args = _args_of(a, q)
    if len(args) != physical:
        raise _wrong(where, "physics_args holds a first value for each number of the program of physics, " + String(physical) + ", got " + String(len(args)))
    _finite(args, String("physics_args"), where)
    args.extend(weights^)
    more.append(numbers_field(String("args"), args, List[Int](length=1, fill=len(args))))
    more.append(_count_field(String("n_physical"), physical))
    more.append(numbers_field(String("losses"), List[Float32](), List[Int](length=1, fill=0)))  # (what a model holds before its first step)
    f5_mint(more^, result)


def universal_written(a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """universal_program: a part of the equation as a program, its numbers inputs, or given."""
    var where = String("mojolearn.integrate.universal_program")
    var eq = _equation(a, q, where)
    var part = q[unsafe_offset=U_PART]
    var record = part_record(eq, part, where)
    if a[unsafe_offset=A_COEF] != 0:
        var all = _singles(a, q, A_COEF)
        if len(all) != eq.numbers():
            raise _wrong(where, "args holds the equation's " + String(eq.numbers()) + " numbers, got " + String(len(all)))
        _finite(all, String("args"), where)
        var physical = eq.physical_numbers()
        var first = physical if part == PART_NETWORK else 0
        var count = physical if part == PART_PHYSICS else eq.numbers() - first
        var values = List[Float32](capacity=count)
        values.extend(Span(all)[first : first + count])
        record = freed_record(record, eq.lead(part), values, List[Bool](length=count, fill=False))
    um_record_answer(f5_lent_text(a[unsafe_offset=T_PATH], q[unsafe_offset=I_PATH]), record, result)


# ---------------------------------------------------------------- what a solve is asked


struct _Ask(Movable):
    """A call's equation, times, starts and numbers, and the solver's settings."""

    var where: String
    var eq: Equation
    var times: List[Float64]
    var starts: Int         # the trajectories
    var one: Bool           # y0 is a line: so is an answer without the trajectories' axis
    var method: String      # "": the solver's own default
    var rtol: Float64
    var atol: Float64
    var dt: Float64
    var paths: Int
    var seed: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, var where: String) raises:
        self.eq = _equation(a, q, where)
        if a[unsafe_offset=A_T] == 0 or a[unsafe_offset=A_X0] == 0:
            raise Error("TypeError: " + where + ": t and y0 are required")
        self.times = _times(a, q, where)
        var shape = shape_of(q, A_X0)
        self.one = len(shape) == 1
        if len(shape) < 1 or len(shape) > 2 or shape[len(shape) - 1] != self.eq.states or f5_count(shape) < 1:
            raise _wrong(where, "y0 is the state at the first time, (" + String(self.eq.states) + ",), or a row a trajectory; got shape "
                         + f5_shape_text(shape))
        self.starts = 1 if self.one else shape[0]
        var numbers = f5_count(shape_of(q, A_COEF)) if a[unsafe_offset=A_COEF] != 0 else 0
        if numbers != self.eq.numbers():
            raise _wrong(where, "args holds the equation's " + String(self.eq.numbers()) + " numbers, the physical ones and then the network's, got "
                         + String(numbers))
        self.method = f5_lent_text(a[unsafe_offset=T_FUNCTIONS], q[unsafe_offset=I_FUNCTIONS])
        self.rtol = f[unsafe_offset=UF_RTOL]
        self.atol = f[unsafe_offset=UF_ATOL]
        self.dt = f[unsafe_offset=UF_DT]
        self.paths = q[unsafe_offset=U_PATHS]
        self.seed = q[unsafe_offset=I_SEED]
        if self.paths < 1 or self.paths > 1 << 20:
            raise _wrong(where, "n_paths must be from 1 to 1048576, got " + String(self.paths))
        if self.seed < 0:
            raise _wrong(where, "random_state must be None or a nonnegative int")
        self.where = where^

    def copies(self) -> Int:
        """The paths of one start."""
        return self.paths if self.eq.kind == KIND_SDE else 1

    def solver(self) -> String:
        return _solver_of(self.eq.kind)

    def arguments(self) raises -> String:
        """The arguments of the whole trajectories' solve (`asked_of`)."""
        var noise = List[UmRecord]()
        if self.eq.kind == KIND_SDE:
            noise.append(part_record(self.eq, PART_DIFFUSION, self.where))
        return self.asked_of(self.eq.kind, part_record(self.eq, PART_ALL, self.where), noise, self.eq.noise_type, self.times)

    def asked_of(self, kind: Int, right: UmRecord, noise: List[UmRecord], noise_type: Int, times: List[Float64]) raises -> String:
        """The arguments of the solver of `kind` as a node takes them: the starts its input 0, the numbers, where there are any, its input 1.
        `noise`: a stochastic equation's, one."""
        var right_text = rule_objective("", record_text(right))
        var text = String("")
        if kind == KIND_SDE:
            var noises: List[String] = ["diagonal", "scalar", "additive", "commutative", "general"]
            text = ("{\"f\": " + right_text + ", \"g\": " + rule_objective("", record_text(noise[0]))
                    + ", \"ts\": " + _array_text(times) + ", \"noise_type\": \"" + noises[noise_type] + "\", \"sde_type\": \""
                    + ("ito" if self.eq.sde_type == 1 else "stratonovich") + "\", \"dt\": " + json_float_text(self.dt) + ", \"random_state\": "
                    + String(self.seed))
        else:
            var span: List[Float64] = [times[0], times[len(times) - 1]]
            text = ((String("{\"f\": ") if kind == KIND_DDE else String("{\"fun\": ")) + right_text + ", \"t_span\": " + _array_text(span)
                    + ", \"t_eval\": " + _array_text(times) + ", \"rtol\": " + json_float_text(self.rtol) + ", \"atol\": "
                    + json_float_text(self.atol))
            if kind == KIND_DDE:
                text += ", \"history\": " + rule_objective("", record_text(self.eq.history[0])) + ", \"delays\": " + _array_text(self.eq.lags)
        if self.method.byte_length() > 0:
            text += ", \"method\": \"" + self.method + "\""
        text += ", \"y0\": {\"@input\": 0}"
        if self.eq.numbers() > 0:
            text += ", \"args\": {\"@input\": 1}"
        return text + "}"


def _solver_of(kind: Int) -> String:
    if kind == KIND_SDE:
        return String("sde.sdeint")
    return String("dde.solve_dde") if kind == KIND_DDE else String("integrate.solve_ivp")


def _equation(a: F5IntPtr, q: F5IntPtr, where: String) raises -> Equation:
    if a[unsafe_offset=A_LIBRARY] == 0:
        raise Error("TypeError: " + where + ": equation is required")
    return equation_read(f5_lent[DType.uint32](a[unsafe_offset=A_LIBRARY], f5_count(shape_of(q, A_LIBRARY))), where)


def _times(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Float64]:
    var shape = shape_of(q, A_T)
    var times = List[Float64]()
    if there(a, q, A_T):  # (the few times a solver is asked at are the driver's own)
        times = lent_home[DType.float64](a[unsafe_offset=A_T], f5_count(shape))
    else:
        times = f5_lent[DType.float64](a[unsafe_offset=A_T], f5_count(shape))
    if len(shape) != 1 or len(times) < 2:
        raise _wrong(where, "t is (times,), two at least, the first that of y0; got shape " + f5_shape_text(shape))
    for k in range(len(times)):  # admission: the times
        if not (abs(times[k]) < 1.0e300) or (k > 0 and not (times[k] > times[k - 1])):
            raise _wrong(where, "the times of t must be finite and rise")
    return times^


def _words_field(name: String, words: List[UInt32]) raises -> ResultArray:
    var field = f5_field(name, MEMBER_U32, List[Int](length=1, fill=len(words)), False)
    f5_fill(field, words)
    return field^


def _count_field(name: String, count: Int) raises -> ResultArray:
    var field = f5_field(name, MEMBER_I64, List[Int](), False)
    var one: List[Int64] = [Int64(count)]
    f5_fill(field, one)
    return field^


# ---------------------------------------------------------------- the graph of a solve


def _solved(s: SessionCalls, ask: _Ask, starts: Int, numbers: Int) raises -> Int:
    """The states at the times as a tensor of the session, (trajectories, states, times): of a stochastic equation the mean over its paths.
    `starts`: y0, (trajectories, states); `numbers`: args, or 0."""
    var B = ask.starts
    var n = ask.eq.states
    var m = len(ask.times)
    var copies = ask.copies()
    var given = starts
    if copies > 1:
        var ones = s.tensor(List[Float32](length=copies, fill=Float32(1)), [1, copies, 1], False)
        given = s.reshape(s.two(ASK_MUL, s.reshape(starts, [B, 1, n]), ones), [B * copies, n])
    var inputs: List[Int] = [given]
    if numbers != 0:
        inputs.append(numbers)
    var made = s.function(ask.solver(), ask.arguments(), inputs)
    if ask.eq.kind != KIND_SDE:
        return made.at(String("y"))
    var paths = s.reshape(made.at(String("ys")), [m, B, copies, n])
    var mean = s.ask(ASK_MEAN, [String("input"), String("dim")], [whole_value(paths), whole_value(2)])
    return s.permute(mean, [1, 2, 0])


def _solved_apart(s: SessionCalls, ask: _Ask, cut: Segments, starts: Int, others: Int, numbers: Int, mut gaps: Int) raises -> Int:
    """`_solved`'s answer read from the segments (sindy/segments.mojo), all of them in one call of the solver, and into `gaps` each segment's end
    less the next one's start. `others`: the starts behind the first, (trajectories, segments - 1, paths, states)."""
    var B = ask.starts
    var n = ask.eq.states
    var m = len(ask.times)
    var K = cut.count
    var G = len(cut.grid)
    var P = ask.copies()
    var first = s.reshape(starts, [B, 1, 1, n])
    if P > 1:
        first = s.two(ASK_MUL, first, s.tensor(List[Float32](length=P, fill=Float32(1)), [1, 1, P, 1], False))
    var given = s.joined([first, others], 1) if K > 1 else first
    var wide = n
    if cut.clocked:
        wide = n + 1
        var clocks = List[Float32](capacity=B * K * P)
        for _ in range(B):  # admission: the trajectories
            for k in range(K):  # admission: the segments
                for _ in range(P):  # admission: the paths
                    clocks.append(Float32(cut.bounds[k]))
        given = s.joined([given, s.tensor(clocks, [B, K, P, 1], False)], 3)
    var flat = 0  # (trajectories paths, segments grid, states)
    if ask.eq.kind == KIND_SDE:
        var noise_type = _NOISE_COMMUTATIVE if cut.clocked and ask.eq.noise_type == _NOISE_ADDITIVE else ask.eq.noise_type
        # (the noise's program reads the clock among its states, so it is no longer one that reads none; additive noise commutes)
        var inputs: List[Int] = [s.reshape(given, [B * K * P, wide])]
        if numbers != 0:
            inputs.append(numbers)
        var made = s.function(_solver_of(KIND_SDE), ask.asked_of(KIND_SDE, cut.right[0], cut.noise, noise_type, cut.grid), inputs)
        var table = s.reshape(made.at(String("ys")), [G, B, K, P, wide])
        flat = s.reshape(s.permute(table, [1, 3, 2, 0, 4]), [B * P, K * G, wide])
        if cut.clocked:
            var own = List[Int]()
            for i in range(n):  # small-loop(the states)
                own.append(i)
            flat = s.picked(flat, 2, own)
    else:
        var inputs: List[Int] = [s.reshape(given, [B, K * n])]
        if numbers != 0:
            inputs.append(numbers)
        var made = s.function(_solver_of(KIND_ODE), ask.asked_of(KIND_ODE, cut.right[0], cut.noise, 0, cut.grid), inputs)
        var table = s.reshape(made.at(String("y")), [B, K, n, G])
        flat = s.reshape(s.permute(table, [0, 1, 3, 2]), [B, K * G, n])
    if K > 1:
        var next_starts = s.reshape(s.permute(others, [0, 2, 1, 3]), [B * P, K - 1, n])
        gaps = s.two(ASK_SUB, s.picked(flat, 1, cut.joints()), next_starts)
    var paths = s.reshape(s.picked(flat, 1, cut.places()), [B, P, m, n])
    var mean = s.ask(ASK_MEAN, [String("input"), String("dim")], [whole_value(paths), whole_value(1)])
    return s.permute(mean, [0, 2, 1])


struct _Seen(Movable):
    """The observations of a fit, (trajectories, numbers, times), and what they are observed through."""

    var y: List[Float32]
    var sigma: List[Float32]
    var sigma_dims: List[Int]   # as they weigh (trajectories, numbers, times); empty: none
    var numbers: Int
    var rows: Int               # the trajectories
    var observe: String         # the observation program as a library; "": the states themselves
    var through: List[UmRecord]  # that program, one or none

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, ask: _Ask) raises:
        self.numbers = ask.eq.states
        self.rows = ask.starts
        self.observe = String("")
        self.through = List[UmRecord]()
        if q[unsafe_offset=U_OBSERVE] != 0:
            var record = _program_of_handle(q[unsafe_offset=U_OBSERVE], String("observe"), ask.where)
            self.numbers = record_answers(record)
            var takes = 0
            var counts = record_inputs(record)
            for k in range(len(counts)):  # small-loop(its inputs)
                takes += counts[k]
            if takes != ask.eq.states:
                raise _wrong(ask.where, "the program of observe takes the state, " + String(ask.eq.states) + " numbers, got " + String(takes))
            self.observe = _words_text(program_words(record, self.numbers, List[String](), False))
            self.through.append(record^)
        if a[unsafe_offset=A_X] == 0:
            raise Error("TypeError: " + ask.where + ": y is required")
        var wanted: List[Int] = [self.numbers, len(ask.times)]
        if not ask.one:
            wanted.insert(0, ask.starts)
        var shape = shape_of(q, A_X)
        if f5_shape_text(shape) != f5_shape_text(wanted):
            raise _wrong(ask.where, "y holds the observations, a row a number observed and a column a time, NaN where there is none, "
                         + f5_shape_text(wanted) + "; got shape " + f5_shape_text(shape))
        self.y = _singles(a, q, A_X)
        self.sigma = List[Float32]()
        self.sigma_dims = List[Int]()
        if a[unsafe_offset=A_THETA] != 0:
            self.sigma = _singles(a, q, A_THETA)
            var own = shape_of(q, A_THETA)
            if len(own) == 0:
                self.sigma_dims = [1, 1, 1]
            elif len(own) == 1 and own[0] == self.numbers:
                self.sigma_dims = [1, self.numbers, 1]
            elif f5_shape_text(own) == f5_shape_text(shape):
                self.sigma_dims = [ask.starts, self.numbers, len(ask.times)]
            else:
                raise _wrong(ask.where, "sigma holds one error, one a number observed, (" + String(self.numbers) + ",), or one an observation, "
                             + f5_shape_text(shape) + "; got shape " + f5_shape_text(own))
            for k in range(len(self.sigma)):  # admission: the errors
                if not (self.sigma[k] > Float32(0)) or not (self.sigma[k] < _nd_inf()):
                    raise _wrong(ask.where, "the errors of sigma must be positive finite numbers")

    def loss(self, s: SessionCalls, ask: _Ask, states: Int) raises -> Int:
        """L of the states (module note), one number."""
        var B = ask.starts
        var m = len(ask.times)
        var dims: List[Int] = [B, self.numbers, m]
        var seen = states
        if self.observe.byte_length() > 0:
            var rows = s.reshape(s.permute(states, [0, 2, 1]), [B * m, ask.eq.states])
            var made = s.function(String("sindy.library_transform"), "{\"feature_library\": " + self.observe + ", \"x\": {\"@input\": 0}}", [rows])
            seen = s.permute(s.reshape(made.at(String("theta")), [B, m, self.numbers]), [0, 2, 1])
        var data = s.tensor(self.y, dims, False)
        var weight = s.two(ASK_EQ, data, data)  # (0 where the observation is no number)
        var none = s.tensor(List[Float32](length=1, fill=Float32(0)), [1, 1, 1], False)
        var target = s.ask(ASK_WHERE, [String("condition"), String("input"), String("other")], [whole_value(weight), whole_value(data), whole_value(none)])
        if len(self.sigma_dims) > 0:
            var errors = s.tensor(self.sigma, self.sigma_dims, False)
            weight = s.two(ASK_MUL, weight, s.one(ASK_SQUARE, s.one(ASK_RECIPROCAL, errors)))
        return s.ask(ASK_MSE, [String("input"), String("target"), String("weight")], [whole_value(seen), whole_value(target), whole_value(weight)])

    def weight(self) -> Float64:
        """The sum of w over the observations that were made."""
        var total = 0.0
        for e in range(len(self.y)):  # admission: the observations
            if self.y[e] != self.y[e]:
                continue
            var which = e
            if len(self.sigma) == 0:
                total += 1.0
                continue
            if len(self.sigma) == 1:
                which = 0
            elif len(self.sigma) != len(self.y):  # (one a number observed)
                which = (e // (len(self.y) // (self.rows * self.numbers))) % self.numbers
            var error = Float64(self.sigma[which])
            total += 1.0 / (error * error)
        return total


# ---------------------------------------------------------------- the numbers that move


struct _Moved(Movable):
    """Which of the numbers a fit moves, and between what (module note, NUMBERS HELD AND BOUNDED)."""

    var values: List[Float32]
    var free: List[Bool]
    var low: List[Float32]
    var high: List[Float32]
    var held: Bool       # some number is
    var bounded: Bool    # some free number is

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, var values: List[Float32], where: String) raises:
        var count = len(values)
        _finite(values, String("args"), where)
        self.values = values^
        self.free = List[Bool](length=count, fill=True)
        self.low = _side(a, q, A_RULE_LHS, count, -_nd_inf(), String("args_lower"), where)
        self.high = _side(a, q, A_RULE_RHS, count, _nd_inf(), String("args_upper"), where)
        self.held = False
        self.bounded = False
        var marks = _wholes(a, q, A_TENSOR)
        if len(marks) != 0 and len(marks) != count:
            raise _wrong(where, "args_fixed holds a mark a number, " + String(count) + ", got " + String(len(marks)))
        for k in range(count):  # admission: the numbers
            if len(marks) > 0 and marks[k] != 0:
                self.free[k] = False
                self.held = True
                continue
            if not (self.low[k] < self.high[k]):
                raise _wrong(where, "each of args_lower must be below its args_upper; a number that stands still is named in args_fixed")
            if not (self.values[k] > self.low[k]) or not (self.values[k] < self.high[k]):
                raise _wrong(where, "number " + String(k) + " of args, " + String(self.values[k]) + ", does not lie between its bounds")
            self.bounded = self.bounded or self.low[k] > -_nd_inf() or self.high[k] < _nd_inf()

    def moving(self) -> Int:
        var some = 0
        for k in range(len(self.free)):  # admission: the numbers
            some += 1 if self.free[k] else 0
        return some

    def start(self) -> List[Float32]:
        """u at the given numbers."""
        var u = self.values.copy()
        for k in range(len(u)):  # admission: the numbers
            if not self.free[k]:
                u[k] = Float32(0)
                continue
            var below = self.low[k] > -_nd_inf()
            var above = self.high[k] < _nd_inf()
            if below and above:
                var wide = _nd_sub(self.high[k], self.low[k])
                u[k] = _nd_sub(identical_log(_nd_div(_nd_sub(u[k], self.low[k]), wide)), identical_log(_nd_div(_nd_sub(self.high[k], u[k]), wide)))
            elif below or above:
                var far = _nd_sub(u[k], self.low[k]) if below else _nd_sub(self.high[k], u[k])
                # (log(e^far - 1); near the bound, where e^far - 1 loses its digits, log(far) + far / 2, whose next term is far^2 / 24)
                if far > Float32(20):
                    u[k] = far
                elif far < Float32(0.01):
                    u[k] = _nd_add(identical_log(far), _nd_mul(Float32(0.5), far))
                else:
                    u[k] = identical_log(_nd_sub(identical_exp(far), Float32(1)))
        return u^

    def numbers(self, s: SessionCalls, u: Int) raises -> Int:
        """The numbers as a function of u in the session."""
        if not self.held and not self.bounded:
            return u
        var count = len(self.values)
        var base = List[Float32](length=count, fill=Float32(0))
        var plain = List[Float32](length=count, fill=Float32(0))
        var span = List[Float32](length=count, fill=Float32(0))
        var side = List[Float32](length=count, fill=Float32(0))
        var some = List[Bool](length=3, fill=False)
        for k in range(count):  # admission: the numbers
            var below = self.low[k] > -_nd_inf()
            var above = self.high[k] < _nd_inf()
            if not self.free[k]:
                base[k] = self.values[k]
            elif below and above:
                base[k] = self.low[k]
                span[k] = _nd_sub(self.high[k], self.low[k])
                some[1] = True
            elif below or above:
                base[k] = self.low[k] if below else self.high[k]
                side[k] = Float32(1) if below else Float32(-1)
                some[2] = True
            else:
                plain[k] = Float32(1)
                some[0] = True
        var dims: List[Int] = [count]
        var total = s.tensor(base, dims, False)
        if some[0]:
            total = s.two(ASK_ADD, total, s.two(ASK_MUL, u, s.tensor(plain, dims, False)))
        if some[1]:
            total = s.two(ASK_ADD, total, s.two(ASK_MUL, s.one(ASK_SIGMOID, u), s.tensor(span, dims, False)))
        if some[2]:
            total = s.two(ASK_ADD, total, s.two(ASK_MUL, s.one(ASK_SOFTPLUS, u), s.tensor(side, dims, False)))
        return total


def _side(a: F5IntPtr, q: F5IntPtr, k: Int, count: Int, none: Float32, name: String, where: String) raises -> List[Float32]:
    """One side of the bounds."""
    var made = List[Float32](length=count, fill=none)
    if a[unsafe_offset=k] == 0:
        return made^
    var given = f5_lent[DType.float64](a[unsafe_offset=k], f5_count(shape_of(q, k)))
    if len(given) != count:
        raise _wrong(where, name + " holds a number for each of args', " + String(count) + ", got " + String(len(given)))
    for e in range(count):  # admission: the bounds
        if given[e] != given[e]:
            raise _wrong(where, name + " must hold numbers, an infinite one for none")
        made[e] = Float32(given[e])
    return made^


# ---------------------------------------------------------------- by multiple shooting


struct Shot(Movable):
    """The settings of a fit by integrate.multiple_shooting, and what it is asked of."""

    var where: String
    var times: List[Float64]
    var y: List[Float32]        # the observations, and their shape: (numbers, times), or that a trajectory
    var y_dims: List[Int]
    var y0: List[Float32]
    var y0_dims: List[Int]
    var through: List[UmRecord]  # the program of what is observed, of the state alone: one or none
    var sigma: List[Float32]
    var sigma_dims: List[Int]   # of multiple_shooting's sigma; with no number in sigma: none
    var method: String
    var rtol: Float64
    var atol: Float64
    var segments: Int
    var constrained: Bool
    var weight: Float64
    var most: Int               # max_nfev, -1: its own
    var fits_start: Bool

    def __init__(out self, var where: String, var times: List[Float64], var y: List[Float32], var y_dims: List[Int], var y0: List[Float32],
                 var y0_dims: List[Int]):
        self.where = where^
        self.times = times^
        self.y = y^
        self.y_dims = y_dims^
        self.y0 = y0^
        self.y0_dims = y0_dims^
        self.through = List[UmRecord]()
        self.sigma = List[Float32]()
        self.sigma_dims = List[Int]()
        self.method = String("")
        self.rtol = 1.0e-4
        self.atol = 1.0e-6
        self.segments = -1
        self.constrained = False
        self.weight = 100.0
        self.most = -1
        self.fits_start = True


struct Found(Movable):
    """The numbers a fit ended at, and of a gradient the observations' and their errors'."""

    var args: List[Float32]
    var y0: List[Float32]
    var status: Int
    var cost: Float32
    var y_bar: List[Float32]
    var sigma_bar: List[Float32]
    var y0_bar: List[Float32]   # 0 where the start was fitted: what was given is a first guess then

    def __init__(out self):
        self.args = List[Float32]()
        self.y0 = List[Float32]()
        self.status = 1
        self.cost = Float32(0)
        self.y_bar = List[Float32]()
        self.sigma_bar = List[Float32]()
        self.y0_bar = List[Float32]()


def shot_fitted(shot: Shot, record: UmRecord, lead: Int, moved: _Moved, grad: List[Float32]) raises -> Found:
    """The free numbers of `record`'s behind its first `lead` inputs (t, y) fitted to shot.y by integrate.multiple_shooting; `grad`, a number's gradient
    in the numbers it ends at (none: no gradient asked), goes back to the observations through the fit's own rule, where the solution is."""
    var free = List[Float32]()
    var low = List[Float64]()
    var high = List[Float64]()
    var bar = List[Float32]()
    var back = len(grad) > 0
    for k in range(len(moved.values)):  # admission: the numbers
        if moved.free[k]:
            free.append(moved.values[k])
            low.append(Float64(moved.low[k]))
            high.append(Float64(moved.high[k]))
            if back:
                bar.append(grad[k])
    var program = record_text(freed_record(record, lead, moved.values, moved.free)) if moved.held else record_text(record)
    var n = len(shot.y0)  # (the first states of all the trajectories)
    var text = ("{\"fun\": " + rule_objective("", program) + ", \"t\": " + _array_text(shot.times) + ", \"y\": {\"@input\": 0}, \"y0\": {\"@input\": 1}"
                + ", \"rtol\": " + json_float_text(shot.rtol) + ", \"atol\": " + json_float_text(shot.atol) + ", \"continuity\": \""
                + ("constraint" if shot.constrained else "penalty") + "\", \"continuity_weight\": " + json_float_text(shot.weight) + ", \"fit_y0\": "
                + ("true" if shot.fits_start else "false"))
    if shot.segments >= 0:
        text += ", \"n_segments\": " + String(shot.segments)
    if shot.most >= 0:
        text += ", \"max_nfev\": " + String(shot.most)
    if shot.method.byte_length() > 0:
        text += ", \"method\": \"" + shot.method + "\""
    if len(shot.through) > 0:
        var states = shot.y0_dims[len(shot.y0_dims) - 1]
        text += ", \"observe\": " + rule_objective("", record_text(observed_record(shot.through[0], states, len(free))))
    if moved.bounded:
        text += ", \"args_lower\": " + _array_text(low) + ", \"args_upper\": " + _array_text(high)
    var found = Found()
    found.args = moved.values.copy()
    var s = SessionCalls(back)
    try:
        var y = s.tensor(shot.y, shot.y_dims, back)
        var given = s.tensor(shot.y0, shot.y0_dims, back and not shot.fits_start)
        var inputs: List[Int] = [y, given]
        if len(free) > 0:
            text += ", \"args\": {\"@input\": " + String(len(inputs)) + "}"
            inputs.append(s.tensor(free, [len(free)], False))
        var errors = 0
        if len(shot.sigma) > 0:
            errors = s.tensor(shot.sigma, shot.sigma_dims, back)
            text += ", \"sigma\": {\"@input\": " + String(len(inputs)) + "}"
            inputs.append(errors)
        var made = s.function(String("integrate.multiple_shooting"), text + "}", inputs)
        if len(free) > 0:
            var fitted = made.at(String("args"))
            var ended = s.numbers(fitted)
            var at = 0
            for k in range(len(moved.values)):  # admission: the numbers
                if moved.free[k]:
                    found.args[k] = ended[at]
                    at += 1
            if back:
                var weighed = s.two(ASK_MUL, fitted, s.tensor(bar, [len(bar)], False))
                s.backward(s.ask(ASK_SUM, [String("input")], [whole_value(weighed)]))
                found.y_bar = s.gradient(y)
                if errors != 0:
                    found.sigma_bar = s.gradient(errors)
                found.y0_bar = List[Float32](length=n, fill=Float32(0)) if shot.fits_start else s.gradient(given)
        var states = s.numbers(made.at(String("states")))
        var trajectories = shot.y0_dims[0] if len(shot.y0_dims) == 2 else 1
        var each = len(states) // trajectories  # (a trajectory's segments, the first of them its start)
        for b in range(trajectories):  # admission: the starts
            for k in range(n // trajectories):  # small-loop(the state)
                found.y0.append(states[b * each + k])
        found.status = Int(s.numbers(made.at(String("status")))[0])
        found.cost = s.numbers(made.at(String("cost")))[0]
    finally:
        s.close()
    return found^


# ---------------------------------------------------------------- universal_fit


def _segments_of(q: F5IntPtr, f: F5FloatPtr, ask: _Ask) raises -> Segments:
    """A stochastic or a delay equation's segments; refused where least squares' own settings were asked of an optimizer."""
    if q[unsafe_offset=U_CONTINUITY] != 0:
        raise Error("NotImplementedError: " + ask.where + ": continuity='constraint' is least squares', which takes ordinary equations; the optimizer that "
                    + "fits a stochastic or a delay equation weighs the gaps: raise continuity_weight")
    if q[unsafe_offset=U_MAX_NFEV] >= 0:
        raise _wrong(ask.where, "max_nfev counts least squares' integrations; a stochastic or a delay equation is fitted by the optimizer, in epochs steps")
    var weight = f[unsafe_offset=UF_WEIGHT]
    if not (weight > 0.0) or not (weight < 1.0e30):
        raise _wrong(ask.where, "continuity_weight must be a positive finite number")
    return segments_cut(ask.eq, ask.times, q[unsafe_offset=U_SEGMENTS], ask.where)


def _descended(q: F5IntPtr, f: F5FloatPtr, ask: _Ask, seen: _Seen, moved: _Moved, cuts: List[Segments], mut y0: List[Float32],
               mut args: List[Float32], mut losses: List[Float32]) raises:
    """The numbers (and y0, where it is fitted) after the optimizer's steps on L (module note, 'adjoint'); `cuts`: the segments L is read from, one,
    or none for the whole trajectories."""
    var epochs = q[unsafe_offset=U_EPOCHS]
    var rate = f[unsafe_offset=UF_RATE]
    if q[unsafe_offset=U_PATIENCE] < 1:
        raise _wrong(ask.where, "n_iter_no_change must be at least 1, got " + String(q[unsafe_offset=U_PATIENCE]))
    if epochs < 1 or epochs > _MOST_EPOCHS:
        raise _wrong(ask.where, "epochs must be from 1 to " + String(_MOST_EPOCHS) + ", got " + String(epochs))
    if not (rate > 0.0) or not (rate < 1.0e30):
        raise _wrong(ask.where, "learning_rate must be positive and finite")
    var kinds: List[String] = ["adam", "adamw", "sgd", "rmsprop", "adagrad", "lion", "adamax", "nadam"]
    var s = SessionCalls(False)
    try:
        var starts = s.tensor(y0, [ask.starts, ask.eq.states], False)
        var trained = List[Int]()
        var u = 0
        var numbers = 0
        if len(args) > 0:
            u = s.tensor(moved.start(), [len(args)], False)
            numbers = moved.numbers(s, u)
            if moved.moving() > 0:
                trained.append(u)
        if q[unsafe_offset=U_FIT_Y0] != 0:
            trained.append(starts)
        # (Program.fit asks for data to divide into steps: one row, the number 1, and the loss times it)
        var one = s.tensor(List[Float32](length=1, fill=Float32(1)), [1, 1], False)
        var whole = 0
        if len(cuts) == 0:
            whole = seen.loss(s, ask, _solved(s, ask, starts, numbers))
        else:
            var others = 0
            var joints = cuts[0].count - 1
            var paths = ask.copies()
            if joints > 0:
                var guess = starts_guessed(cuts[0], ask.eq.states, seen.numbers, len(seen.through) > 0, ask.starts, y0, seen.y, ask.times)
                var every = List[Float32](capacity=len(guess) * paths)  # (each path its own start, all from one guess)
                for k in range(ask.starts * joints):  # admission: the starts
                    for _ in range(paths):  # admission: a start's paths
                        every.extend(Span(guess)[k * ask.eq.states : (k + 1) * ask.eq.states])
                others = s.tensor(every, [ask.starts, joints, paths, ask.eq.states], False)
                trained.append(others)
            var gaps = 0
            whole = seen.loss(s, ask, _solved_apart(s, ask, cuts[0], starts, others, numbers, gaps))
            if joints > 0:
                var counted = Float32(f[unsafe_offset=UF_WEIGHT] / (Float64(paths) * seen.weight()))
                var squares = s.ask(ASK_SUM, [String("input")], [whole_value(s.two(ASK_MUL, gaps, gaps))])
                whole = s.two(ASK_ADD, whole, s.two(ASK_MUL, squares, s.tensor([counted], [1, 1], False)))
        var loss = s.two(ASK_MUL, whole, one)
        s.capture(one, loss)
        var optimizer = s.ask(ASK_OPTIMIZER, [String("kind"), String("lr")], [text_value(kinds[q[unsafe_offset=U_OPTIMIZER]].copy()), real_value(rate)],
                              String("optimizer"))
        var curve = s.train(List[Float32](length=1, fill=Float32(1)), [1, 1], trained, optimizer, epochs, f[unsafe_offset=UF_TOL],
                            q[unsafe_offset=U_PATIENCE])
        for k in range(len(curve)):  # small-loop(the steps of the fit, PACK)
            losses.append(Float32(curve[k]))
            if not (abs(losses[k]) < _nd_inf()):
                raise _wrong(ask.where, "the loss is not finite at step " + String(k) + ": the solution did not reach the last time, or no observation of y is "
                             + "a number. Lower learning_rate, start nearer, name a method for a stiff equation, or train by 'multiple_shooting'")
        if len(args) > 0:
            args = s.numbers(moved.numbers(s, u))
        y0 = s.numbers(starts)
    finally:
        s.close()


def _shot_of(q: F5IntPtr, f: F5FloatPtr, ask: _Ask, seen: _Seen, y0: List[Float32]) raises -> Shot:
    """An ordinary equation's fit as integrate.multiple_shooting is asked it."""
    var y_dims: List[Int] = [seen.numbers, len(ask.times)]
    var y0_dims: List[Int] = [ask.eq.states]
    if not ask.one:
        y_dims.insert(0, ask.starts)
        y0_dims.insert(0, ask.starts)
    var shot = Shot(ask.where.copy(), ask.times.copy(), seen.y.copy(), y_dims^, y0.copy(), y0_dims^)
    for k in range(len(seen.through)):  # small-loop(one or none)
        ref held = seen.through[k]
        shot.through.append(UmRecord(held.ints.copy(), held.floats.copy(), held.params.copy(), held.given.copy(), held.what.copy()))
    shot.sigma = seen.sigma.copy()
    if len(shot.sigma) > 0:
        shot.sigma_dims = shape_of(q, A_THETA)
    shot.method = ask.method.copy()
    shot.rtol = ask.rtol
    shot.atol = ask.atol
    _shooting_settings(shot, q, f)
    return shot^


def _shooting_settings(mut shot: Shot, q: F5IntPtr, f: F5FloatPtr):
    shot.segments = q[unsafe_offset=U_SEGMENTS]
    shot.constrained = q[unsafe_offset=U_CONTINUITY] != 0
    shot.weight = f[unsafe_offset=UF_WEIGHT]
    shot.most = q[unsafe_offset=U_MAX_NFEV]
    shot.fits_start = q[unsafe_offset=U_FIT_Y0] != 0


def _args_of(a: F5IntPtr, q: F5IntPtr) raises -> List[Float32]:
    return _singles(a, q, A_COEF) if a[unsafe_offset=A_COEF] != 0 else List[Float32]()


def _stopped(q: F5IntPtr, f: F5FloatPtr, losses: List[Float32]) -> Bool:
    """Whether the optimizer's own stopping test ended the fit: `tol` was given, and a step was left."""
    return f[unsafe_offset=UF_TOL] >= 0.0 and len(losses) < q[unsafe_offset=U_EPOCHS]


def universal_fitted(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """universal_fit."""
    var ask = _Ask(a, q, f, String("mojolearn.integrate.universal_fit"))
    var seen = _Seen(a, q, ask)
    var args = _args_of(a, q)
    var y0 = _singles(a, q, A_X0)
    _finite(y0, String("y0"), ask.where)
    var moved = _Moved(a, q, args.copy(), ask.where)
    if moved.moving() == 0 and q[unsafe_offset=U_FIT_Y0] == 0:
        raise _wrong(ask.where, "nothing to fit: every number is fixed, and fit_y0 is False")
    var losses = List[Float32]()
    var success = True
    var apart = q[unsafe_offset=U_TRAINING] == _SHOOTING
    var shoots = apart and ask.eq.kind == KIND_ODE
    if shoots:
        var shot = _shot_of(q, f, ask, seen, y0)
        var found = shot_fitted(shot, part_record(ask.eq, PART_ALL, ask.where), 2, moved, List[Float32]())
        args = found.args.copy()
        y0 = found.y0.copy()
        success = found.status > 0
    else:
        var cuts = List[Segments]()
        if apart:
            cuts.append(_segments_of(q, f, ask))
        _descended(q, f, ask, seen, moved, cuts, y0, args, losses)
        success = _stopped(q, f, losses) or f[unsafe_offset=UF_TOL] < 0.0
    # the loss of the whole trajectories where the fit ended: one solve
    var last = List[Float32]()
    var s = SessionCalls(False)
    try:
        var starts = s.tensor(y0, [ask.starts, ask.eq.states], False)
        var numbers = s.tensor(args, [len(args)], False) if len(args) > 0 else 0
        last = s.numbers(seen.loss(s, ask, _solved(s, ask, starts, numbers)))
    finally:
        s.close()
    var more = List[ResultArray]()
    more.append(numbers_field(String("args"), args, List[Int](length=1, fill=len(args))))
    more.append(numbers_field(String("y0"), y0, shape_of(q, A_X0)))
    more.append(numbers_field(String("loss"), last, List[Int]()))
    if not shoots:
        more.append(numbers_field(String("losses"), losses, List[Int](length=1, fill=len(losses))))
    more.append(_truth_field(String("success"), success and abs(last[0]) < _nd_inf()))
    f5_mint(more^, result)


def _truth_field(name: String, value: Bool) raises -> ResultArray:
    var field = f5_field(name, MEMBER_U8, List[Int](), False)
    var one: List[UInt8] = [UInt8(1) if value else UInt8(0)]
    f5_fill(field, one)
    return field^


def universal_fitted_back(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """universal_fit_vjp: the gradient of a fit in the observations, their errors and a start that is given (module note THE GRADIENT OF A FIT)."""
    var ask = _Ask(a, q, f, String("mojolearn.integrate.universal_fit_vjp"))
    var descends = q[unsafe_offset=U_TRAINING] != _SHOOTING
    if ask.eq.kind != KIND_ODE:
        raise Error("NotImplementedError: " + ask.where + ": the gradient of a fit is asked of integrate.multiple_shooting's solution, which is an ordinary "
                    + "equation's; a stochastic or a delay equation's fit has none here")
    if descends and f[unsafe_offset=UF_TOL] < 0.0:
        raise Error("NotImplementedError: " + ask.where + ": a fit by 'adjoint' ends after so many steps: nothing says that the gradient of its loss is 0 "
                    + "there, which the implicit function theorem asks for. Give tol, so that the fit ends where the loss stops falling, or fit by "
                    + "training='multiple_shooting'")
    var seen = _Seen(a, q, ask)
    var moved = _Moved(a, q, _args_of(a, q), ask.where)
    var grad = _gradient(a, q, [len(moved.values)], String("args"), ask.where)
    var y0 = _singles(a, q, A_X0)
    var ended = Float64(0)
    if descends and moved.moving() > 0:
        var losses = List[Float32]()
        var args = moved.values.copy()
        _descended(q, f, ask, seen, moved, List[Segments](), y0, args, losses)
        if not _stopped(q, f, losses):
            raise _wrong(ask.where, "the loss was still falling by tol when the epochs ran out: the gradient of the loss is not 0 there, and the fit has no "
                         + "derivative by the implicit function theorem. Raise epochs, learning_rate or tol")
        moved.values = args^
        ended = Float64(losses[len(losses) - 1])
    var shot = _shot_of(q, f, ask, seen, y0)
    if descends:  # (the same loss, over one segment, from where the optimizer ended)
        shot.segments = 1
        shot.constrained = False
        shot.most = -1
    var found = Found()
    if moved.moving() > 0:
        found = shot_fitted(shot, part_record(ask.eq, PART_ALL, ask.where), 2, moved, grad)
        if descends and ended - 2.0 * Float64(found.cost) / seen.weight() > f[unsafe_offset=UF_TOL]:
            raise _wrong(ask.where, "the optimizer stopped more than tol above the least of the loss, so its numbers are not the solution's, whose "
                         + "derivative this is: lower tol, or raise n_iter_no_change")
    else:
        found.y_bar = List[Float32](length=len(seen.y), fill=Float32(0))
        found.sigma_bar = List[Float32](length=len(seen.sigma), fill=Float32(0))
        found.y0_bar = List[Float32](length=len(y0), fill=Float32(0))
    var more = List[ResultArray]()
    more.append(numbers_field(String("grad_y"), found.y_bar, shape_of(q, A_X)))
    more.append(numbers_field(String("grad_y0"), found.y0_bar, shape_of(q, A_X0)))
    if len(seen.sigma) > 0:  # (last: an answer's place is the same with sigma and without)
        more.append(numbers_field(String("grad_sigma"), found.sigma_bar, shape_of(q, A_THETA)))
    f5_mint(more^, result)


def _gradient(a: F5IntPtr, q: F5IntPtr, shape: List[Int], of: String, where: String) raises -> List[Float32]:
    if a[unsafe_offset=A_GRAD] == 0:
        raise Error("TypeError: " + where + ": grad is required")
    if f5_shape_text(shape_of(q, A_GRAD)) != f5_shape_text(shape):
        raise _wrong(where, "grad has the shape of " + of + ", " + f5_shape_text(shape) + ", got " + f5_shape_text(shape_of(q, A_GRAD)))
    return _singles(a, q, A_GRAD)


# ---------------------------------------------------------------- universal_predict


def _answer_shape(ask: _Ask) -> List[Int]:
    """A prediction's shape: (trajectories, paths, states, times), without the axes the call has not."""
    var shape = List[Int]()
    if not ask.one:
        shape.append(ask.starts)
    if ask.eq.kind == KIND_SDE:
        shape.append(ask.paths)
    shape.append(ask.eq.states)
    shape.append(len(ask.times))
    return shape^


def _asked_solver(ask: _Ask, y0: Int, y0_there: Bool, args: Int, args_there: Bool, mut states: List[Int], mut families: List[Int]) raises -> Int:
    """The solver's RESULT, called with the starts and the numbers where they lie; the objectives made for it go to `states`, which the caller frees."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    var records = List[UmRecord]()
    records.append(part_record(ask.eq, PART_ALL, ask.where))
    keys.append(String("fun") if ask.eq.kind == KIND_ODE else String("f"))
    if ask.eq.kind == KIND_SDE:
        records.append(part_record(ask.eq, PART_DIFFUSION, ask.where))
        keys.append(String("g"))
    elif ask.eq.kind == KIND_DDE:
        records.append(freed_record(ask.eq.history[0], 1, List[Float32](), List[Bool]()))
        keys.append(String("history"))
    for k in range(len(records)):  # small-loop(the equation's programs)
        var family = 0
        var own = List[SchemaValue]()
        own.append(um_record_tree(records[k]))
        states.append(verify_c_new(String("UserObjective"), [String("program")], own, family))
        families.append(family)
        values.append(SchemaValue(SCHEMA_VALUE_ESTIMATOR, 0.0, Int64(states[k]), String("")))
    if ask.method.byte_length() > 0:
        keys.append(String("method"))
        values.append(text_value(ask.method.copy()))
    var block = CArrayBlock()
    var m: List[Int] = [len(ask.times)]
    var two: List[Int] = [2]
    var span: List[Float64] = [ask.times[0], ask.times[len(ask.times) - 1]]
    if ask.eq.kind == KIND_SDE:
        var noises: List[String] = ["diagonal", "scalar", "additive", "commutative", "general"]
        keys.extend([String("noise_type"), String("sde_type"), String("dt"), String("random_state")])
        values.append(text_value(noises[ask.eq.noise_type].copy()))
        values.append(text_value(String("ito") if ask.eq.sde_type == 1 else String("stratonovich")))
        values.append(real_value(ask.dt))
        values.append(whole_value(ask.seed))
        block.add(String("ts"), Int(ask.times.unsafe_ptr()), MEMBER_F64, m)
    else:
        keys.extend([String("rtol"), String("atol")])
        values.append(real_value(ask.rtol))
        values.append(real_value(ask.atol))
        if ask.eq.kind == KIND_DDE:
            keys.append(String("delays"))
            values.append(SchemaValue(SCHEMA_VALUE_ARRAY, ask.eq.lags.copy(), 0, List[String]()))
        block.add(String("t_span"), Int(span.unsafe_ptr()), MEMBER_F64, two)
        block.add(String("t_eval"), Int(ask.times.unsafe_ptr()), MEMBER_F64, m)
    _lend(block, String("y0"), y0, MEMBER_F32, [ask.starts * ask.copies(), ask.eq.states], y0_there)
    if ask.eq.numbers() > 0:
        _lend(block, String("args"), args, MEMBER_F32, [ask.eq.numbers()], args_there)
    var handle = verify_c_function_call(verify_c_function_find(ask.solver()), keys, values, block.keys, block.datas, block.ranks, block.shapes,
                                        block.dtypes, 0, 0)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    _ = len(span)
    _ = len(ask.times)
    return handle


def _handed[C: WordColumn](ask: _Ask, handle: Int, dst: Int, stays: Bool) raises:
    """The solver's states to where the call wants them; those of paths turned, the times last."""
    var kept = result_at(handle)
    ref y = kept[].arrays[result_field(kept, String("ys") if ask.eq.kind == KIND_SDE else String("y"))]
    var m = len(ask.times)
    var rows = ask.starts * ask.copies() * ask.eq.states
    var count = rows * m
    if y.count() != count:
        raise _wrong(ask.where, "the integration stopped before the last time of t: the equation grows without bound or is stiff there; name another "
                     + "method, or ask a shorter time")
    var on = y.on_device()
    var turned = ask.eq.kind == KIND_SDE
    var c = C(1 + (2 if turned else 1) * count, 0)
    c.load(1, y.device_word(0) if on else Int(y.data.unsafe_ptr()), count, False, on)
    if turned:
        c.run[SC_TURN](count, 0, 0, 4, QuadArgs(1, 1 + count, m, rows))
    c.give(1 + (count if turned else 0), count, dst, False, stays)
    c.finish()


def universal_predicted(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """universal_predict."""
    var ask = _Ask(a, q, f, String("mojolearn.integrate.universal_predict"))
    var y0_there = there(a, q, A_X0)
    var args_there = there(a, q, A_COEF)
    var answers = SindyAnswers(y0_there or args_there)
    answers.add("y", _answer_shape(ask))
    var start_at = a[unsafe_offset=A_X0]
    var starts = List[Float32]()
    var copies = ask.copies()
    if copies > 1:  # (a path a start: each start as often as it has paths)
        var own = _singles(a, q, A_X0)
        var n = ask.eq.states
        for k in range(ask.starts):  # admission: the starts
            for _ in range(copies):  # admission: a start's paths
                starts.extend(Span(own)[k * n : (k + 1) * n])
        start_at = Int(starts.unsafe_ptr())
        y0_there = False
    var states = List[Int]()
    var families = List[Int]()
    var handle = 0
    try:
        handle = _asked_solver(ask, start_at, y0_there, a[unsafe_offset=A_COEF], args_there, states, families)
        _ = len(starts)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _handed[SindyHost](ask, handle, answers.at[0], answers.made.there)
        else:
            _handed[SindyDevice](ask, handle, answers.at[0], answers.made.there)
    finally:
        verify_c_result_free(handle)
        for k in range(len(states)):  # small-loop(the objectives)
            verify_c_free(families[k], states[k])
    answers.mint(List[ResultArray](), result)


def universal_predicted_back(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """universal_predict_vjp: the gradient in y0 and args, by the solver's own adjoint."""
    var ask = _Ask(a, q, f, String("mojolearn.integrate.universal_predict_vjp"))
    var grad = _gradient(a, q, _answer_shape(ask), String("the prediction"), ask.where)
    var copies = ask.copies()
    var n = ask.eq.states
    var m = len(ask.times)
    var args = _args_of(a, q)
    var more = List[ResultArray]()
    var s = SessionCalls(True)
    try:
        var starts = s.tensor(_singles(a, q, A_X0), [ask.starts, n], True)
        var numbers = s.tensor(args, [len(args)], True) if len(args) > 0 else 0
        var given = starts
        if copies > 1:
            var ones = s.tensor(List[Float32](length=copies, fill=Float32(1)), [1, copies, 1], False)
            given = s.reshape(s.two(ASK_MUL, s.reshape(starts, [ask.starts, 1, n]), ones), [ask.starts * copies, n])
        var inputs: List[Int] = [given]
        if numbers != 0:
            inputs.append(numbers)
        var made = s.function(ask.solver(), ask.arguments(), inputs)
        var states = made.at(String("y")) if ask.eq.kind != KIND_SDE else s.permute(made.at(String("ys")), [1, 2, 0])
        var weighed = s.two(ASK_MUL, states, s.tensor(grad, [ask.starts * copies, n, m], False))
        s.backward(s.ask(ASK_SUM, [String("input")], [whole_value(weighed)]))
        more.append(numbers_field(String("grad_y0"), s.gradient(starts), shape_of(q, A_X0)))
        if numbers != 0:
            more.append(numbers_field(String("grad_args"), s.gradient(numbers), [len(args)]))
    finally:
        s.close()
    f5_mint(more^, result)


# ---------------------------------------------------------------- SINDy.refine


def refined(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    """refine_model: the coefficients an identification kept, fitted to the measured trajectory itself, those it set to 0 left out; `back`:
    refine_model_vjp, the gradient in the measured states."""
    var name = String("refine_model_vjp") if back else String("SINDy.refine")
    var where = "mojolearn.sindy." + name
    if a[unsafe_offset=A_X] == 0 or a[unsafe_offset=A_T] == 0:
        raise Error("TypeError: " + where + ": x and t are required")
    var shape = shape_of(q, A_X)
    var times = _times(a, q, where)
    var m = len(times)
    var d = shape[1] if len(shape) == 2 else 1
    if len(shape) < 1 or len(shape) > 2 or shape[0] != m or d < 1:
        raise _wrong(where, "x is (samples, states), a row for each of the " + String(m) + " times of t; got shape " + f5_shape_text(shape))
    var controls = List[Float32]()
    if a[unsafe_offset=A_U] != 0:
        if len(shape_of(q, A_U)) != 1:
            raise Error("NotImplementedError: " + where + ": u is one row of controls, held through the whole time: a fit integrates many stretches "
                        + "at once by one program")
        controls = _singles(a, q, A_U)
        _finite(controls, String("u"), where)
    var lib = library_of(a, q, List[Int](), d, len(controls), name)
    if lib.spatial:
        raise Error("NotImplementedError: " + where + ": a model with derivatives in space is no ordinary differential equation of one state")
    var p = len(lib.features)
    if coefficients_admitted(a, q, p, name) != d:
        raise _wrong(where, "coef has a row for each of the " + String(d) + " states")
    var coef = _singles(a, q, A_COEF)
    var record = model_record(lib, List[Float32](), d, CONTROL_HELD if len(controls) > 0 else CONTROL_NONE)
    var ahead = len(controls)
    var values = controls.copy()
    values.extend(coef.copy())
    var moved = _Moved(a, q, values^, where)  # (the slots of bounds and marks are no arguments of this call: none is given)
    for k in range(len(moved.values)):  # admission: the numbers
        if k < ahead or moved.values[k] == Float32(0):
            moved.free[k] = False
            moved.held = True
    if moved.moving() == 0:
        raise _wrong(where, "every coefficient is 0: there is nothing to refine; fit again with a lower threshold")
    # the measured states as the solvers lay them, a row a state
    var x = _singles(a, q, A_X)
    var y = List[Float32](capacity=d * m)
    var y0 = List[Float32](capacity=d)
    for j in range(d):  # admission: the states
        y0.append(x[j])
        for k in range(m):  # admission: the samples
            y.append(x[k * d + j])
    _finite(y0, String("the first sample of x"), where)
    var shot = Shot(where.copy(), times^, y^, [d, m], y0^, [d])
    shot.method = f5_lent_text(a[unsafe_offset=T_FUNCTIONS], q[unsafe_offset=I_FUNCTIONS])
    shot.rtol = f[unsafe_offset=UF_RTOL]
    shot.atol = f[unsafe_offset=UF_ATOL]
    _shooting_settings(shot, q, f)
    var more = List[ResultArray]()
    if back:
        var given = _gradient(a, q, [d, p], String("coef"), where)
        var grad = List[Float32](length=ahead, fill=Float32(0))
        grad.extend(given^)
        var found = shot_fitted(shot, record, 2, moved, grad)
        var x_bar = List[Float32](length=d * m, fill=Float32(0))
        for j in range(d):  # admission: the states
            for k in range(m):  # admission: the samples
                x_bar[k * d + j] = found.y_bar[j * m + k]
            x_bar[j] += found.y0_bar[j]  # (the first sample is the start too, where that is not fitted)
        more.append(numbers_field(String("grad_x"), x_bar, shape))
        f5_mint(more^, result)
        return
    var found = shot_fitted(shot, record, 2, moved, List[Float32]())
    var learned = List[Float32](capacity=d * p)
    learned.extend(Span(found.args)[ahead : ahead + d * p])
    more.append(numbers_field(String("coef"), learned, [d, p]))
    more.append(numbers_field(String("x0"), found.y0, [d]))
    more.append(_truth_field(String("success"), found.status > 0))
    f5_mint(more^, result)
