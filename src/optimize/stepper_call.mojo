# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A CALL OF ANY STEPPER ADMITS AND ANSWERS, ONCE: the host side of the interface whose kernel side is
optimize/stepper_field.mojo. Moved out of optimize/ivp_fn_entry.mojo, bodies unchanged, when the stochastic differential
equations (sde/sde_entry.mojo) became its second user.

  stepper_checked     the caller's function f(t, y, *args), a UserObjective over a saved mojolearn.ops program, as the plan
                      the kernels run: its inputs' sizes checked, t put before y where the program takes y first
  stepper_plan        that plan in the word of the call's float block
  stepper_times       t_eval, checked against the interval in scipy's words, as times since t0
  StepperClock        a time since t0 back as the caller's, in float64
  stepper_tolerance   rtol or atol as one word a component
  stepper_attribute, stepper_limits   an event's `terminal` and `direction`
  stepper_states      the answer's y: a row a component, a column a time, NaN where the integration did not come

WHO USES IT: solve_ivp and odeint (optimize/ivp_fn_entry.mojo), and through its `ivp_plan` the solver classes and ode
(ode_solver_entry.mojo, ode_class_entry.mojo); sdeint and sdeint_vjp, their two functions. Each once per call. No state."""
from autograd.program_literals import ProgramLiterals
from core.fn_f5_shared import F5FloatPtr, f5_addr, f5_field, f5_floats, f5_shape_text
from core.host_parallel import host_parallelize
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.result_store import ResultArray
from core.width_words import unan
from pkpd.width_steps import onumber, oword
from usermodel.arith import int_word, word_int
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import (
    UH_D, UH_INST, UH_NIN, UH_NINST, UH_OUT, UI_A, UI_B, UI_OP, UI_WORDS, UO_MATMUL, uh_in_size, uh_in_slot, um_is_binary,
)


def stepper_wrong(name: String) -> String:
    """What a state that is no program is told, given as `name`."""
    return name + " must be a mojolearn.optimize.UserObjective"


def stepper_checked(var plan: List[Float32], name: String, n: Int, nargs: Int, where: String, t_last: Bool,
                    numbers: String = "args") raises -> List[Float32]:
    """The plan of f or of the events (its caller read it: optimize/asked_programs.mojo `GivenProgram`), its inputs t (1 value), y
    (n) and args (nargs); `t_last`: the program takes y before t (odeint's order), and the plan returned t before y."""
    var t_at = 1 if t_last else 0
    if um_plan_header(plan, UH_NIN) < 2 or um_plan_header(plan, uh_in_size(t_at)) != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + ("y as its first input, t (one value)"
                    if t_last else "t (one value) as its first input, y") + " as its second and args as the others")
    if um_plan_header(plan, uh_in_size(1 - t_at)) != n:
        raise Error("ValueError: " + where + ": y0 holds " + String(n) + " values; the " + ("first" if t_last
                    else "second") + " input of the program of " + name + ", y, holds "
                    + String(um_plan_header(plan, uh_in_size(1 - t_at))))
    var rest = um_plan_header(plan, UH_D) - 1 - n
    if rest != nargs:
        raise Error("ValueError: " + where + ": " + numbers + " holds " + String(nargs) + " numbers; the program of " + name
                    + " takes " + String(rest) + " after t and y")
    if t_last:
        _time_first(plan, n)
    return plan^


def stepper_plan[W: DType, //](mut dst: List[Scalar[W]], plan: List[Float32], wide: ProgramLiterals):
    """A program's plan behind `dst`, the float block of a call, in the block's word; in float64 its numbers are the ones that were written
    (`wide`: GivenProgram's, usermodel/lower.mojo `um_widen_plan`)."""
    if len(plan) == 0:  # (no events)
        return
    comptime if W == DType.float32:
        dst.extend(Span(rebind[List[Scalar[W]]](plan)))
    else:
        var words = um_widen_plan(plan, wide)
        dst.extend(Span(rebind[List[Scalar[W]]](words)))


def _moved(word: Float32, n: Int) -> Float32:
    """A reference word of a plan whose first n + 1 scratch words are (y, t), in the plan where they are (t, y)."""
    var r = word_int(word)
    if r < 0 or r > n:
        return word
    return int_word(0 if r == n else r + 1)


def _time_first(mut plan: List[Float32], n: Int):
    """The plan of a program of (y, t, ..) as one of (t, y, ..): the inputs hold the first scratch words in their order
    (usermodel/lower.mojo), and a reference is a value's first word, so y's words 0 .. n - 1 become 1 .. n and t's word n
    becomes 0. Once per call; the steps run the plan as any other."""
    var at = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # the program's instructions (admission, once per call)
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        plan[w + UI_A] = _moved(plan[w + UI_A], n)  # (an instruction never writes an input)
        if um_is_binary(op) or op == UO_MATMUL:
            plan[w + UI_B] = _moved(plan[w + UI_B], n)
    plan[UH_OUT] = _moved(plan[UH_OUT], n)
    plan[uh_in_size(0)] = int_word(1)
    plan[uh_in_slot(0)] = int_word(0)
    plan[uh_in_size(1)] = int_word(n)
    plan[uh_in_slot(1)] = int_word(1)


def stepper_tolerance[W: DType, //](address: Int, form: Int, count: Int, value: Float64, n: Int, wrong: String,
                                    mut dst: List[Scalar[W]]) raises:
    """One tolerance as n words: a number for every component (`form` 0), or one a component, `count` float64 at
    `address`. W: the integration's word (pkpd/width_steps.mojo), as of every list below."""
    if form == 0:
        for _ in range(n):  # admission: the components
            dst.append(oword[W](value))
        return
    if count != n:
        raise Error(wrong)
    var src = f5_floats(address)
    for i in range(n):  # admission: the components
        dst.append(oword[W](src[unsafe_offset=i]))


def stepper_attribute(address: Int, shape: List[Int], ne: Int, name: String, where: String) raises -> List[Float64]:
    """An event attribute as one value an event: absent (address 0: zeros), one for every event, or one each."""
    var v = List[Float64](length=ne, fill=Float64(0))
    if address == 0:
        return v^
    if len(shape) > 1 or (len(shape) == 1 and shape[0] != ne):
        raise Error("ValueError: " + where + ": " + name + " must be one value, or one for each of the "
                    + String(ne) + " events, got shape " + f5_shape_text(shape))
    var src = f5_floats(address)
    for e in range(ne):  # small-loop(the events)
        v[e] = src[unsafe_offset=e] if len(shape) == 1 else src[unsafe_offset=0]
    return v^


def stepper_limits(terminal: List[Float64]) raises -> List[Float32]:
    """scipy's `prepare_events`: the count at which each event ends the integration, 0 for never."""
    var limits = List[Float32](capacity=len(terminal))
    for e in range(len(terminal)):  # small-loop(the events)
        var v = terminal[e]
        if not (v >= Float64(0)) or v > Float64(2147483647) or Float64(Int(v)) != v:
            raise Error("ValueError: The `terminal` attribute of each event must be a boolean or positive integer.")
        limits.append(int_word(Int(v)))
    return limits^


def stepper_times[W: DType = DType.float32](src: F5FloatPtr, shape: List[Int], t0: Float64, tf: Float64,
                                            name: String = "t_eval") raises -> List[Scalar[W]]:
    """t_eval as times since t0 in the integration's word (scipy's checks, in its words), or the argument `name` by the same checks."""
    if len(shape) != 1:
        raise Error("ValueError: `" + name + "` must be 1-dimensional.")
    var low = min(t0, tf)
    var high = max(t0, tf)
    var times = List[Scalar[W]](capacity=shape[0])
    for k in range(shape[0]):  # admission: the times
        if not (src[unsafe_offset=k] >= low and src[unsafe_offset=k] <= high):
            raise Error("ValueError: Values in `" + name + "` are not within `t_span`.")
        times.append(oword[W](abs(src[unsafe_offset=k] - t0)))
    for k in range(1, shape[0]):  # admission: the times' order
        if (tf > t0 and src[unsafe_offset=k] <= src[unsafe_offset=k - 1]) or (tf < t0 and src[unsafe_offset=k] >= src[unsafe_offset=k - 1]):
            raise Error("ValueError: Values in `" + name + "` are not properly sorted.")
    return times^


#: the clock of a float32 integration
comptime StepperClock = StepperTime[DType.float32]


struct StepperTime[W: DType](Copyable, Movable):
    """The solver's time back to the caller's: t0 +- the time since t0, tf at the end."""

    var t0: Float64
    var tf: Float64
    var span: Scalar[Self.W]

    def __init__(out self, t0: Float64, tf: Float64):
        self.t0 = t0
        self.tf = tf
        self.span = oword[Self.W](abs(tf - t0))

    @always_inline
    def at(self, tl: Scalar[Self.W]) -> Float64:
        if tl == self.span:  # (the same word: the last step ends on the span's own)
            return self.tf
        return self.t0 + onumber(tl) if self.tf >= self.t0 else self.t0 - onumber(tl)


#: the schema's spelling of dtype='float64' in every stepper's request (0 None, 1 'float32')
comptime STEPPER_FLOAT64 = 2


@always_inline
def stepper_dtype[W: DType]() -> Int:
    """The MEMBER dtype of an answer's words W."""
    return MEMBER_F64 if W == DType.uint64 else MEMBER_F32


@always_inline
def stepper_bytes[W: DType]() -> Int:
    return 8 if W == DType.uint64 else 4


def stepper_launch[W: DType](most: Int, each: Int) -> Int:
    """The steps of `each` operations one launch takes a trajectory: `most`, or in float64 as many as 2^24 operations hold, at most
    that many: on an Apple GPU an operation is integer work (some 10^8 a second a thread: optimize/words.mojo), and a launch may not
    run for seconds. Where a launch ends changes no word of the answer; the rule is every column's."""
    comptime if W == DType.float32:
        return most
    else:
        return max(1, min(most, 16777216 // max(each, 1)))


@always_inline
def stepper_words[W: DType](address: Int) -> MutPointer[Scalar[W], MutUntrackedOrigin]:
    """The words W at a host address the call lends, or a field's (`f5_singles` and `f5_floats` over the word)."""
    return MutPointer[Scalar[W], MutUntrackedOrigin](unsafe_from_address=address)


def stepper_states[W: DType, //](states: List[Scalar[W]], reached: List[Int], shape: List[Int], B: Int, n: Int, m: Int,
                                 stored: Int) raises -> ResultArray:
    """scipy's y, (n, m) or (B, n, m): `states` holds `stored` rows of n words a trajectory, the first reached[b] of them
    written; the others are NaN."""
    var field = f5_field("y", stepper_dtype[W](), shape, False)
    var dst = f5_addr(field)
    var gap = unan[W]()

    def pack(b: Int) {imm states, imm reached, imm dst, imm n, imm m, imm stored, imm gap}:
        var y = stepper_words[W](dst).unsafe_offset(b * n * m)
        for i in range(n):  # PACK: a row a component
            for k in range(m):  # PACK: the times, NaN where the state never came
                y[unsafe_offset=i * m + k] = states[(b * stored + k) * n + i] if k < reached[b] else gap

    host_parallelize(pack, B, B * n * m)
    return field^
