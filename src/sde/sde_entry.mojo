# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.sde behind the C interface: the table "mojolearn.sde.functions.v1" (core/schema/functions/sde.json).

  1 sdeint               the paths of dy = f(t, y) dt + g(t, y) dW at the times ts
  2 sdeint_vjp           the gradient, in y0 and args, of a number whose gradient in sdeint's answer is given
  3 brownian_interval    the Brownian path sdeint uses, asked for its own sake

f and g are UserObjectives over saved mojolearn.ops programs of (t, y, args), admitted as solve_ivp's fun is
(optimize/stepper_call.mojo); no Python function is called. Names and their order follow torchsde's sdeint, whose sde object's f, g,
noise_type and sde_type are arguments here.

IN FLOAT64 (dtype; lane S10b, sdeint_vjp lane w1464): the same bodies over the word W of 64 bits, on a path of float64 normals and 2^48 ticks
(sde/brownian.mojo). An array of the other width is converted once, where it lies. A call whose programs call the library is float32's.

THE REQUEST (SDE_FN_ADDRESSES, _INTS, _FLOATS):
  addresses 0 y0, 2 args, 3 the given gradient (float32 or float64), 1 ts (float64), 4 ta, 5 tb (float64)
  ints      k array k's rank, 8 + 8 k .. its extents, 56 + k its dtype word; 62, 63 jump_rate's and jump_effect's handles (sdeint alone;
            sde/jump_body.mojo); 64, 65 f's and g's handles; 66 noise_type
            (NOISE_*), 67 sde_type (1 'ito', 0 'stratonovich'), 68 the method (0 None, else SDE_* + 1), 69 adaptive, 70 whether
            levy_steps is given, 71 it; 72 random_state, 73 whether it is given; 74 full_output; 75 n_paths, 76 m; 77
            checkpoint_every, 78 whether it is given (lane w1224); 80 dtype (0 None, 1 'float32', 2 'float64')
  floats    0 dt, 1 rtol, 2 atol, 3 dt_min; 4 t0, 5 t1

ON THE DEVICE every step runs there (sde/run_device.mojo); of a call that was lent an array the answers stay there. Python-free; no state;
each function of this file once per call."""
from std.math import ceil
from std.memory import bitcast
from checks.numerics import _nd_inf
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles, f5_words32,
)
from core.member_dtypes import MEMBER_I32
from core.width_words import uabs, uge, ult, upos_inf
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from core.seed_none import SEED_NONE_SAMPLER, seed_of_none
from optimize.fn_shared import opt_shape
from optimize.program_work import program_work
from optimize.asked_programs import GivenProgram  # lane w1253: programs that call the library
from optimize.asked_step_cells import STEP_ASK_FUN, STEP_ASK_SPREAD, step_scratch_words
from optimize.asked_stepper import AskedSteps
from optimize.ivp_lent import StepperGiven
from optimize.stepper_answer import stepper_tiny
from optimize.stepper_call import (
    STEPPER_FLOAT64, stepper_bytes, stepper_checked, stepper_dtype, stepper_launch, stepper_plan, stepper_words, stepper_wrong,
)
from pkpd.width_steps import oint, oq, oword
from sde.asked_run import sde_additive, sde_run_asked
from sde.brownian import BM_MOST_CHANNELS_WIDE, BM_TICKS, bm_table, bm_ticks
from sde.call import SdeCall, SdeCallOf
from sde.jump_body import JP_COUNT, JP_EFFECT, JP_EFFECT_SLOTS, JP_LEN, JP_RATE, JP_RATE_SLOTS
from sde.jump_run import jump_run
from sde.run_device import bm_run_device, sde_run_device
from sde.run_host import bm_run_host, sde_run_host
from sde.tableaus import SDE_EULER, SDE_MIDPOINT, SDE_MILSTEIN, SDE_SRK, sde_table
from sde.words import (
    PC_ATOL, PC_HEAD, PC_POWER, PC_RTOL, PC_T0, PC_TICK, SD_LAUNCH, SP_ADAPT, SP_AREAS, SP_ARGS, SP_ASK_POINT, SP_ASK_ROOM, SP_ASK_WIDE, SP_BRIDGE, SP_D,
    SP_DIAGONAL, SP_F, SP_FIRST, SP_FIRST_HIGH, SP_F_SLOTS, SP_G, SP_G_SLOTS, SP_HEAD, SP_ITO, SP_K, SP_KEEP, SP_LAUNCH, SP_LEAST, SP_LEAST_HIGH,
    SP_LEVY, SP_M, SP_MILSTEIN, SP_NT, SP_PATHS, SP_SEED_HI, SP_SEED_LO, SP_STAGES, SP_STRIDE, SP_TAB,
)
from autograd.solver_node import solver_keep, SOLVER_DEFAULT_ALL
from usermodel.arith import word_int
from usermodel.lower import um_plan_header
from usermodel.words import (
    UH_INST, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_A, UI_B, UI_OP, UI_WORDS, UO_MATMUL, um_is_binary,
)

comptime SDE_FN_ABI = "mojolearn.sde.functions.v1"
comptime SDE_FN_SDEINT = 1
comptime SDE_FN_VJP = 2
comptime SDE_FN_BROWNIAN = 3
comptime SDE_FN_OPERATION_COUNT = 4  # one past the highest code
comptime SDE_FN_OPERATIONS = "1 sdeint -;2 sdeint_vjp -;3 brownian_interval -"
comptime SDE_FN_ADDRESSES = 6
comptime SDE_FN_INTS = 81
comptime SDE_FN_FLOATS = 6

comptime _A_Y0 = 0
comptime _A_TS = 1
comptime _A_ARGS = 2
comptime _A_GIVEN = 3
comptime _A_TA = 4
comptime _A_TB = 5
comptime _I_DTYPE = 56
comptime _I_JUMP_RATE = 62
comptime _I_JUMP_EFFECT = 63
comptime _I_F = 64
comptime _I_G = 65
comptime _I_NOISE = 66
comptime _I_TYPE = 67
comptime _I_METHOD = 68
comptime _I_ADAPTIVE = 69
comptime _I_LEVY_GIVEN = 70
comptime _I_LEVY = 71
comptime _I_SEED = 72
comptime _I_SEED_GIVEN = 73
comptime _I_FULL_OUTPUT = 74
comptime _I_PATHS = 75
comptime _I_M = 76
comptime _I_EVERY = 77
comptime _I_EVERY_GIVEN = 78
comptime _I_ANSWERS = 79
comptime _I_WORD = 80


#: noise_type
comptime NOISE_DIAGONAL = 0
comptime NOISE_SCALAR = 1
comptime NOISE_ADDITIVE = 2
comptime NOISE_COMMUTATIVE = 3
comptime NOISE_GENERAL = 4

#: levy_steps where the noise is general, the method Milstein's and none is given
comptime _LEVY_STEPS = 16
comptime _MOST_LEVY = 4096
comptime _MOST_PATHS = 2147483647


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def _method_name(method: Int) -> String:
    var names: List[String] = ["euler", "milstein", "srk", "midpoint", "heun", "euler_heun"]
    return names[method].copy()


def _noise_name(noise: Int) -> String:
    var names: List[String] = ["diagonal", "scalar", "additive", "commutative", "general"]
    return names[noise].copy()


def _twice_order(method: Int, noise: Int) -> Int:
    """Twice the method's strong order for the noise (docs/families/sde.md)."""
    if method == SDE_SRK:
        return 3
    if noise == NOISE_ADDITIVE:
        return 2
    if method == SDE_EULER or noise == NOISE_GENERAL:
        return 1
    return 2


def _method(q: F5IntPtr, noise: Int, ito: Bool, where: String) raises -> Int:
    """The method asked for, or the calculus's own; refused where it solves another equation."""
    var asked = q[unsafe_offset=_I_METHOD]
    if asked == 0:
        if not ito:
            return SDE_MIDPOINT
        if noise == NOISE_GENERAL:
            return SDE_EULER
        return SDE_MILSTEIN if noise == NOISE_COMMUTATIVE else SDE_SRK
    var method = asked - 1
    if method == SDE_SRK and (noise == NOISE_COMMUTATIVE or noise == NOISE_GENERAL):
        raise Error("ValueError: " + where + ": method='srk' takes noise_type 'diagonal', 'scalar' or 'additive', got '"
                    + _noise_name(noise) + "': use 'milstein', or 'euler'")
    if noise == NOISE_ADDITIVE or method == SDE_MILSTEIN:  # (additive noise: the two integrals are one)
        return method
    var of_ito = method == SDE_EULER or method == SDE_SRK
    if of_ito != ito:
        raise Error("ValueError: " + where + ": method='" + _method_name(method) + "' solves an equation in "
                    + ("Ito's" if of_ito else "Stratonovich's") + " sense, and sde_type is '" + ("ito" if ito else "stratonovich")
                    + "': use " + ("'euler', 'milstein' or 'srk'" if ito else "'midpoint', 'heun', 'euler_heun' or 'milstein'"))
    return method


def sd_reads(plan: List[Float32], first: Int, last: Int) -> Bool:
    """Whether a program of (t, y, args) reads any of the words first .. last of its scratch, whose word 0 is t and whose words 1 .. d are
    y's (a reference is a value's first word)."""
    var r = word_int(plan[UH_OUT])
    if r >= first and r <= last:
        return True
    var at = um_plan_header(plan, UH_INST)
    for s in range(um_plan_header(plan, UH_NINST)):  # the program's instructions (admission, once per call)
        var w = at + s * UI_WORDS
        var op = word_int(plan[w + UI_OP])
        var a = word_int(plan[w + UI_A])
        if a >= first and a <= last:
            return True
        if um_is_binary(op) or op == UO_MATMUL:
            var b = word_int(plan[w + UI_B])
            if b >= first and b <= last:
                return True
    return False


def _reads_state(plan: List[Float32], d: Int) -> Bool:
    """Whether a program of (t, y, args) reads y anywhere."""
    return sd_reads(plan, 1, d)


def _positive(value: Float64, name: String, where: String) raises:
    if not (value > 0.0) or not (value < Float64(_nd_inf())):
        raise Error("ValueError: " + where + ": " + name + " must be a positive finite number, got " + String(value))


def sd_seed_words(given: Bool, state: Int, where: String, mut p: List[Int], lo: Int, hi: Int) raises:
    """random_state's two words into p[lo] and p[hi]; None is the library's fixed seed (core/seed_none.mojo)."""
    var seed = seed_of_none(SEED_NONE_SAMPLER, where)
    if given:
        if state < 0:
            raise Error("ValueError: " + where + ": random_state must be None or a non-negative int")
        seed = UInt64(state)
    p[lo] = Int(bitcast[DType.int32](UInt32(seed & 0xFFFFFFFF)))
    p[hi] = Int(bitcast[DType.int32](UInt32((seed >> 32) & 0xFFFFFFFF)))


def _seed_words(q: F5IntPtr, where: String, mut p: List[Int]) raises:
    sd_seed_words(q[unsafe_offset=_I_SEED_GIVEN] != 0, q[unsafe_offset=_I_SEED], where, p, SP_SEED_LO, SP_SEED_HI)


def _half(v: Int, high: Bool) -> Int:
    """One of the two int32 that a count of ticks takes in a float64 call (sde/words.mojo THE TICKS)."""
    return v >> 32 if high else Int(bitcast[DType.int32](UInt32(v & 0xFFFFFFFF)))


def _put_ticks[W: DType](mut p: List[Int], low: Int, high: Int, v: Int):
    comptime if W == DType.uint64:
        p[low] = _half(v, False)
        p[high] = _half(v, True)
    else:
        p[low] = v


def _add_ticks[W: DType](mut p: List[Int], v: Int):
    """One more tick of a row of them."""
    comptime if W == DType.uint64:
        p.append(_half(v, False))
        p.append(_half(v, True))
    else:
        p.append(v)


def _finest[W: DType]() -> String:
    """The shortest time the path resolves, as a refusal says it."""
    return ("2**-48 of the interval, the path's" if W == DType.uint64 else "2**-24 of the interval, float32's") + " resolution of it"


struct _Ticks[W: DType](Copyable, Movable):
    """The interval [t0, t1] in ticks."""

    var t0: Float64
    var span: Float64

    def __init__(out self, t0: Float64, t1: Float64):
        self.t0 = t0
        self.span = t1 - t0

    def at(self, t: Float64) -> Int:
        """The nearest tick to t."""
        return Int((t - self.t0) / self.span * Float64(bm_ticks[Self.W]()) + 0.5)

    def count(self, length: Float64) -> Int:
        """The whole ticks in a length, at most the interval's."""
        var ticks = length / self.span * Float64(bm_ticks[Self.W]())
        return bm_ticks[Self.W]() if ticks >= Float64(bm_ticks[Self.W]()) else Int(ticks)

    def head(self) -> List[Scalar[Self.W]]:
        """The float block's first words (sde/words.mojo PC_*)."""
        var c = List[Scalar[Self.W]](length=PC_HEAD, fill=Scalar[Self.W](0))
        c[PC_T0] = oword[Self.W](self.t0)
        c[PC_TICK] = oword[Self.W](self.span / Float64(bm_ticks[Self.W]()))
        return c^


def _span[W: DType](t0: Float64, t1: Float64, names: String, where: String) raises -> _Ticks[W]:
    var width = oword[W](t1 - t0)
    if (not ult(width, upos_inf[W]()) or not ult(uabs(oword[W](t0)), upos_inf[W]())
            or not uge(oq(width, oint[W](bm_ticks[W]())), stepper_tiny[W]())):
        raise Error("ValueError: " + where + ": " + names + " must be finite " + ("float64" if W == DType.uint64 else "float32")
                    + " times, the last after the first")
    return _Ticks[W](t0, t1)


struct _Admitted[W: DType](Movable):
    """A call read and laid out, and what the answer needs of it."""

    var call: SdeCallOf[Self.W]
    var given_y0: StepperGiven[Self.W]  # y0 and args in the call's word, which the run reads
    var given_args: StepperGiven[Self.W]
    var work: Int
    var steps: Int       # the fixed steps of a path (0: adaptive)
    var adaptive: Bool
    var batch: Bool      # y0 is (paths, d)
    var lent: Bool
    var asked: AskedSteps  # lane w1253: f and g where one of them calls the library (off: neither does)
    var channels: Int      # the kinds of jumps (0: none; sde/jump_body.mojo)

    def __init__(out self, var call: SdeCallOf[Self.W], work: Int, steps: Int, adaptive: Bool, batch: Bool, lent: Bool,
                 var given_y0: StepperGiven[Self.W], var given_args: StepperGiven[Self.W]):
        self.given_y0 = given_y0^
        self.given_args = given_args^
        self.call = call^
        self.work = work
        self.lent = lent
        self.steps = steps
        self.adaptive = adaptive
        self.batch = batch
        self.asked = AskedSteps()
        self.channels = 0

    def answer_shape(self) -> List[Int]:
        var shape: List[Int] = [self.call.p[SP_NT]]
        if self.batch:
            shape.append(self.call.p[SP_PATHS])
        shape.append(self.call.p[SP_D])
        return shape^


def _program(mut asked: AskedSteps, kind: Int, mut given: GivenProgram, name: String, d: Int, k: Int, where: String) raises -> List[Float32]:
    """f or g as the kernels run it, or, where the call's programs are replayed (lane w1253), the header that stands in its
    place. Once a program."""
    if asked.on:
        return asked.admit(kind, given.handle, name, d, k, "args")
    return stepper_checked(given.take(where, stepper_wrong(name)), name, d, k, where, False)


def _jumps[W: DType, //](q: F5IntPtr, d: Int, k: Int, where: String, mut p: List[Int], mut c: List[Scalar[W]], mut work: Int) raises -> Int:
    """jump_rate and jump_effect laid behind the call's ints and floats (sde/jump_body.mojo JP_*); the channels. `work`: one turn's operations."""
    if q[unsafe_offset=_I_JUMP_RATE] == 0 or q[unsafe_offset=_I_JUMP_EFFECT] == 0:
        raise Error("TypeError: " + where + ": give jump_rate and jump_effect together: how often each kind of jump comes, and what it adds to the state")
    var own_rate = GivenProgram(q[unsafe_offset=_I_JUMP_RATE])
    var own_effect = GivenProgram(q[unsafe_offset=_I_JUMP_EFFECT])
    if own_rate.asks() or own_effect.asks():
        raise Error("NotImplementedError: " + where + ": jump_rate and jump_effect may not call functions of the library: write them of "
                    + "mojolearn.ops' own operations")
    var rate = stepper_checked(own_rate.take(where, stepper_wrong("jump_rate")), "jump_rate", d, k, where, False)
    var effect = stepper_checked(own_effect.take(where, stepper_wrong("jump_effect")), "jump_effect", d, k, where, False)
    var channels = um_plan_header(rate, UH_OUTN)
    if um_plan_header(effect, UH_OUTN) != d * channels:
        raise Error("ValueError: " + where + ": the program of jump_effect answers " + String(um_plan_header(effect, UH_OUTN)) + " values for "
                    + String(d) + " components and the " + String(channels) + " rates of jump_rate: it has one for each pair, a row a component")
    var words = List[Int](length=JP_LEN, fill=0)
    words[JP_COUNT] = channels
    words[JP_RATE_SLOTS] = um_plan_header(rate, UH_SLOTS)
    words[JP_EFFECT_SLOTS] = um_plan_header(effect, UH_SLOTS)
    work = program_work(rate) + program_work(effect)
    words[JP_RATE] = len(c)
    stepper_plan(c, rate, own_rate.wide)
    words[JP_EFFECT] = len(c)
    stepper_plan(c, effect, own_effect.wide)
    p.extend(words^)
    return channels


def _admit[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, pulls: Bool = False) raises -> _Admitted[W]:
    """sdeint's arguments, which sdeint_vjp (`pulls`) shares."""
    if a[unsafe_offset=_A_Y0] == 0 or a[unsafe_offset=_A_TS] == 0:
        raise Error("TypeError: " + where + ": y0 and ts are required")
    var shape = opt_shape(q, _A_Y0)
    if len(shape) != 1 and len(shape) != 2:
        raise Error("ValueError: " + where + ": y0 must be one state, (d,), or a batch of them, (paths, d), got shape " + f5_shape_text(shape))
    var batch = len(shape) == 2
    var paths = shape[0] if batch else 1
    var d = shape[len(shape) - 1]
    if paths < 1 or d < 1 or paths > _MOST_PATHS:
        raise Error("ValueError: " + where + ": y0 is empty, or holds more than 2147483647 paths")
    var ts_shape = opt_shape(q, _A_TS)
    if len(ts_shape) != 1 or ts_shape[0] < 2:
        raise Error("ValueError: " + where + ": ts must hold two times or more, the first that of y0, got shape " + f5_shape_text(ts_shape))
    var nt = ts_shape[0]
    var ts = f5_floats(a[unsafe_offset=_A_TS])
    for j in range(1, nt):  # admission: the times
        if not (ts[unsafe_offset=j] > ts[unsafe_offset=j - 1]):
            raise Error("ValueError: " + where + ": the times of ts must increase strictly")
    var clock = _span[W](ts[unsafe_offset=0], ts[unsafe_offset=nt - 1], "the ends of ts", where)
    var noise = q[unsafe_offset=_I_NOISE]
    var ito = q[unsafe_offset=_I_TYPE] != 0
    var method = _method(q, noise, ito, where)
    var adaptive = q[unsafe_offset=_I_ADAPTIVE] != 0
    var order = _twice_order(method, noise)
    if adaptive and order < 2:
        raise Error("ValueError: " + where + ": adaptive=True needs a method of strong order 1 or more: with steps chosen along the path, "
                    + "method='" + _method_name(method) + "' for noise_type '" + _noise_name(noise)
                    + "' can converge to another equation's solution; use "
                    + ("a fixed dt" if noise == NOISE_GENERAL else "'milstein'"))
    _positive(f[unsafe_offset=0], "dt", where)
    if adaptive:
        _positive(f[unsafe_offset=3], "dt_min", where)
        if not (f[unsafe_offset=1] >= 0.0) or not (f[unsafe_offset=2] >= 0.0) or not (f[unsafe_offset=1] + f[unsafe_offset=2] > 0.0):
            raise Error("ValueError: " + where + ": rtol and atol must be at least 0, and one of them above it")
    var levy = 0
    if method == SDE_MILSTEIN and noise == NOISE_GENERAL:
        levy = q[unsafe_offset=_I_LEVY] if q[unsafe_offset=_I_LEVY_GIVEN] != 0 else _LEVY_STEPS
        if levy < 1 or levy > _MOST_LEVY:
            raise Error("ValueError: " + where + ": levy_steps must be in [1, 4096], got " + String(levy))
    elif q[unsafe_offset=_I_LEVY_GIVEN] != 0:
        raise Error("ValueError: " + where + ": levy_steps belongs to method='milstein' with noise_type='general'")
    if q[unsafe_offset=_I_F] == 0 or q[unsafe_offset=_I_G] == 0:
        raise Error("TypeError: " + where + ": give f and g, each a mojolearn.optimize.UserObjective over a saved mojolearn.ops program "
                    + "of t and y: the drift and the diffusion")
    var k = f5_count(opt_shape(q, _A_ARGS)) if a[unsafe_offset=_A_ARGS] != 0 else 0
    var given_y0 = StepperGiven[W](a[unsafe_offset=_A_Y0], paths * d, q[unsafe_offset=_I_DTYPE + _A_Y0])
    var given_args = StepperGiven[W](a[unsafe_offset=_A_ARGS], k, q[unsafe_offset=_I_DTYPE + _A_ARGS])
    var asked = AskedSteps()
    var own_f = GivenProgram(q[unsafe_offset=_I_F])
    var own_g = GivenProgram(q[unsafe_offset=_I_G])
    if own_f.asks() or own_g.asks():
        # lane w1253: once a call. Where one of the two calls the library both are replayed (sde/asked_run.mojo), given
        # args there: args lent on the device are read where they lie
        if W != DType.float32:
            raise Error("ValueError: " + where + ": a program of this call calls functions of the library, which is run in float32: leave "
                        + "dtype to its default")
        asked.on = True
        asked.where = where.copy()
        if k > 0 and on_device(q[unsafe_offset=_I_DTYPE + _A_ARGS]):
            asked.args_there = given_args.address
        elif k > 0:
            asked.args.extend(Span(unsafe_ptr=f5_singles(given_args.address), length=k))
    var drift = _program(asked, STEP_ASK_FUN, own_f, "f", d, k, where)
    if um_plan_header(drift, UH_OUTN) != d:
        raise Error("ValueError: " + where + ": the program of f answers " + String(um_plan_header(drift, UH_OUTN))
                    + " values; the drift has the " + String(d) + " of a state")
    var spread = _program(asked, STEP_ASK_SPREAD, own_g, "g", d, k, where)
    var answered = um_plan_header(spread, UH_OUTN)
    var diagonal = noise == NOISE_DIAGONAL
    var m = d
    if diagonal or noise == NOISE_SCALAR:
        if answered != d:
            raise Error("ValueError: " + where + ": the program of g answers " + String(answered) + " values; " + _noise_name(noise)
                        + " noise has one for each of the " + String(d) + " components of a state")
        if not diagonal:
            m = 1
    else:
        if answered % d != 0:
            raise Error("ValueError: " + where + ": the program of g answers " + String(answered) + " values; " + _noise_name(noise)
                        + " noise has d * m of them, a row for each of the " + String(d) + " components of a state")
        m = answered // d
    if noise == NOISE_ADDITIVE and _reads_state(spread, d):
        raise Error("ValueError: " + where + ": noise_type='additive' is for a g that does not depend on y, and its program reads y")
    if asked.on:
        if noise == NOISE_ADDITIVE:
            if not sde_additive(asked, given_y0.address, on_device(q[unsafe_offset=_I_DTYPE + _A_Y0]), d, Float32(ts[unsafe_offset=0])):
                raise Error("ValueError: " + where + ": noise_type='additive' is for a g that does not depend on y, and its program, which "
                            + "calls functions of the library, answers other values at another state")
        elif method == SDE_MILSTEIN:
            asked.sloped = STEP_ASK_SPREAD  # (the derivative of g along g: g's pulls at the step's start)
        if pulls:  # lane w1265: the backward pass asks pulls, whose points hold args too (optimize/asked_stepper.mojo)
            asked.whole_points(STEP_ASK_FUN, k)
            asked.whole_points(STEP_ASK_SPREAD, k)
    if W == DType.uint64 and m > BM_MOST_CHANNELS_WIDE:
        raise Error("ValueError: " + where + ": dtype='float64' serves at most 32768 channels of noise, got " + String(m))
    # the words
    var table = sde_table[W](method, noise == NOISE_ADDITIVE)
    var p = List[Int](length=SP_HEAD, fill=0)
    var c = clock.head()
    c[PC_RTOL] = oword[W](f[unsafe_offset=1])
    c[PC_ATOL] = oword[W](f[unsafe_offset=2])
    c[PC_POWER] = oword[W](-2.0 / Float64(order + 1))
    p[SP_D] = d
    p[SP_M] = m
    p[SP_K] = k
    p[SP_DIAGONAL] = 1 if diagonal else 0
    p[SP_ITO] = 1 if ito else 0
    p[SP_STAGES] = table.stages
    p[SP_TAB] = len(c)
    c.extend(table.words.copy())
    p[SP_MILSTEIN] = 1 if method == SDE_MILSTEIN and noise != NOISE_ADDITIVE else 0  # (additive: the derivative is 0)
    p[SP_AREAS] = 0 if method != SDE_SRK else (1 if noise == NOISE_ADDITIVE else 2)  # (SRA1 reads U alone)
    p[SP_LEVY] = levy
    p[SP_F_SLOTS] = um_plan_header(drift, UH_SLOTS)
    p[SP_G_SLOTS] = um_plan_header(spread, UH_SLOTS)
    if asked.on:  # (one scratch for both, whose tape has their answers; the tapes' place is set a round)
        p[SP_ASK_ROOM] = asked.room()
        p[SP_ASK_POINT] = asked.point_words() if pulls else 1 + d
        p[SP_ASK_WIDE] = 1 + d + (k if pulls else 0)
        p[SP_F_SLOTS] = step_scratch_words(p[SP_ASK_POINT], p[SP_ASK_ROOM], 0)
    var drift_work = program_work(drift)
    var spread_work = program_work(spread)
    p[SP_F] = len(c)
    stepper_plan(c, drift, own_f.wide)
    p[SP_G] = len(c)
    stepper_plan(c, spread, own_g.wide)
    p[SP_BRIDGE] = len(c)
    c.extend(bm_table(oword[W](clock.span)))
    _seed_words(q, where, p)
    p[SP_ADAPT] = 1 if adaptive else 0
    p[SP_NT] = nt
    p[SP_LAUNCH] = SD_LAUNCH
    p[SP_PATHS] = paths
    var ticks = List[Int](capacity=nt)
    for j in range(nt):  # admission: the times
        ticks.append(bm_ticks[W]() if j == nt - 1 else clock.at(ts[unsafe_offset=j]))
        _add_ticks[W](p, ticks[j])
    var steps = 0
    var most_steps = min(bm_ticks[W](), 2147483647)
    var dt = f[unsafe_offset=0]
    for j in range(nt - 1):  # admission: the steps between two times
        var room = ticks[j + 1] - ticks[j]
        if room < 1:
            raise Error("ValueError: " + where + ": two times of ts are closer than " + _finest[W]())
        if adaptive:
            p.append(0)
            continue
        # (dt fits a whole number of times to 1e-9: a count is not raised by a decimal's rounding)
        var fits = (ts[unsafe_offset=j + 1] - ts[unsafe_offset=j]) / dt
        if not (fits <= Float64(most_steps)):
            if fits == fits and W == DType.uint64:
                raise Error("ValueError: " + where + ": dt makes more than 2147483647 steps of a path")
            raise Error("ValueError: " + where + ": dt is under " + _finest[W]())
        var count = max(Int(ceil(fits * (1.0 - 1e-9))), 1)
        if count > room:
            raise Error("ValueError: " + where + ": dt is under " + _finest[W]())
        p.append(count)
        steps += count
    if steps > 2147483647:
        raise Error("ValueError: " + where + ": dt makes more than 2147483647 steps of a path")
    var first_ticks = max(clock.count(dt), 2)
    _put_ticks[W](p, SP_FIRST, SP_FIRST_HIGH, first_ticks)
    _put_ticks[W](p, SP_LEAST, SP_LEAST_HIGH, max(clock.count(f[unsafe_offset=3]), 2) if adaptive else 1)
    var channels = 0
    var jump_work = 0
    if q[unsafe_offset=_I_JUMP_RATE] != 0 or q[unsafe_offset=_I_JUMP_EFFECT] != 0:  # (one test a call without jumps)
        if adaptive:
            raise Error("ValueError: " + where + ": a path with jumps takes the steps of dt: adaptive=True is for paths without them")
        if asked.on:
            raise Error("NotImplementedError: " + where + ": with jumps neither f nor g may call functions of the library: write them of "
                        + "mojolearn.ops' own operations")
        channels = _jumps(q, d, k, where, p, c, jump_work)
    # args last: where they lie on the device their place is behind the host's words
    var args_lent = k > 0 and on_device(q[unsafe_offset=_I_DTYPE + _A_ARGS])
    var args_there = args_lent and not asked.on
    p[SP_ARGS] = len(c)
    if k > 0 and not args_lent:
        c.extend(Span(unsafe_ptr=stepper_words[W](given_args.address), length=k))
    elif k > 0 and asked.on and pulls:
        comptime if W == DType.float32:
            asked.lay_args(rebind[List[Float32]](c), given_args.address, k)  # (the asks' points hold args: copied there where the block lies)
    # one path's operations: the stages' evaluations and their shares of the later states, Milstein's tangent sweeps (each about
    # two evaluations), and the splits of the path, two normals of about 50 each a channel
    var expected = steps if steps > 0 else 3 * max(bm_ticks[W]() // first_ticks, nt - 1)
    var splits = 2
    var each = BM_TICKS // max(expected, 1)  # (a float64 step too ends on one of these: sde/solve_body.mojo `_even`)
    while each > 1:  # small-loop(the levels under a step)
        each = each >> 1
        splits += 2
    var evaluations = table.stages * table.stages * answered
    evaluations += table.drifts * drift_work + (table.stages - table.drifts) * spread_work
    if p[SP_MILSTEIN] != 0:
        evaluations += 2 * spread_work * (1 if diagonal else m)
    var a_step = evaluations + 100 * splits * m * max(levy, 1)
    var work = expected * a_step
    if W == DType.uint64:
        p[SP_LAUNCH] = stepper_launch[W](SD_LAUNCH, a_step * (3 if adaptive or pulls else 1) + jump_work)  # (a step backward is some three)
    var y0_there = on_device(q[unsafe_offset=_I_DTYPE + _A_Y0])
    var call = SdeCallOf[W](p^, c^, given_y0.address, y0_there, given_args.address if args_there else 0)
    var admitted = _Admitted[W](call^, work, steps, adaptive, batch, y0_there or args_lent, given_y0^, given_args^)
    admitted.channels = channels
    admitted.work += expected * jump_work
    swap(admitted.asked, asked)
    return admitted^


def _run[W: DType, //](mut admitted: _Admitted[W], pulls: Bool) raises:
    """The call on this library's column. What y0 and args were converted to is `admitted`'s."""
    comptime if W == DType.float32:
        if admitted.asked.on:  # lane w1253: one test a call
            sde_run_asked(rebind[SdeCall](admitted.call), admitted.asked, admitted.work, pulls)
            return
    comptime if W == DType.uint64:  # (a solve without a gradient keeps no state: known here, asked in no step; one test a call)
        if not pulls:
            _run_by[False](admitted, False)
            return
    _run_by[True](admitted, pulls)


def _run_by[W: DType, //, KEEPS: Bool](mut admitted: _Admitted[W], pulls: Bool) raises:
    """`_run` on the host's column or the device's (sde/solve_body.mojo `sd_solve` has KEEPS)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        sde_run_host[KEEPS](admitted.call, admitted.work * (3 if pulls else 1), pulls)
    else:
        sde_run_device[KEEPS](admitted.call, pulls)


def _notices[W: DType, //](admitted: _Admitted[W], mut fields: List[ResultArray], where: String) raises:
    """What the caller is told of steps held at dt_min and of paths that stopped."""
    if not admitted.adaptive:
        return
    var held = 0
    var stopped = 0
    for path in range(admitted.call.p[SP_PATHS]):  # PACK: the paths' counts
        held += Int(admitted.call.floor[path])
        stopped += Int(admitted.call.failed[path])
    var texts = List[String]()
    if held > 0:
        texts.append(where + ": " + String(held) + " steps were taken at the shortest length, dt_min, though their error was above the tolerance")
    if stopped > 0:
        texts.append(where + ": " + String(stopped) + " paths are no longer finite at the shortest step: their later times are NaN")
    if len(texts) > 0:
        result_notices_append(fields, texts, List[Int](length=len(texts), fill=MEMBER_NOTICE_CATEGORY_USER))


def _jump_notices[W: DType, //](admitted: _Admitted[W],mut fields: List[ResultArray], where: String) raises:
    """What the caller is told of paths that met a rate no jump can have."""
    var stopped = 0
    for path in range(admitted.call.p[SP_PATHS]):  # PACK: the paths' ends
        stopped += Int(admitted.call.failed[path])
    if stopped > 0:
        var texts: List[String] = [where + ": " + String(stopped) + " paths met a jump_rate below 0 or not finite: their later times are NaN"]
        result_notices_append(fields, texts, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))


def _counts(name: String, counts: List[Int32], batch: Bool) raises -> ResultArray:
    """One whole number a path: (paths,), or a number for one state."""
    var shape = List[Int]()
    if batch:
        shape.append(len(counts))
    var field = f5_field(name, MEMBER_I32, shape, False)
    var dst = f5_words32(f5_addr(field))
    for k in range(len(counts)):  # PACK: the paths
        dst[unsafe_offset=k] = counts[k]
    return field^


def _every(q: F5IntPtr, where: String) raises -> Int:
    """checkpoint_every (lane w1224): 0 for None, else the caller's whole number, 1 at least."""
    if q[unsafe_offset=_I_EVERY_GIVEN] == 0:
        return 0
    if q[unsafe_offset=_I_EVERY] < 1:
        raise Error("ValueError: " + where + ": checkpoint_every must be >= 1, got " + String(q[unsafe_offset=_I_EVERY]))
    return q[unsafe_offset=_I_EVERY]


def _sdeint[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.sde.sdeint")
    _ = _every(q, where)  # (refused here as the gradient would refuse it; the solve itself keeps no state)
    var admitted = _admit[W](a, q, f, where)
    var shape = admitted.answer_shape()
    var fields = List[ResultArray]()
    var there = LentAnswers(admitted.lent)
    if admitted.lent:
        admitted.call.ys = there.make(String("ys"), stepper_dtype[W](), shape, stepper_bytes[W]() * f5_count(shape), 0)
        admitted.call.there = True
    else:
        fields.append(f5_field("ys", stepper_dtype[W](), shape, False))
        admitted.call.ys = f5_addr(fields[0])
    var jumped = List[Int32]()
    if admitted.channels > 0:
        jumped = List[Int32](length=admitted.call.p[SP_PATHS], fill=Int32(0))
        jump_run(admitted.call, jumped, admitted.work)
    else:
        _run(admitted, False)
    there.give_into(fields)
    if q[unsafe_offset=_I_FULL_OUTPUT] != 0:
        fields.append(_counts("steps", admitted.call.taken, admitted.batch))
        fields.append(_counts("rejected", admitted.call.rejected, admitted.batch))
        if admitted.channels > 0:
            fields.append(_counts("jumps", jumped, admitted.batch))
    if admitted.channels > 0:
        _jump_notices(admitted, fields, where)
    _notices(admitted, fields, where)
    f5_mint(fields^, result)


def _vjp[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """sdeint_vjp: the forward pass again with its states kept, then backward, both in the word W."""
    var where = String("mojolearn.sde.sdeint_vjp")
    var every = _every(q, where)
    var admitted = _admit[W](a, q, f, where, True)
    if a[unsafe_offset=_A_GIVEN] == 0:
        raise Error("TypeError: " + where + ": grad_ys is required")
    var shape = admitted.answer_shape()
    var given = opt_shape(q, _A_GIVEN)
    if not _same(given, shape):
        raise Error("ValueError: " + where + ": grad_ys has the shape of sdeint's answer, " + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    var k = admitted.call.p[SP_K]
    var paths = admitted.call.p[SP_PATHS]
    if admitted.adaptive:  # the steps are counted first: each keeps two states
        _run(admitted, False)
        var most = 0
        for path in range(paths):  # PACK: the paths' counts
            most = max(most, Int(admitted.call.taken[path]))
        admitted.call.p[SP_KEEP] = 2 * most + 1
    else:
        admitted.call.p[SP_KEEP] = admitted.steps + 1
    # THE KEPT STATES (lane w1224; sde/solve_body.mojo): the stride every solver's node has (autograd/solver_node.mojo
    # `solver_keep`): the caller's checkpoint_every, else every state, which makes none again
    admitted.call.p[SP_STRIDE] = solver_keep(admitted.call.p[SP_KEEP] - 1, every, SOLVER_DEFAULT_ALL)
    var given_ys = StepperGiven[W](a[unsafe_offset=_A_GIVEN], f5_count(shape), q[unsafe_offset=_I_DTYPE + _A_GIVEN])
    admitted.call.given = given_ys.address
    admitted.call.given_there = on_device(q[unsafe_offset=_I_DTYPE + _A_GIVEN])
    var lent = admitted.lent or admitted.call.given_there
    var y0_shape = opt_shape(q, _A_Y0)
    var args_shape = List[Int]()  # a row a path, in args' own shape
    if admitted.batch:
        args_shape.append(paths)
    args_shape.append(k)
    var fields = List[ResultArray]()
    var there = LentAnswers(lent)
    if lent:
        admitted.call.y0_bar = there.make(String("grad_y0"), stepper_dtype[W](), y0_shape, stepper_bytes[W]() * f5_count(y0_shape), 0)
        if k > 0:
            admitted.call.args_bar = there.make(String("grad_args"), stepper_dtype[W](), args_shape, stepper_bytes[W]() * paths * k, 0)
        admitted.call.there = True
    else:
        fields.append(f5_field("grad_y0", stepper_dtype[W](), y0_shape, False))
        admitted.call.y0_bar = f5_addr(fields[0])
        if k > 0:
            fields.append(f5_field("grad_args", stepper_dtype[W](), args_shape, False))
            admitted.call.args_bar = f5_addr(fields[1])
    _run(admitted, True)
    _ = given_ys^  # (what the launches read: `_run` has waited for them)
    there.give_into(fields)
    _notices(admitted, fields, where)
    f5_mint(fields^, result)


def _brownian[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """brownian_interval: W(tb) - W(ta), and the integral of W - W(ta) from ta to tb."""
    var where = String("mojolearn.sde.brownian_interval")
    if a[unsafe_offset=_A_TA] == 0 or a[unsafe_offset=_A_TB] == 0:
        raise Error("TypeError: " + where + ": ta and tb are required")
    var clock = _span[W](f[unsafe_offset=4], f[unsafe_offset=5], "t0 and t1", where)
    var shape = opt_shape(q, _A_TA)
    var other = opt_shape(q, _A_TB)
    if len(shape) > 1 or not _same(shape, other):
        raise Error("ValueError: " + where + ": ta and tb must be two times or two 1-dimensional arrays of one length, got shapes "
                    + f5_shape_text(shape) + " and " + f5_shape_text(other))
    var asked = f5_count(shape)
    var paths = q[unsafe_offset=_I_PATHS]
    var m = q[unsafe_offset=_I_M]
    if asked < 1 or paths < 1 or paths > _MOST_PATHS or m < 1 or m > 16777216:
        raise Error("ValueError: " + where + ": ta, n_paths and m must each hold or be at least 1")
    if W == DType.uint64 and m > BM_MOST_CHANNELS_WIDE:
        raise Error("ValueError: " + where + ": dtype='float64' serves at most 32768 channels, got " + String(m))
    var p = List[Int](length=SP_HEAD, fill=0)
    var c = clock.head()
    p[SP_M] = m
    p[SP_PATHS] = paths
    p[SP_D] = m
    p[SP_NT] = asked
    p[SP_BRIDGE] = len(c)
    c.extend(bm_table(oword[W](clock.span)))
    _seed_words(q, where, p)
    var ticks = List[Int](capacity=2 * asked)
    var ends: List[Int] = [_A_TA, _A_TB]
    for e in range(2):  # small-loop(the starts, then the ends)
        var src = f5_floats(a[unsafe_offset=ends[e]])
        for k in range(asked):  # admission: the times
            var t = src[unsafe_offset=k]
            if not (t >= clock.t0 and t <= f[unsafe_offset=5]):
                raise Error("ValueError: " + where + ": the times of ta and tb must lie in [t0, t1]")
            ticks.append(clock.at(t))
            _add_ticks[W](p, ticks[len(ticks) - 1])
    for k in range(asked):  # admission: the intervals
        if ticks[k] > ticks[asked + k]:
            raise Error("ValueError: " + where + ": ta must not be after tb")
    var out_shape = shape.copy()
    out_shape.append(paths)
    out_shape.append(m)
    var fields = List[ResultArray]()
    var call = SdeCallOf[W](p^, c^, 0, False, 0)
    comptime DTYPE = stepper_dtype[W]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        fields.append(f5_field("W", DTYPE, out_shape, False))
        fields.append(f5_field("U", DTYPE, out_shape, False))
        bm_run_host(call, f5_addr(fields[0]), f5_addr(fields[1]))
    else:
        # a session on a device keeps the paths where they are made (the schema's device_answers: core/function_call.mojo
        # FUNCTION_KEEPS_THERE writes the int; a standalone caller never does). The times are numbers of the call, read above
        var keeps = q[unsafe_offset=_I_ANSWERS] != 0
        var there = LentAnswers(keeps)
        var w_at = 0
        var u_at = 0
        if keeps:
            w_at = there.make(String("W"), DTYPE, out_shape, stepper_bytes[W]() * f5_count(out_shape), 0)
            u_at = there.make(String("U"), DTYPE, out_shape, stepper_bytes[W]() * f5_count(out_shape), 0)
        else:
            fields.append(f5_field("W", DTYPE, out_shape, False))
            fields.append(f5_field("U", DTYPE, out_shape, False))
            w_at = f5_addr(fields[0])
            u_at = f5_addr(fields[1])
        bm_run_device(call, w_at, u_at, keeps)
        there.give_into(fields)
    f5_mint(fields^, result)


def sde_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.sde.functions.v1" (module note)."""
    try:
        if na != SDE_FN_ADDRESSES or np != SDE_FN_INTS or nf != SDE_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn sde entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        var wide = q[unsafe_offset=_I_WORD] == STEPPER_FLOAT64
        if operation == SDE_FN_SDEINT:
            if wide:
                _sdeint[DType.uint64](a, q, f, result)
            else:
                _sdeint[DType.float32](a, q, f, result)
        elif operation == SDE_FN_VJP:
            if wide:
                _vjp[DType.uint64](a, q, f, result)
            else:
                _vjp[DType.float32](a, q, f, result)
        elif operation == SDE_FN_BROWNIAN:
            if wide:
                _brownian[DType.uint64](a, q, f, result)
            else:
                _brownian[DType.float32](a, q, f, result)
        else:
            raise Error("RuntimeError: mojolearn sde entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
