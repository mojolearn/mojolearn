# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHAT A SAMPLER IS GIVEN: a distribution of this library as the law it holds (core/dist_law_words.mojo), or the caller's own density,
its derivative and its distribution function, each a saved program of x and then args' numbers (a mojolearn.optimize.UserObjective).
`Density` answers either at many points at once, on this library's column: the setup asks for the values on the host (`values`), a
rejection's rounds leave points and values where they lie (`ask`).

  a law       core/dist_law_run.mojo's steps, run by the column's companion (the laws' own unit: no law is compiled here)
  a program   sampling/body.mojo S_PROGRAM, in 64-bit words, an item a point

THE DERIVATIVE OF A LAW'S DENSITY is a central difference of it over 2^-17 of the point's size: an error of about 1e-10 of it, which moves
a hat's tangent by as much and no accepted draw, since a draw is judged by the density itself.

CARE: once per call and per round; nothing per point on the host but the setup's own tables. No state outside the call."""
from autograd.program_literals import ProgramLiterals
from core.d64_words import D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO
from core.device_write import DEVICE_ARRAY_BIT
from core.member_dtypes import MEMBER_F64
from core.dist_law_cell_words import DLC_EXP
from core.dist_law_make import base_law
from core.dist_law_run import GIVEN_LOWER, LawRun, Spread, law_density, law_quantile, law_tails
from core.dist_law_words import DL_HEAD, CW_S1, DLO_AFFINE, Law, law_parse
from core.fn_entry_kit import FN_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall
from core.session_context import sequence_ctx
from core.special_tails_entry import cont_shape_count
from core.step_run import StepInts, StepRun
from max.gpu.host import DeviceContext
from optimize.fn_shared import opt_objective_plan_wide
from sampling.body import SamplingBody
from sampling.real import Real, larger, real
from sampling.words import S_PROGRAM, S_TANGENTS
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime ON_DEVICE = not MEMBER_ROUTE_COLUMN_HOST
comptime Run = StepRun[SamplingBody, ON_DEVICE]
#: The dtype word of a run's own float64 words for LawRun.array (core/dist_law_run.mojo): on the device where the run is.
comptime _RUN_WORD = (MEMBER_F64 | DEVICE_ARRAY_BIT) if ON_DEVICE else MEMBER_F64

#: what is asked of a density
comptime ASK_PDF = 0
comptime ASK_DPDF = 1
comptime ASK_CDF = 2
comptime _PROGRAMS = 3

#: the words of a program's evaluations held at once (32 MiB)
comptime _HELD = 1 << 22


def run_of(var ints: List[Int32], int_room: Int, var words: List[UInt64], room: Int) raises -> Run:
    """A run on this library's column, on a device the session's own queue."""
    var ctx = List[DeviceContext]()
    comptime if ON_DEVICE:
        ctx.append(sequence_ctx())
    if len(ints) == 0:  # (an upload of nothing is none)
        ints.append(Int32(0))
    if len(words) == 0:
        words.append(UInt64(0))
    return Run(ctx^, ints^, int_room, words^, room)


def place_of(mut run: Run, at: Int) raises -> Int:
    """The address of 64-bit word `at` of a run, on its column; the run outlives its use."""
    comptime if ON_DEVICE:
        return Int(run.on_u[0].unsafe_ptr()) + 8 * at
    else:
        return Int(run.u.unsafe_ptr()) + 8 * at


struct _Program(Copyable, Movable):
    """A lowered program: its 64-bit words and the words one evaluation holds; none where it was not given."""
    var words: List[UInt64]
    var slots: Int

    def __init__(out self):
        self.words = List[UInt64]()
        self.slots = 0


def _lowered(handle: Int, name: String, numbers: Int, where: String) raises -> _Program:
    var made = _Program()
    if handle == 0:
        return made^
    var wide = ProgramLiterals()
    var plan = opt_objective_plan_wide(handle, where, name + " must be a mojolearn.optimize.UserObjective over a saved mojolearn.ops program", wide)
    if um_plan_header(plan, UH_D) != 1 + numbers:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(um_plan_header(plan, UH_D))
                    + " numbers; x and args' are " + String(1 + numbers))
    if um_plan_header(plan, UH_OUTN) != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(um_plan_header(plan, UH_OUTN))
                    + " values; it must answer one")
    made.slots = um_plan_header(plan, UH_SLOTS)
    made.words = um_widen_plan(plan, wide)
    return made^


struct Density(Movable):
    var where: String
    var law: List[UInt64]        # a law's words; empty: programs
    var compute: List[NativeDescriptorCall]  # the column's companion of the laws
    var programs: List[_Program]  # by ASK_*
    var args: List[UInt64]
    #: where `put` left the law, the programs and args in a run's words, and the room behind them
    var law_at: Int
    var program_at: List[Int]
    var args_at: Int

    def __init__(out self, where: String):
        self.where = where
        self.law = List[UInt64]()
        self.compute = List[NativeDescriptorCall]()
        self.programs = List[_Program]()
        self.args = List[UInt64]()
        self.law_at = 0
        self.program_at = List[Int]()
        self.args_at = 0

    def of_law(mut self, var words: List[UInt64], compute: NativeDescriptorCall) raises:
        """A distribution with numbers for its parameters; args take the place of its shape parameters."""
        var shape = List[Int]()
        var law = law_parse(self.where, words, shape^, 1)
        self.compute.append(compute)
        if len(self.args) > 0:
            if len(law.parts) != 1 or law.parts[0].is_table() or len(law.parts[0].ops) != 0:
                raise Error("ValueError: " + self.where + ": args are the shape parameters of a distribution by name, with no shift, "
                            + "scale or transformation (stats.make_distribution('gamma', 2)): use loc and scale")
            var count = cont_shape_count(law.parts[0].base)
            if len(self.args) != count:
                raise Error("ValueError: " + self.where + ": args holds " + String(len(self.args)) + " numbers; dist has "
                            + String(count) + " shape parameters")
            words = self.shaped(words, self.args)
        self.law = words^

    def shaped(self, words: List[UInt64], shapes: List[UInt64]) raises -> List[UInt64]:
        """The law of `words`, a base law untransformed, at other shape parameters: its support and corners made again."""
        var none = List[Int]()
        var law = law_parse(self.where, words, none.copy(), 1)
        ref part = law.parts[0]
        var run = LawRun()
        var places = List[Int]()
        for k in range(4 if part.fourth() else 3):  # small-loop(the shape parameters)
            var held = words[DL_HEAD + CW_S1 + k] if k < 3 else words[part.load_word()]
            places.append(run.constant(shapes[k] if k < len(shapes) else held, 1))
        var made = base_law(run, part.base, places, none)
        var answer = List[UInt64](length=made.words, fill=UInt64(0))
        run.answer_into(made.place, answer)
        run.run(self.compute[0])
        return answer^

    def of_programs(mut self, pdf: Int, dpdf: Int, cdf: Int) raises:
        """The caller's programs by their UserObjectives' handles, 0: not given."""
        self.programs.append(_lowered(pdf, "pdf", len(self.args), self.where))
        self.programs.append(_lowered(dpdf, "dpdf", len(self.args), self.where))
        self.programs.append(_lowered(cdf, "cdf", len(self.args), self.where))

    def standard(mut self) raises -> List[UInt64]:
        """The shift and the scale of a named law that holds those and nothing else (stats.gamma(2, loc=1, scale=3)), which is the
        law without them from here on, its support made again; else 0 and 1, the law as it is."""
        var made: List[UInt64] = [D64_ZERO, D64_ONE]
        if not self.is_law():
            return made^
        var law = self._parsed()
        if len(law.parts) != 1 or law.parts[0].is_table() or len(law.parts[0].ops) != 1 or law.parts[0].ops[0] != DLO_AFFINE:
            return made^
        var at = law.parts[0].op_word(0)
        var scale = Real(self.law[at + 2])
        if not (Real(self.law[at + 1]).finite() and scale.finite() and scale > real(0.0)):
            return made^
        made = [self.law[at + 1], scale.w]
        var own = self.law.copy()
        self.law = self.shaped(own, List[UInt64]())
        return made^

    def is_law(self) -> Bool:
        return len(self.law) > 0

    def has(self, what: Int) -> Bool:
        return self.is_law() or self.programs[what].slots > 0

    def need(self, what: Int, why: String) raises:
        if not self.has(what):
            var names: List[String] = ["pdf", "dpdf", "cdf"]
            raise Error("ValueError: " + self.where + ": " + names[what] + " is required " + why
                        + ": a mojolearn.optimize.UserObjective over a saved mojolearn.ops program, or give dist, a distribution of mojolearn.stats")

    def support(self) raises -> List[Real]:
        """The law's own ends; minus and plus infinity of a program."""
        if not self.is_law():
            return [Real(D64_NEG_INF), Real(D64_INF)]
        var law = self._parsed()
        var low = Real(D64_INF)
        var high = Real(D64_NEG_INF)
        for k in range(len(law.parts)):  # small-loop(a mixture's components)
            var at = law.parts[k].corner_word()
            var a = Real(self.law[at])
            var b = Real(self.law[at + 1])
            low = a if a < low else low
            high = b if b > high else high
        return [low, high]

    def corners(self) raises -> List[Real]:
        """The places inside a law's support where its density jumps or turns."""
        var made = List[Real]()
        if self.is_law():
            var law = self._parsed()
            for k in range(len(law.parts)):  # small-loop(a mixture's components)
                for c in range(law.parts[k].corners):  # small-loop(its corners)
                    made.append(Real(self.law[law.parts[k].corner_word() + c]))
        return made^

    def discrete(self) raises -> Bool:
        return self.is_law() and self._parsed().discrete()

    def _parsed(self) raises -> Law:
        var shape = List[Int]()
        return law_parse(self.where, self.law, shape^, 1)

    # ---------------------------------------------------------------- in a run

    def put(mut self, mut words: List[UInt64], what: Int):
        """What `ask` of `what` reads, behind a run's other words."""
        self.args_at = len(words)
        words.extend(self.args.copy())
        self.law_at = len(words)
        words.extend(self.law.copy())
        self.program_at = List[Int](length=_PROGRAMS, fill=len(words))
        if len(self.programs) > 0:  # (a list of probabilities has neither)
            words.extend(self.programs[what].words.copy())

    def scratch(self, what: Int, count: Int, sweeps: Int = 1) -> Int:
        """The words `ask` of `what` at `count` points needs for itself (`sweeps` 2: with derivatives)."""
        if self.is_law() or len(self.programs) == 0:
            return 0
        var each = self.programs[what].slots * sweeps
        return each * self.together(what, count, sweeps)

    def together(self, what: Int, count: Int, sweeps: Int = 1) -> Int:
        return max(min(count, _HELD // max(self.programs[what].slots * sweeps, 1)), 1)

    def ask(self, mut run: Run, what: Int, x: Int, count: Int, y: Int, scratch: Int) raises:
        """The values at the `count` words from `x` into those from `y`."""
        if count < 1:
            return
        if not self.is_law():
            ref program = self.programs[what]
            var together = self.together(what, count)
            var first = 0
            while first < count:  # driver-loop: over the parts whose scratch is held (one unless they are many)
                var now = min(together, count - first)
                run.run[S_PROGRAM](now, now * 8 * program.slots, StepInts(
                    a0=x + first, a1=y + first, a2=self.program_at[what], a3=self.args_at, a4=len(self.args), a5=scratch,
                    a6=program.slots))
                first += now
            return
        var steps = LawRun()
        var law = self._parsed()
        law.place = steps.array(place_of(run, self.law_at), law.words, _RUN_WORD)
        var at = steps.array(place_of(run, x), count, _RUN_WORD)
        var size: List[Int] = [count]
        var over = Spread(1, size^)
        var answer: Int
        if what == ASK_CDF:
            answer = steps.copy_of(law_tails(steps, law, over, at, False).low, count)
        else:
            var d = law_density(steps, law, over, at)
            answer = steps.hold(count)
            steps.cell(DLC_EXP, count, d, answer)
        steps.answer(answer, place_of(run, y), count)
        comptime if ON_DEVICE:
            steps.out_word = FN_F64 | DEVICE_ARRAY_BIT
        steps.run(self.compute[0])

    def tangents(self, mut run: Run, x: Int, count: Int, y: Int, scratch: Int) raises:
        """The derivatives of the program pdf in args' numbers at `count` points, one behind another from `y`."""
        ref program = self.programs[ASK_PDF]
        var numbers = len(self.args)
        var together = self.together(ASK_PDF, count, 2)
        var first = 0
        while first < count:  # driver-loop: over the parts whose scratch is held (one unless they are many)
            var now = min(together, count - first)
            run.run[S_TANGENTS](now, now * 8 * program.slots * (1 + 2 * numbers), StepInts(
                a0=x + first, a1=y + first * numbers, a2=self.program_at[ASK_PDF], a3=self.args_at, a4=numbers, a5=scratch,
                a6=program.slots))
            first += now

    def replaced(self, mut run: Run) raises:
        """The law's words as they are now, in the place `put` gave them."""
        comptime if ON_DEVICE:
            var part = run.on_u[0].create_sub_buffer[DType.uint64](self.law_at, len(self.law))
            run.ctx[0].enqueue_copy(dst_buf=part, src_ptr=self.law.unsafe_ptr())
            run.ctx[0].synchronize()
            _ = part^
        else:
            for k in range(len(self.law)):  # small-loop(a law's words)
                run.u[self.law_at + k] = self.law[k]

    def quantiles_in(self, mut run: Run, p: Int, count: Int, x: Int) raises:
        """The law's own quantiles of the `count` probabilities from `p`, into the words from `x`."""
        var steps = LawRun()
        var law = self._parsed()
        law.place = steps.array(place_of(run, self.law_at), law.words, _RUN_WORD)
        var at = steps.array(place_of(run, p), count, _RUN_WORD)
        var size: List[Int] = [count]
        var answer = law_quantile(steps, law, Spread(1, size^), at, GIVEN_LOWER)
        steps.answer(answer, place_of(run, x), count)
        comptime if ON_DEVICE:
            steps.out_word = FN_F64 | DEVICE_ARRAY_BIT
        steps.run(self.compute[0])

    # ---------------------------------------------------------------- for a setup

    def values(mut self, what: Int, points: List[Real]) raises -> List[Real]:
        """The values at a setup's points, all at once."""
        var n = len(points)
        var made = List[Real](capacity=n)
        if n == 0:
            return made^
        var words = List[UInt64](capacity=n)
        for k in range(n):  # driver-loop: over a setup's points
            words.append(points[k].w)
        self.put(words, what)
        var y = len(words)
        var run = run_of(List[Int32](), 1, words^, y + n + self.scratch(what, n))
        self.ask(run, what, 0, n, y, y + n)
        var got = run.words(y, n)
        for k in range(n):  # driver-loop: over a setup's points
            made.append(Real(got[k]))
        return made^

    def slopes(mut self, points: List[Real], low: Real, high: Real) raises -> List[Real]:
        """The density's derivative at a setup's points: the caller's dpdf, or a law's difference (module note) inside the domain."""
        if not self.is_law():
            return self.values(ASK_DPDF, points)
        var n = len(points)
        var both = List[Real](capacity=2 * n)
        for side in range(2):  # small-loop(below, above)
            for k in range(n):  # driver-loop: over a setup's points
                var h = larger(points[k].size(), real(1.0)) * real(7.62939453125e-06)
                var x = points[k] - h if side == 0 else points[k] + h
                x = low if x < low else x
                both.append(high if x > high else x)
        var f = self.values(ASK_PDF, both)
        var made = List[Real](capacity=n)
        for k in range(n):  # driver-loop: over a setup's points
            made.append((f[n + k] - f[k]) / (both[n + k] - both[k]))
        return made^

    def middle(self) raises -> Real:
        """A law's median."""
        var half: List[Real] = [Real(D64_HALF)]
        return self.quantiles(half)[0]

    def quantiles(self, p: List[Real]) raises -> List[Real]:
        """A law's own quantiles (evaluate_error's reference)."""
        var given = List[UInt64](capacity=len(p))
        for k in range(len(p)):  # driver-loop: over a setup's points
            given.append(p[k].w)
        var steps = LawRun()
        var law = self._parsed()
        law.place = steps.array_of(self.law)
        var at = steps.array_of(given)
        var size: List[Int] = [len(p)]
        var x = law_quantile(steps, law, Spread(1, size^), at, GIVEN_LOWER)
        var answer = List[UInt64](length=len(p), fill=UInt64(0))
        steps.answer_into(x, answer)
        steps.run(self.compute[0])
        _ = len(given)
        var made = List[Real](capacity=len(p))
        for k in range(len(p)):  # driver-loop: over a setup's points
            made.append(Real(answer[k]))
        return made^
