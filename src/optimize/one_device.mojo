# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTION OF ONE VARIABLE WHOSE PROGRAM HOLDS AN ARRAY OF DATA, EVALUATED ON THE LIBRARY'S COLUMN (lane w996,
2026-12-28; AGENTS.md part 2 "a GPU request is never silently served on the CPU"). `OneFn` is an `OptSlopeFn`
(optimize/root_body.mojo), so the bodies of the searches over one number (optimize/scalar_body.mojo, root_body.mojo)
take it where they take a host program (optimize/open_root_body.mojo `OptProgramFn`, `OptProgramSlope`): the chain
of points, each chosen from the last, stays where it was, and each evaluation is the launches of
optimize/one_cells.mojo's units over the data: one word of the point up, a launch an instruction, a few words down.

WHICH PROGRAMS (`one_holds_data`): the ones the entries' notice named: more constant words than twice the
instructions (each instruction has at most two scalar operands, so more constants than that are data). The rule is
of the program's own words; it reads no size of the data and no timing.

THE SAME WORDS. A value is `um_forward_element` of every word of every instruction in the program's order, which
is `um_value`; a slope is `whole_tangent_cell` of them along the direction 1, which is `um_jacobian_product`: the
host program's own two (optimize/open_root_body.mojo).

A FAILED LAUNCH. `at` and `eval` cannot raise (the bodies run in kernels too): a launch that raises sets the
caller's `failed` word and answers NaN, which ends every search; the entry reads the word after the search and
raises (`one_check`).

UNSAFE MEMORY OPERATIONS: none of its own. The device words are the run's (optimize/search_run.mojo)."""
from checks.numerics import _nd_nan
from optimize.linalg_body import PF
from optimize.lsq_whole import whole_units
from optimize.one_cells import (
    ONE_LEN, ONE_MOST, ONE_OUT, ONE_X, OQ_HEAD, OQ_HELD, OQ_PLAN, OQ_SCR, OQ_TABLE, OQ_WORDS,
)
from optimize.root_body import OptSlopeFn
from optimize.search_cells import SU_ONE_LOAD, SU_ONE_OUT, SU_ONE_SEED, SU_ONE_TANGENT, SU_ONE_VALUE
from optimize.search_run import SearchRun
from usermodel.arith import word_int
from usermodel.lower import um_plan_header
from usermodel.words import UH_INST, UH_NCONST, UH_NINST, UH_SLOTS, UI_C, UI_OP, UI_R, UI_WORDS

comptime _U = MutPointer[Float32, MutUntrackedOrigin]


def one_holds_data(plan: List[Float32]) -> Bool:
    """Whether the program holds an array of data (module note). Two header reads."""
    return um_plan_header(plan, UH_NCONST) > 2 * um_plan_header(plan, UH_NINST)


def one_check(failed: List[Float32], where: String) raises:
    """After a search over a `OneFn`: raise when a launch of it failed (module note). One compare a call."""
    if failed[0] != Float32(0):
        raise Error("RuntimeError: " + where + ": the device refused a launch of the program's evaluation")


def _one_put(p: List[Float32], place: Int, mut a: List[Float32], mut q: List[Int32], mut steps: List[Int],
             mut at: List[Int], mut sizes: List[Int]):
    """Program `p` as the call's program `place`: its plan behind the block's, its words in `q` and its table behind
    them, its instructions' first units behind `steps` (optimize/one_cells.mojo's note). `sizes`: the state's words so
    far, the units so far, the most units of one instruction. Once per program and call."""
    var head = OQ_HEAD + place * OQ_WORDS
    q[head + OQ_PLAN] = Int32(len(a))
    q[head + OQ_SCR] = Int32(sizes[0])
    q[head + OQ_TABLE] = Int32(len(q))
    sizes[0] += 2 * um_plan_header(p, UH_SLOTS)
    at.append(len(steps))
    var first = um_plan_header(p, UH_INST)
    for k in range(um_plan_header(p, UH_NINST)):  # small-loop(the program's instructions)
        var w = first + k * UI_WORDS
        var units = whole_units(word_int(p[w + UI_OP]), word_int(p[w + UI_R]), word_int(p[w + UI_C]))
        steps.append(sizes[1])
        q.append(Int32(sizes[1]))
        sizes[1] += units
        sizes[2] = max(sizes[2], units)
    steps.append(sizes[1])
    q.append(Int32(sizes[1]))
    a.extend(Span(p))


struct OneFn[DEVICE: Bool](Movable, OptSlopeFn):
    """The programs of one call on the library's column (module note). `own`: the slope is the function's own;
    `own2`: the second derivative is the slope program's own; `slope`, `second`: the place of the slope's program and
    of the second derivative's among the call's (-1: none)."""

    var r: SearchRun[Self.DEVICE]
    #: every instruction's first unit, program after program, each program's end behind its last
    var steps: List[Int]
    #: where each program's begin in `steps`, and the end
    var begins: List[Int]
    var own: Bool
    var own2: Bool
    var slope: Int
    var second: Int
    var failed: _U

    def __init__(out self, plan: List[Float32], d: List[Float32], d2: List[Float32], own: Bool, has_slope: Bool,
                 own2: Bool, has2: Bool, failed: _U) raises:
        """`plan` the function's; `d` the slope's program (read when `has_slope` and not `own`); `d2` the second
        derivative's (read when `has2`). Once per call: the plans go up once."""
        var a = List[Float32]()
        var q = List[Int32](length=OQ_HEAD + ONE_MOST * OQ_WORDS, fill=Int32(0))
        var steps = List[Int]()
        var at = List[Int]()
        var sizes: List[Int] = [ONE_LEN, 0, 1]  # the state's words so far, the units so far, the most of one launch
        var slope = -1
        var second = -1
        _one_put(plan, 0, a, q, steps, at, sizes)
        var programs = 1
        if has_slope and not own:
            slope = programs
            _one_put(d, programs, a, q, steps, at, sizes)
            programs += 1
        if has2:
            second = programs
            _one_put(d2, programs, a, q, steps, at, sizes)
            programs += 1
        at.append(len(steps))
        q[OQ_HELD] = Int32(programs)
        self.r = SearchRun[Self.DEVICE](a^, q^, sizes[0], 1, sizes[2], 8)
        self.steps = steps^
        self.begins = at^
        self.own = own and has_slope
        self.own2 = own2
        self.slope = slope
        self.second = second
        self.failed = failed

    def _sweep[OP: Int](self, p: Int) raises:
        """Program p's instructions in their order, a launch each (the units of OP that are its words)."""
        for k in range(self.begins[p], self.begins[p + 1] - 1):  # driver-loop: over the program's instructions
            self.r.run[OP](self.steps[k + 1] - self.steps[k], 0, self.steps[k])

    def _value(self, p: Int, slope: Bool) raises:
        """Program p at the point the run holds: its value, and with `slope` its slope, into their two words."""
        self.r.run[SU_ONE_LOAD](1, 0, p)
        self._sweep[SU_ONE_VALUE](p)
        if slope:
            self.r.run[SU_ONE_SEED](1, 0, p)
            self._sweep[SU_ONE_TANGENT](p)
        self.r.run[SU_ONE_OUT](2 if slope else 1, 0, 2 * p)

    def _point(self, t: Float32) raises:
        self.r.write_one(ONE_X, t)  # (queued: an evaluation waits once, for its value; it waited for the point's copy too)

    def _at(self, t: Float32) raises -> Float32:
        self._point(t)
        self._value(0, False)
        return self.r.words(ONE_OUT, 1)[0]

    def _eval(self, t: Float32, dst: PF) raises:
        self._point(t)
        self._value(0, self.own)
        if self.slope >= 0:
            self._value(self.slope, self.own2)
        if self.second >= 0:
            self._value(self.second, False)
        var got = self.r.words(ONE_OUT, 2 * ONE_MOST)
        dst[unsafe_offset=0] = got[0]
        if self.own:
            dst[unsafe_offset=1] = got[1]
        elif self.slope >= 0:
            dst[unsafe_offset=1] = got[2 * self.slope]
            if self.own2:
                dst[unsafe_offset=2] = got[2 * self.slope + 1]
        if self.second >= 0:
            dst[unsafe_offset=2] = got[2 * self.second]

    def at(self, t: Float32) -> Float32:
        """The function at t (`OptScalarFn`)."""
        try:
            return self._at(t)
        except:
            self.failed[unsafe_offset=0] = Float32(1)
        return _nd_nan()

    def eval(self, t: Float32, dst: PF):
        """The function, its slope and (Halley's) its second derivative at t into dst (`OptSlopeFn`)."""
        try:
            self._eval(t, dst)
        except:
            self.failed[unsafe_offset=0] = Float32(1)
            dst[unsafe_offset=0] = _nd_nan()
            dst[unsafe_offset=1] = _nd_nan()
            dst[unsafe_offset=2] = _nd_nan()
