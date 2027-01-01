# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FUNCTION OF ONE VARIABLE WHOSE PROGRAM CALLS THE LIBRARY (lane w1253, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): `AskedOne`, an `OptSlopeFn` (optimize/root_body.mojo) as optimize/one_device.mojo `OneFn` is, which the scalar
finders' bodies take where they take a host program or a device one.

NO RUN-AGAIN. The chain of points of a search over one number runs on the host on every column (optimize/scalar_fn_entry.mojo
WHERE THEY RUN), so an evaluation is a replay where the point is chosen: N evaluations are N replays, nothing is asked twice.
The program's own work runs where its session runs, on words that stay there: the point's one word goes up (queued, no wait)
and the values of the call's programs (each with its slope) come back behind one wait, as `OneFn` has it; the args go up once.

A REPLAY THAT FAILS. `at` and `eval` cannot raise (the bodies run in kernels too): the first refusal's words are kept, every
later evaluation answers NaN without a call, which ends the search, and `finish` raises those words.

CARE: once a call: the sessions, the words. Once an evaluation: one call of the library a program. State: none beyond the
sessions this value owns. UNSAFE MEMORY OPERATIONS: none of its own."""
from std.memory import ArcPointer
from checks.numerics import _nd_nan
from optimize.asked_programs import AskedProgram, AskedRuns, LentWords
from optimize.linalg_body import PF
from optimize.root_body import OptSlopeFn

# ---- the words: the point, each program's value and its slope (two words a program, three programs at most), the
# gradient's seed, then args
comptime _POINT = 0
comptime _VALUES = 1
comptime _SEED = 7
comptime _ARGS = 8


def _one_program(handle: Int, name: String, where: String, args: Int) raises -> String:
    """The path of a program of one variable, `args` numbers behind it, that answers one value; refused else."""
    var program = AskedProgram(handle, name, where)
    if program.inputs[0] != 1 or program.words() - args != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + String(program.words()) + " numbers, "
                    + String(program.inputs[0]) + " of them in its first input, and args holds " + String(args)
                    + "; a function of one variable takes one, then args")
    if program.outputs != 1:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(program.outputs)
                    + " values; it must answer one")
    return program.path.copy()


struct AskedOne(Movable, OptSlopeFn):
    """The function of one variable, replayed (module note). `own`: its slope is the program's own gradient; `own2`: the
    second derivative is the gradient of the slope's program; `slope`, `second`: those programs' places (-1: none)."""

    var runs: AskedRuns
    var words: LentWords
    var own: Bool
    var own2: Bool
    var slope: Int
    var second: Int
    #: the first refusal's words, once there is one
    var refused: ArcPointer[List[String]]

    def __init__(out self, fun: Int, name: String, args: List[Float32], where: String, own: Bool = False, slope: Int = 0,
                 own2: Bool = False, second: Int = 0) raises:
        """`fun`, `slope`, `second`: the handles of the function, its slope's program and its second derivative's (0: none).
        Every program's inputs are checked before a session is opened. Once per call."""
        self.own = own
        self.own2 = own2
        self.slope = -1
        self.second = -1
        self.refused = ArcPointer(List[String]())
        var paths = List[String]()
        paths.append(_one_program(fun, name, where, len(args)))
        if slope != 0:
            self.slope = len(paths)
            paths.append(_one_program(slope, String("fprime"), where, len(args)))
        if second != 0:
            self.second = len(paths)
            paths.append(_one_program(second, String("fprime2"), where, len(args)))
        var first = List[Float32](length=_ARGS, fill=Float32(0))
        first[_SEED] = Float32(1)
        first.extend(args.copy())
        self.words = LentWords(first^)
        self.runs = AskedRuns()
        try:
            for k in range(len(paths)):  # small-loop(the call's programs: at most three)
                _ = self.runs.open(paths[k], where, 1)
        except problem:
            self.runs.close()
            raise problem^

    def _run(self, k: Int, slope: Bool) raises:
        """Program k at the point the words hold: its value and, with `slope`, its slope, into its own two words."""
        var at = _VALUES + 2 * k
        if slope:
            self.runs.value_grad(k, self.words.at(_POINT), self.words.at(_ARGS), self.words.at(at), self.words.at(at + 1),
                                 self.words.at(_SEED))
        else:
            self.runs.value(k, self.words.at(_POINT), self.words.at(_ARGS), self.words.at(at))

    def _point(self, t: Float32) raises:
        self.words.put(_POINT, t)

    def _at(self, t: Float32) raises -> Float32:
        self._point(t)
        self._run(0, False)
        return self.words.words(_VALUES, 1)[0]

    def _eval(self, t: Float32, dst: PF) raises:
        """`eval`'s answers; optimize/one_device.mojo `OneFn._eval` has the same places. Every program is replayed at the
        point, then their words are read together (a read, and a wait, a program before)."""
        self._point(t)
        self._run(0, self.own)
        if self.slope >= 0:
            self._run(self.slope, self.own2)
        if self.second >= 0:
            self._run(self.second, False)
        var got = self.words.words(_VALUES, 2 * (max(0, max(self.slope, self.second)) + 1))
        dst[unsafe_offset=0] = got[0]
        if self.own:
            dst[unsafe_offset=1] = got[1]
        if self.slope >= 0:
            dst[unsafe_offset=1] = got[2 * self.slope]
            if self.own2:
                dst[unsafe_offset=2] = got[2 * self.slope + 1]
        if self.second >= 0:
            dst[unsafe_offset=2] = got[2 * self.second]

    def at(self, t: Float32) -> Float32:
        """The function at t (`OptScalarFn`)."""
        if len(self.refused[]) == 0:
            try:
                return self._at(t)
            except problem:
                self.refused[].append(String(problem))
        return _nd_nan()

    def eval(self, t: Float32, dst: PF):
        """The function, its slope and (Halley's) its second derivative at t into dst (`OptSlopeFn`)."""
        if len(self.refused[]) == 0:
            try:
                self._eval(t, dst)
                return
            except problem:
                self.refused[].append(String(problem))
        dst[unsafe_offset=0] = _nd_nan()
        dst[unsafe_offset=1] = _nd_nan()
        dst[unsafe_offset=2] = _nd_nan()

    def finish(mut self) raises:
        """After the search: the sessions end, and the first refusal, if any, is raised in its own words."""
        try:
            if len(self.refused[]) == 0:
                self.runs.count_crossings()
        except problem:
            self.refused[].append(String(problem))
        self.runs.close()
        if len(self.refused[]) > 0:
            raise Error(self.refused[][0])
