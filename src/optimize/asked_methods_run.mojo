# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize's BFGS, CG, Newton-CG, Powell, TNC, dogleg, trust-ncg, trust-krylov and trust-exact of an objective whose program
calls the library (lane w1254, 2026-12-31): the request optimize/minimize_methods_entry.mojo makes of the family table's
operation 5, solved in rounds (optimize/asked_search.mojo) by the same bodies, a problem a unit
(optimize/asked_cells.mojo `asked_method_unit`), and its answers put where the operation puts them.

CARE: once per public call but for the rounds. No state."""
from std.memory import unsafe_memcpy

from core.device_lent import device_view, publish_words
from core.fn_f5_shared import f5_singles
from core.member_dtypes import MEMBER_F32
from core.result_store import ResultArray
from optimize.asked_cells import AK_STATES, AM_BLOCK, AM_COUNT, AM_LEN, AM_START, AM_X0, AM_X0_STRIDE
from optimize.asked_run import AskedObjective
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.device import _opt_ctx, opt_floats32
from optimize.fn_shared import opt_put
from optimize.lent_parts import LentParts
from optimize.method_problem import opt_method_matrix_words, opt_method_saved, opt_method_scratch
from optimize.min_body import opt_min_scratch
from optimize.search_cells import SU_ASKED_METHOD, SU_ASKED_SIMPLEX
from optimize.search_request import block_put
from optimize.search_run import SearchRun
from optimize.usermodel_objective import OBJ_ASKED
from optimize.words import (
    MI_ITER, MI_LEN, MIN_BFGS, MIN_CG, MIN_DIFFERENCED, MIN_DOGLEG, MIN_KEPT, MIN_NELDER_MEAD, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC,
    MIN_TRUST_EXACT, MIN_TRUST_KRYLOV, MIN_TRUST_NCG, MW_BATCH, MW_LEN, MW_M, MW_METHOD, MW_N, MW_OBJECTIVE, MW_START, MW_SX0, XI_ITER,
    XI_LEN,
)
from usermodel.arith import word_int
from usermodel.asked import AS_KEPT, AS_POINT, AS_RESUMES


@fieldwise_init
struct AskedAnswers(Copyable, Movable):
    """Where the answers go: addresses of x, the gradient (0: not kept) and the matrix (0: the method has none); `there`:
    they are device words of the RESULT's own."""

    var x: Int
    var g: Int
    var matrix: Int
    var there: Bool


def asked_give[DEVICE: Bool](run: SearchRun[DEVICE], at: Int, count: Int, address: Int, there: Bool) raises:
    """`count` words of the run's answers from word `at` on, to `address`: copied where they lie (`there`; the next wait of
    the queue is the caller's), or brought to the host."""
    if there:
        comptime if DEVICE:
            var ctx = _opt_ctx()
            var source = run.s.held[0].create_sub_buffer[DType.float32](at, count)
            var place = device_view[DType.float32](ctx, address, count)
            ctx.enqueue_copy(dst_buf=place, src_buf=source)
            publish_words(ctx, address, count, MEMBER_F32)
            ctx.synchronize()
            _ = source^
            _ = place^
            return
    var words = run.words(at, count)
    unsafe_memcpy(dest=f5_singles(address), src=words.unsafe_ptr(), count=count)


struct KeptIterates(Movable):
    """options['return_all'] of a solve in rounds (lane w1264): the point after every iteration, which optimize/iterates_run.mojo gets of any
    other solve by running it again beside itself; here an evaluation is a replay, and nothing is run for it. A METHOD SAVES THE POINT AT THE
    BOUNDARY OF EVERY ITERATION (usermodel/asked.mojo THE SAVED ITERATION), and no run passes two of them: the first evaluation behind a
    new boundary is pending. So the saved step, read after each round of such a call, holds each iterate once. `on` False: not asked for."""

    var on: Bool
    var n: Int
    var word: Int    # which kept number is the iteration's count, and the count of the first
    var first: Int
    var at: Int      # where the iterate stands among the saved arrays
    var points: List[Float32]  # n words each, the start's first

    def __init__(out self):
        self.on = False
        self.n = 0
        self.word = 0
        self.first = 0
        self.at = 0
        self.points = List[Float32]()

    def __init__(out self, method: Int, var start: List[Float32]):
        """Of `method` from `start`, scipy's first iterate."""
        self.on = True
        self.n = len(start)
        self.points = start^
        # (the numbers each body keeps: optimize/min_methods_body.mojo, trust_body.mojo, min_body.mojo)
        self.word = 7
        self.first = 0
        self.at = 0
        if method == MIN_BFGS or method == MIN_CG:
            self.word = 6
        elif method == MIN_POWELL:
            self.word = 4
            self.at = self.n  # (where the iteration began: its lines move the point itself, and so does the line behind the last iteration's)
        elif method == MIN_NELDER_MEAD:
            self.word = 1
            self.first = 1    # (the first simplex counts as one; the best vertex is the first saved word on)

    def look[DEVICE: Bool](mut self, solve: AskedSolve[DEVICE]) raises:
        """After a round: the iterate of the saved step, where it is a new one. Its head is the one the round read (the replays
        write no head), so a round that made no iterate reads nothing more."""
        if word_int(solve.heads[AS_RESUMES]) == 0:
            return
        var iterate = word_int(solve.heads[AS_KEPT + self.word]) - self.first
        if len(self.points) >= (iterate + 1) * self.n:
            return
        var x = solve.run.words(Int(solve.q[AK_STATES]) + AS_POINT + 2 * self.n + self.at, self.n)
        while len(self.points) < (iterate + 1) * self.n:  # (once: each iteration has its boundary)
            self.points.extend(x.copy())

    def end(mut self, steps: Int, x: List[Float32]):
        """The solve took `steps` iterations and answered x, the last iterate."""
        while len(self.points) < (steps + 1) * self.n:  # (once at most: the last iteration has no boundary behind it)
            self.points.extend(x.copy())
        if steps > 0:
            for j in range(self.n):  # PACK: the last iterate
                self.points[steps * self.n + j] = x[j]

    def field(self, steps: Int) -> ResultArray:
        """allvecs, (steps + 1, n)."""
        var shape: List[Int] = [steps + 1, self.n]
        return opt_put("allvecs", self.points, 0, shape)


def _rounds[OP: Int, DEVICE: Bool](mut solve: AskedSolve[DEVICE], mut iterates: KeptIterates) raises:
    """The rounds of unit OP; the iterates read between them where they are kept."""
    if not iterates.on:
        solve.solve[OP]()
        return
    try:
        solve.begin()
        var more = True
        while more:  # driver-loop: over the rounds of one solve
            more = solve.round[OP]()
            iterates.look(solve)
        solve.counted()
    except problem:
        solve.close()
        raise problem^
    solve.close()


def asked_simplex_solve[DEVICE: Bool](ints: List[Int], floats: List[Float64], x0: Int, x0_lent: Bool, block: List[Float32],
                                      var asked: AskedObjective, answers: AskedAnswers, mut info: List[Float32],
                                      mut iterates: KeptIterates, where: String) raises:
    """One problem of operation 4 by Nelder-Mead that keeps its iterates (lane w1264): the request `ints` (MW_*) and `floats` (MF_*) that
    optimize/asked_run.mojo's rounds run for every other call, by the same body; x at `answers`, the info row in `info`. `block`: the
    first simplex and the bounds, as operation 4 reads them."""
    var n = ints[MW_N]
    var a = opt_floats32(floats)
    var family = List[Int32](length=AM_LEN, fill=Int32(0))
    for k in range(MW_LEN):  # small-loop(the operation's plan words)
        family[k] = Int32(ints[k])
    family[MW_OBJECTIVE] = Int32(OBJ_ASKED)
    family[MW_M] = Int32(1)
    family[AM_COUNT] = Int32(1)
    family[AM_BLOCK] = Int32(block_put(a, block))
    var parts = LentParts()
    if x0_lent:
        family[AM_X0] = Int32(parts.behind(a, x0, n))
    else:
        family[AM_X0] = Int32(len(a))
        a.extend(Span(unsafe_ptr=f5_singles(x0), length=n))
    var solve = AskedSolve[DEVICE](a^, family, AskedProgram(asked^, n, False), AskedProgram(), AskedProgram(), n, 1, 2 * n + MI_LEN,
                                   (n + 1) * (n + 1), opt_min_scratch(n, 1, 1, 0, True), 64 * n * n, parts, where)
    _rounds[SU_ASKED_SIMPLEX](solve, iterates)
    info = solve.run.words(2 * n, MI_LEN)
    iterates.end(Int(info[MI_ITER]) - 1, solve.run.words(0, n))  # (nit counts the first simplex)
    asked_give[DEVICE](solve.run, 0, n, answers.x, answers.there)


def asked_method_solve[DEVICE: Bool](ints: List[Int], floats: List[Float64], x0: Int, x0_lent: Bool, block: List[Float32],
                                     start: Int, var asked: AskedObjective, answers: AskedAnswers, mut info: List[Float32],
                                     mut iterates: KeptIterates, where: String) raises:
    """The problems that `ints` (words.mojo MW_*) and `floats` (XF_*) describe: x, the gradient and the matrix at `answers`,
    the info rows in `info`. `x0`: the starts' address (`x0_lent`: on the device); `block`: operation 5's block; `start`: the
    caller's hess_inv0 or direc (0: none). `iterates`: what options['return_all'] keeps of one problem."""
    var n = ints[MW_N]
    var count = ints[MW_BATCH]
    var method = ints[MW_METHOD]
    var a = List[Float32](capacity=len(floats))
    for k in range(len(floats)):  # small-loop(the method's floats)
        a.append(Float32(floats[k]))
    var family = List[Int32](length=AM_LEN, fill=Int32(0))
    for k in range(MW_LEN):  # small-loop(the operation's plan words)
        family[k] = Int32(ints[k])
    family[MW_OBJECTIVE] = Int32(OBJ_ASKED)
    family[MW_M] = Int32(1)  # (the objective's words are not read: one stands in for them)
    family[MW_START] = Int32(1 if start != 0 else 0)
    family[AM_COUNT] = Int32(count)
    family[AM_X0_STRIDE] = Int32(ints[MW_SX0])
    family[AM_BLOCK] = Int32(block_put(a, block))
    var square = opt_method_matrix_words(method, n)
    if start != 0:
        family[AM_START] = Int32(len(a))
        a.extend(Span(unsafe_ptr=f5_singles(start), length=square))
    var parts = LentParts()
    var starts = n if ints[MW_SX0] == 0 else count * ints[MW_SX0]
    if x0_lent:
        family[AM_X0] = Int32(parts.behind(a, x0, starts))
    else:
        family[AM_X0] = Int32(len(a))
        a.extend(Span(unsafe_ptr=f5_singles(x0), length=starts))
    var per = opt_method_scratch(method, n, 1, 0, 0, 0)
    var gradient = method != MIN_POWELL
    var total = count * (2 * n + XI_LEN + square)
    var solve = AskedSolve[DEVICE](a^, family, AskedProgram(asked^, n, gradient), AskedProgram(), AskedProgram(), n, count,
                                   total, opt_method_saved(method, n), per, 64 * n * n, parts, where)
    _solve_by[DEVICE](solve, method, iterates, where)
    info = solve.run.words(2 * count * n, count * XI_LEN)
    if iterates.on:
        iterates.end(Int(info[XI_ITER]), solve.run.words(0, n))
    asked_give[DEVICE](solve.run, 0, count * n, answers.x, answers.there)
    if answers.g != 0:
        asked_give[DEVICE](solve.run, count * n, count * n, answers.g, answers.there)
    if answers.matrix != 0:
        asked_give[DEVICE](solve.run, count * (2 * n + XI_LEN), count * square, answers.matrix, answers.there)


def _solve_by[DEVICE: Bool](mut solve: AskedSolve[DEVICE], method: Int, mut iterates: KeptIterates, where: String) raises:
    """The rounds by operation 5's code `method`: a kernel a method, as optimize/device_methods.mojo."""
    if method == MIN_BFGS:
        _rounds[SU_ASKED_METHOD + MIN_BFGS](solve, iterates)
    elif method == MIN_CG:
        _rounds[SU_ASKED_METHOD + MIN_CG](solve, iterates)
    elif method == MIN_NEWTON_CG:
        _rounds[SU_ASKED_METHOD + MIN_NEWTON_CG](solve, iterates)
    elif method == MIN_POWELL:
        _rounds[SU_ASKED_METHOD + MIN_POWELL](solve, iterates)
    elif method == MIN_TNC:
        _rounds[SU_ASKED_METHOD + MIN_TNC](solve, iterates)
    elif method == MIN_DOGLEG:
        _rounds[SU_ASKED_METHOD + MIN_DOGLEG](solve, iterates)
    elif method == MIN_TRUST_NCG:
        _rounds[SU_ASKED_METHOD + MIN_TRUST_NCG](solve, iterates)
    elif method == MIN_TRUST_KRYLOV:
        _rounds[SU_ASKED_METHOD + MIN_TRUST_KRYLOV](solve, iterates)
    elif method == MIN_TRUST_EXACT:
        _rounds[SU_ASKED_METHOD + MIN_TRUST_EXACT](solve, iterates)
    elif method == MIN_DIFFERENCED + MIN_NEWTON_CG:
        _rounds[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_NEWTON_CG](solve, iterates)
    elif method == MIN_DIFFERENCED + MIN_TRUST_NCG:
        _rounds[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_TRUST_NCG](solve, iterates)
    elif method == MIN_DIFFERENCED + MIN_TRUST_KRYLOV:
        _rounds[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_TRUST_KRYLOV](solve, iterates)
    elif method == MIN_KEPT + MIN_NEWTON_CG:
        _rounds[SU_ASKED_METHOD + MIN_KEPT + MIN_NEWTON_CG](solve, iterates)
    elif method == MIN_KEPT + MIN_TRUST_NCG:
        _rounds[SU_ASKED_METHOD + MIN_KEPT + MIN_TRUST_NCG](solve, iterates)
    elif method == MIN_KEPT + MIN_TRUST_KRYLOV:
        _rounds[SU_ASKED_METHOD + MIN_KEPT + MIN_TRUST_KRYLOV](solve, iterates)
    else:
        raise Error("RuntimeError: " + where + ": method code " + String(method) + " has no asking instance")
