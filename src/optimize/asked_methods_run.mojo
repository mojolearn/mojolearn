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
from core.member_abi import MEMBER_F32
from optimize.asked_cells import AM_BLOCK, AM_COUNT, AM_LEN, AM_START, AM_X0, AM_X0_STRIDE
from optimize.asked_run import AskedObjective
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.device import _opt_ctx
from optimize.lent_parts import LentParts
from optimize.method_problem import opt_method_matrix_words, opt_method_saved, opt_method_scratch
from optimize.search_cells import SU_ASKED_METHOD
from optimize.search_request import block_put
from optimize.search_run import SearchRun
from optimize.usermodel_objective import OBJ_ASKED
from optimize.words import (
    MIN_BFGS, MIN_CG, MIN_DIFFERENCED, MIN_DOGLEG, MIN_KEPT, MIN_NEWTON_CG, MIN_POWELL, MIN_TNC, MIN_TRUST_EXACT,
    MIN_TRUST_KRYLOV, MIN_TRUST_NCG, MW_BATCH, MW_LEN, MW_M, MW_METHOD, MW_N, MW_OBJECTIVE, MW_START, MW_SX0, XI_LEN,
)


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


def asked_method_solve[DEVICE: Bool](ints: List[Int], floats: List[Float64], x0: Int, x0_lent: Bool, block: List[Float32],
                                     start: Int, var asked: AskedObjective, answers: AskedAnswers, mut info: List[Float32],
                                     where: String) raises:
    """The problems that `ints` (words.mojo MW_*) and `floats` (XF_*) describe: x, the gradient and the matrix at `answers`,
    the info rows in `info`. `x0`: the starts' address (`x0_lent`: on the device); `block`: operation 5's block; `start`: the
    caller's hess_inv0 or direc (0: none)."""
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
    _solve_by[DEVICE](solve, method, where)
    info = solve.run.words(2 * count * n, count * XI_LEN)
    asked_give[DEVICE](solve.run, 0, count * n, answers.x, answers.there)
    if answers.g != 0:
        asked_give[DEVICE](solve.run, count * n, count * n, answers.g, answers.there)
    if answers.matrix != 0:
        asked_give[DEVICE](solve.run, count * (2 * n + XI_LEN), count * square, answers.matrix, answers.there)


def _solve_by[DEVICE: Bool](mut solve: AskedSolve[DEVICE], method: Int, where: String) raises:
    """The rounds by operation 5's code `method`: a kernel a method, as optimize/device_methods.mojo."""
    if method == MIN_BFGS:
        solve.solve[SU_ASKED_METHOD + MIN_BFGS]()
    elif method == MIN_CG:
        solve.solve[SU_ASKED_METHOD + MIN_CG]()
    elif method == MIN_NEWTON_CG:
        solve.solve[SU_ASKED_METHOD + MIN_NEWTON_CG]()
    elif method == MIN_POWELL:
        solve.solve[SU_ASKED_METHOD + MIN_POWELL]()
    elif method == MIN_TNC:
        solve.solve[SU_ASKED_METHOD + MIN_TNC]()
    elif method == MIN_DOGLEG:
        solve.solve[SU_ASKED_METHOD + MIN_DOGLEG]()
    elif method == MIN_TRUST_NCG:
        solve.solve[SU_ASKED_METHOD + MIN_TRUST_NCG]()
    elif method == MIN_TRUST_KRYLOV:
        solve.solve[SU_ASKED_METHOD + MIN_TRUST_KRYLOV]()
    elif method == MIN_TRUST_EXACT:
        solve.solve[SU_ASKED_METHOD + MIN_TRUST_EXACT]()
    elif method == MIN_DIFFERENCED + MIN_NEWTON_CG:
        solve.solve[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_NEWTON_CG]()
    elif method == MIN_DIFFERENCED + MIN_TRUST_NCG:
        solve.solve[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_TRUST_NCG]()
    elif method == MIN_DIFFERENCED + MIN_TRUST_KRYLOV:
        solve.solve[SU_ASKED_METHOD + MIN_DIFFERENCED + MIN_TRUST_KRYLOV]()
    elif method == MIN_KEPT + MIN_NEWTON_CG:
        solve.solve[SU_ASKED_METHOD + MIN_KEPT + MIN_NEWTON_CG]()
    elif method == MIN_KEPT + MIN_TRUST_NCG:
        solve.solve[SU_ASKED_METHOD + MIN_KEPT + MIN_TRUST_NCG]()
    elif method == MIN_KEPT + MIN_TRUST_KRYLOV:
        solve.solve[SU_ASKED_METHOD + MIN_KEPT + MIN_TRUST_KRYLOV]()
    else:
        raise Error("RuntimeError: " + where + ": method code " + String(method) + " has no asking instance")
