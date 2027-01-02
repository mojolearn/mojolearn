# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's root, fsolve and fixed_point behind the C interface (lane w750, 2026-12-23; scipy 1.18.1: _root.py,
_minpack_py.py, _nonlin.py, _spectral.py), over the bodies of optimize/roots_body.mojo on the call's own column
(optimize/search_run.mojo): one start is one unit, and a batch of starts (B, n) runs at once.

root(method='lm') is least_squares' Levenberg-Marquardt (optimize/lsq_fn_entry.mojo, operation 10 of the optimize table)
called as it is and answered in root's fields.

A PROGRAM THAT CALLS THE LIBRARY (lane w1255) takes every method here: its evaluations, and its Jacobian by pulls, are replays
between launches (optimize/roots_asked.mojo).

THE FUNCTION is a UserObjective of n variables that answers n values. The Jacobian is the program's own, exact: jac takes
None or True, and band, eps and col_deriv, which say how scipy differences one or reads a caller's, change nothing.

WHICH METHOD RAN is read back from the unit, not from the request: each writes its own code (RI_METHOD, RI_INNER), and
the answer's `method` and `inner_method` are those.

THE REQUEST (optimize/search_request.mojo): array 0 x0, 1 diag; ints 72 fun; 77 the method; 78 full_output; 84 jac given
(0 None, else 1 + its truth); 85 tol given; 86 line_search (-1: the method's own); 87 maxfev or maxiter; 88
inner_method (-1: None); 89 reduction_method (-1: None); 90 root's inner_M and 91 its jac as value objects
(optimize/value_objects.mojo; 0: none), 84 newton_krylov's inner_M; floats 0 tol, 1 xtol, 2 factor."""
from checks.numerics import _nd_inf
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.fn_f5_shared import f5_count, f5_mint, f5_text_field
from core.result_store import ResultArray
from optimize.asked_run import AskedObjective
from optimize.fn_shared import opt_put, opt_put_column, opt_put_int
from optimize.inner_call import InnerCall
from optimize.lsq_fn_entry import LSQ_F_FACTOR, leastsq_code, leastsq_message
from optimize.roots_body import (
    RD_SVD, RI_INNER, RI_LEN, RI_METHOD, RI_NFEV, RI_NIT, RI_NJEV, RI_STATUS, RK_BICGSTAB, RK_CGS, RK_GMRES, RK_LGMRES,
    RK_MINRES, RK_TFQMR, ROOT_ANDERSON, ROOT_BROYDEN1, ROOT_BROYDEN2, ROOT_DEL2, ROOT_DFSANE, ROOT_DIAGBROYDEN,
    ROOT_EXCITINGMIXING, ROOT_HYBR, ROOT_ITERATION, ROOT_KRYLOV, ROOT_LINEARMIXING, ROOT_LM, ROOT_NO_STEP, RP_ALPHA,
    RP_ALPHAMAX, RP_FACTOR, RP_FATOL, RP_FRTOL, RP_HELD_ALPHA, RP_HELD_ALPHAMAX, RP_LEN, RP_SIGMA0, RP_SIGMA_EPS, RP_W0,
    RP_XATOL, RP_XRTOL, RP_XTOL, RQ_DIAG, RQ_HELD, RQ_HELD_RANK, RQ_ITER, RQ_LEN, RQ_LIMIT, RQ_MEMORY, RQ_N, RQ_OUTER,
    RQ_PLAN, RQ_RANK, RQ_REDUCE, RQ_RETAIN, RQ_SEARCH, RQ_SLOTS, RQ_X0, RS_ARMIJO, RS_CHENG, RS_CRUZ, root_row, root_scratch,
    RP_HELD_W0, RQ_HELD_MEMORY, RQ_LEVELS, RQ_LEVELS_AT, asked_pushes, asked_slots, held_scratch,
)
from optimize.roots_asked import PRODUCT_REFUSED, RootAsks, asked_program  # lane w1255
from optimize.lent_parts import LentParts  # lane w922
from optimize.row_answers import RowAnswers
from optimize.search_cells import SU_KRYLOV, SU_KRYLOV_HELD, SU_KRYLOV_SOLVED, SU_ROOT, SU_ROOT_ASKED
from optimize.search_request import (
    S_FULL, S_FUN, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, SearchOptions, block_put,
    plan_slots, plan_values,
)
from optimize.search_run import SearchRun
from optimize.value_objects import (
    JacobianObject, VO_ANDERSON, VO_BROYDEN_FIRST, VO_BROYDEN_SECOND, VO_DIAG_BROYDEN, VO_EXCITING_MIXING, VO_INVERSE,
    VO_KRYLOV, VO_LINEAR_MIXING, inner_steps, jacobian_name, jacobian_object, preconditioner_chain,
)
from spectral.krylov_cells import KRY_LEAST, KRY_MOST, kry_exponent
from spectral.krylov_nest import NEST_GIVEN, nest_level_words
from usermodel.arith import int_word
from usermodel.lower import um_plan_header
from usermodel.words import UH_CONST, UH_NINST, UH_OUT, UH_OUTN, UH_SLOTS, UI_WORDS, UO_SCALE
from x_decomp.eigh_tridiag_cells import tf_ldexp

comptime _I_JAC = S_OWN
comptime _I_TOL_GIVEN = S_OWN + 1
comptime _I_SEARCH = S_OWN + 2
comptime _I_LIMIT = S_OWN + 3
comptime _I_INNER = S_OWN + 4
comptime _I_REDUCTION = S_OWN + 5
#: lane w813: root's inner_M and jac given as value objects (state handles; 0: none), and newton_krylov's inner_M (its jac
#: slot, unread by nonlin_run)
comptime _I_ROOT_HELD = S_OWN + 6
comptime _I_JAC_OBJECT = S_OWN + 7
comptime _I_NONLIN_HELD = S_OWN
comptime _F_TOL = 0
comptime _F_XTOL = 1
comptime _F_FACTOR = 2


struct _Solve(Movable):
    """What one root finding call hands its run."""

    var n: Int
    var count: Int
    var batched: Bool
    var p: List[Float32]
    var limit: Int
    var memory: Int
    var search: Int
    var iterations: Int
    var outer: Int   # krylov's outer_k
    var rank: Int    # the Broyden methods' max_rank (0: none), reduction and to_retain
    var reduction: Int
    var retain: Int
    var held: Int       # krylov's preconditioner kept as numbers (value_objects.mojo VO_*; 0: none), its max_rank and M
    var held_rank: Int
    var held_memory: Int
    var levels: List[Float32]  # the solves before it, NEST_GIVEN words each, and the scratch they take
    var levels_words: Int
    var row: Int
    var words: List[Float32]
    # lane w922: of a start that lies on the device the answer's vectors stay there (`kept`), and `words` holds the starts'
    # info words alone: start t's are at `base` + t `stride` in either case
    var kept: RowAnswers
    var base: Int
    var stride: Int
    #: lane w1255: the program, where it calls the library (`on`) and so is replayed
    var asked: AskedObjective
    #: lane w1261: krylov's products J v were refused by a rule of the program: its Jacobian is asked whole (`run`)
    var whole: Bool
    #: lane w1318: args that lie on the device, their places in the plan (optimize/roots_asked.mojo `asked_program`)
    var bound: LentParts

    def __init__(out self, n: Int, count: Int, batched: Bool, var asked: AskedObjective, var bound: LentParts):
        self.bound = bound^
        self.whole = False
        self.asked = asked^
        self.kept = RowAnswers(False)
        self.base = 0
        self.stride = 0
        self.held = 0
        self.held_rank = 0
        self.held_memory = 0
        self.levels = List[Float32]()
        self.levels_words = 0
        self.n = n
        self.count = count
        self.batched = batched
        self.p = List[Float32](length=RP_LEN, fill=Float32(0))
        self.limit = 0
        self.memory = 0
        self.search = RS_ARMIJO
        self.iterations = 0
        self.outer = 0
        self.rank = 0
        self.reduction = 0
        self.retain = -1
        self.row = 0
        self.words = List[Float32]()

    def run[METHOD: Int, DEVICE: Bool, INNER: Int = 0](mut self, call: SearchCall, plan: List[Float32],
                                                       diag: Bool) raises:
        var a = self.p.copy()
        var parts = LentParts()
        var x0 = call.put(0, a, parts)
        var d = block_put(a, call.array(1)) if diag else 0
        var at = block_put(a, plan)
        self.bound.onto(at, parts)
        # lane w1255: a program that calls the library is replayed between launches (optimize/roots_asked.mojo)
        # (lane w1261: whether krylov asks its products one by one, decided here once a call, as its kernel decides it)
        var pushes = 0
        if self.asked.on and not self.whole:
            pushes = asked_pushes(METHOD, INNER, self.n, self.memory, self.outer, len(self.levels) > 0)
        var slots = asked_slots(METHOD, self.n, pushes) if self.asked.on else plan_slots(plan)
        var q = List[Int32](length=RQ_LEN, fill=Int32(0))
        q[RQ_N] = Int32(self.n)
        q[RQ_PLAN] = Int32(at)
        q[RQ_SLOTS] = Int32(slots)
        q[RQ_X0] = Int32(x0)
        q[RQ_DIAG] = Int32(d)
        q[RQ_LIMIT] = Int32(self.limit)
        q[RQ_MEMORY] = Int32(self.memory)
        q[RQ_SEARCH] = Int32(self.search)
        q[RQ_ITER] = Int32(self.iterations)
        q[RQ_OUTER] = Int32(self.outer)
        q[RQ_RANK] = Int32(self.rank)
        q[RQ_REDUCE] = Int32(self.reduction)
        q[RQ_RETAIN] = Int32(self.retain)
        q[RQ_HELD] = Int32(self.held)
        q[RQ_HELD_RANK] = Int32(self.held_rank)
        q[RQ_HELD_MEMORY] = Int32(self.held_memory)
        if len(self.levels) > 0:
            q[RQ_LEVELS] = Int32(len(self.levels) // NEST_GIVEN)
            q[RQ_LEVELS_AT] = Int32(block_put(a, self.levels))
        self.row = root_row(METHOD, self.n)
        var total = self.count * self.row
        var aid = held_scratch(self.held, self.n, self.held_rank, self.held_memory) if self.held != 0 else 0
        aid += 1 + self.levels_words if len(self.levels) > 0 else 0
        var per = root_scratch(METHOD, self.n, slots, self.memory, self.outer, self.rank, aid)
        var words = total
        var asks = List[RootAsks]()  # (one or none)
        if self.asked.on:
            asks.append(RootAsks(METHOD, self.search, self.n, self.count, len(self.asked.args), total, per, pushes))
            asks[0].say(q, call.where)
            words = asks[0].words
            per = 1  # (a start's scratch is among its own words of `s`)
        var r = SearchRun[DEVICE](a^, q^, words, per, self.count, self.limit * (len(plan) + self.n * self.n))
        r.lend(parts)
        if self.asked.on:
            # (lane w1261: a product J v that a rule of the program refuses ends the first round that asks one; the call is
            # then solved from its start with the Jacobian asked whole, decided once: `whole`)
            var again = False
            try:
                self._asked[METHOD, DEVICE, INNER](r, asks[0], call.where)
            except problem:
                var words_said = String(problem)
                if pushes == 0 or not words_said.startswith(String(PRODUCT_REFUSED)):
                    raise Error(words_said)  # (the same words: any other failure is the caller's to read)
                again = True
            if again:
                self.whole = True
                self.run[METHOD, DEVICE, INNER](call, plan, diag)
                return
        else:
            self._launch[METHOD, DEVICE, INNER](r)
        if parts.any() or self.asked.bound.any():
            self.kept = RowAnswers(True)
            self.kept.hold(r)
            self.stride = RI_LEN
            self.words = self.kept.numbers(2 * self.n, RI_LEN, self.row, self.count)
        else:
            self.base = 2 * self.n
            self.stride = self.row
            self.words = r.words(0, total)

    def _launch[METHOD: Int, DEVICE: Bool, INNER: Int](self, r: SearchRun[DEVICE]) raises:
        """The one launch over the starts of a program that has a plan."""
        comptime if METHOD == ROOT_KRYLOV and INNER != RK_MINRES:
            if len(self.levels) > 0:
                r.run[SU_KRYLOV_SOLVED + INNER](self.count)
            elif self.held != 0:
                r.run[SU_KRYLOV_HELD + INNER](self.count)
            else:
                r.run[SU_KRYLOV + INNER](self.count)
        elif METHOD == ROOT_KRYLOV:
            r.run[SU_KRYLOV + INNER](self.count)
        else:
            r.run[SU_ROOT + METHOD](self.count)

    def _asked[METHOD: Int, DEVICE: Bool, INNER: Int](self, r: SearchRun[DEVICE], asks: RootAsks, where: String) raises:
        """`_launch`'s units of a program that is replayed (lane w1255): the rounds."""
        comptime if METHOD == ROOT_KRYLOV and INNER != RK_MINRES:
            if len(self.levels) > 0:
                asks.run[SU_ROOT_ASKED + SU_KRYLOV_SOLVED + INNER](r, self.asked, where)
            elif self.held != 0:
                asks.run[SU_ROOT_ASKED + SU_KRYLOV_HELD + INNER](r, self.asked, where)
            else:
                asks.run[SU_ROOT_ASKED + SU_KRYLOV + INNER](r, self.asked, where)
        elif METHOD == ROOT_KRYLOV:
            asks.run[SU_ROOT_ASKED + SU_KRYLOV + INNER](r, self.asked, where)
        else:
            asks.run[SU_ROOT_ASKED + SU_ROOT + METHOD](r, self.asked, where)

    def info(self, t: Int, word: Int) -> Int:
        return Int(self.words[t * self.stride + self.base + word])

    def one(self) -> List[Int]:
        """The shape of one number a start."""
        return List[Int](length=1, fill=self.count) if self.batched else List[Int]()

    def rows(mut self, mut fields: List[ResultArray], name: String, first: Int, width: Int, inner: List[Int]) raises:
        """The next field: `width` words of every start's answer from `first` on, as (B, *inner) or `inner`."""
        var shape = List[Int]()
        if self.batched:
            shape.append(self.count)
        for k in range(len(inner)):  # small-loop(the field's axes)
            shape.append(inner[k])
        if self.kept.there:
            self.kept.row(fields, name.copy(), first, width, self.row, self.count, shape)
            return
        var picked = List[Float32](capacity=self.count * width)
        for t in range(self.count):  # PACK: the starts
            for k in range(width):  # PACK: one start's words
                picked.append(self.words[t * self.row + first + k])
        fields.append(opt_put(name, picked, 0, shape))

    def text(self, name: String, texts: List[String]) -> ResultArray:
        return f5_text_field(name, texts, 1 if self.batched else 0)


def _run_krylov[DEVICE: Bool](mut s: _Solve, inner: Int, call: SearchCall, plan: List[Float32], diag: Bool) raises:
    """Krylov's launch, and a second one for the starts whose F is out of range. AN F OF ANY SIZE (lane w1472a): the unit squares F (the inner
    solve's norms, the line search), so an F whose squares vanish or overflow in float32 gets the zero step of its first iteration. Such a start,
    and no other, is solved again on F times a power of two: one instruction behind the program's answer, its tolerance and the
    preconditioner's alphas with it, its `fun` taken back, all exact. The unit is the same; a call without such a start pays one look at each status."""
    _launched_krylov[DEVICE](s, inner, call, plan, diag)
    if s.kept.there or s.asked.on:
        return
    for t in range(s.count):  # driver-loop: over the starts
        var k = _far_exponent(s, t)
        if k == 0:
            continue
        # the starts whose own power is near this one's go together; each was left where it began
        var words = s.words.copy()
        var given = s.p.copy()
        s.p[RP_FATOL] = tf_ldexp(given[RP_FATOL], k)
        s.p[RP_HELD_ALPHA] = tf_ldexp(given[RP_HELD_ALPHA], -k)
        s.p[RP_HELD_ALPHAMAX] = tf_ldexp(given[RP_HELD_ALPHAMAX], -k)
        _launched_krylov[DEVICE](s, inner, call, _plan_times(plan, tf_ldexp(Float32(1), k)), diag)
        swap(words, s.words)
        s.p = given^
        for u in range(t, s.count):  # driver-loop: over the starts from this one on
            var own = _far_exponent(s, u)
            if own == 0 or abs(own - k) > 8:
                continue
            var at = u * s.row
            for j in range(s.n):  # PACK: one start's x and F
                s.words[at + j] = words[at + j]
                s.words[at + s.n + j] = tf_ldexp(words[at + s.n + j], -k)
            for j in range(RI_LEN):  # small-loop(one start's info words)
                s.words[at + s.base + j] = words[at + s.base + j]


def _far_exponent(s: _Solve, t: Int) -> Int:
    """The k with the largest |F| 2^k in [1/2, 1) for a start that ended with no step at its first iteration, where it began, and whose F is out of
    the range of the Krylov solvers (spectral/krylov_cells.mojo); else 0."""
    if s.info(t, RI_STATUS) != ROOT_NO_STEP or s.info(t, RI_NIT) != 1:
        return 0
    var largest = Float32(0)
    for j in range(s.n):  # small-loop(one start's F)
        largest = max(largest, abs(s.words[t * s.row + s.n + j]))
    if largest >= KRY_LEAST and largest <= KRY_MOST:
        return 0
    return max(kry_exponent(largest), -126)  # (2^-126 is the least power a float32 instruction holds)


def _plan_times(plan: List[Float32], by: Float32) -> List[Float32]:
    """The plan with one instruction more, its answer times `by` (usermodel/words.mojo; a constant's place is counted from the constants' start)."""
    var consts = um_plan_header(plan, UH_CONST)
    var slots = um_plan_header(plan, UH_SLOTS)
    var count = um_plan_header(plan, UH_OUTN)
    var made = List[Float32](capacity=len(plan) + UI_WORDS)
    for i in range(consts):  # PACK: the header, the inputs and the instructions
        made.append(plan[i])
    var step: List[Int] = [UO_SCALE, slots, um_plan_header(plan, UH_OUT), 0, 1, count, 0, 0, 1, 0, 0]
    for i in range(len(step)):  # small-loop(an instruction's integers)
        made.append(int_word(step[i]))
    made.append(by)
    for i in range(consts, len(plan)):  # PACK: the constants
        made.append(plan[i])
    made[UH_NINST] = int_word(um_plan_header(plan, UH_NINST) + 1)
    made[UH_CONST] = int_word(consts + UI_WORDS)
    made[UH_SLOTS] = int_word(slots + count)
    made[UH_OUT] = int_word(slots)
    return made^


def _launched_krylov[DEVICE: Bool](mut s: _Solve, inner: Int, call: SearchCall, plan: List[Float32], diag: Bool) raises:
    if inner == RK_LGMRES:
        s.run[ROOT_KRYLOV, DEVICE, RK_LGMRES](call, plan, diag)
    elif inner == RK_GMRES:
        s.run[ROOT_KRYLOV, DEVICE, RK_GMRES](call, plan, diag)
    elif inner == RK_BICGSTAB:
        s.run[ROOT_KRYLOV, DEVICE, RK_BICGSTAB](call, plan, diag)
    elif inner == RK_CGS:
        s.run[ROOT_KRYLOV, DEVICE, RK_CGS](call, plan, diag)
    elif inner == RK_MINRES:
        s.run[ROOT_KRYLOV, DEVICE, RK_MINRES](call, plan, diag)
    else:
        s.run[ROOT_KRYLOV, DEVICE, RK_TFQMR](call, plan, diag)


def _inner_word(inner: Int) -> String:
    var names: List[String] = ["lgmres", "gmres", "bicgstab", "cgs", "minres", "tfqmr"]
    return names[inner].copy()


def _run[DEVICE: Bool](mut s: _Solve, method: Int, inner: Int, call: SearchCall, plan: List[Float32],
                       diag: Bool) raises:
    if method == ROOT_HYBR:
        s.run[ROOT_HYBR, DEVICE](call, plan, diag)
    elif method == ROOT_BROYDEN1:
        s.run[ROOT_BROYDEN1, DEVICE](call, plan, diag)
    elif method == ROOT_BROYDEN2:
        s.run[ROOT_BROYDEN2, DEVICE](call, plan, diag)
    elif method == ROOT_ANDERSON:
        s.run[ROOT_ANDERSON, DEVICE](call, plan, diag)
    elif method == ROOT_KRYLOV:
        _run_krylov[DEVICE](s, inner, call, plan, diag)
    elif method == ROOT_LINEARMIXING:
        s.run[ROOT_LINEARMIXING, DEVICE](call, plan, diag)
    elif method == ROOT_DIAGBROYDEN:
        s.run[ROOT_DIAGBROYDEN, DEVICE](call, plan, diag)
    elif method == ROOT_EXCITINGMIXING:
        s.run[ROOT_EXCITINGMIXING, DEVICE](call, plan, diag)
    elif method == ROOT_DFSANE:
        s.run[ROOT_DFSANE, DEVICE](call, plan, diag)
    elif method == ROOT_DEL2:
        s.run[ROOT_DEL2, DEVICE](call, plan, diag)
    else:
        s.run[ROOT_ITERATION, DEVICE](call, plan, diag)


def _method_word(method: Int) -> String:
    if method == ROOT_HYBR:
        return "hybr"
    if method == ROOT_BROYDEN1:
        return "broyden1"
    if method == ROOT_BROYDEN2:
        return "broyden2"
    if method == ROOT_ANDERSON:
        return "anderson"
    if method == ROOT_KRYLOV:
        return "krylov"
    if method == ROOT_LINEARMIXING:
        return "linearmixing"
    if method == ROOT_DIAGBROYDEN:
        return "diagbroyden"
    if method == ROOT_EXCITINGMIXING:
        return "excitingmixing"
    return "lm" if method == ROOT_LM else "df-sane"


def _square(call: SearchCall, plan: List[Float32], n: Int, name: String) raises:
    call.variables(plan, name, n)
    if plan_values(plan) != n:
        raise Error("TypeError: " + call.where + ": there is a mismatch between the input and output shape of the '"
                    + name + "' argument: it takes " + String(n) + " variables and answers " + String(plan_values(plan))
                    + " values")


def _check_diag(call: SearchCall, n: Int) raises -> Bool:
    if not call.given(1):
        return False
    var d = call.array(1)
    if len(d) != n:
        raise call.refuse("diag must hold " + String(n) + " numbers, one a variable, got " + String(len(d)))
    for k in range(n):  # admission: the scale factors
        if not (d[k] > Float32(0)) or not (d[k] < _nd_inf()):
            raise call.refuse("diag must hold positive numbers")
    return True


def _check_factor(call: SearchCall, factor: Float64) raises:
    if not (factor > 0.0):
        raise call.refuse("factor must be positive, got " + String(factor))


def _hybr_message(code: Int, maxfev: Int, xtol: Float64) -> String:
    """scipy/optimize/_minpack_py.py `_root_hybr`."""
    if code == 1:
        return "The solution converged."
    if code == 2:
        return "The number of calls to function has reached maxfev = " + String(maxfev) + "."
    if code == 3:
        return ("xtol=" + String(xtol) + " is too small, no further improvement in the approximate\n solution is "
                + "possible.")
    if code == 4:
        return ("The iteration is not making good progress, as measured by the \n improvement from the last five "
                + "Jacobian evaluations.")
    return ("The iteration is not making good progress, as measured by the \n improvement from the last ten "
            + "iterations.")


# ---------------------------------------------------------------- the Jacobian approximations given as objects (lane w813)


def _object_method(code: Int) -> Int:
    """The method that runs an approximation (scipy's `nonlin_solve(jacobian=it)`)."""
    if code == VO_BROYDEN_FIRST:
        return ROOT_BROYDEN1
    if code == VO_BROYDEN_SECOND:
        return ROOT_BROYDEN2
    if code == VO_ANDERSON:
        return ROOT_ANDERSON
    if code == VO_DIAG_BROYDEN:
        return ROOT_DIAGBROYDEN
    if code == VO_LINEAR_MIXING:
        return ROOT_LINEARMIXING
    if code == VO_EXCITING_MIXING:
        return ROOT_EXCITINGMIXING
    return ROOT_KRYLOV


def _hold(mut s: _Solve, var given: JacobianObject, inner: Int, where: String) raises:
    """krylov's preconditioner: inner_M = InverseJacobian(an approximation), or a chain of them (`preconditioner_chain`)."""
    var chain = preconditioner_chain(given^, where)
    var solver = inner  # the method that the next one of the chain preconditions
    for k in range(len(chain)):  # small-loop(the chain)
        if solver == RK_MINRES:  # (scipy's minres, of M = -alpha I at the start)
            raise Error("ValueError: indefinite preconditioner")
        if chain[k].code == VO_KRYLOV:
            solver = _hold_solve(s, chain[k], where)
        else:
            _hold_numbers(s, chain[k], where)


def _hold_solve(mut s: _Solve, o: JacobianObject, where: String) raises -> Int:
    """A KrylovJacobian of the chain: its words (spectral/krylov_nest.mojo NEST_GIVEN); its method."""
    var method = o.inner_method()
    var steps = o.inner_maxiter()
    if steps < 1 or steps > SEARCH_MOST:
        raise Error("ValueError: " + where + ": inner_maxiter must be in [1, 16777216], got " + String(steps))
    var outer = 0
    if method == RK_LGMRES:
        if o.outer() < 0:
            raise Error("ValueError: " + where + ": outer_k must be at least 0, got " + String(o.outer()))
        outer = min(o.outer(), s.n)
    s.levels.append(Float32(method))
    s.levels.append(Float32(steps))
    s.levels.append(Float32(outer))
    s.levels_words += nest_level_words(s.n, steps, outer)
    return method


def _hold_numbers(mut s: _Solve, o: JacobianObject, where: String) raises:
    """An approximation kept as numbers, the last of the chain."""
    s.held = o.code
    s.p[RP_HELD_ALPHA] = Float32(o.alpha(where))
    if o.code == VO_ANDERSON:
        s.held_memory = o.memory()
        s.p[RP_HELD_W0] = Float32(o.w0())
        if s.held_memory < 0 or s.held_memory > SEARCH_MOST:
            raise Error("ValueError: " + where + ": M must be in [0, 16777216], got " + String(s.held_memory))
    elif o.code == VO_EXCITING_MIXING:
        s.p[RP_HELD_ALPHAMAX] = Float32(o.alphamax())
    elif o.code == VO_BROYDEN_FIRST or o.code == VO_BROYDEN_SECOND:
        s.held_rank = o.max_rank(where)
        s.reduction = o.reduction()


def _apply_object(mut s: _Solve, o: JacobianObject, mut inner: Int, where: String) raises:
    """root's jac = an approximation: its own parameters in the place of the method's options."""
    if o.code == VO_KRYLOV:
        inner = o.inner_method()
        s.memory = o.inner_maxiter()
        if s.memory < 1 or s.memory > SEARCH_MOST:
            raise Error("ValueError: " + where + ": inner_maxiter must be in [1, 16777216], got " + String(s.memory))
        if inner == RK_LGMRES:
            if o.outer() < 0:
                raise Error("ValueError: " + where + ": outer_k must be at least 0, got " + String(o.outer()))
            s.outer = min(o.outer(), s.n)
        if o.holds():
            _hold(s, o.nested(where, "inner_M"), inner, where)
        return
    s.p[RP_ALPHA] = Float32(o.alpha(where))
    if o.code == VO_BROYDEN_FIRST or o.code == VO_BROYDEN_SECOND:
        s.reduction = o.reduction()
        s.rank = o.max_rank(where)
    elif o.code == VO_ANDERSON:
        s.memory = o.memory()
        s.p[RP_W0] = Float32(o.w0())
        if s.memory < 0 or s.memory > SEARCH_MOST:
            raise Error("ValueError: " + where + ": M must be in [0, 16777216], got " + String(s.memory))
    elif o.code == VO_EXCITING_MIXING:
        s.p[RP_ALPHAMAX] = Float32(o.alphamax())


# ---------------------------------------------------------------- root


def root_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy/optimize/_root.py `root`, in its order."""
    var method = call.q[unsafe_offset=S_METHOD]
    var asked = AskedObjective()
    var bound = LentParts()  # lane w1318: args that lie on the device
    var plan = asked_program(call, S_FUN, "fun", asked, bound)
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    var notes = SearchNotes()
    var tolerant = call.q[unsafe_offset=_I_TOL_GIVEN] != 0
    var tol = call.f[unsafe_offset=_F_TOL]
    if tolerant and not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    var search = call.q[unsafe_offset=_I_SEARCH]
    var inner = call.q[unsafe_offset=_I_INNER]
    if inner >= 0 and method != ROOT_KRYLOV:
        raise call.refuse("inner_method is an option of method='krylov'")
    if call.q[unsafe_offset=_I_REDUCTION] >= 0 and method != ROOT_BROYDEN1 and method != ROOT_BROYDEN2:
        raise call.refuse("reduction_method is an option of method='broyden1' and 'broyden2'")
    if call.q[unsafe_offset=_I_ROOT_HELD] != 0 and method != ROOT_KRYLOV:
        raise call.refuse("inner_M is an option of method='krylov'")
    var objects = List[JacobianObject]()  # jac given as an approximation: one, or none
    if call.q[unsafe_offset=_I_JAC_OBJECT] != 0:
        var o = jacobian_object(call.q[unsafe_offset=_I_JAC_OBJECT], call.where, "jac")
        if o.code == VO_INVERSE:
            raise Error("TypeError: " + call.where + ": jac is an InverseJacobian, the inverse of one: give the Jacobian "
                        + "approximation itself (InverseJacobian is KrylovJacobian's inner_M)")
        if _object_method(o.code) != method:
            raise call.refuse("jac is a " + jacobian_name(o.code) + ", the approximation of method='"
                              + _method_word(_object_method(o.code)) + "', not of '" + _method_word(method) + "'")
        if inner >= 0 or call.q[unsafe_offset=_I_REDUCTION] >= 0 or call.q[unsafe_offset=_I_ROOT_HELD] != 0:
            raise call.refuse("inner_method, inner_M and reduction_method are parameters of the object given as jac")
        objects.append(o^)
    if method == ROOT_LM:
        if search >= 0:
            raise call.refuse("line_search is an option of the methods that take one, not of 'lm'")
        _root_lm[DEVICE](call, n, batched, tol, tolerant)
        return
    _square(call, plan, n, "fun")
    if call.q[unsafe_offset=_I_JAC] != 0 and method != ROOT_HYBR:
        notes.add("Method " + _method_word(method) + " does not use the jacobian (jac).",
                  MEMBER_NOTICE_CATEGORY_RUNTIME)
    if call.given(1) and method != ROOT_HYBR:
        raise call.refuse("diag is an option of method='hybr'")
    var o = SearchOptions(call)
    var s = _Solve(n, count, batched, asked^, bound^)
    var inf = Float64(_nd_inf())
    var xtol = 1.49012e-08
    if method == ROOT_HYBR:
        if search >= 0:
            raise call.refuse("line_search is an option of the methods that take one, not of 'hybr'")
        o.unread("col_deriv")
        o.unread("eps")
        o.unread("band")
        xtol = o.number("xtol", tol if tolerant else xtol)
        s.limit = o.whole("maxfev", 0)
        if s.limit == 0:
            s.limit = min(200 * (n + 1), SEARCH_MOST)
        var factor = o.number("factor", 100.0)
        _check_factor(call, factor)
        s.p[RP_XTOL] = Float32(xtol)
        s.p[RP_FACTOR] = Float32(factor)
        if not (xtol >= 0.0):
            raise call.refuse("options['xtol'] must be nonnegative, got " + String(xtol))
    elif method == ROOT_DFSANE:
        if search >= 0 and search != RS_CRUZ and search != RS_CHENG:
            raise Error("ValueError: Invalid value for 'line_search': 'df-sane' takes 'cruz' and 'cheng'")
        s.search = search if search >= 0 else RS_CRUZ
        s.p[RP_FRTOL] = Float32(o.number("ftol", tol if tolerant else 1e-8))
        s.p[RP_FATOL] = Float32(o.number("fatol", 0.0))  # scipy's 1e-300 is 0 in float32
        s.limit = o.whole("maxfev", 1000)
        s.memory = o.whole("M", 10)
        s.p[RP_SIGMA_EPS] = Float32(o.number("sigma_eps", 1e-10))
        s.p[RP_SIGMA0] = Float32(o.number("sigma_0", 1.0))
        o.silent("disp")
        if s.memory < 1:
            raise call.refuse("options['M'] must be at least 1, got " + String(s.memory))
        if not (s.p[RP_SIGMA_EPS] > Float32(0)):
            raise call.refuse("options['sigma_eps'] must be positive")
    else:
        if search == RS_CRUZ or search == RS_CHENG:
            raise Error("ValueError: Invalid line search")
        s.search = search if search >= 0 else RS_ARMIJO
        s.iterations = o.whole("nit", 0)
        s.limit = o.whole("maxiter", s.iterations + 1 if s.iterations > 0 else 100 * (n + 1))
        s.p[RP_FRTOL] = Float32(o.number("ftol", inf))
        s.p[RP_FATOL] = Float32(o.number("fatol", inf if tolerant else 6.055454452393343e-06))
        s.p[RP_XRTOL] = Float32(o.number("xtol", tol if tolerant else inf))
        s.p[RP_XATOL] = Float32(o.number("xatol", inf))
        o.silent("disp")
        if len(objects) > 0:
            _apply_object(s, objects[0], inner, call.where)
        elif method == ROOT_KRYLOV:
            inner = max(inner, RK_LGMRES)
            if call.q[unsafe_offset=_I_ROOT_HELD] != 0:
                _hold(s, jacobian_object(call.q[unsafe_offset=_I_ROOT_HELD], call.where, "inner_M"), inner, call.where)
            s.memory = o.whole("inner_maxiter", inner_steps(inner))
            o.unread("rdiff")
            if s.memory < 1:
                raise call.refuse("options['inner_maxiter'] must be at least 1, got " + String(s.memory))
            if inner == RK_LGMRES:
                s.outer = o.whole("outer_k", 10)
                if s.outer < 0:
                    raise call.refuse("options['outer_k'] must be at least 0, got " + String(s.outer))
                s.outer = min(s.outer, n)  # n corrections span everything
        else:
            var chosen = o.given.has("alpha")
            s.p[RP_ALPHA] = Float32(o.number("alpha", 0.0))
            if chosen and s.p[RP_ALPHA] == Float32(0):
                raise call.refuse("options['alpha'] must not be 0: the first Jacobian is -1 / alpha")
        var own = len(objects) == 0  # (an object's parameters stand in the place of the options)
        if own and (method == ROOT_BROYDEN1 or method == ROOT_BROYDEN2):
            s.reduction = max(call.q[unsafe_offset=_I_REDUCTION], 0)
            if o.given.has("max_rank"):
                s.rank = o.whole("max_rank", 0)
                if s.rank < 2:
                    raise call.refuse("options['max_rank'] must be at least 2 (or absent: no reduction), got "
                                      + String(s.rank))
            if s.reduction == RD_SVD:
                s.retain = o.whole("to_retain", -1)
                if s.retain < 0 and o.given.has("to_retain"):
                    raise call.refuse("options['to_retain'] must be at least 0, got " + String(s.retain))
        if own and method == ROOT_ANDERSON:
            s.memory = o.whole("M", 5)
            s.p[RP_W0] = Float32(o.number("w0", 0.01))
            if s.memory < 0:
                raise call.refuse("options['M'] must be at least 0, got " + String(s.memory))
        if own and method == ROOT_EXCITINGMIXING:
            s.p[RP_ALPHAMAX] = Float32(o.number("alphamax", 1.0))
        if s.iterations < 0:
            raise call.refuse("options['nit'] must be at least 1")
    if s.limit < 0:
        raise call.refuse("the limit on the evaluations or iterations must be nonnegative, got " + String(s.limit))
    o.finish(notes)
    _run[DEVICE](s, method, inner, call, plan, _check_diag(call, n))
    var texts = List[String]()
    for t in range(count):  # driver-loop: over the starts (PACK of their messages)
        var code = s.info(t, RI_STATUS)
        if method == ROOT_HYBR:
            texts.append(_hybr_message(code, s.limit, xtol))
        elif method == ROOT_DFSANE:
            texts.append(String("successful convergence") if code == 1 else String(
                "too many function evaluations required"))
        elif code == ROOT_NO_STEP:
            texts.append("The Jacobian approximation gave a step that is zero or not finite.")
        else:
            texts.append(String("A solution was found at the specified tolerance.") if code == 1 else String(
                "The maximum number of iterations allowed has been reached."))
    var ok = List[Float32](capacity=count)
    for t in range(count):  # driver-loop: over the starts (PACK of their flags)
        ok.append(Float32(1 if s.info(t, RI_STATUS) == 1 else 0))
    var words = s.base
    var fields = List[ResultArray]()
    s.rows(fields, "x", 0, n, List[Int](length=1, fill=n))
    fields.append(opt_put_column("success", ok, 0, 1, s.one(), True))
    if method != ROOT_DFSANE:
        fields.append(opt_put_column("status", s.words, words + RI_STATUS, s.stride, s.one(), False))
    fields.append(s.text("message", texts))
    s.rows(fields, "fun", n, n, List[Int](length=1, fill=n))
    fields.append(opt_put_column("nfev", s.words, words + RI_NFEV, s.stride, s.one(), False))
    if method == ROOT_HYBR:
        fields.append(opt_put_column("njev", s.words, words + RI_NJEV, s.stride, s.one(), False))
        _put_factors(s, fields)
    else:
        fields.append(opt_put_column("nit", s.words, words + RI_NIT, s.stride, s.one(), False))
    var names = List[String](length=count, fill=_method_word(s.info(0, RI_METHOD)))
    fields.append(s.text("method", names))
    if method == ROOT_KRYLOV:
        fields.append(s.text("inner_method", List[String](length=count, fill=_inner_word(s.info(0, RI_INNER)))))
    s.kept.give(fields)
    notes.mint(fields^, call.result)


# ---------------------------------------------------------------- SciPy's older names of root's methods (lane w804)

#: their words beyond root's: ints 90 / 91 iter given and its value, 92 / 93 maxiter, 94 .. 98 f_tol, f_rtol, x_tol, x_rtol and
#: alpha given, 99 / 100 max_rank, 101 M, 102 inner_maxiter, 103 outer_k; floats 3 .. 7 the five given, 8 w0, 9 alphamax
comptime _I_ITER = S_OWN + 6
comptime _I_MAXITER = S_OWN + 8
comptime _I_NUMBERS = S_OWN + 10
comptime _I_MAX_RANK = S_OWN + 15
comptime _I_INNER_GIVEN = S_OWN + 15  # (newton_krylov, which has no max_rank)
comptime _I_MEMORY = S_OWN + 17
comptime _I_INNER_MAXITER = S_OWN + 18
comptime _I_OUTER = S_OWN + 19
comptime _F_NUMBERS = 3
comptime _F_W0 = 8
comptime _F_ALPHAMAX = 9


def _at_least(call: SearchCall, value: Int, least: Int, name: String) raises -> Int:
    if value < least or value > SEARCH_MOST:
        raise call.refuse(name + " must be in [" + String(least) + ", 16777216], got " + String(value))
    return value


def nonlin_run[DEVICE: Bool](call: SearchCall, method: Int) raises:
    """scipy/optimize/_nonlin.py `broyden1`, `broyden2`, `anderson`, `linearmixing`, `diagbroyden`, `excitingmixing` and
    `newton_krylov`: root's method of that name under nonlin_solve's arguments. The answer is x alone, and a solve that
    ends without one is SciPy's NoConvergence."""
    var asked = AskedObjective()
    var bound = LentParts()
    var plan = asked_program(call, S_FUN, "F", asked, bound)
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    _square(call, plan, n, "F")
    var s = _Solve(n, count, batched, asked^, bound^)
    var inf = Float64(_nd_inf())
    var given = List[Float64](capacity=5)  # f_tol, f_rtol, x_tol, x_rtol, alpha
    for k in range(5):  # small-loop(five numbers)
        var v = inf if k > 0 and k < 4 else (6.055454452393343e-06 if k == 0 else 0.0)
        if call.q[unsafe_offset=_I_NUMBERS + k] != 0:
            v = call.f[unsafe_offset=_F_NUMBERS + k]
        if not (v == v):
            raise call.refuse("a tolerance or alpha is NaN")
        given.append(v)
    s.p[RP_FATOL] = Float32(given[0])
    s.p[RP_FRTOL] = Float32(given[1])
    s.p[RP_XATOL] = Float32(given[2])
    s.p[RP_XRTOL] = Float32(given[3])
    s.search = call.q[unsafe_offset=_I_SEARCH]
    if call.q[unsafe_offset=_I_ITER] != 0:
        s.iterations = _at_least(call, call.q[unsafe_offset=_I_ITER + 1], 1, "iter")
    s.limit = s.iterations + 1 if s.iterations > 0 else 100 * (n + 1)
    if call.q[unsafe_offset=_I_MAXITER] != 0:
        s.limit = _at_least(call, call.q[unsafe_offset=_I_MAXITER + 1], 0, "maxiter")
    var inner = RK_LGMRES
    if method == ROOT_KRYLOV:
        inner = call.q[unsafe_offset=_I_INNER]
        s.memory = inner_steps(inner)
        if call.q[unsafe_offset=_I_INNER_GIVEN] != 0:
            s.memory = _at_least(call, call.q[unsafe_offset=_I_INNER_MAXITER], 1, "inner_maxiter")
        if inner == RK_LGMRES:
            s.outer = min(_at_least(call, call.q[unsafe_offset=_I_OUTER], 0, "outer_k"), n)
        if call.q[unsafe_offset=_I_NONLIN_HELD] != 0:
            _hold(s, jacobian_object(call.q[unsafe_offset=_I_NONLIN_HELD], call.where, "inner_M"), inner, call.where)
    else:
        if call.q[unsafe_offset=_I_NUMBERS + 4] != 0 and given[4] == 0.0:
            raise call.refuse("alpha must not be 0: the first Jacobian is -1 / alpha")
        s.p[RP_ALPHA] = Float32(given[4])
    if method == ROOT_BROYDEN1 or method == ROOT_BROYDEN2:
        s.reduction = call.q[unsafe_offset=_I_REDUCTION]
        if call.q[unsafe_offset=_I_MAX_RANK] != 0:
            s.rank = _at_least(call, call.q[unsafe_offset=_I_MAX_RANK + 1], 2, "max_rank")
    elif method == ROOT_ANDERSON:
        s.memory = _at_least(call, call.q[unsafe_offset=_I_MEMORY], 0, "M")
        s.p[RP_W0] = Float32(call.f[unsafe_offset=_F_W0])
    elif method == ROOT_EXCITINGMIXING:
        s.p[RP_ALPHAMAX] = Float32(call.f[unsafe_offset=_F_ALPHAMAX])
    _run[DEVICE](s, method, inner, call, plan, False)
    for t in range(count):  # driver-loop: over the starts (scipy's NoConvergence)
        var code = s.info(t, RI_STATUS)
        if code == ROOT_NO_STEP:
            raise Error("RuntimeError: " + _method_word(method)
                        + ": the Jacobian approximation gave a step that is zero or not finite")
        if code != 1 and (s.iterations == 0 or s.limit <= s.iterations):  # (with `iter` the solve ends after that many)
            raise Error("NoConvergence: " + _method_word(method) + ": no convergence within " + String(s.limit)
                        + " iterations")
    var fields = List[ResultArray]()
    s.rows(fields, "x", 0, n, List[Int](length=1, fill=n))
    s.kept.give(fields)
    f5_mint(fields^, call.result)


def _put_factors(mut s: _Solve, mut fields: List[ResultArray]) raises:
    """hybr's fjac (Q^T of the last factored Jacobian), r (R packed by rows) and qtf."""
    var n = s.n
    var at = 2 * n + RI_LEN
    var square: List[Int] = [n, n]
    s.rows(fields, "fjac", at, n * n, square)
    var packed = n * (n + 1) // 2
    s.rows(fields, "r", at + n * n, packed, List[Int](length=1, fill=packed))
    s.rows(fields, "qtf", at + n * n + packed, n, List[Int](length=1, fill=n))


def _root_lm[DEVICE: Bool](call: SearchCall, n: Int, batched: Bool, tol: Float64, tolerant: Bool) raises:
    """method='lm' on least_squares(method='lm'), its message and status in leastsq's words and codes."""
    if batched:
        raise call.refuse("method='lm' takes one start, x0 of shape (n,)")
    var o = SearchOptions(call)
    var notes = SearchNotes()
    var tight = 1.49012e-08
    var xtol = o.number("xtol", tol if tolerant else tight)
    var ftol = o.number("ftol", tight)
    var gtol = o.number("gtol", 0.0)
    var limit = o.whole("maxiter", 0)
    var factor = o.number("factor", 100.0)
    o.unread("col_deriv")
    o.unread("eps")
    o.finish(notes)
    # options['factor']: MINPACK's first region, factor |D x0| (factor itself where that norm is 0), read by the one
    # Levenberg-Marquardt body (optimize/lsq_body.mojo `lsq_lm`) through the least_squares request's float
    # LSQ_F_FACTOR, as leastsq's is (optimize/legacy_fn_entry.mojo). Was refused unless 100; once per call
    _check_factor(call, factor)
    if limit < 1:
        limit = 200 * (n + 1)
    var solve = InnerCall()
    solve.f[LSQ_F_FACTOR] = factor
    # lane w1328: a start on the device is handed on as it lies (least_squares takes its steps there and leaves x and
    # fun there). Before, it came home here, once
    solve.array(0, call, 0)
    solve.least_squares_lm(call, call.q[unsafe_offset=S_FUN], leastsq_diag(call, n), ftol, xtol, gtol, limit)
    var code = leastsq_code(solve.whole("status"))
    var texts = List[String]()
    texts.append(leastsq_message(code, xtol, ftol, gtol, limit))
    var names = List[String]()
    names.append("lm")
    var fields = List[ResultArray]()
    fields.append(solve.field("x", "x"))
    fields.append(solve.field("success", "success"))
    fields.append(opt_put_int("status", code))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(solve.field("fun", "fun"))
    fields.append(solve.field("nfev", "nfev"))
    fields.append(f5_text_field("method", names, 0))
    solve.done(notes)
    notes.mint(fields^, call.result)


def leastsq_diag(call: SearchCall, n: Int) raises -> List[Float64]:
    """The caller's scale factors for the least-squares call (empty: none given)."""
    var l = List[Float64]()
    if _check_diag(call, n):
        var d = call.array(1)
        for k in range(n):  # admission: the scale factors
            l.append(Float64(d[k]))
    return l^


# ---------------------------------------------------------------- fsolve, fixed_point


def fsolve_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy/optimize/_minpack_py.py `fsolve`: hybr, its root alone or with infodict's words, ier and mesg."""
    var asked = AskedObjective()
    var bound = LentParts()
    var plan = asked_program(call, S_FUN, "func", asked, bound)
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    _square(call, plan, n, "func")
    var xtol = call.f[unsafe_offset=_F_XTOL]
    if not (xtol >= 0.0):
        raise call.refuse("xtol must be nonnegative, got " + String(xtol))
    _check_factor(call, call.f[unsafe_offset=_F_FACTOR])
    var limit = call.q[unsafe_offset=_I_LIMIT]
    if limit < 0 or limit > SEARCH_MOST:
        raise call.refuse("maxfev must be in [0, 16777216], got " + String(limit))
    var s = _Solve(n, count, batched, asked^, bound^)
    s.p[RP_XTOL] = Float32(xtol)
    s.p[RP_FACTOR] = Float32(call.f[unsafe_offset=_F_FACTOR])
    s.limit = limit if limit > 0 else min(200 * (n + 1), SEARCH_MOST)
    s.run[ROOT_HYBR, DEVICE](call, plan, _check_diag(call, n))
    var fields = List[ResultArray]()
    s.rows(fields, "x", 0, n, List[Int](length=1, fill=n))
    var notes = SearchNotes()
    var texts = List[String]()
    for t in range(count):  # driver-loop: over the starts (PACK of their messages)
        texts.append(_hybr_message(s.info(t, RI_STATUS), s.limit, xtol))
    if call.q[unsafe_offset=S_FULL] != 0:
        var words = s.base
        fields.append(opt_put_column("nfev", s.words, words + RI_NFEV, s.stride, s.one(), False))
        fields.append(opt_put_column("njev", s.words, words + RI_NJEV, s.stride, s.one(), False))
        s.rows(fields, "fvec", n, n, List[Int](length=1, fill=n))
        _put_factors(s, fields)
        fields.append(opt_put_column("ier", s.words, words + RI_STATUS, s.stride, s.one(), False))
        fields.append(s.text("mesg", texts))
    else:
        for t in range(count):  # driver-loop: over the starts (scipy's RuntimeWarning of a start that did not converge)
            if s.info(t, RI_STATUS) != 1:
                notes.add(texts[t].copy(), MEMBER_NOTICE_CATEGORY_RUNTIME)
    s.kept.give(fields)
    notes.mint(fields^, call.result)


def fixed_point_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy/optimize/_minpack_py.py `fixed_point`: x0 of any shape, the program over its words."""
    var asked = AskedObjective()
    var bound = LentParts()
    var plan = asked_program(call, S_FUN, "func", asked, bound)
    if not call.given(0):
        raise Error("TypeError: " + call.where + ": x0 is required")
    var shape = call.shape(0)
    var n = f5_count(shape)
    if n < 1:
        raise call.refuse("x0 is empty")
    _square(call, plan, n, "func")
    var limit = call.q[unsafe_offset=_I_LIMIT]
    if limit < 1 or limit > SEARCH_MOST:
        raise call.refuse("maxiter must be in [1, 16777216], got " + String(limit))
    if not (call.f[unsafe_offset=_F_XTOL] > 0.0):
        raise call.refuse("xtol must be positive, got " + String(call.f[unsafe_offset=_F_XTOL]))
    var s = _Solve(n, 1, False, asked^, bound^)
    s.p[RP_XTOL] = Float32(call.f[unsafe_offset=_F_XTOL])
    s.limit = limit
    if call.q[unsafe_offset=S_METHOD] == 0:
        s.run[ROOT_DEL2, DEVICE](call, plan, False)
    else:
        s.run[ROOT_ITERATION, DEVICE](call, plan, False)
    if s.info(0, RI_STATUS) != 1:
        var value = s.kept.numbers(0, 1, 1, 1)[0] if s.kept.there else s.words[0]
        raise Error("RuntimeError: Failed to converge after " + String(limit) + " iterations, value is "
                    + String(value) + (String(" ...") if n > 1 else String("")))
    var fields = List[ResultArray]()
    s.rows(fields, "xf", 0, n, shape)
    s.kept.give(fields)
    f5_mint(fields^, call.result)
