# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF basinhopping AND dual_annealing OF A FUNCTION THAT CALLS THE LIBRARY (lane w1264, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the walks run a start a unit by the asking instance of their own bodies
(optimize/hops_body.mojo HOP_ASKED, hops_asked_body.mojo) over optimize/asked_search.mojo `AskedSolve`, which answers the values they ask.
A LOCAL SEARCH is an ask of the walks' own (ASK_LOCAL), answered here between two rounds: one call of minimize from the points of all the
walks that wait, by the method, the tolerance, the limit and the bounds the caller named. minimize takes such a function by every method, so
every local method is served by the code that serves it, and none is compiled into the walk's kernel a second time.

WHAT CROSSES THE HOST, a round: the heads; and of a round with local searches the points they start from and what they found (3 n + 4
words a walk), as the polishing steps and shgo's searches of every function do (optimize/inner_call.mojo).

CARE: once per public call but for the rounds. State: none. UNSAFE MEMORY OPERATIONS: a RESULT field's words read through its address, as
optimize/inner_call.mojo reads them; the field is named after the read."""
from core.member_abi import MEMBER_U8
from core.result_store import ResultArray
from optimize.asked_run import AskedObjective
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.hops_body import ASK_LOCAL, WL_FUN, WL_LEN, WL_NFEV, WL_NJEV, WL_OK, hop_row, walk_answer_words, walk_saved_words
from optimize.inner_call import InnerCall
from optimize.lent_parts import LentParts
from optimize.row_answers import RowAnswers
from optimize.search_request import S_FUN, SEARCH_MOST, SearchCall, SearchNotes
from optimize.words import MIN_NELDER_MEAD, MIN_POWELL, MIN_TNC, MIN_TRUST_CONSTR, XI_LEN

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
#: minimize's own tolerance among an inner request's floats: its place, and that it is given (optimize/optimize_fn_entry.mojo _F_TOL)
comptime _INNER_TOL = 0
comptime _INNER_TOL_GIVEN = 1


struct WalkSearch(Movable):
    """The local searches of one call: minimize's method (optimize/words.mojo MIN_*), the tolerance (`tight`: it was given), the most
    iterations (0: the method's own) and the bounds, (n, 2) pairs (empty: none)."""

    var method: Int
    var tight: Bool
    var tol: Float64
    var limit: Int
    var pairs: List[Float32]

    def __init__(out self, method: Int, tight: Bool, tol: Float64, limit: Int, limits: List[Float32], boxed: Bool):
        """`limits`: lb then ub, read where `boxed`."""
        self.method = method
        self.tight = tight
        self.tol = tol
        self.limit = limit
        self.pairs = List[Float32]()
        var n = len(limits) // 2
        for j in range(n if boxed else 0):  # admission: the variables' bounds
            self.pairs.append(limits[j])
            self.pairs.append(limits[n + j])


def _wholes(mut solve: InnerCall, name: String, count: Int) raises -> List[Int]:
    """The whole numbers (int32, or bytes) of a field of the answer, one a start; zeros where the method answers none."""
    var l = List[Int](capacity=count)
    if not solve.has(name):
        l.resize(count, 0)
        return l^
    var f = solve.field(name, name)
    var words = _I32P(unsafe_from_address=Int(f.data.unsafe_ptr()))
    for k in range(count):  # PACK: the starts
        l.append(Int(f.data[k]) if f.dtype == MEMBER_U8 else Int(words[unsafe_offset=k]))
    _ = len(f.data)
    return l^


def _answer_searches[DEVICE: Bool](call: SearchCall, mut solve: AskedSolve[DEVICE], search: WalkSearch) raises:
    """The local searches the last round left pending, as one batch of minimize's, each answer into its walk's row."""
    var n = solve.n
    var count = len(solve.waiting)
    var starts = List[Float32](capacity=count * n)
    for e in range(count):  # driver-loop: over the walks that wait (the points they ask from)
        starts.extend(solve.run.words(solve.row_at(solve.waiting[e], solve.waiting_row[e]) + 1, n))
    var inner = InnerCall()
    var batch: List[Int] = [count, n]
    var two: List[Int] = [n, 2]
    inner.lend(0, starts, batch)
    if len(search.pairs) > 0:
        inner.lend(4, search.pairs, two)
    if search.tight:
        inner.f[_INNER_TOL] = search.tol
        inner.f[_INNER_TOL_GIVEN] = 1.0
    if search.limit > 0:
        # (the walk's one limit is of evaluations for TNC; Nelder-Mead's other limit is then infinite, as scipy's)
        inner.option("maxfun" if search.method == MIN_TNC else "maxiter", Float64(search.limit))
        if search.method == MIN_NELDER_MEAD:
            inner.option("maxfev", Float64(SEARCH_MOST))
    inner.minimize(call, call.q[unsafe_offset=S_FUN], search.method)
    _ = len(starts)
    var x = inner.numbers("x", count * n)
    var f = inner.numbers("fun", count)
    var g = List[Float32]()
    var gradient = String("grad") if search.method == MIN_TRUST_CONSTR else String("jac")
    if search.method != MIN_POWELL and inner.has(gradient):
        g = inner.numbers(gradient, count * n)
    else:
        g.resize(count * n, Float32(0))
    var ok = _wholes(inner, "success", count)
    var nfev = _wholes(inner, "nfev", count)
    var njev = _wholes(inner, "njev", count)
    var unsaid = SearchNotes()  # (a walk says nothing of its searches' notices: it counts the ones that failed)
    inner.done(unsaid)
    for e in range(count):  # driver-loop: over the walks that wait (their answers into their rows)
        var row = List[Float32](length=walk_answer_words(n), fill=Float32(0))
        row[WL_FUN] = f[e]
        row[WL_OK] = Float32(1) if ok[e] != 0 else Float32(0)
        row[WL_NFEV] = Float32(nfev[e])
        row[WL_NJEV] = Float32(njev[e])
        for j in range(n):  # PACK: one local minimum
            row[WL_LEN + j] = x[e * n + j]
            row[WL_LEN + n + j] = g[e * n + j]
        solve.run.write(solve.row_at(solve.waiting[e], solve.waiting_row[e]) + 1 + 2 * n, row)


def walk_asked[OP: Int, DEVICE: Bool](call: SearchCall, var a: List[Float32], q: List[Int32], n: Int, count: Int,
                                      var asked: AskedObjective, search: WalkSearch, work: Int, parts: LentParts,
                                      mut kept: RowAnswers) raises -> List[Float32]:
    """The `count` walks' rows (hops_body.mojo `hop_row`), OP SU_ASKED_HOP or SU_ASKED_ANNEAL; `a`, `q`: the walk's own blocks, as its
    other instances read them. Of starts on the device (`parts`) they are held in `kept` too."""
    var total = count * hop_row(n)
    var program = AskedProgram(asked^, n, False)
    program.answer = walk_answer_words(n)
    var solve = AskedSolve[DEVICE](a^, q, program^, AskedProgram(), AskedProgram(), n, count, total, walk_saved_words(n), 5 * n + XI_LEN + 1,
                                   work, parts, call.where)
    solve.own_kind = ASK_LOCAL
    try:
        solve.begin()
        while solve.round[OP]():  # driver-loop: over the rounds (one a value or a local search that a walk asks)
            if len(solve.waiting) > 0:
                _answer_searches(call, solve, search)
        solve.counted()
    except problem:
        solve.close()
        raise problem^
    solve.close()
    if kept.there:
        kept.hold(solve.run)
    return solve.run.words(0, total)
