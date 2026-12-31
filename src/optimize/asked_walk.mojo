# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ROUNDS OF basinhopping AND dual_annealing OF A FUNCTION THAT CALLS THE LIBRARY (lane w1264, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): the walks run a start a unit by the asking instance of their own bodies
(optimize/hops_body.mojo HOP_ASKED, hops_asked_body.mojo) over optimize/asked_search.mojo `AskedSolve`, which answers the values they ask.
A LOCAL SEARCH is an ask of the walks' own (ASK_LOCAL), answered here between two rounds: one call of minimize from the points of all the
walks that wait, by the method, the tolerance, the limit and the bounds the caller named. minimize takes such a function by every method, so
every local method is served by the code that serves it, and none is compiled into the walk's kernel a second time.

WHAT CROSSES THE HOST, a round: the heads; and of a round with local searches THREE WHOLE NUMBERS A WALK (the search's success, nfev
and njev). Lane w1267: the points the searches start from and what they found (x, the gradient, the value) stay on the device of a
device run: the starts are gathered into one device array that minimize is lent, and its answer's vectors are copied device to device
into the walks' rows (`_searches_there`). Before, 3 n + 4 words a walk went through the host, as the polishing steps and shgo's searches
of every function still do (optimize/inner_call.mojo). The host column reads and writes its own memory.

CARE: once per public call but for the rounds; a round with local searches makes, a waiting walk, four queued device copies (or three
and a fill) and one write of three words, and two waits a round, where it made two waits a walk. State: none. UNSAFE MEMORY OPERATIONS:
a RESULT field's words read through its address, as optimize/inner_call.mojo reads them; the field is named after the read; a device
answer's words are read through the one view of them (core/device_lent.mojo `device_view`), held to the wait."""
from std.sys.compile import is_defined
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view, words_home
from core.member_abi import MEMBER_I32, MEMBER_U8
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.result_array import RESULT_LAYOUT_DEVICE
from core.result_store import ResultArray
from optimize.device import _opt_ctx
from optimize.asked_run import AskedObjective
from optimize.asked_search import AskedProgram, AskedSolve
from optimize.hops_body import ASK_LOCAL, WL_FUN, WL_LEN, WL_NFEV, WL_NJEV, WL_OK, hop_row, walk_answer_words, walk_saved_words
from optimize.inner_call import InnerCall
from optimize.lent_parts import LentParts
from optimize.row_answers import RowAnswers
from optimize.search_request import S_FUN, SEARCH_MOST, SearchCall, SearchNotes
from optimize.words import MIN_NELDER_MEAD, MIN_POWELL, MIN_TNC, MIN_TRUST_CONSTR, XI_LEN

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
#: lane w1267: a device run's local searches keep their starts and their answers' vectors on the device (`_searches_there`).
#: DEFAULT ON: it is the rule of the GPU path (AGENTS.md part 2: no host step inside a GPU run) applied to a route that
#: had one; it adds no kernel, and the same words reach the rows by copies (so no bit moves). -D
#: MOJOLEARN_OPTIMIZE_WALK_SEARCH_HOME=1 takes the route through the host again (lane w1264's), for the one timing that
#: compares them (docs/apple-fast/EXPERIMENTS.md); the host form is the CPU column's own and stays whatever it shows.
comptime WALK_SEARCH_THERE = not is_defined["MOJOLEARN_OPTIMIZE_WALK_SEARCH_HOME"]()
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
    """The whole numbers (int32, or bytes) of a field of the answer, one a start; zeros where the method answers none.
    Lane w1267: a method that was lent its starts on the device leaves its counts there as int32 words
    (optimize/row_answers.mojo `wholes`); those few are read as the heads are, with one wait, and are not a lent array."""
    var l = List[Int](capacity=count)
    if not solve.has(name):
        l.resize(count, 0)
        return l^
    var f = solve.field(name, name)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if f.on_device():
            if (f.dtype & ~RESULT_LAYOUT_DEVICE) != MEMBER_I32:
                raise Error("RuntimeError: mojolearn core: a walk's local search left '" + name + "' on the device in "
                            + "dtype " + String(f.dtype & ~RESULT_LAYOUT_DEVICE) + ", which is no int32")
            var there = words_home[DType.int32](f.device_word(0), count)
            for k in range(count):  # PACK: the starts
                l.append(Int(there[k]))
            return l^
    var words = _I32P(unsafe_from_address=Int(f.data.unsafe_ptr()))
    for k in range(count):  # PACK: the starts
        l.append(Int(f.data[k]) if f.dtype == MEMBER_U8 else Int(words[unsafe_offset=k]))
    _ = len(f.data)
    return l^


def _search_settings(mut inner: InnerCall, search: WalkSearch, n: Int):
    """The caller's bounds, tolerance and limit as the inner request's (one statement of them for both columns)."""
    if len(search.pairs) > 0:
        var two: List[Int] = [n, 2]
        inner.lend(4, search.pairs, two)
    if search.tight:
        inner.f[_INNER_TOL] = search.tol
        inner.f[_INNER_TOL_GIVEN] = 1.0
    if search.limit > 0:
        # (the walk's one limit is of evaluations for TNC; Nelder-Mead's other limit is then infinite, as scipy's)
        inner.option("maxfun" if search.method == MIN_TNC else "maxiter", Float64(search.limit))
        if search.method == MIN_NELDER_MEAD:
            inner.option("maxfev", Float64(SEARCH_MOST))


def _asked_row[DEVICE: Bool](solve: AskedSolve[DEVICE], e: Int) -> Int:
    """The first word of the row waiting walk e asks in: its kind; its point is the next word, its answer 1 + 2 n on."""
    return solve.row_at(solve.waiting[e], solve.waiting_row[e])


def _vector_there[DEVICE: Bool](ctx: DeviceContext, mut solve: AskedSolve[DEVICE], mut inner: InnerCall, name: String,
                                width: Int, at: Int, mut kept: List[ResultArray],
                                mut moved: List[DeviceBuffer[DType.float32]]) raises:
    """Lane w1267: field `name` of the local searches' answer (`width` float32 words a walk) into word `at` of each
    waiting walk's answer, WHERE THE WORDS LIE: a field the method left on the device is copied device to device, one
    queued copy a walk (the caller waits once, then names `moved` and `kept`); a field the method answered on the host
    (COBYLA, COBYQA and SLSQP over constraint programs take host copies: optimize/optimize_fn_entry.mojo `_minimize`)
    is written as it was. Once a field of a round that holds local searches."""
    comptime if DEVICE:
        var n = solve.n
        var count = len(solve.waiting)
        var f = inner.field(name, name)
        if f.on_device():
            var whole = device_view[DType.float32](ctx, f.device_word(0), count * width)
            for e in range(count):  # driver-loop: over the walks that wait (their answers, device to device)
                var source = whole.create_sub_buffer[DType.float32](e * width, width)
                var place = solve.run.s.held[0].create_sub_buffer[DType.float32](_asked_row(solve, e) + 1 + 2 * n + at, width)
                ctx.enqueue_copy(dst_buf=place, src_buf=source)
                moved.append(source^)
                moved.append(place^)
            moved.append(whole^)
        else:
            var words = _F32P(unsafe_from_address=Int(f.data.unsafe_ptr()))
            for e in range(count):  # driver-loop: over the walks that wait (a host answer's words)
                var part = List[Float32](capacity=width)
                for j in range(width):  # PACK: one walk's words of the field
                    part.append(words[unsafe_offset=e * width + j])
                solve.run.write(_asked_row(solve, e) + 1 + 2 * n + at, part)
        kept.append(f^)


def _searches_there[DEVICE: Bool](call: SearchCall, mut solve: AskedSolve[DEVICE], search: WalkSearch) raises:
    """Lane w1267, THE LOCAL SEARCHES OF A DEVICE RUN, THEIR STARTS AND ANSWERS LEFT ON THE DEVICE. Lane w1264 read each
    waiting walk's start home (n words, a wait a walk), gave minimize a host array, read its answer's fields home and
    wrote each walk's row back (4 + 2 n words, a wait a walk). minimize takes an x0 that lies on the device and, for
    such a call, leaves its vectors there (lane w922; its rounds of a function that calls the library keep everything
    there, lane w1252). So: the starts are gathered into one device array (one queued copy a walk, device to device),
    minimize is lent it, and x, the gradient and the value are copied from its answer's device words into the walks'
    rows (`_vector_there`). WHAT STILL COMES TO THE HOST: three whole numbers a walk (the search's success, nfev and
    njev: `_wholes`), which the walk's row holds as float32 words and no launch of this library converts in place;
    they are read with one wait a field, as a round's heads are, and written with the row's one small write.
    WAITS: one behind the gather (the nested solve runs on the family's one queue, but its own launches are made by
    its own run, so the starts are complete before it is called), and one behind the copies, before the answer's
    words are freed (`done`). No kernel is added: copies and one fill."""
    comptime if DEVICE:
        var n = solve.n
        var count = len(solve.waiting)
        var ctx = _opt_ctx()
        var starts = ctx.enqueue_create_buffer[DType.float32](max(count * n, 1))
        var moved = List[DeviceBuffer[DType.float32]]()
        for e in range(count):  # driver-loop: over the walks that wait (the points they ask from, device to device)
            var source = solve.run.s.held[0].create_sub_buffer[DType.float32](_asked_row(solve, e) + 1, n)
            var place = starts.create_sub_buffer[DType.float32](e * n, n)
            ctx.enqueue_copy(dst_buf=place, src_buf=source)
            moved.append(source^)
            moved.append(place^)
        ctx.synchronize()
        moved.clear()
        var inner = InnerCall()
        var batch: List[Int] = [count, n]
        inner.lend_there(Int(starts.unsafe_ptr()), batch)
        _search_settings(inner, search, n)
        inner.minimize(call, call.q[unsafe_offset=S_FUN], search.method)
        var kept = List[ResultArray]()
        _vector_there(ctx, solve, inner, String("fun"), 1, WL_FUN, kept, moved)
        _vector_there(ctx, solve, inner, String("x"), n, WL_LEN, kept, moved)
        var gradient = String("grad") if search.method == MIN_TRUST_CONSTR else String("jac")
        if search.method != MIN_POWELL and inner.has(gradient):
            _vector_there(ctx, solve, inner, gradient, n, WL_LEN + n, kept, moved)
        else:
            for e in range(count):  # driver-loop: over the walks that wait (no gradient: zeros, filled where they lie)
                var place = solve.run.s.held[0].create_sub_buffer[DType.float32](_asked_row(solve, e) + 1 + 2 * n + WL_LEN + n, n)
                place.enqueue_fill(Float32(0))
                moved.append(place^)
        var ok = _wholes(inner, "success", count)
        var nfev = _wholes(inner, "nfev", count)
        var njev = _wholes(inner, "njev", count)
        ctx.synchronize()  # the copies read the answer's device words, and the gather's array, until here
        _ = len(moved)
        _ = len(kept)
        _ = starts^
        var unsaid = SearchNotes()  # (a walk says nothing of its searches' notices: it counts the ones that failed)
        inner.done(unsaid)
        for e in range(count):  # driver-loop: over the walks that wait (the three whole numbers of each answer)
            var counted: List[Float32] = [Float32(1) if ok[e] != 0 else Float32(0), Float32(nfev[e]), Float32(njev[e])]
            solve.run.write(_asked_row(solve, e) + 1 + 2 * n + WL_OK, counted)


def _answer_searches[DEVICE: Bool](call: SearchCall, mut solve: AskedSolve[DEVICE], search: WalkSearch) raises:
    """The local searches the last round left pending, as one batch of minimize's, each answer into its walk's row. A
    device run keeps the starts and the answers' vectors on the device (`_searches_there`, lane w1267; -D
    MOJOLEARN_OPTIMIZE_WALK_SEARCH_HOME=1 takes lane w1264's route there again); the host column reads and writes its
    own memory, as it did."""
    comptime if DEVICE and WALK_SEARCH_THERE:
        _searches_there(call, solve, search)
    else:
        _searches_home(call, solve, search)


def _searches_home[DEVICE: Bool](call: SearchCall, mut solve: AskedSolve[DEVICE], search: WalkSearch) raises:
    """The local searches through host words (the CPU column's memory; a device run's with the define above: its starts
    and answers then cross, 3 n + 4 words a walk)."""
    var n = solve.n
    var count = len(solve.waiting)
    var starts = List[Float32](capacity=count * n)
    for e in range(count):  # driver-loop: over the walks that wait (the points they ask from)
        starts.extend(solve.run.words(_asked_row(solve, e) + 1, n))
    var inner = InnerCall()
    var batch: List[Int] = [count, n]
    inner.lend(0, starts, batch)
    _search_settings(inner, search, n)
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
        return kept.told(2 * n, hop_row(n), count)  # lane w1278: the rows' own words; the kept vectors stay
    return solve.run.words(0, total)
