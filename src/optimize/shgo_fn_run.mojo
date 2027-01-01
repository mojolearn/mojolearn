# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize.shgo behind the C interface (lane w750, moved here and completed by lane w795; scipy 1.18.1 _shgo.py):
operation 8 of the search table (optimize/search_fn_entry.mojo).

THE ROUNDS. A round samples points (a Sobol or Halton sequence, or the vertices of the simplicial complex), evaluates the
new ones, flags those below every neighbour, and starts a local search from each flagged point no search began at. The
sampling, the values, the constraints and the flags are launches, a point a unit (optimize/direct_body.mojo pool_*,
optimize/simplicial_body.mojo); the driver reads a round's values and flags, once.

THE SIMPLICIAL COMPLEX is scipy's. Where a whole one has a closed form (the first triangulation of any box; every
refinement of one or two variables) the units make it themselves; else optimize/simplicial_complex.mojo grows it on the
host and the units read its edges. A search from a vertex stays in the box its neighbours span, as scipy's does.

THE LOCAL SEARCHES are minimize's L-BFGS-B, or SLSQP with constraints (optimize/rules_fn_run.mojo): a round's starts in one
batch, in one box or each in its own; one after another where options['local_iter'] takes some of them, which the last one's
minimum chooses.

OPTIONS (scipy's `init_options`): maxiter, maxfev, maxev, minhgrd, f_min with f_tol, each of which replaces iters as in
scipy; minimize_every_iter, local_iter, ftol. minhgrd compares the local minima of one round and the one before, which is
what scipy states (its code compares after every single search, and so always ends on 0).

THE REQUEST: array 0 bounds, 5 and 6 the constraint's lb and ub; ints 72 func, 73 the constraint's program, 77 the
sampling (0 Sobol, 1 Halton, 2 simplicial), 82 and 83 the options, 84 n (0: None), 85 iters, 86 the local maxiter (0: the
method's own). Python-free, no state."""
from checks.numerics import _nd_add, _nd_inf, _nd_mul, _nd_sub
from core.fn_f5_shared import f5_text_field
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_USER
from core.result_store import ResultArray
from optimize.direct_body import (
    PQ_DROP, PQ_LEN, PQ_N, PQ_PLAN, PQ_ROOM, PQ_RULES, PQ_RULE_COUNT, PQ_SIDES, PQ_SLOTS, PS_LEN, pool_scratch,
)
from optimize.fn_shared import opt_put, opt_put_flag, opt_put_int, opt_put_one
from optimize.global_fn_entry import _finite, _pairs, _two_sides, _vector
from optimize.inner_call import InnerCall
from optimize.lent_parts import LentParts
from optimize.asked_run import AskedObjective  # lane w1264: a function or a constraint that calls the library
from optimize.asked_walk import _wholes
from optimize.many_asked import ManyAsked, many_asked_plan, many_descent, many_lay, many_plan, many_round
from optimize.rules_fn_run import RuledProblem
from optimize.search_cells import SU_POOL_ASK, SU_POOL_RULES_ASK, SU_POOL_RULES_TAKE, SU_POOL_TAKE, SU_SIMPLICIAL_ASK
from optimize.search_cells import (
    SU_COMPLEX_POOL, SU_POOL, SU_POOL_RULES, SU_POOL_VALUE, SU_SIMPLICIAL_POOL, SU_SIMPLICIAL_VALUE,
)
from optimize.search_request import (
    S_FUN, S_FUN2, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, SearchOptions, block_put, plan_slots,
    plan_values,
)
from optimize.search_run import SearchRun
from optimize.value_objects import search_constraint
from optimize.simplicial_body import SIMPLICIAL_LEN, SIMPLICIAL_MOST, simplicial_count, simplicial_scratch
from optimize.simplicial_complex import COMPLEX_MOST, SimplicialComplex
from optimize.words import MIN_LBFGS, OPT_WS_WORDS
from randstreams.qmc import SOBOL_MAX_DIM, QmcTable, halton_table, sobol_table

comptime _SAMPLED = 65536  # the most points of a sequence: every one is compared with every other
comptime _AHEAD = 8        # the rounds made ready at first where only a criterion ends them
# ---- how the points are made
comptime _SEQUENCE = 0
comptime _WHOLE = 1        # whole triangulations, in closed form
comptime _GROWN = 2        # scipy's complex, vertex by vertex


# ---------------------------------------------------------------- the options


struct _Criteria(Movable):
    """scipy's options; -1 (0 for the counts) is None."""

    var maxiter: Int
    var maxfev: Int
    var maxev: Int
    var minhgrd: Int
    var f_known: Bool
    var f_min: Float64
    var f_tol: Float64
    var every: Bool
    var local: Int
    var ftol: Float64
    var drop: Bool   # infty_constraints=False: a forbidden point leaves the sample

    def __init__(out self, call: SearchCall, mut notes: SearchNotes) raises:
        var o = SearchOptions(call)
        self.maxiter = o.whole("maxiter", 0)
        self.maxfev = o.whole("maxfev", 0)
        self.maxev = o.whole("maxev", 0)
        self.minhgrd = o.whole("minhgrd", -1)
        self.f_min = o.number("f_min", Float64(_nd_inf()))
        self.f_known = self.f_min != Float64(_nd_inf())
        self.f_tol = o.number("f_tol", 1e-4)
        self.every = o.number("minimize_every_iter", 1.0) != 0.0
        self.local = o.whole("local_iter", 0)
        self.ftol = o.number("ftol", -1.0)
        # (read by a sequence's triangulation alone, as in scipy: a complex keeps its vertices)
        self.drop = o.number("infty_constraints", 1.0) == 0.0
        # scipy 1.18.1 hands its complex the bounds as an array, whose row is a new object each time it is read, so
        # `Complex.triangulate`'s test that two symmetric variables have the same bounds always finds them different and
        # gives each variable both of its sides: the whole box is triangulated whatever `symmetry` is, and so it is here
        o.unread("symmetry")
        if o.number("maxtime", 0.0) != 0.0:
            raise Error("NotImplementedError: " + call.where + ": options['maxtime'] is not available: an answer never "
                        + "depends on the clock; use maxiter, maxfev or maxev")
        o.silent("disp")
        if self.maxiter < 0 or self.maxfev < 0 or self.maxev < 0 or self.local < 0 or not (self.f_tol >= 0.0):
            raise call.refuse("options maxiter, maxfev, maxev, local_iter and f_tol must be at least 0")
        if self.f_min != self.f_min:
            raise call.refuse("options['f_min'] must be a number")
        o.finish(notes)

    def replace_iters(self) -> Bool:
        """Whether one of them is given that scipy sets iters aside for."""
        return self.maxiter > 0 or self.maxfev > 0 or self.maxev > 0 or self.minhgrd >= 0 or self.f_known


# ---------------------------------------------------------------- the sample


struct _Sample[DEVICE: Bool](Movable):
    """The points of up to `rounds` rounds, their values and flags, on the call's column. s: the points (n words each),
    a value and a flag each, PS_*, then the cells of a side (_WHOLE), or every vertex's first link and the links
    (_GROWN)."""

    var n: Int
    var form: Int
    var more: Int
    var rounds: Int
    var room: Int
    var known: Int   # the points whose values this run has
    var run: SearchRun[Self.DEVICE]
    var table: QmcTable
    var grown: List[SimplicialComplex]
    var work: Int    # one evaluation's scalar operations, about
    var ruled: Int   # the constraints' too; 0: none
    var fun: ManyAsked[Self.DEVICE]    # lane w1264: the function and the constraint, where their programs call the library
    var rules: ManyAsked[Self.DEVICE]
    var span: Int    # and the points of one launch range then

    def __init__(out self, a: List[Float32], q: List[Int32], n: Int, form: Int, more: Int, rounds: Int, room: Int,
                 scratch: Int, var table: QmcTable, var grown: List[SimplicialComplex], work: Int, ruled: Int,
                 var fun: ManyAsked[Self.DEVICE], var rules: ManyAsked[Self.DEVICE], parts: LentParts, where: String) raises:
        """`parts`: what of `a` lies on the device (the function's args)."""
        self.n = n
        self.form = form
        self.more = more
        self.rounds = rounds
        self.room = room
        self.known = 0
        self.table = table^
        self.work = work
        self.ruled = ruled
        var words = q.copy()
        words[PQ_ROOM] = Int32(room)
        var state = room * (n + 2) + SIMPLICIAL_LEN
        var each = room * room * n
        if form == _WHOLE:
            each = 3 * n << n
        elif form == _GROWN:
            var links = 0
            for k in range(rounds):  # admission: the rounds
                links = max(links, len(grown[0].rounds[k].links))
            state = room * (n + 2) + PS_LEN + room + 1 + links
            each = max(links // max(room, 1), 1)
        self.span = room
        if fun.on or rules.on:
            self.span = many_lay(fun, rules, room, 0, state, words, where)
        self.fun = fun^
        self.rules = rules^
        self.run = SearchRun[Self.DEVICE](a.copy(), words^, state, scratch, room, each)
        self.run.lend(parts)
        if form == _GROWN:
            var scale = Float32(1.0 / Float64(1 << grown[0].bits))  # (a power of two: exact)
            var places = List[Float32](capacity=room * n)
            for t in range(room):  # admission: the complex's vertices
                for j in range(n):  # admission: one place
                    places.append(_nd_mul(Float32(grown[0].digit(t, j)), scale))
            self.run.write(0, places)
        self.grown = grown^

    def points(self, k: Int) -> Int:
        """The points there are after round k (from 0)."""
        if self.form == _SEQUENCE:
            return self.more * (k + 1)
        if self.form == _WHOLE:
            return simplicial_count(self.n, 1 << k)
        return self.grown[0].rounds[k].points

    def round(mut self, k: Int, flags: Bool) raises:
        """Round k's points and their values and, with `flags`, which are below their neighbours."""
        var points = self.points(k)
        var from_ = 0 if self.form == _WHOLE else self.known  # (a finer grid numbers its vertices anew)
        var head = self.room * (self.n + 2)
        var words: List[Float32] = [Float32(from_), Float32(points)]  # PS_FIRST, PS_POINTS
        if self.form == _WHOLE:
            words.append(Float32(1 << k))
        elif self.form == _GROWN:
            ref r = self.grown[0].rounds[k]
            for t in range(self.room + 1):  # admission: every vertex's first link
                words.append(Float32(r.first[min(t, points)]))
            for e in range(len(r.links)):  # admission: the links
                words.append(Float32(r.links[e]))
        self.run.write(head, words)
        if self.form == _WHOLE:
            if self.fun.on:
                many_round[SU_SIMPLICIAL_ASK, SU_POOL_TAKE](self.run, self.fun, points, self.span, self.work)
            else:
                self.run.run[SU_SIMPLICIAL_VALUE](points, self.work)
        else:
            if self.form == _SEQUENCE:
                self.run.points(self.table, from_, points - from_, from_ * self.n)
            if self.fun.on:
                many_round[SU_POOL_ASK, SU_POOL_TAKE](self.run, self.fun, points - from_, self.span, self.work)
            else:
                self.run.run[SU_POOL_VALUE](points - from_, self.work)
        if self.rules.on:
            many_round[SU_POOL_RULES_ASK, SU_POOL_RULES_TAKE](self.run, self.rules, points - from_, self.span, self.ruled)
        elif self.ruled > 0:
            self.run.run[SU_POOL_RULES](points - from_, self.ruled)
        self.known = points
        if not flags:
            return
        if self.form == _SEQUENCE:
            self.run.run[SU_POOL](points, points * points * self.n)
        elif self.form == _WHOLE:
            self.run.run[SU_SIMPLICIAL_POOL](points, 3 * self.n << self.n)
        else:
            self.run.run[SU_COMPLEX_POOL](points, 0)

    def star(self, k: Int, i: Int, place: List[Float32], mut lo: List[Float32], mut hi: List[Float32]):
        """scipy's `construct_lcb_simplicial`: the box the neighbours of vertex i leave around it, in the unit box."""
        lo = List[Float32](length=self.n, fill=Float32(0))
        hi = List[Float32](length=self.n, fill=Float32(1))
        if self.form == _WHOLE:  # the nearest neighbours are half a cell away in every variable
            var half = Float32(0.5 / Float64(1 << k))
            for j in range(self.n):  # small-loop(over the variables)
                lo[j] = max(_nd_sub(place[j], half), Float32(0))
                hi[j] = min(_nd_add(place[j], half), Float32(1))
            return
        ref g = self.grown[0]
        var scale = Float32(1.0 / Float64(1 << g.bits))
        for e in range(g.rounds[k].first[i], g.rounds[k].first[i + 1]):  # small-loop(over one vertex's neighbours)
            for j in range(self.n):  # small-loop(over the variables)
                var x = _nd_mul(Float32(g.digit(Int(g.rounds[k].links[e]), j)), scale)
                if x < place[j]:
                    lo[j] = max(lo[j], x)
                elif x > place[j]:
                    hi[j] = min(hi[j], x)


# ---------------------------------------------------------------- the local searches


struct _Minima(Movable):
    """The local minima found, a row each, their values, and what they took. `scheme`: how the searches form the
    constraint's Jacobian (difference_body.mojo DIFF_*); `asked`: the constraint, where its program calls the library (lane
    w1264)."""

    var n: Int
    var scheme: Int
    var asked: AskedObjective
    var bound: LentParts  # the function's args that lie on the device, their places in its plan (optimize/many_asked.mojo `many_plan`)
    var x: List[Float32]
    var fun: List[Float32]
    var nfev: Int

    def __init__(out self, n: Int, scheme: Int, var asked: AskedObjective, var bound: LentParts):
        self.bound = bound^
        self.n = n
        self.scheme = scheme
        self.asked = asked^
        self.x = List[Float32]()
        self.fun = List[Float32]()
        self.nfev = 0


def _descend[DEVICE: Bool](call: SearchCall, starts: List[Float32], limits: List[Float32], c: _Criteria,
                           plan: List[Float32], rules: List[Float32], sides: List[Float32], mut found: _Minima,
                           mut notes: SearchNotes) raises:
    """The local searches from `starts` (n words each) inside `limits` (lb, ub: one box for all, or a start's behind another's),
    as one batch."""
    var n = found.n
    var count = len(starts) // n
    if len(rules) > 0:
        var p = RuledProblem(n)
        p.bounds = limits.copy()
        if call.q[unsafe_offset=S_OWN + 2] > 0:
            p.maxiter = call.q[unsafe_offset=S_OWN + 2]
        if c.ftol >= 0.0:
            p.acc = c.ftol
        var answer = many_descent[DEVICE](call, p, starts, count, plan, found.bound, rules, found.asked, sides, found.scheme)
        for e in range(count):  # driver-loop: over the starts (PACK of their answers)
            found.nfev += answer.nfev(e)
            found.fun.append(answer.fun(e))
            found.x.extend(answer.x(e))
        return
    var pairs = List[Float32](capacity=2 * n)
    for j in range(n):  # admission: the variables' bounds
        pairs.append(limits[j])
        pairs.append(limits[n + j])
    var solve = InnerCall()
    var batch: List[Int] = [count, n]
    var two: List[Int] = [n, 2]
    solve.lend(0, starts, batch)
    if len(limits) > 2 * n:  # (an inner request's form: optimize_fn_entry.mojo)
        var each: List[Int] = [count, 2, n]
        solve.lend(4, limits, each)
    else:
        solve.lend(4, pairs, two)
    if call.q[unsafe_offset=S_OWN + 2] > 0:
        solve.option("maxiter", Float64(call.q[unsafe_offset=S_OWN + 2]))
    if c.ftol >= 0.0:
        solve.option("ftol", c.ftol)
    solve.minimize(call, call.q[unsafe_offset=S_FUN], MIN_LBFGS)
    _ = len(starts)
    _ = len(limits)
    _ = len(pairs)
    var xs = solve.numbers("x", count * n)
    var fs = solve.numbers("fun", count)
    # (of a call whose args lie on the device minimize leaves its counts there too, as x and fun: the field's host bytes,
    # read here whatever it was, are then none: lane w1411)
    var counts = _wholes(solve, "nfev", count)
    for e in range(count):  # driver-loop: over the starts (PACK of their answers)
        found.nfev += Int(counts[e])
        found.fun.append(fs[e])
        for j in range(n):  # PACK: one local minimum
            found.x.append(xs[e * n + j])
    solve.done(notes)


def _by_value(values: List[Float32]) -> List[Int]:
    """The places of `values` in ascending order, equal ones in their own (a pool of a few points)."""
    var order = List[Int]()
    for k in range(len(values)):  # small-loop(over the pool)
        var at = len(order)
        while at > 0 and values[order[at - 1]] > values[k]:  # small-loop(one insertion)
            at -= 1
        order.insert(at, k)
    return order^


def _begun(mut begun: List[Float32], sample: List[Float32], i: Int, n: Int) -> Bool:
    """Whether a search has begun at the place of vertex i, in this round or one before; it has from now on. (The
    places are exact, and the starts of a whole call are few.)"""
    for k in range(len(begun) // n):  # small-loop(over the starts done)
        var same = True
        for j in range(n):  # small-loop(over the variables)
            same = same and begun[k * n + j] == sample[i * n + j]
        if same:
            return True
    for j in range(n):  # small-loop(over the variables)
        begun.append(sample[i * n + j])
    return False


@always_inline
def _placed_one(sample: List[Float32], i: Int, limits: List[Float32], n: Int, j: Int) -> Float32:
    """Coordinate j of sampled point i in the box, as optimize/direct_body.mojo `_at` places it."""
    var width = _nd_sub(limits[n + j], limits[j])
    return _nd_add(limits[j], _nd_mul(sample[i * n + j], width))


def _placed(sample: List[Float32], i: Int, limits: List[Float32], n: Int) -> List[Float32]:
    """Sampled point i in the box."""
    var x = List[Float32](capacity=n)
    for j in range(n):  # PACK: one point
        x.append(_placed_one(sample, i, limits, n, j))
    return x^


struct _Pool(Movable):
    """The flagged points no search has begun at: their numbers, their places in the unit box, their values."""

    var n: Int
    var which: List[Int]
    var places: List[Float32]
    var values: List[Float32]

    def __init__(out self, n: Int):
        self.n = n
        self.which = List[Int]()
        self.places = List[Float32]()
        self.values = List[Float32]()

    def add(mut self, i: Int, sample: List[Float32], value: Float32):
        self.which.append(i)
        self.values.append(value)
        for j in range(self.n):  # small-loop(over the variables)
            self.places.append(sample[i * self.n + j])

    def next(self, found: _Minima, limits: List[Float32], first: Bool) -> Int:
        """scipy's order: the lowest point first, then the one farthest from the last local minimum."""
        var pick = 0
        var most = Float32(-1)
        for e in range(len(self.which)):  # small-loop(over the pool)
            if first:
                if self.values[e] < self.values[pick]:
                    pick = e
                continue
            var far = Float32(0)
            for j in range(self.n):  # small-loop(over the variables)
                var d = _nd_sub(_placed_one(self.places, e, limits, self.n, j), found.x[len(found.x) - self.n + j])
                far = _nd_add(far, _nd_mul(d, d))
            if far >= most:
                most = far
                pick = e
        return pick

    def take(mut self, e: Int) -> List[Float32]:
        """Point e leaves the pool; its place."""
        _ = self.which.pop(e)
        _ = self.values.pop(e)
        var place = List[Float32](capacity=self.n)
        for _ in range(self.n):  # small-loop(over the variables)
            place.append(self.places.pop(e * self.n))
        return place^


# ---------------------------------------------------------------- shgo


def _form(kind: Int, n: Int, more: Int, planned: Int, open: Bool) -> Int:
    """How the points are made: a complex in closed form where scipy's has one (module note)."""
    if kind != 2:
        return _SEQUENCE
    if more == 0 and n <= 2:
        return _WHOLE
    if planned == 1 and not open and (more == 0 or more == (1 << n) + 1):
        return _WHOLE
    return _GROWN


def _sample[DEVICE: Bool](call: SearchCall, a: List[Float32], q: List[Int32], n: Int, more: Int, planned: Int,
                          open: Bool, plan: List[Float32], parts: LentParts, rules: List[Float32], rule_words: Int,
                          mut short: Bool) raises -> _Sample[DEVICE]:
    """Room for `planned` rounds, or, where only a criterion ends them (`open`), for as many as fit (`short`)."""
    var kind = call.q[unsafe_offset=S_METHOD]
    var form = _form(kind, n, more, planned, open)
    var rounds = planned
    var room = 0
    short = False
    var grown = List[SimplicialComplex]()
    var most = min(SEARCH_MOST, OPT_WS_WORDS // (n + 2))
    if form == _SEQUENCE:
        if open and more * rounds > _SAMPLED:
            rounds = max(_SAMPLED // more, 1)
            short = True
        if more > _SAMPLED or rounds > _SAMPLED or more * rounds > _SAMPLED:
            raise call.refuse("at most 65536 points are sampled: every one is compared with every other")
        room = more * rounds
    elif form == _WHOLE:
        if n > SIMPLICIAL_MOST:
            raise call.refuse("sampling_method='simplicial' takes at most " + String(SIMPLICIAL_MOST) + " variables")
        rounds = 0
        while rounds < planned and simplicial_count(n, 1 << rounds) <= most:  # admission: the rounds, a few
            room = simplicial_count(n, 1 << rounds)
            rounds += 1
    else:
        if n > COMPLEX_MOST:
            raise call.refuse("sampling_method='simplicial' takes at most " + String(COMPLEX_MOST) + " variables beyond "
                              + "the first triangulation (n=100 or None, and iters=1)")
        grown.append(SimplicialComplex(n, more, planned, most))
        rounds = len(grown[0].rounds)
        room = grown[0].rounds[rounds - 1].points if rounds > 0 else 0
    if form != _SEQUENCE and rounds < planned:
        if not open or rounds < 1:
            raise call.refuse("the complex of round " + String(rounds + 1) + " has more than " + String(most)
                              + " vertices: use fewer iters, or sampling_method='sobol'")
        short = True
    var slots = Int(q[PQ_SLOTS])
    var scratch = pool_scratch(n, slots, room) if form == _SEQUENCE else simplicial_scratch(n, slots)
    scratch = max(scratch, rule_words)
    var table = sobol_table(n, False, UInt64(0), on_device=DEVICE) if kind == 0 else halton_table(n, False, UInt64(0))
    return _Sample[DEVICE](a, q, n, form, more, rounds, room, scratch, table^, grown^, len(plan) + n, len(rules),
                           ManyAsked[DEVICE](plan, call.where), ManyAsked[DEVICE](rules, call.where), parts, call.where)


def shgo_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy's SHGO (module note)."""
    var n = 0
    var limits = _pairs(call, 0, n)
    for j in range(n):  # admission: the bounds
        if not _finite(limits[j]) or not _finite(limits[n + j]) or not (limits[j] < limits[n + j]):
            raise call.refuse("the bounds must be finite, each lower one below its upper one")
    var bound = LentParts()  # (args that lie on the device)
    var parts = LentParts()
    var plan = many_plan(call, S_FUN, "func", n, bound)  # (lane w1264: of a function that calls the library, its asking plan)
    var sobol = call.q[unsafe_offset=S_METHOD] == 0
    var simplicial = call.q[unsafe_offset=S_METHOD] == 2
    var more = call.q[unsafe_offset=S_OWN]
    var iters = call.q[unsafe_offset=S_OWN + 1]
    if more < 0 or iters < 1:
        raise call.refuse("n and iters must be at least 1")
    if simplicial and n > SIMPLICIAL_MOST:
        raise call.refuse("sampling_method='simplicial' takes at most " + String(SIMPLICIAL_MOST) + " variables")
    if more == 0 and not simplicial:  # n None
        more = 100
    elif more == 100 and simplicial:  # scipy reads its default as the first triangulation's vertices
        more = (1 << n) + 1
    if sobol:
        var two = 1
        while two < more:  # small-loop(over the powers of two: a Sobol sample's balance)
            two *= 2
        more = two
        if n > SOBOL_MAX_DIM:
            raise call.refuse("sampling_method='sobol' takes at most " + String(SOBOL_MAX_DIM) + " variables")
    var rules = List[Float32]()
    var sides = List[Float32]()
    var rule_scheme = 0
    var rule_asked = AskedObjective()
    var notes = SearchNotes()
    if call.q[unsafe_offset=S_FUN2] != 0:
        var constraint = search_constraint(call, "the constraint's function")  # (lane w813: a NonlinearConstraint too)
        var ignored = constraint.ignored()
        if ignored.byte_length() > 0:
            notes.add(ignored^, MEMBER_NOTICE_CATEGORY_OPTIMIZE)
        rule_scheme = constraint.jac  # (the local searches' SLSQP reads it, as minimize's)
        swap(rule_asked, constraint.asked)
        if rule_asked.on:  # lane w1264: a constraint that calls the library
            rules = many_asked_plan(rule_asked, List[Float32](), n, call.where, "the constraint")
        else:
            swap(rules, constraint.plan)
            call.variables(rules, "the constraint", n)
        swap(sides, constraint.limits)
        if len(sides) == 0:
            sides = _two_sides(call, 5, 6, plan_values(rules))
    elif call.given(5) or call.given(6):
        raise call.refuse("a constraint is the triple (fun, lb, ub): its function is missing")
    var c = _Criteria(call, notes)
    var open = c.replace_iters()
    var planned = iters
    if open:  # the rounds a count ends at; else a few at first, and more as they are needed
        planned = _AHEAD if more > 0 else 2  # (a whole refinement multiplies the vertices by 2^n)
        if c.maxiter > 0:
            planned = c.maxiter
        elif more > 0 and (c.maxev > 0 or (c.maxfev > 0 and len(rules) == 0)):
            var most = min(c.maxev if c.maxev > 0 else SEARCH_MOST,
                           c.maxfev if c.maxfev > 0 and len(rules) == 0 else SEARCH_MOST)
            planned = (most + more - 1) // more
    var a = limits.copy()
    var q = List[Int32](length=PQ_LEN, fill=Int32(0))
    q[PQ_N] = Int32(n)
    q[PQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[PQ_PLAN]), parts)
    q[PQ_SLOTS] = Int32(plan_slots(plan))
    var rule_words = 0
    if len(rules) > 0:
        q[PQ_RULES] = Int32(block_put(a, rules))
        q[PQ_SIDES] = Int32(block_put(a, sides))
        q[PQ_RULE_COUNT] = Int32(len(sides) // 2)
        q[PQ_DROP] = Int32(1 if c.drop else 0)
        rule_words = n + len(sides) // 2 + plan_slots(rules)
    var short = False
    var s = _sample[DEVICE](call, a, q, n, more, planned, open, plan, parts, rules, rule_words, short)
    var found = _Minima(n, rule_scheme, rule_asked^, bound^)
    var pool = _Pool(n)
    var done = List[Bool]()
    var begun = List[Float32]()  # the starts done of whole triangulations, by their places: a vertex's number changes
    #                              with the round
    var sampled = 0
    var allowed = 0  # the points the constraints allow, which are scipy's count of evaluations
    var f_low = _nd_inf()
    var x_low = List[Float32]()
    var k = 0
    while True:  # driver-loop: over the rounds
        if k == s.rounds:  # only a criterion ends them, and none has yet
            if short:
                notes.add(call.where + ": the sample has reached the most points there are, " + String(s.room)
                          + ", before the options ended the search", MEMBER_NOTICE_CATEGORY_USER)
                break
            s = _sample[DEVICE](call, a, q, n, more, 2 * k, open, plan, parts, rules, rule_words, short)
            if k == s.rounds:
                continue
        var last = not open and k + 1 == iters  # (with minimize_every_iter False the searches wait for the end)
        var look = c.every or open or last
        s.round(k, look)
        var points = s.points(k)
        var sample = s.run.words_queue(0, points * n)  # (home behind the next line's wait: one wait a round, not two)
        var values = s.run.words(s.room * n, 2 * s.room if look else points)
        if s.form == _WHOLE:
            sampled += points
        else:
            sampled = points
        allowed = points
        var low = -1
        f_low = _nd_inf()
        while len(done) < points:  # admission: the round's new points
            done.append(False)
        for i in range(points):  # driver-loop: over the sampled points' values (which starts the next batch has)
            if values[i] < f_low:
                f_low = values[i]
                low = i
            if values[i] == _nd_inf():
                allowed -= 1
        if low >= 0:
            x_low = _placed(sample, low, limits, n)
        var before = len(found.fun)
        k += 1
        if c.every or last:
            _flagged(s, values, sample, done, begun, pool)
            _search_pool[DEVICE](call, s, k - 1, pool, limits, c, plan, rules, sides, found, notes)
        if _ended(c, open, iters, k, points, allowed, len(found.fun) - before, f_low, found, notes):
            if not c.every and not last:
                _flagged(s, values, sample, done, begun, pool)
                _search_pool[DEVICE](call, s, k - 1, pool, limits, c, plan, rules, sides, found, notes)
            break
    _mint(call, notes, found, f_low, x_low, len(rules) > 0, (sampled if len(rules) == 0 else allowed), k)


def _flagged[DEVICE: Bool](s: _Sample[DEVICE], values: List[Float32], sample: List[Float32], mut done: List[Bool],
                           mut begun: List[Float32], mut pool: _Pool):
    """The flagged points of a round that no search began at, into the pool."""
    for i in range(len(sample) // s.n):  # driver-loop: over the flags of the sampled points
        if values[s.room + i] == Float32(0):
            continue
        if s.form == _WHOLE:
            if _begun(begun, sample, i, s.n):
                continue
        elif done[i]:
            continue
        else:
            done[i] = True
        pool.add(i, sample, values[i])


def _search_pool[DEVICE: Bool](call: SearchCall, s: _Sample[DEVICE], k: Int, mut pool: _Pool, limits: List[Float32],
                               c: _Criteria, plan: List[Float32], rules: List[Float32], sides: List[Float32],
                               mut found: _Minima, mut notes: SearchNotes) raises:
    """The local searches from the pool after round k: all of them, or options['local_iter'] of them."""
    var n = s.n
    if len(pool.which) == 0:
        return
    if s.form == _SEQUENCE and c.local == 0:  # one box: one batch, the lowest first
        var order = _by_value(pool.values)
        var starts = List[Float32](capacity=len(order) * n)
        for e in range(len(order)):  # driver-loop: over the pool (its starts as one batch)
            var x = _placed(pool.places, order[e], limits, n)
            for j in range(n):  # admission: one start
                starts.append(x[j])
        pool = _Pool(n)
        _descend[DEVICE](call, starts, limits, c, plan, rules, sides, found, notes)
        return
    var most = len(pool.which)
    if c.local == 0:  # every star is searched, whatever the others find: one batch, each in its own box
        var starts = List[Float32](capacity=most * n)
        var boxes = List[Float32](capacity=2 * most * n)
        for e in range(most):  # driver-loop: over the pool (its starts and their boxes as one batch)
            starts.extend(_placed(pool.places, e, limits, n))
            var place = List[Float32](capacity=n)
            for j in range(n):  # admission: one point's place
                place.append(pool.places[e * n + j])
            boxes.extend(_star_box(s, k, pool.which[e], place, limits))
        var before = len(found.fun)
        _descend[DEVICE](call, starts, boxes, c, plan, rules, sides, found, notes)
        # the minima in scipy's order, which the next point's distance from the last minimum decides
        var xs = List[Float32](capacity=most * n)
        var fs = List[Float32](capacity=most)
        var left = List[Int](capacity=most)
        for e in range(most):  # PACK: the batch's answers
            left.append(e)
            fs.append(found.fun[before + e])
            for j in range(n):  # PACK: one minimum
                xs.append(found.x[(before + e) * n + j])
        found.fun.resize(before, Float32(0))
        found.x.resize(before * n, Float32(0))
        for turn in range(most):  # driver-loop: over the minima (PACK in that order)
            var pick = pool.next(found, limits, turn == 0)
            _ = pool.take(pick)
            var e = left.pop(pick)
            found.fun.append(fs[e])
            for j in range(n):  # PACK: one minimum
                found.x.append(xs[e * n + j])
        return
    for e in range(min(c.local, most)):  # driver-loop: over the searches (each waits for the last one's end, which says which is next)
        var pick = pool.next(found, limits, e == 0)
        var i = pool.which[pick]
        var place = pool.take(pick)
        var start = _placed(place, 0, limits, n)
        var box = limits.copy() if s.form == _SEQUENCE else _star_box(s, k, i, place, limits)
        _descend[DEVICE](call, start, box, c, plan, rules, sides, found, notes)


def _star_box[DEVICE: Bool](s: _Sample[DEVICE], k: Int, i: Int, place: List[Float32], limits: List[Float32]) -> List[Float32]:
    """The box (lb, ub) the star of vertex i, at `place` in the unit box, leaves its search in round k."""
    var n = s.n
    var lo = List[Float32]()
    var hi = List[Float32]()
    s.star(k, i, place, lo, hi)
    var box = _placed(lo, 0, limits, n)
    var upper = _placed(hi, 0, limits, n)
    for j in range(n):  # admission: the star's box
        box.append(upper[j] if hi[j] < Float32(1) else limits[n + j])
    return box^


def _ended(c: _Criteria, open: Bool, iters: Int, k: Int, points: Int, allowed: Int, growth: Int, f_low: Float32,
           found: _Minima, mut notes: SearchNotes) -> Bool:
    """scipy's `stopping_criteria` after k rounds."""
    if not open:
        return k >= iters
    var over = (c.maxiter > 0 and k >= c.maxiter) or (c.maxfev > 0 and allowed >= c.maxfev) or (
        c.maxev > 0 and points >= c.maxev)
    if c.minhgrd >= 0 and len(found.fun) > 0 and growth <= c.minhgrd:
        over = True
    if c.f_known:
        var least = f_low
        for e in range(len(found.fun)):  # small-loop(over the local minima)
            least = min(least, found.fun[e])
        if least < _nd_inf():
            var gap = Float64(least)
            if c.f_min != 0.0:
                gap = (Float64(least) - c.f_min) / abs(c.f_min)
                if Float64(least) <= c.f_min and abs(gap) >= 2.0 * c.f_tol:
                    notes.add("A much lower value than expected f* = " + String(c.f_min) + " was found f_lowest = "
                              + String(least), MEMBER_NOTICE_CATEGORY_USER)
            over = over or gap <= c.f_tol
    return over


def _mint(call: SearchCall, mut notes: SearchNotes, found: _Minima, f_low: Float32, x_low: List[Float32], ruled: Bool,
          sampled: Int, rounds: Int) raises:
    """scipy's result: the local minima, least first, or the lowest sampled point where no search began."""
    var n = found.n
    var fields = List[ResultArray]()
    var texts = List[String]()
    var order = _by_value(found.fun)
    var ok = len(order) > 0
    var x = x_low.copy()
    var fun = f_low
    if ok:
        texts.append("Optimization terminated successfully.")
        fun = found.fun[order[0]]
        x = List[Float32](length=n, fill=Float32(0))
        for j in range(n):  # PACK: the least minimum
            x[j] = found.x[order[0] * n + j]
    elif ruled and len(x) == 0:
        raise Error("ValueError: " + call.where + ": no sampled point meets the constraints: raise n or iters")
    else:
        texts.append("Failed to find a feasible minimizer point. Lowest sampling point = " + String(f_low))
    if len(x) == 0:  # no sampled value is a number
        x = List[Float32](length=n, fill=_nd_inf() - _nd_inf())
    var xs = List[Float32](capacity=len(found.x))
    var fs = List[Float32](capacity=len(found.fun))
    for e in range(len(order)):  # PACK: the local minima, ascending
        fs.append(found.fun[order[e]])
        for j in range(n):  # PACK: one of them
            xs.append(found.x[order[e] * n + j])
    var rows: List[Int] = [len(order), n]
    fields.append(opt_put("x", x, 0, _vector(n)))
    fields.append(opt_put("xl", xs, 0, rows))
    fields.append(opt_put_one("fun", fun))
    fields.append(opt_put("funl", fs, 0, _vector(len(fs))))
    fields.append(opt_put_flag("success", ok))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_int("nfev", sampled + found.nfev))
    fields.append(opt_put_int("nlfev", found.nfev))
    fields.append(opt_put_int("nljev", found.nfev))
    fields.append(opt_put_int("nlhev", 0))
    fields.append(opt_put_int("nit", rounds))
    notes.mint(fields^, call.result)
