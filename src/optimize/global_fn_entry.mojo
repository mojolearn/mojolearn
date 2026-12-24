# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's global searches behind the C interface (lane w750, 2026-12-23; scipy 1.18.1:
_differentialevolution.py, _dual_annealing.py, _basinhopping.py, _shgo.py, _direct_py.py, _optimize.py `brute`), on the
call's own column (optimize/search_run.mojo) over optimize/evolve_body.mojo, hops_body.mojo and direct_body.mojo.

THE FUNCTION is a UserObjective of one value; bounds are scipy's sequence of (min, max) pairs, (n, 2). A generation of
differential_evolution (updating='deferred'), brute's grid, shgo's sample and the new points of an iteration of direct are
evaluated a point a unit in one launch; a walk of basinhopping or dual_annealing is a chain by definition, each step from
the last, so one unit a start; so is a generation with updating='immediate'. The local searches after them (polish, finish,
shgo's pool) are minimize's own operations over the column's family table (optimize/inner_call.mojo), shgo's pool as one
batch of starts.

EVERY SEARCH IS DETERMINISTIC: rng=None is the fixed seed of core/seed_none.mojo.

THE REQUEST (optimize/search_request.mojo): array 0 bounds (brute: ranges; basinhopping: x0); each function states its
other words beside its reading. ON THE HOST, once per call: the admission, one read of the state (a generation's few
words, now and then) and the PACK of the answers."""
from std.math import ceil, floor
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub, identical_exp64, identical_log64
from core.fn_f5_shared import f5_mint, f5_text_field
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_store import ResultArray
from core.tails64 import log_gamma
from optimize.direct_body import (
    DIRECT_FMIN, DIRECT_LEVEL, DIRECT_MAXFUN, DIRECT_MAXITER, DIRECT_VOLUME, PQ_LEN, PQ_N, PQ_PLAN, PQ_ROOM, PQ_SLOTS,
    PS_LEN, TF_EPS, TF_FMIN, TF_FMIN_RTOL, TF_LEN, TF_SIDE, TF_VOL, TI_CODE, TI_DIVIDED, TI_FUN, TI_LEN,
    TI_NEW, TI_NFEV, TI_NIT, TQ_BIASED, TQ_LEN, TQ_MAXFUN, TQ_N, TQ_PLAN, direct_capacity, direct_scratch,
    direct_state, pool_scratch,
)
from optimize.evolve_body import (
    BQ_COUNTS, BQ_N, BQ_PLAN, BQ_TOTAL, DE_CHUNKS, DF_ATOL, DF_CROSS, DF_LEN, DF_MUTATE_LO, DF_MUTATE_SPAN, DF_TOL,
    DQ_E, DQ_EXPONENTIAL, DQ_LATIN, DQ_LEN, DQ_LIMITS, DQ_MEMBERS, DQ_N, DQ_PLAN, DQ_RULES, DQ_RULE_COUNT,
    DQ_RULE_LIMITS, DQ_RULE_SLOTS, DQ_SEED_LO, DQ_SLOTS, DQ_STRATEGY, DQ_X, DS_BEST, DS_DONE, DS_LEN,
    DS_NFEV, DS_STEP, de_scratch,
)
from optimize.fn_shared import opt_put, opt_put_column, opt_put_flag, opt_put_int, opt_put_one
from optimize.hops_body import (
    ANNEAL_MAXFUN, ANNEAL_MAXFUN_DUAL, ANNEAL_MAXFUN_LOCAL, ANNEAL_NO_START, HF_ACCEPT, HF_FACTOR, HF_FACTOR4,
    HF_FACTOR6, HF_FTOL, HF_GTOL, HF_LEN, HF_RESTART, HF_STEP, HF_T, HF_T1, HF_TARGET, HF_VISIT, HI_CODE, HI_FAILURES,
    HI_FUN, HI_NFEV, HI_NIT, HI_NJEV, HI_OK, HOP_SETTLED, HQ_BOUNDS, HQ_INTERVAL, HQ_ITER, HQ_LEN, HQ_LOCAL_ITER,
    HQ_MAXFUN, HQ_N, HQ_NO_LOCAL, HQ_PLAN, HQ_SEED_LO, HQ_SLOTS, HQ_SUCCESS, HQ_X0, hop_row, hop_scratch,
)
from optimize.free_fn_run import free_hop_request
from optimize.hop_free_body import hop_free_scratch
from optimize.hop_local_body import hop_local_scratch
from optimize.hop_local_words import hop_local_words, hop_method_bounds, hop_method_gradient
from optimize.inner_call import InnerCall
from optimize.minimize_methods_entry import opt_method_name
from optimize.opt_batch_run import opt_out_shape
from optimize.rules_fn_run import RuledProblem, ruled_solve
from optimize.search_cells import (
    SU_ANNEAL, SU_DE_FOLD, SU_DE_JUDGE, SU_DE_MEAN, SU_DE_PLACE, SU_DE_SCORE, SU_DE_SHOW, SU_DE_SPREAD, SU_DE_TRIAL,
    SU_DE_WALK, SU_DIRECT_CHOOSE, SU_DIRECT_CLOSE, SU_DIRECT_END, SU_DIRECT_MARK, SU_DIRECT_OPEN, SU_DIRECT_PLACE,
    SU_DIRECT_PLAN, SU_DIRECT_SCAN, SU_DIRECT_SPLIT, SU_DIRECT_VALUE, SU_GRID_AXIS, SU_GRID_FOLD, SU_GRID_VALUE,
    SU_HOP_BFGS, SU_HOP_FREE, SU_HOP_LBFGS, SU_HOP_LINE, SU_HOP_TRUST, SU_POOL, SU_POOL_VALUE, SU_SIMPLICIAL_POOL,
    SU_SIMPLICIAL_VALUE,
)
from optimize.search_request import (
    S_FULL, S_FUN, S_FUN2, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, block_put, plan_slots, plan_values,
)
from optimize.search_run import SearchRun
from optimize.simplicial_body import SIMPLICIAL_LEN, SIMPLICIAL_MOST, simplicial_count, simplicial_scratch
from optimize.words import (
    MIN_COBYLA, MIN_DOGLEG, MIN_LBFGS, MIN_NELDER_MEAD, MIN_SLSQP, OPT_WS_WORDS, XF_C1, XF_C2, XF_GTOL, XF_NORM,
)
from randstreams.qmc import SOBOL_MAX_DIM, halton_table, sobol_table

#: the generations between two reads of a device's state words (a read waits for the queue)
comptime _GENERATIONS_PER_READ = 16


def _pairs(call: SearchCall, k: Int, mut n: Int) raises -> List[Float32]:
    """Array k, scipy's sequence of (min, max) pairs, as lb (n words) then ub (n)."""
    if not call.given(k):
        raise Error("TypeError: " + call.where + ": bounds is required")
    var shape = call.shape(k)
    if len(shape) != 2 or shape[1] != 2 or shape[0] < 1:
        raise call.refuse("bounds must be a sequence of (min, max) pairs, one a variable: shape (n, 2)")
    n = shape[0]
    var src = call.array(k)
    var l = List[Float32](length=2 * n, fill=Float32(0))
    for j in range(n):  # admission: the variables' bounds
        l[j] = src[2 * j]
        l[n + j] = src[2 * j + 1]
    return l^


def _finite(v: Float32) -> Bool:
    return v > -_nd_inf() and v < _nd_inf()


def _vector(n: Int) -> List[Int]:
    return List[Int](length=1, fill=n)


def _seed_words(call: SearchCall, mut q: List[Int32], low: Int) raises:
    """The seed's two words at q[low], q[low + 1]."""
    var seed = call.seed()
    q[low] = (seed & UInt64(0xFFFFFFFF)).cast[DType.uint32]().cast[DType.int32]()
    q[low + 1] = (seed >> UInt64(32)).cast[DType.uint32]().cast[DType.int32]()


# ---------------------------------------------------------------- differential_evolution


def evolution_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy's `DifferentialEvolutionSolver`. Arrays 0 bounds, 1 mutation, 2 init_population, 3 x0, 4 integrality, 5 and
    6 the constraint program's lb and ub; ints 73 that program, 84 the strategy, 85 maxiter, 86 popsize, 87 polish, 88
    init (0 Latin hypercube, 1 Sobol, 2 Halton, 3 random), 89 updating (0 'deferred', 1 'immediate'); floats 0 tol,
    1 recombination, 2 atol."""
    var n = 0
    var limits = _pairs(call, 0, n)
    for k in range(2 * n):  # admission: the bounds
        if not _finite(limits[k]):
            raise Error("ValueError: bounds should be a sequence containing finite real valued (min, max) pairs for each "
                        + "value in x")
    var fixed = 0
    for j in range(n):  # admission: the bounds, in order
        if limits[j] > limits[n + j]:
            raise call.refuse("each lower bound must be at most its upper bound")
        fixed += 1 if limits[j] == limits[n + j] else 0
    var plan = call.objective(S_FUN, "func", n)
    var lo_scale = Float32(0.5)
    var hi_scale = Float32(1)
    if call.given(1):
        var m = call.array(1)
        var last = len(m) - 1
        if last < 0 or last > 1 or not (m[0] >= Float32(0) and m[0] < Float32(2)) or not (
                m[last] >= Float32(0) and m[last] < Float32(2)):
            raise Error("ValueError: The mutation constant must be a float in U[0, 2), or specified as a tuple(min, max) "
                        + "where min < max and min, max are in U[0, 2).")
        lo_scale = min(m[0], m[last])  # (scipy sorts the pair)
        hi_scale = max(m[0], m[last])
    var cross = call.f[1]
    if not (cross >= 0.0 and cross <= 1.0):
        raise call.refuse("recombination must be in [0, 1], got " + String(cross))
    var maxiter = call.q[S_OWN + 1]
    var popsize = call.q[S_OWN + 2]
    if maxiter < 0 or maxiter >= SEARCH_MOST:
        raise call.refuse("maxiter must be in [0, 16777216), got " + String(maxiter))
    if popsize < 1:
        raise call.refuse("popsize must be at least 1, got " + String(popsize))
    # integral variables: their bounds move to the integers inside, and draws cover half a unit on each side
    var whole = List[Float32](length=n, fill=Float32(0))
    var integral = 0
    if call.given(4):
        var flags = call.array(4)
        if len(flags) != 1 and len(flags) != n:
            raise call.refuse("integrality must hold one flag, or one a variable")
        for j in range(n):  # admission: the variables
            if flags[j if len(flags) == n else 0] == Float32(0):
                continue
            var lb = Float32(ceil(Float64(limits[j])))
            var ub = Float32(floor(Float64(limits[n + j])))
            if not (ub >= lb):
                raise Error("ValueError: One of the integrality constraints does not have any possible integer values "
                            + "between the lower/upper bounds.")
            whole[j] = Float32(1)
            integral += 1
            limits[j] = lb
            limits[n + j] = ub
    var rules = List[Float32]()
    var rule_limits = List[Float32]()
    var rule_count = 0
    if call.q[S_FUN2] != 0:
        rules = call.program(S_FUN2, "the constraint's function")
        call.variables(rules, "the constraint", n)
        rule_count = plan_values(rules)
        rule_limits = _two_sides(call, 5, 6, rule_count)
    elif call.given(5) or call.given(6):
        raise call.refuse("a constraint is the triple (fun, lb, ub): its function is missing")
    var init = call.q[S_OWN + 4]
    var members = max(5, popsize * max(1, n - fixed))
    var given = call.given(2)
    if given:
        var ps = call.shape(2)
        if len(ps) != 2 or ps[1] != n or ps[0] < 5:
            raise Error("ValueError: The population supplied needs to have shape (S, len(x)), where S > 4.")
        members = ps[0]
    elif init == 1:
        var two = 1
        while two < members:  # small-loop(over the powers of two)
            two *= 2
        members = two
    if members > SEARCH_MOST or members * n > (1 << 30):
        raise call.refuse("the population of " + String(members) + " members is too large")
    var a = List[Float32](length=DF_LEN, fill=Float32(0))
    a[DF_MUTATE_LO] = lo_scale
    a[DF_MUTATE_SPAN] = _nd_sub(hi_scale, lo_scale)
    a[DF_CROSS] = Float32(cross)
    a[DF_TOL] = Float32(call.f[0])
    a[DF_ATOL] = Float32(call.f[2])
    var q = List[Int32](length=DQ_LEN, fill=Int32(0))
    q[DQ_LIMITS] = Int32(block_put(a, limits))
    _ = block_put(a, whole)
    q[DQ_PLAN] = Int32(block_put(a, plan))
    q[DQ_RULES] = Int32(block_put(a, rules))
    q[DQ_RULE_LIMITS] = Int32(block_put(a, rule_limits))
    q[DQ_N] = Int32(n)
    q[DQ_SLOTS] = Int32(plan_slots(plan))
    q[DQ_MEMBERS] = Int32(members)
    var strategy = call.q[S_OWN]
    q[DQ_STRATEGY] = Int32(strategy // 2)
    q[DQ_EXPONENTIAL] = Int32(strategy % 2)
    q[DQ_RULE_COUNT] = Int32(rule_count)
    var rule_slots = plan_slots(rules) if rule_count > 0 else 0
    q[DQ_RULE_SLOTS] = Int32(rule_slots)
    _seed_words(call, q, DQ_SEED_LO)
    var row = 1 + rule_count
    q[DQ_X] = Int32(DS_LEN)
    q[DQ_E] = Int32(DS_LEN + 2 * members * n)
    q[DQ_LATIN] = Int32(1 if init == 0 else 0)
    var state = DS_LEN + 2 * members * n + 2 * members * row + members
    var r = SearchRun[DEVICE](a^, q^, state, de_scratch(n, plan_slots(plan), rule_count, rule_slots), max(members, 1),
                              len(plan) + len(rules) + 8 * n)
    # the first population, in the unit cube
    if given:
        r.write(DS_LEN, _unit_words(call.array(2), limits, whole, n))
    elif init == 1:
        if n > SOBOL_MAX_DIM:
            raise call.refuse("init='sobol' takes at most " + String(SOBOL_MAX_DIM) + " variables")
        r.points(sobol_table(n, True, call.seed()), 0, members, DS_LEN)
    elif init == 2:
        r.points(halton_table(n, True, call.seed()), 0, members, DS_LEN)
    else:
        r.run[SU_DE_PLACE](members * n)
    if call.given(3):
        var x0 = call.array(3)
        if len(x0) != n:
            raise call.refuse("x0 must hold " + String(n) + " numbers, got " + String(len(x0)))
        for j in range(n):  # admission: the start inside the bounds
            if not (x0[j] >= limits[j] and x0[j] <= limits[n + j]):
                raise Error("ValueError: Some entries in x0 lay outside the specified bounds")
        r.write(DS_LEN, _unit_words(x0, limits, whole, n))
    r.run[SU_DE_SCORE](members)
    r.run[SU_DE_FOLD](DE_CHUNKS)
    r.run[SU_DE_MEAN](1)
    r.run[SU_DE_JUDGE](1)
    var immediate = call.q[S_OWN + 5] == 1
    var every = _GENERATIONS_PER_READ if DEVICE else 1
    for g in range(maxiter):  # driver-loop: over the generations (a converged run's launches do nothing)
        if immediate:
            r.run[SU_DE_WALK](1)
        else:
            r.run[SU_DE_TRIAL](members)
        r.run[SU_DE_FOLD](DE_CHUNKS)
        r.run[SU_DE_MEAN](1)
        r.run[SU_DE_SPREAD](DE_CHUNKS)
        r.run[SU_DE_JUDGE](1)
        if (g + 1) % every == 0 and r.words(DS_DONE, 1)[0] != Float32(0):
            break
    r.run[SU_DE_SHOW](members)
    var head = r.words(0, DS_LEN)
    var step = Int(head[DS_STEP])
    var last = (step - 1) & 1
    var best = Int(head[DS_BEST])
    var population = r.words(DS_LEN + (1 - last) * members * n, members * n)
    var scores = r.words(DS_LEN + 2 * members * n + last * members * row, members * row)
    var nit = step - 1
    var nfev = Int(head[DS_NFEV]) if rule_count > 0 else step * members
    var done = head[DS_DONE] != Float32(0)
    var x = List[Float32](capacity=n)
    for j in range(n):  # PACK: the best member, first in the population as scipy keeps it
        x.append(population[best * n + j])
        population[best * n + j] = population[j]
        population[j] = x[j]
    var energies = List[Float32](capacity=members)
    for i in range(members):  # PACK: the values
        energies.append(scores[(best if i == 0 else (0 if i == best else i)) * row])
    var fun = energies[0]
    var worst = Float32(0)
    for k in range(rule_count):  # PACK: the best member's violations
        worst = max(worst, scores[best * row + 1 + k])
    var notes = SearchNotes()
    var jac = List[Float32]()
    if call.q[S_OWN + 3] != 0 and integral < n:
        if worst > Float32(0):
            notes.add("differential evolution didn't find a solution satisfying the constraints, attempting to polish "
                      + "from the least infeasible solution", MEMBER_NOTICE_CATEGORY_USER)
        for j in range(n):  # admission: an integral variable stays where it is
            if whole[j] != Float32(0):
                limits[j] = x[j]
                limits[n + j] = x[j]
        var better = False
        var fp = Float32(0)
        var xp = List[Float32]()
        var gp = List[Float32]()
        if rule_count > 0:
            var p = RuledProblem(n)
            p.bounds = limits.copy()
            p.slots_of(plan, List[Float32](), rules)
            p.limits = rule_limits.copy()
            var answer = ruled_solve[DEVICE](p, x, 1, plan, List[Float32](), rules)
            nfev += answer.nfev(0)
            fp = answer.fun(0)
            better = answer.ok(0)
            xp = answer.x(0)
            gp = answer.jac(0)
        else:
            var pairs = List[Float32](capacity=2 * n)
            for j in range(n):  # admission: the variables' bounds
                pairs.append(limits[j])
                pairs.append(limits[n + j])
            var solve = InnerCall()
            var two: List[Int] = [n, 2]
            solve.lend(0, x, _vector(n))
            solve.lend(4, pairs, two)
            solve.minimize(call, call.q[S_FUN], MIN_LBFGS)
            _ = len(pairs)
            nfev += solve.whole("nfev")
            fp = solve.number("fun")
            better = solve.whole("success") != 0
            xp = solve.numbers("x", n)
            gp = solve.numbers("jac", n)
            solve.done(notes)
        better = better and (fp < fun or (rule_count > 0 and worst > Float32(0)))
        for j in range(n):  # admission: the polished point inside the bounds
            better = better and xp[j] >= limits[j] and xp[j] <= limits[n + j]
        if better:
            fun = fp
            energies[0] = fp
            for j in range(n):  # PACK: the polished point
                x[j] = xp[j]
                population[j] = xp[j]
            jac = gp^
            worst = Float32(0)
    var text = String("Optimization terminated successfully.") if done else String(
        "Maximum number of iterations has been exceeded.")
    var ok = done
    if worst > Float32(0):
        ok = False
        text = "The solution does not satisfy the constraints, MAXCV = " + String(worst)
    var texts = List[String]()
    texts.append(text)
    var shape: List[Int] = [members, n]
    var fields = List[ResultArray]()
    fields.append(opt_put("x", x, 0, _vector(n)))
    fields.append(opt_put_one("fun", fun))
    fields.append(opt_put_int("nfev", nfev))
    fields.append(opt_put_int("nit", nit))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_flag("success", ok))
    fields.append(opt_put("population", population, 0, shape))
    fields.append(opt_put("population_energies", energies, 0, _vector(members)))
    if len(jac) > 0:
        fields.append(opt_put("jac", jac, 0, _vector(n)))
    if rule_count > 0:
        fields.append(opt_put_one("maxcv", worst))
    notes.mint(fields^, call.result)


def _unit_words(x: List[Float32], limits: List[Float32], whole: List[Float32], n: Int) -> List[Float32]:
    """Points (n words each) as words of the unit cube, clipped into it (optimize/evolve_body.mojo E1, read back)."""
    var l = List[Float32](capacity=len(x))
    for k in range(len(x)):  # admission: the caller's points
        var j = k % n
        var width = _nd_add(_nd_sub(limits[n + j], limits[j]), whole[j])
        var from_ = _nd_add(_nd_sub(x[k], limits[j]), _nd_mul(Float32(0.5), whole[j]))
        var u = _nd_div(from_, width) if width > Float32(0) else Float32(0)
        l.append(min(max(u, Float32(0)), Float32(1)))
    return l^


def _two_sides(call: SearchCall, lower: Int, upper: Int, count: Int) raises -> List[Float32]:
    """A constraint's lb then ub, one number or one a value each (an absent side is infinite)."""
    var l = List[Float32](capacity=2 * count)
    for side in range(2):  # small-loop(the two sides)
        var k = lower if side == 0 else upper
        var none = -_nd_inf() if side == 0 else _nd_inf()
        if not call.given(k):
            for _ in range(count):  # admission: the constraint's values
                l.append(none)
            continue
        var words = call.array(k)
        if len(words) != 1 and len(words) != count:
            raise call.refuse("a constraint's lb and ub hold one number, or one for each of the " + String(count)
                              + " values its program answers")
        for i in range(count):  # admission: the constraint's values
            l.append(words[i if len(words) == count else 0])
    for i in range(count):  # admission: the two sides in order
        if not (l[i] <= l[count + i]):
            raise call.refuse("a constraint's lb must be at most its ub")
    return l^


# ---------------------------------------------------------------- basinhopping, dual_annealing


def _walk_answer[OP: Int, DEVICE: Bool](var a: List[Float32], var q: List[Int32], n: Int, count: Int, scratch: Int,
                                        work: Int) raises -> List[Float32]:
    var total = count * hop_row(n)
    var r = SearchRun[DEVICE](a^, q^, total, scratch, count, work)
    r.run[OP](count)
    return r.words(0, total)


def _walk_fields(words: List[Float32], n: Int, count: Int, batched: Bool, gradient: Bool, var texts: List[String],
                 mut fields: List[ResultArray]):
    """The fields the two walks share."""
    var row = hop_row(n)
    var one = _vector(count) if batched else List[Int]()
    var x = List[Float32](capacity=count * n)
    var g = List[Float32](capacity=count * n)
    var f = List[Float32](capacity=count)
    for t in range(count):  # PACK: the starts
        for j in range(n):  # PACK: one start's point
            x.append(words[t * row + j])
            g.append(words[t * row + n + j])
        f.append(words[t * row + 2 * n + HI_FUN])
    var info = 2 * n
    fields.append(opt_put("x", x, 0, opt_out_shape(batched, count, n)))
    fields.append(opt_put("fun", f, 0, one))
    fields.append(opt_put_column("nit", words, info + HI_NIT, row, one, False))
    fields.append(opt_put_column("nfev", words, info + HI_NFEV, row, one, False))
    fields.append(opt_put_column("njev", words, info + HI_NJEV, row, one, False))
    fields.append(opt_put_column("success", words, info + HI_OK, row, one, True))
    fields.append(f5_text_field("message", texts, 1 if batched else 0))
    if gradient:
        fields.append(opt_put("jac", g, 0, opt_out_shape(batched, count, n)))


def basinhopping_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 x0 (one start, or (B, n)), 1 bounds; ints 77 the local method (0 'BFGS', 1 'L-BFGS-B', 2 'Nelder-Mead',
    3 'SLSQP', from 4 on optimize/words.mojo MIN_*), 84 niter,
    85 interval, 86 niter_success (-1: None), 87 tol given, 88 the local maxiter (0: the method's); floats 0 T,
    1 stepsize, 2 target_accept_rate, 3 stepwise_factor, 4 tol."""
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    var plan = call.objective(S_FUN, "func", n)
    var niter = call.q[S_OWN]
    var interval = call.q[S_OWN + 1]
    if niter < 0 or niter > SEARCH_MOST:
        raise call.refuse("niter must be in [0, 16777216], got " + String(niter))
    if interval < 1:
        raise call.refuse("interval must be at least 1, got " + String(interval))
    var target = call.f[2]
    var factor = call.f[3]
    if not (target > 0.0 and target < 1.0):
        raise Error("ValueError: target_accept_rate has to be in range (0, 1)")
    if not (factor > 0.0 and factor < 1.0):
        raise Error("ValueError: stepwise_factor has to be in range (0, 1)")
    if not (call.f[0] >= 0.0):
        raise call.refuse("T must be nonnegative, got " + String(call.f[0]))
    var bounded = call.q[S_METHOD] == 1
    var other = call.q[S_METHOD] > 1  # lane w787: minimize's other methods (optimize/hop_local_body.mojo)
    var method = call.q[S_METHOD]
    if method == 2 or method == 3:
        method = MIN_NELDER_MEAD if method == 2 else MIN_SLSQP
    if call.given(1) and not bounded and not (other and hop_method_bounds(method)):
        raise call.refuse("Method " + (opt_method_name(method) if other else String("BFGS")) + " cannot handle bounds: "
                          + "use 'L-BFGS-B', 'TNC', 'SLSQP', 'Powell', 'Nelder-Mead', 'trust-constr', 'COBYLA' or 'COBYQA'")
    var a = List[Float32](length=HF_LEN, fill=Float32(0))
    var tol = call.f[4]
    var tight = call.q[S_OWN + 3] != 0
    if tight and not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    a[XF_GTOL] = Float32(tol if tight else 1e-5)
    a[XF_NORM] = _nd_inf()
    a[XF_C1] = Float32(1e-4)
    a[XF_C2] = Float32(0.9)
    a[HF_GTOL] = Float32(tol if tight else 1e-5)
    a[HF_FTOL] = Float32(tol if tight else 2.220446049250313e-09)
    a[HF_T] = Float32(call.f[0])
    a[HF_STEP] = Float32(call.f[1])
    a[HF_TARGET] = Float32(target)
    a[HF_FACTOR] = Float32(factor)
    var q = List[Int32](length=HQ_LEN, fill=Int32(0))
    q[HQ_N] = Int32(n)
    q[HQ_SLOTS] = Int32(plan_slots(plan))
    q[HQ_X0] = Int32(block_put(a, call.array(0)))
    var limits = List[Float32](length=2 * n, fill=-_nd_inf())
    for j in range(n):  # admission: no bound
        limits[n + j] = _nd_inf()
    if call.given(1):
        var k = 0
        limits = _pairs(call, 1, k)
        if k != n:
            raise Error("ValueError: The number of bounds is not compatible with the length of `x0`.")
    q[HQ_BOUNDS] = Int32(block_put(a, limits))
    q[HQ_PLAN] = Int32(block_put(a, plan))
    q[HQ_ITER] = Int32(niter)
    q[HQ_SUCCESS] = Int32(call.q[S_OWN + 2] if call.q[S_OWN + 2] >= 0 else niter + 2)
    q[HQ_INTERVAL] = Int32(interval)
    var local = call.q[S_OWN + 4]
    if local < 0 or local > SEARCH_MOST:
        raise call.refuse("maxiter must be in [0, 16777216], got " + String(local))
    q[HQ_LOCAL_ITER] = Int32(local if local > 0 else (15000 if bounded else 200 * n))
    _seed_words(call, q, HQ_SEED_LO)
    var work = (niter + 1) * 50 * len(plan)
    var scratch = hop_scratch(n, plan_slots(plan), not bounded)
    var words = List[Float32]()
    if method >= MIN_COBYLA:
        var w = free_hop_request(method, n, 2 * plan_slots(plan), plan, limits, tight, tol, local, call.where)
        scratch = 5 * n + hop_free_scratch(n, w.nf, w.points, w.per)
        work = (niter + 1) * w.solve_work
        q.append(Int32(block_put(a, w.a)))
        q.extend(Span(w.q))
        words = _walk_answer[SU_HOP_FREE, DEVICE](a^, q^, n, count, scratch, work)
    elif other:
        hop_local_words(method, n, 2 * plan_slots(plan), call.given(1), tight, tol, local, call.where, a, q)
        scratch = 5 * n + hop_local_scratch(method, n, 2 * plan_slots(plan))
        if method >= MIN_DOGLEG:
            words = _walk_answer[SU_HOP_TRUST, DEVICE](a^, q^, n, count, scratch, work)
        else:
            words = _walk_answer[SU_HOP_LINE, DEVICE](a^, q^, n, count, scratch, work)
    elif bounded:
        words = _walk_answer[SU_HOP_LBFGS, DEVICE](a^, q^, n, count, scratch, work)
    else:
        words = _walk_answer[SU_HOP_BFGS, DEVICE](a^, q^, n, count, scratch, work)
    var texts = List[String]()
    for t in range(count):  # driver-loop: over the starts (PACK of their messages)
        texts.append(String("success condition satisfied") if Int(words[t * hop_row(n) + 2 * n + HI_CODE]) == HOP_SETTLED
                     else String("requested number of basinhopping iterations completed successfully"))
    var fields = List[ResultArray]()
    _walk_fields(words, n, count, batched, not other or hop_method_gradient(method), texts^, fields)
    fields.append(opt_put_column("minimization_failures", words, 2 * n + HI_FAILURES, hop_row(n),
                                 _vector(count) if batched else List[Int](), False))
    f5_mint(fields^, call.result)


def annealing_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 bounds, 1 x0 (one start, or (B, n)); ints 84 maxiter, 85 maxfun, 86 no_local_search; floats
    0 initial_temp, 1 restart_temp_ratio, 2 visit, 3 accept."""
    var n = 0
    var limits = _pairs(call, 0, n)
    var batched = False
    var count = 1
    if call.given(1):
        var m = call.starts(1, batched, count)
        if m != n:
            raise Error("ValueError: Bounds size does not match x0")
    var ratio = call.f[1]
    if not (ratio > 0.0 and ratio < 1.0):
        raise Error("ValueError: Restart temperature ratio has to be in range (0, 1)")
    for k in range(2 * n):  # admission: the bounds
        if not _finite(limits[k]):
            raise Error("ValueError: Some bounds values are inf values or nan values")
    for j in range(n):  # admission: the bounds, in order
        if not (limits[j] < limits[n + j]):
            raise Error("ValueError: Bounds are not consistent min < max")
    var plan = call.objective(S_FUN, "func", n)
    var maxiter = call.q[S_OWN]
    var maxfun = call.q[S_OWN + 1]
    if maxiter < 0 or maxiter > SEARCH_MOST or maxfun < 1 or maxfun > SEARCH_MOST:
        raise call.refuse("maxiter must be in [0, 16777216] and maxfun in [1, 16777216]")
    var temperature = call.f[0]
    var visit = call.f[2]
    var accept = call.f[3]
    if not (temperature > 0.0):
        raise call.refuse("initial_temp must be positive, got " + String(temperature))
    if not (visit > 1.0 and visit < 3.0):
        raise call.refuse("visit must be in (1, 3), got " + String(visit))
    if not (accept <= 0.0):
        raise call.refuse("accept must be at most 0, got " + String(accept))
    # scipy's VisitingDistribution constants, once per call (H1)
    var log2 = identical_log64(2.0)
    var factor2 = identical_exp64((4.0 - visit) * identical_log64(visit - 1.0))
    var factor3 = identical_exp64((2.0 - visit) * log2 / (visit - 1.0))
    var factor4 = 1.7724538509055159 * factor2 / (factor3 * (3.0 - visit))  # sqrt(pi)
    # scipy's pi (1 - f) / sin(pi (1 - f)) / gamma(2 - f), f = 1 / (visit - 1) - 1/2, is gamma(f) (the reflection)
    var factor6 = identical_exp64(log_gamma(1.0 / (visit - 1.0) - 0.5))
    var a = List[Float32](length=HF_LEN, fill=Float32(0))
    a[HF_GTOL] = Float32(1e-5)
    a[HF_FTOL] = Float32(2.220446049250313e-09)
    a[HF_T] = Float32(temperature)
    a[HF_RESTART] = Float32(ratio)
    a[HF_VISIT] = Float32(visit)
    a[HF_ACCEPT] = Float32(accept)
    a[HF_T1] = Float32(identical_exp64((visit - 1.0) * log2) - 1.0)
    a[HF_FACTOR4] = Float32(factor4)
    a[HF_FACTOR6] = Float32(factor6)
    var q = List[Int32](length=HQ_LEN, fill=Int32(0))
    q[HQ_N] = Int32(n)
    q[HQ_SLOTS] = Int32(plan_slots(plan))
    if call.given(1):
        q[HQ_X0] = Int32(block_put(a, call.array(1)))
    q[HQ_BOUNDS] = Int32(block_put(a, limits))
    q[HQ_PLAN] = Int32(block_put(a, plan))
    q[HQ_ITER] = Int32(maxiter)
    q[HQ_LOCAL_ITER] = Int32(min(max(6 * n, 100), 1000))
    q[HQ_MAXFUN] = Int32(maxfun)
    q[HQ_NO_LOCAL] = Int32(call.q[S_OWN + 2])
    _seed_words(call, q, HQ_SEED_LO)
    var words = _walk_answer[SU_ANNEAL, DEVICE](a^, q^, n, count, hop_scratch(n, plan_slots(plan), False),
                                                2 * n * maxiter * len(plan))
    var texts = List[String]()
    for t in range(count):  # driver-loop: over the starts (PACK of their messages)
        var code = Int(words[t * hop_row(n) + 2 * n + HI_CODE])
        if code == ANNEAL_NO_START:
            raise Error("ValueError: Stopping algorithm because function create NaN or (+/-) infinity values even with "
                        + "trying new random parameters")
        if code == ANNEAL_MAXFUN:
            texts.append("Maximum number of function call reached during annealing")
        elif code == ANNEAL_MAXFUN_LOCAL:
            texts.append("Maximum number of function call reached during local search")
        elif code == ANNEAL_MAXFUN_DUAL:
            texts.append("Maximum number of function call reached during dual annealing")
        else:
            texts.append("Maximum number of iteration reached")
    var fields = List[ResultArray]()
    _walk_fields(words, n, count, batched, False, texts^, fields)
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- direct


def direct_run[DEVICE: Bool](call: SearchCall) raises:
    """Array 0 bounds; ints 84 maxfun (-1: 1000 n), 85 maxiter, 86 locally_biased, 87 f_min given (else -inf); floats
    0 eps, 1 f_min, 2 f_min_rtol, 3 vol_tol, 4 len_tol."""
    var n = 0
    var limits = _pairs(call, 0, n)
    for j in range(n):  # admission: the bounds, in order
        if not (limits[j] < limits[n + j]):
            raise Error("ValueError: Bounds are not consistent min < max")
    for k in range(2 * n):  # admission: the bounds
        if not _finite(limits[k]):
            raise Error("ValueError: Bounds must not be inf.")
    var names: List[String] = ["vol_tol", "len_tol", "f_min_rtol"]
    var places: List[Int] = [3, 4, 2]
    for k in range(3):  # small-loop(the three tolerances)
        if not (call.f[places[k]] >= 0.0 and call.f[places[k]] <= 1.0):
            raise Error("ValueError: " + names[k] + " must be between 0 and 1.")
    var maxfun = call.q[S_OWN] if call.q[S_OWN] != -1 else 1000 * n
    var maxiter = call.q[S_OWN + 1]
    if maxfun < 0:
        raise Error("ValueError: maxfun must be > 0.")
    if maxiter < 0:
        raise Error("ValueError: maxiter must be > 0.")
    if direct_capacity(n, maxfun) > SEARCH_MOST or maxiter > SEARCH_MOST or direct_state(n, maxfun) > (1 << 29):
        raise call.refuse("maxfun is too large: a search keeps every rectangle it makes")
    if not (call.f[0] >= 0.0):
        raise call.refuse("eps must be nonnegative, got " + String(call.f[0]))
    var plan = call.objective(S_FUN, "func", n)
    var a = List[Float32](length=TF_LEN, fill=Float32(0))
    a[TF_EPS] = Float32(call.f[0])
    a[TF_FMIN] = Float32(call.f[1]) if call.q[S_OWN + 3] != 0 else -_nd_inf()
    a[TF_FMIN_RTOL] = Float32(call.f[2])
    a[TF_VOL] = Float32(call.f[3])
    a[TF_SIDE] = Float32(call.f[4])
    _ = block_put(a, limits)
    var q = List[Int32](length=TQ_LEN, fill=Int32(0))
    q[TQ_PLAN] = Int32(block_put(a, plan))
    q[TQ_N] = Int32(n)
    q[TQ_MAXFUN] = Int32(maxfun)
    q[TQ_BIASED] = Int32(call.q[S_OWN + 2])
    var most = direct_capacity(n, maxfun)
    var r = SearchRun[DEVICE](a^, q^, direct_state(n, maxfun), direct_scratch(n, plan_slots(plan)), most, len(plan) + n)
    r.run[SU_DIRECT_OPEN](1)
    var count = 1
    for _ in range(maxiter):  # driver-loop: over the iterations (each chooses among the rectangles of the ones before)
        var part = (count // DE_CHUNKS + 1) * 4
        r.run[SU_DIRECT_SCAN](DE_CHUNKS, part)
        r.run[SU_DIRECT_CHOOSE](1)
        r.run[SU_DIRECT_MARK](DE_CHUNKS, part)
        r.run[SU_DIRECT_PLAN](1)
        var now = r.words(n, TI_LEN)
        if now[TI_CODE] != Float32(0):
            break
        var fresh = Int(now[TI_NEW])
        r.run[SU_DIRECT_PLACE](Int(now[TI_DIVIDED]), 2 * n * n)
        r.run[SU_DIRECT_VALUE](fresh)
        r.run[SU_DIRECT_SPLIT](Int(now[TI_DIVIDED]), 4 * n * n)
        r.run[SU_DIRECT_END](1)
        count += fresh
    r.run[SU_DIRECT_CLOSE](1)
    var words = r.words(0, n + TI_LEN)
    var code = Int(words[n + TI_CODE])
    var text = String("")
    if code == DIRECT_MAXFUN:
        text = "Number of function evaluations done is larger than maxfun=" + String(maxfun)
    elif code == DIRECT_MAXITER:
        text = "Number of iterations is larger than maxiter=" + String(maxiter)
    elif code == DIRECT_FMIN:
        text = ("The best function value found is within a relative error=" + String(call.f[2])
                + " of the (known) global optimum f_min")
    elif code == DIRECT_VOLUME:
        text = ("The volume of the hyperrectangle containing the lowest function value found is below vol_tol="
                + String(call.f[3]))
    elif code == DIRECT_LEVEL:
        text = "Maximum number of levels has been reached."
    else:
        text = ("The side length measure of the hyperrectangle containing the lowest function value found is below "
                + "len_tol=" + String(call.f[4]))
    var texts = List[String]()
    texts.append(text)
    var fields = List[ResultArray]()
    fields.append(opt_put("x", words, 0, _vector(n)))
    fields.append(opt_put_one("fun", words[n + TI_FUN]))
    fields.append(opt_put_int("status", code))
    fields.append(opt_put_flag("success", code > 2))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_int("nfev", Int(words[n + TI_NFEV])))
    fields.append(opt_put_int("nit", Int(words[n + TI_NIT])))
    f5_mint(fields^, call.result)


# ---------------------------------------------------------------- shgo


def _by_value(values: List[Float32]) -> List[Int]:
    """The places of `values` in ascending order, equal ones in their own (a pool of a few points)."""
    var order = List[Int]()
    for k in range(len(values)):  # small-loop(over the pool)
        var at = len(order)
        while at > 0 and values[order[at - 1]] > values[k]:  # small-loop(one insertion)
            at -= 1
        order.insert(at, k)
    return order^


def shgo_run[DEVICE: Bool](call: SearchCall) raises:
    """scipy's SHGO with a Sobol (or Halton) sample: iters rounds of n more points; after each, the sampled points whose
    value is below every neighbour's in the Delaunay complex are minimized from, those already done left out. With
    'simplicial' (lane w787: optimize/simplicial_body.mojo) a round refines the triangulated box instead, once, or, for an
    n that is not the default, until n vertices are new. Array 0 bounds; ints 77 the sampling (0 Sobol, 1 Halton, 2
    simplicial), 84 n, 85 iters, 86 the local maxiter (0: L-BFGS-B's)."""
    var n = 0
    var limits = _pairs(call, 0, n)
    for j in range(n):  # admission: the bounds
        if not _finite(limits[j]) or not _finite(limits[n + j]) or not (limits[j] < limits[n + j]):
            raise call.refuse("the bounds must be finite, each lower one below its upper one")
    var plan = call.objective(S_FUN, "func", n)
    var sobol = call.q[S_METHOD] == 0
    var more = call.q[S_OWN]
    var iters = call.q[S_OWN + 1]
    if more < 1 or iters < 1:
        raise call.refuse("n and iters must be at least 1")
    if sobol:
        var two = 1
        while two < more:  # small-loop(over the powers of two: a Sobol sample's balance)
            two *= 2
        more = two
        if n > SOBOL_MAX_DIM:
            raise call.refuse("sampling_method='sobol' takes at most " + String(SOBOL_MAX_DIM) + " variables")
    var simplicial = call.q[S_METHOD] == 2
    var cells = List[Int]()  # the cells of a side in each round
    var room = 0
    if simplicial:
        if n > SIMPLICIAL_MOST:
            raise call.refuse("sampling_method='simplicial' takes at most " + String(SIMPLICIAL_MOST) + " variables")
        var k = 1
        for _ in range(iters):  # admission: the rounds, a few (the room below bounds them)
            var before = room
            while True:  # small-loop(over the powers of two)
                room = simplicial_count(n, k)
                cells.append(k)
                k *= 2
                if more == 100 or room - before >= more or room > SEARCH_MOST:  # 100: scipy's word for one refinement
                    break
                _ = cells.pop()
            if room > SEARCH_MOST or room * (n + 2) > OPT_WS_WORDS:
                raise call.refuse("the complex of round " + String(len(cells)) + " has more than "
                                  + String(min(SEARCH_MOST, OPT_WS_WORDS // (n + 2))) + " vertices: use fewer iters, or "
                                  + "sampling_method='sobol'")
    elif more > 65536 or iters > 65536 or more * iters > 65536:
        raise call.refuse("at most 65536 points are sampled: every one is compared with every other")
    else:
        room = more * iters
    var a = limits.copy()
    var q = List[Int32](length=PQ_LEN, fill=Int32(0))
    q[PQ_N] = Int32(n)
    q[PQ_PLAN] = Int32(block_put(a, plan))
    q[PQ_SLOTS] = Int32(plan_slots(plan))
    q[PQ_ROOM] = Int32(room)
    var table = sobol_table(n, False, UInt64(0)) if sobol else halton_table(n, False, UInt64(0))
    var pairs = List[Float32](capacity=2 * n)
    for j in range(n):  # admission: the variables' bounds
        pairs.append(limits[j])
        pairs.append(limits[n + j])
    var notes = SearchNotes()
    var xl = List[Float32]()     # the local minima, a row each, and their values
    var funl = List[Float32]()
    var done = List[Bool](length=0 if simplicial else room, fill=False)
    var begun = List[Float32]()  # the simplicial starts done, by their places: a vertex's number changes with the round
    var sampled = 0
    var nlfev = 0
    var low = 0
    var f_low = _nd_inf()
    var x_low = List[Float32]()
    # one run for every round: a round samples and evaluates its own points only
    var per = simplicial_scratch(n, plan_slots(plan)) if simplicial else pool_scratch(n, plan_slots(plan), room)
    var r = SearchRun[DEVICE](a^, q^, room * (n + 2) + SIMPLICIAL_LEN, per, room,
                              3 * n << n if simplicial else room * room * n)
    for k in range(iters):  # driver-loop: over the rounds
        var points = simplicial_count(n, cells[k]) if simplicial else more * (k + 1)
        var round_words: List[Float32] = [Float32(more * k), Float32(points)]  # PS_FIRST, PS_POINTS
        if simplicial:  # every vertex of the finer complex, the coarser one's among them
            round_words = [Float32(0), Float32(points), Float32(cells[k])]
            r.write(room * (n + 2), round_words)
            r.run[SU_SIMPLICIAL_VALUE](points, len(plan) + n)
            r.run[SU_SIMPLICIAL_POOL](points, 3 * n << n)
            sampled += points
            f_low = _nd_inf()
        else:
            r.write(room * (n + 2), round_words)
            r.points(table, more * k, more, more * k * n)
            r.run[SU_POOL_VALUE](more, len(plan) + n)
            r.run[SU_POOL](points, points * points * n)
            sampled += more
        var found = r.words(room * n, 2 * room)
        var sample = r.words(0, points * n)
        var pool = List[Int]()
        var values = List[Float32]()
        for i in range(points):  # driver-loop: over the flags of the sampled points (which starts the next batch has)
            if found[i] < f_low:
                f_low = found[i]
                low = i
            if found[room + i] != Float32(0):
                if simplicial:
                    if _begun(begun, sample, i, n):
                        continue
                elif done[i]:
                    continue
                else:
                    done[i] = True
                pool.append(i)
                values.append(found[i])
        x_low = _placed(sample, low, limits, n)
        if len(pool) == 0:
            continue
        var order = _by_value(values)
        var starts = List[Float32](capacity=len(pool) * n)
        for e in range(len(order)):  # driver-loop: over the pool (its starts as one batch)
            var x = _placed(sample, pool[order[e]], limits, n)
            for j in range(n):  # admission: one start
                starts.append(x[j])
        var solve = InnerCall()
        var batch: List[Int] = [len(pool), n]
        var two: List[Int] = [n, 2]
        solve.lend(0, starts, batch)
        solve.lend(4, pairs, two)
        if call.q[S_OWN + 2] > 0:
            solve.option("maxiter", Float64(call.q[S_OWN + 2]))
        solve.minimize(call, call.q[S_FUN], MIN_LBFGS)
        _ = len(starts)
        var xs = solve.numbers("x", len(pool) * n)
        var fs = solve.numbers("fun", len(pool))
        var calls = solve.field("nfev", "nfev")
        var counts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(calls.data.unsafe_ptr()))
        for e in range(len(pool)):  # driver-loop: over the pool (PACK of its answers)
            nlfev += Int(counts[e])
            funl.append(fs[e])
            for j in range(n):  # PACK: one local minimum
                xl.append(xs[e * n + j])
        _ = len(calls.data)
        solve.done(notes)
    var fields = List[ResultArray]()
    var texts = List[String]()
    var order = _by_value(funl)
    var ok = len(order) > 0
    var x = x_low.copy()
    var fun = f_low
    if ok:
        texts.append("Optimization terminated successfully.")
        fun = funl[order[0]]
        for j in range(n):  # PACK: the least minimum
            x[j] = xl[order[0] * n + j]
    else:
        texts.append("Failed to find a feasible minimizer point. Lowest sampling point = " + String(f_low))
    var xs = List[Float32](capacity=len(xl))
    var fs = List[Float32](capacity=len(funl))
    for e in range(len(order)):  # PACK: the local minima, ascending
        fs.append(funl[order[e]])
        for j in range(n):  # PACK: one of them
            xs.append(xl[order[e] * n + j])
    var rows: List[Int] = [len(order), n]
    fields.append(opt_put("x", x, 0, _vector(n)))
    fields.append(opt_put("xl", xs, 0, rows))
    fields.append(opt_put_one("fun", fun))
    fields.append(opt_put("funl", fs, 0, _vector(len(fs))))
    fields.append(opt_put_flag("success", ok))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_int("nfev", sampled + nlfev))
    fields.append(opt_put_int("nlfev", nlfev))
    fields.append(opt_put_int("nljev", nlfev))
    fields.append(opt_put_int("nlhev", 0))
    fields.append(opt_put_int("nit", iters))
    notes.mint(fields^, call.result)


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


def _placed(sample: List[Float32], i: Int, limits: List[Float32], n: Int) -> List[Float32]:
    """Sampled point i in the box, as optimize/direct_body.mojo `_at` places it."""
    var x = List[Float32](capacity=n)
    for j in range(n):  # PACK: one point
        var width = _nd_sub(limits[n + j], limits[j])
        x.append(_nd_add(limits[j], _nd_mul(sample[i * n + j], width)))
    return x^


# ---------------------------------------------------------------- brute


def brute_run[DEVICE: Bool](call: SearchCall) raises:
    """Array 0 ranges, (n, 2) rows (low, high) of Ns points each, both ends in, or (n, 3) rows (start, stop, step) as
    scipy's slices; ints 78 full_output, 84 Ns, 85 finish (1: fmin)."""
    if not call.given(0):
        raise Error("TypeError: " + call.where + ": ranges is required")
    var shape = call.shape(0)
    if len(shape) != 2 or shape[0] < 1 or (shape[1] != 2 and shape[1] != 3):
        raise call.refuse("ranges must be n rows of (low, high), or of (start, stop, step)")
    var n = shape[0]
    if n > 40:
        raise Error("ValueError: Brute Force not possible with more than 40 variables.")
    var plan = call.objective(S_FUN, "func", n)
    var src = call.array(0)
    var ns = call.q[S_OWN]
    var a = List[Float32](length=2 * n, fill=Float32(0))
    var q = List[Int32](length=BQ_COUNTS + n, fill=Int32(0))
    var counts = List[Int]()
    var total = 1
    for j in range(n):  # admission: the axes
        var start = src[j * shape[1]]
        var stop = src[j * shape[1] + 1]
        var step = Float32(0)
        var count = ns
        if shape[1] == 3:
            step = src[j * 3 + 2]
            if not (step > Float32(0)) and not (step < Float32(0)):
                raise call.refuse("a range's step must not be 0")
            count = max(Int(ceil(Float64(_nd_div(_nd_sub(stop, start), step)))), 0)
        elif ns > 1:
            step = _nd_div(_nd_sub(stop, start), Float32(ns - 1))
        if count < 1 or count > SEARCH_MOST or not _finite(start) or not _finite(stop):
            raise call.refuse("range " + String(j) + " holds no point (Ns must be at least 1, the ends finite)")
        a[j] = start
        a[n + j] = step
        q[BQ_COUNTS + j] = Int32(count)
        counts.append(count)
        total *= count
        if total > SEARCH_MOST:
            raise call.refuse("the grid holds more than 16777216 points")
    q[BQ_N] = Int32(n)
    q[BQ_TOTAL] = Int32(total)
    q[BQ_PLAN] = Int32(block_put(a, plan))
    var full = call.q[S_FULL] != 0
    var axes = a.copy()
    var r = SearchRun[DEVICE](a^, q^, 2 * DE_CHUNKS + total + (n * total if full else 0), n + 2 * plan_slots(plan), total,
                              len(plan))
    r.run[SU_GRID_VALUE](total)
    r.run[SU_GRID_FOLD](DE_CHUNKS)
    if full:
        r.run[SU_GRID_AXIS](n * total)
    var parts = r.words(0, 2 * DE_CHUNKS)
    var best = -1
    var fval = Float32(0)
    for k in range(DE_CHUNKS):  # small-loop(the chunks, in order)
        if parts[2 * k] < Float32(0):
            continue
        if best < 0 or parts[2 * k + 1] < fval or (parts[2 * k + 1] != parts[2 * k + 1] and fval == fval):
            best = Int(parts[2 * k])
            fval = parts[2 * k + 1]
    var x = List[Float32](length=n, fill=Float32(0))
    var left = best
    for k in range(n):  # small-loop(over the axes, last first)
        var j = n - 1 - k
        x[j] = _nd_add(axes[j], _nd_mul(Float32(left % counts[j]), axes[n + j]))
        left = left // counts[j]
    var notes = SearchNotes()
    var fields = List[ResultArray]()
    if call.q[S_OWN + 1] != 0:
        var solve = InnerCall()
        solve.lend(0, x, _vector(n))
        solve.minimize(call, call.q[S_FUN], MIN_NELDER_MEAD)
        _ = len(x)  # lent until here
        fields.append(solve.field("x", "x0"))
        fval = solve.number("fun")
        solve.done(notes)
    else:
        fields.append(opt_put("x0", x, 0, List[Int]() if n == 1 else _vector(n)))
    if full:
        fields.append(opt_put_one("fval", fval))
        var grid = List[Int]()
        if n > 1:
            grid.append(n)
        for j in range(n):  # small-loop(over the axes)
            grid.append(counts[j])
        if len(grid) > 8:
            raise call.refuse("full_output answers the grid as an array of n + 1 axes, at most 8")
        fields.append(opt_put("grid", r.words(2 * DE_CHUNKS + total, n * total), 0, grid))
        fields.append(opt_put("Jout", r.words(2 * DE_CHUNKS, total), 0, counts))
    notes.mint(fields^, call.result)
