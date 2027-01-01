# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.optimize's global searches behind the C interface (lane w750, 2026-12-23; scipy 1.18.1:
_differentialevolution.py, _dual_annealing.py, _basinhopping.py, _shgo.py, _direct_py.py, _optimize.py `brute`), on the
call's own column (optimize/search_run.mojo) over optimize/evolve_body.mojo, hops_body.mojo and direct_body.mojo.

THE FUNCTION is a UserObjective of one value; bounds are scipy's sequence of (min, max) pairs, (n, 2). A generation of
differential_evolution (updating='deferred'), brute's grid and the new points of an iteration of direct are
evaluated a point a unit in one launch; a walk of basinhopping or dual_annealing is a chain by definition, each step from
the last, so one unit a start; so is a generation with updating='immediate'. The local searches after them (polish, finish)
are minimize's own operations over the column's family table (optimize/inner_call.mojo). shgo: optimize/shgo_fn_run.mojo.

EVERY SEARCH IS DETERMINISTIC: rng=None is the fixed seed of core/seed_none.mojo.

THE REQUEST (optimize/search_request.mojo): array 0 bounds (brute: ranges; basinhopping: x0); each function states its
other words beside its reading. ON THE HOST, once per call: the admission, one read of the state (a generation's few
words, now and then) and the PACK of the answers."""
from std.math import ceil, floor
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub, identical_exp64, identical_log64
from core.device_lent import device_view
from core.device_lent import publish_words, words_home  # lane w1278: the searches' answers that stay on the device
from core.fn_f5_shared import f5_mint, f5_text_field
from core.member_dtypes import MEMBER_F32  # lane w1278
from optimize.row_answers import opt_rows_launch  # lane w1278
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_OPTIMIZE, MEMBER_NOTICE_CATEGORY_USER
from core.result_store import ResultArray
from core.tails64 import log_gamma
from optimize.device import OPT_TPB, _gid, _grid
from optimize.linalg_body import PF
from optimize.direct_body import (
    DIRECT_FMIN, DIRECT_LEVEL, DIRECT_MAXFUN, DIRECT_MAXITER, DIRECT_VOLUME, TF_EPS, TF_FMIN, TF_FMIN_RTOL, TF_LEN,
    TF_SIDE, TF_VOL, TI_CODE, TI_DIVIDED, TI_FUN, TI_LEN, TI_NEW, TI_NFEV, TI_NIT, TQ_BIASED, TQ_LEN, TQ_MAXFUN, TQ_N,
    TQ_PLAN, direct_capacity, direct_scratch, direct_state,
)
from optimize.evolve_body import (
    BQ_COUNTS, BQ_N, BQ_PLAN, BQ_TOTAL, DE_CHUNKS, DF_ATOL, DF_CROSS, DF_LEN, DF_MUTATE_LO, DF_MUTATE_SPAN, DF_TOL,
    DQ_E, DQ_EXPONENTIAL, DQ_LATIN, DQ_LEN, DQ_LIMITS, DQ_MEMBERS, DQ_N, DQ_PLAN, DQ_RULES, DQ_RULE_COUNT,
    DQ_RULE_LIMITS, DQ_RULE_SLOTS, DQ_SEED_LO, DQ_SLOTS, DQ_STRATEGY, DQ_X, DS_BEST, DS_DONE, DS_LEN,
    DS_NFEV, DS_STEP, de_scratch,
)
from optimize.fn_shared import opt_one_value, opt_put, opt_put_column, opt_put_flag, opt_put_int, opt_put_one
from optimize.hops_body import (
    ANNEAL_MAXFUN, ANNEAL_MAXFUN_DUAL, ANNEAL_MAXFUN_LOCAL, ANNEAL_NO_START, HF_ACCEPT, HF_FACTOR, HF_LOG_SCALE,
    HF_FTOL, HF_GTOL, HF_LEN, HF_RESTART, HF_STEP, HF_T, HF_T1, HF_TARGET, HF_VISIT, HI_CODE, HI_FAILURES,
    HI_FUN, HI_NFEV, HI_NIT, HI_NJEV, HI_OK, HOP_SETTLED, HQ_BOUNDS, HQ_INTERVAL, HQ_ITER, HQ_LEN, HQ_LOCAL_ITER,
    HQ_MAXFUN, HQ_N, HQ_NO_LOCAL, HQ_PLAN, HQ_SEED_LO, HQ_SLOTS, HQ_SUCCESS, HQ_X0, hop_row, hop_scratch,
)
from optimize.free_fn_run import free_hop_request
from optimize.hop_free_body import hop_free_scratch
from optimize.hop_local_body import hop_local_scratch
from optimize.hop_local_words import hop_local_words, hop_method_bounds, hop_method_gradient
from optimize.inner_call import InnerCall
from optimize.lent_parts import LentParts  # lane w922
from optimize.minimize_methods_entry import opt_method_name
from optimize.asked_run import AskedObjective, asked_objective_of  # lane w1264: a function that calls the library
from optimize.asked_walk import WalkSearch, walk_asked
from optimize.many_asked import ManyAsked, many_asked_plan, many_descent, many_lay, many_plan, many_round
from optimize.opt_batch_run import opt_out_shape
from optimize.row_answers import RowAnswers
from optimize.rules_fn_run import RuledProblem
from optimize.search_cells import (  # lane w1264
    SU_ASKED_ANNEAL, SU_ASKED_HOP, SU_DE_ASKED_COPY, SU_DE_ASKED_STEP, SU_DE_ASKED_STEP_TAKE, SU_DE_ASKED_STEP_VALUE, SU_DE_ASKED_TAKE, SU_DE_ASKED_TRIAL,
    SU_DE_ASKED_VALUE, SU_DIRECT_OPEN_ASK, SU_DIRECT_OPEN_TAKE, SU_DIRECT_VALUE_ASK, SU_DIRECT_VALUE_TAKE, SU_GRID_ASK,
    SU_GRID_TAKE,
)
from optimize.search_cells import (
    SU_ANNEAL, SU_DE_FOLD, SU_DE_JUDGE, SU_DE_MEAN, SU_DE_PLACE, SU_DE_SCORE, SU_DE_SHOW, SU_DE_SPREAD, SU_DE_TRIAL,
    SU_DE_WALK, SU_DIRECT_CHOOSE, SU_DIRECT_CLOSE, SU_DIRECT_END, SU_DIRECT_MARK, SU_DIRECT_OPEN, SU_DIRECT_PLACE,
    SU_DIRECT_PLAN, SU_DIRECT_SCAN, SU_DIRECT_SPLIT, SU_DIRECT_VALUE, SU_GRID_AXIS, SU_GRID_FOLD, SU_GRID_VALUE,
    SU_ANNEAL_BFGS, SU_ANNEAL_COBYLA, SU_ANNEAL_COBYQA, SU_ANNEAL_LINE, SU_ANNEAL_TRUST, SU_HOP_BFGS, SU_HOP_COBYLA,
    SU_HOP_COBYQA, SU_HOP_LBFGS, SU_HOP_LINE, SU_HOP_TRUST,
)
from optimize.search_cells import SU_GRID_BEST  # lane w1278
from optimize.search_request import (
    S_ANSWERS, S_FULL, S_FUN, S_FUN2, S_METHOD, S_OWN, SEARCH_MOST, SearchCall, SearchNotes, block_put, plan_slots,
    plan_values,
)
from optimize.search_run import SearchRun
from optimize.value_objects import search_constraint
from optimize.words import (
    MIN_BFGS, MIN_COBYLA, MIN_DOGLEG, MIN_LBFGS, MIN_NELDER_MEAD, MIN_SLSQP, XF_C1, XF_C2, XF_GTOL, XF_NORM,
)
from randstreams.qmc import halton_table, sobol_table

#: the generations between two reads of a device's state words (a read waits for the queue)
comptime _GENERATIONS_PER_READ = 16


def _pairs(call: SearchCall, k: Int, mut n: Int) raises -> List[Float32]:
    """Array k, scipy's sequence of (min, max) pairs, as lb (n words) then ub (n)."""
    if not call.given(k):
        raise Error("TypeError: " + call.where + ": bounds is required")
    var shape = call.shape(k)
    # (lane w835: a third column is Bounds' keep_feasible, which these methods do not read, as SciPy's)
    var cols = shape[1] if len(shape) == 2 else 0
    if (cols != 2 and cols != 3) or shape[0] < 1:
        raise call.refuse("bounds must be a sequence of (min, max) pairs, one a variable: shape (n, 2)")
    n = shape[0]
    var src = call.array(k)
    var l = List[Float32](length=2 * n, fill=Float32(0))
    for j in range(n):  # admission: the variables' bounds
        l[j] = src[cols * j]
        l[n + j] = src[cols * j + 1]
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


def _rows_into[DEVICE: Bool](mut kept: RowAnswers, address: Int, at: Int, first: Int, width: Int, stride: Int,
                             count: Int) raises:
    """Lane w1278: `count` rows' words of the run `kept` holds (`RowAnswers.row`'s gather: `width` words from word `first`
    of a row of `stride`) into the words from `at` on of a kept answer at device `address`: a row of an answer put in
    another place than the run has it. Enqueued; the views are held with the run's rows to the wait. The caller publishes
    the answer after its last write. (Lane w1318: the view begins where the answer does and the words are a part of it, so no
    buffer is made from an address inside another one's words: a Metal kernel is given a buffer and its offset.)"""
    comptime if DEVICE:
        var whole = device_view[DType.float32](kept.ctx[0], address, at + width * count)
        var view = whole.create_sub_buffer[DType.float32](at, width * count)
        opt_rows_launch[DType.float32](kept.ctx[0], kept.rows[0], view, first, width, stride, count)
        kept.rows.append(view^)
        kept.rows.append(whole^)


def _start_there[DEVICE: Bool](mut kept: RowAnswers, at: Int, n: Int) raises -> Int:
    """The device address of n words of the call's own that hold the run's words from `at` on: a start for an inner minimize that
    is lent it (optimize/inner_call.mojo `lend_there`). Lane w1318: the inner solve was lent the address INSIDE the run's
    state, of which it made a buffer of its own; a buffer begins at an allocation's first word on every device, so the point
    is copied into one (one launch). The words live in `kept` until `RowAnswers.give`, after the inner solve's last wait. 0
    on the host column, which keeps none."""
    comptime if DEVICE:
        var address = kept.made.room(n)
        _rows_into[DEVICE](kept, address, 0, at, n, n, 1)
        return address
    else:
        return 0


def _evolution_kept[DEVICE: Bool](call: SearchCall, r: SearchRun[DEVICE], limits: List[Float32], n: Int, members: Int,
                                  best: Int, pop_at: Int, e_at: Int, evaluations: Int, nit: Int, done: Bool,
                                  mut notes: SearchNotes) raises:
    """Lane w1278, THE ANSWER OF differential_evolution THAT STAYS ON THE DEVICE (a session there that keeps it; no
    constraint, no integral variable: a value is one word a member). What `evolution_run` does with the members' numbers
    on the host is done where they lie: the polish is L-BFGS-B from the best member, copied there (`_start_there`;
    optimize/inner_call.mojo `lend_there`: minimize reads it there and leaves x and jac there); x is that answer or the
    best member's row; the population and its values are gathered into the RESULT's own device words, the best member
    first and the first in its place as scipy keeps them, the polished point and its value over them where the polish
    won. WHAT THE HOST READS: the best member's value and the polish's value, success and count, one word each; and the
    polished point's n words, the inner solve's own answer, once, for scipy's test that it lies inside the bounds.
    WHAT GOES UP: the polished value, one word, into the values' first place. Launches: the gathers (three, seven with
    a best member that is not the first; one for the polish's start), two copies after a polish that won; one wait (`RowAnswers.give`). Once a
    call. The host column, which keeps nothing on a device, compiles the refusal alone."""
    comptime if DEVICE:
        var kept = RowAnswers(True)
        kept.hold(r)
        var ctx = kept.ctx[0].copy()
        var nfev = evaluations
        var fun = r.words(e_at + best, 1)[0]
        var moved = List[ResultArray]()  # of a polish that won: its gradient, then its x
        if call.q[unsafe_offset=S_OWN + 3] != 0:
            var pairs = List[Float32](capacity=2 * n)
            for j in range(n):  # admission: the variables' bounds
                pairs.append(limits[j])
                pairs.append(limits[n + j])
            var solve = InnerCall()
            var two: List[Int] = [n, 2]
            var start_at = _start_there[DEVICE](kept, pop_at + best * n, n)
            solve.lend_there(start_at, _vector(n))
            solve.lend(4, pairs, two)
            solve.minimize(call, call.q[unsafe_offset=S_FUN], MIN_LBFGS)
            _ = len(pairs)
            nfev += solve.whole("nfev")
            var fp = solve.number("fun")
            var better = solve.whole("success") != 0 and fp < fun
            if better:
                var x_there = solve.there("x")
                var xp = List[Float32]()
                if x_there != 0:
                    xp = words_home[DType.float32](x_there, n)
                else:
                    xp = solve.numbers("x", n)
                for j in range(n):  # admission: the polished point inside the bounds
                    better = better and xp[j] >= limits[j] and xp[j] <= limits[n + j]
            if better:
                fun = fp
                moved.append(solve.field("jac", "jac"))
                moved.append(solve.field("x", "x"))
            solve.done(notes)
        var polished = len(moved) > 0
        var texts = List[String]()
        texts.append(String("Optimization terminated successfully.") if done else String(
            "Maximum number of iterations has been exceeded."))
        var shape: List[Int] = [members, n]
        var fields = List[ResultArray]()
        var x_at = 0
        var polished_there = 0
        if polished:
            var answered = moved.pop()
            if answered.on_device():
                polished_there = answered.device_word(0)
            fields.append(answered^)
        else:
            x_at = kept.made.make("x", MEMBER_F32, _vector(n), 4 * n, 0)
            _rows_into[DEVICE](kept, x_at, 0, pop_at + best * n, n, n, 1)
        fields.append(opt_put_one("fun", fun))
        fields.append(opt_put_int("nfev", nfev))
        fields.append(opt_put_int("nit", nit))
        fields.append(f5_text_field("message", texts, 0))
        fields.append(opt_put_flag("success", done))
        var p_at = kept.made.make("population", MEMBER_F32, shape, 4 * members * n, len(fields))
        var v_at = kept.made.make("population_energies", MEMBER_F32, _vector(members), 4 * members, len(fields))
        _rows_into[DEVICE](kept, p_at, 0, pop_at, members * n, members * n, 1)
        _rows_into[DEVICE](kept, v_at, 0, e_at, members, members, 1)
        if best != 0:  # the best member first, the first in its place
            _rows_into[DEVICE](kept, p_at, 0, pop_at + best * n, n, n, 1)
            _rows_into[DEVICE](kept, p_at, best * n, pop_at, n, n, 1)
            _rows_into[DEVICE](kept, v_at, 0, e_at + best, 1, 1, 1)
            _rows_into[DEVICE](kept, v_at, best, e_at, 1, 1, 1)
        var one = List[Float32](length=1, fill=fun)
        if polished:
            var first = device_view[DType.float32](ctx, p_at, n)
            if polished_there != 0:
                var source = device_view[DType.float32](ctx, polished_there, n)
                ctx.enqueue_copy(dst_buf=first, src_buf=source)
                kept.rows.append(source^)
            else:  # (a method that answered x in host memory: its words go up, as a session would send them)
                ctx.enqueue_copy(dst_buf=first, src_ptr=MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(fields[0].data.unsafe_ptr())))
            kept.rows.append(first^)
            var value = device_view[DType.float32](ctx, v_at, 1)
            ctx.enqueue_copy(dst_buf=value, src_ptr=one.unsafe_ptr())
            kept.rows.append(value^)
        else:
            publish_words(ctx, x_at, n, MEMBER_F32)
        publish_words(ctx, p_at, members * n, MEMBER_F32)
        publish_words(ctx, v_at, members, MEMBER_F32)
        kept.give(fields)  # the one wait: every launch and copy above is behind it
        _ = len(one)  # read by the copy until the wait
        if len(moved) > 0:
            fields.append(moved.pop())  # the polish's gradient
        _ = r.span  # (the run's words: the rows the answers were gathered from)
        notes.mint(fields^, call.result)
    else:
        raise Error("RuntimeError: mojolearn core: the host column was asked to keep an answer on a device")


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
    var bound = LentParts()  # (args that lie on the device)
    var parts = LentParts()
    var plan = many_plan(call, S_FUN, "func", n, bound)  # (lane w1264: of a function that calls the library, its asking plan)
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
    var cross = call.f[unsafe_offset=1]
    if not (cross >= 0.0 and cross <= 1.0):
        raise call.refuse("recombination must be in [0, 1], got " + String(cross))
    var maxiter = call.q[unsafe_offset=S_OWN + 1]
    var popsize = call.q[unsafe_offset=S_OWN + 2]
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
    var rule_asked = AskedObjective()
    var rule_count = 0
    var rule_scheme = 0
    var notes = SearchNotes()
    if call.q[unsafe_offset=S_FUN2] != 0:
        var constraint = search_constraint(call, "the constraint's function")  # (lane w813: a NonlinearConstraint too)
        var ignored = constraint.ignored()
        if ignored.byte_length() > 0:
            notes.add(ignored^, MEMBER_NOTICE_CATEGORY_OPTIMIZE)
        rule_scheme = constraint.jac  # (the polishing SLSQP reads it, as minimize's)
        swap(rule_asked, constraint.asked)
        if rule_asked.on:  # lane w1264: a constraint that calls the library
            rules = many_asked_plan(rule_asked, List[Float32](), n, call.where, "the constraint")
        else:
            swap(rules, constraint.plan)
            call.variables(rules, "the constraint", n)
        swap(rule_limits, constraint.limits)
        rule_count = plan_values(rules)
        if len(rule_limits) == 0:
            rule_limits = _two_sides(call, 5, 6, rule_count)
    elif call.given(5) or call.given(6):
        raise call.refuse("a constraint is the triple (fun, lb, ub): its function is missing")
    var init = call.q[unsafe_offset=S_OWN + 4]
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
    a[DF_TOL] = Float32(call.f[unsafe_offset=0])
    a[DF_ATOL] = Float32(call.f[unsafe_offset=2])
    var q = List[Int32](length=DQ_LEN, fill=Int32(0))
    q[DQ_LIMITS] = Int32(block_put(a, limits))
    _ = block_put(a, whole)
    q[DQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[DQ_PLAN]), parts)
    q[DQ_RULES] = Int32(block_put(a, rules))
    q[DQ_RULE_LIMITS] = Int32(block_put(a, rule_limits))
    q[DQ_N] = Int32(n)
    q[DQ_SLOTS] = Int32(plan_slots(plan))
    q[DQ_MEMBERS] = Int32(members)
    var strategy = call.q[unsafe_offset=S_OWN]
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
    # lane w1264: a function or a constraint that calls the library is asked between two launches (optimize/many_asked.mojo)
    var fun_asks = ManyAsked[DEVICE](plan, call.where)
    var rule_asks = ManyAsked[DEVICE](rules, call.where)
    var asks = fun_asks.on or rule_asks.on
    var span = members
    if asks:
        span = many_lay(fun_asks, rule_asks, members, n + row, state, q, call.where)
    var r = SearchRun[DEVICE](a^, q^, state, de_scratch(n, plan_slots(plan), rule_count, rule_slots), max(members, 1),
                              len(plan) + len(rules) + 8 * n)
    r.lend(parts)
    # the first population, in the unit cube
    if given and call.lent(2):
        _unit_there(r, call.a[unsafe_offset=2], n, members)
    elif given:
        r.write(DS_LEN, _unit_words(call.array(2), limits, whole, n))
    elif init == 1:
        r.points(sobol_table(n, True, call.seed(), on_device=DEVICE), 0, members, DS_LEN)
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
    if asks:
        _asked_generation(r, fun_asks, rule_asks, members, span)
    else:
        r.run[SU_DE_SCORE](members)
    r.run[SU_DE_FOLD](DE_CHUNKS)
    r.run[SU_DE_MEAN](1)
    r.run[SU_DE_JUDGE](1)
    var immediate = call.q[unsafe_offset=S_OWN + 5] == 1
    # (a generation that asks costs replays: whether the run has converged is read before each)
    var every = _GENERATIONS_PER_READ if DEVICE and not asks else 1
    for g in range(maxiter):  # driver-loop: over the generations (a converged run's launches do nothing)
        if asks and immediate:
            _asked_walk(r, fun_asks, rule_asks, members)
        elif asks:
            _asked_generation(r, fun_asks, rule_asks, members, span)
        elif immediate:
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
    _ = fun_asks.on or rule_asks.on  # (the replays' words are read by the queued launches until the wait above)
    var step = Int(head[DS_STEP])
    var last = (step - 1) & 1
    var best = Int(head[DS_BEST])
    var nit = step - 1
    var nfev = Int(head[DS_NFEV]) if rule_count > 0 else step * members
    var done = head[DS_DONE] != Float32(0)
    var pop_at = DS_LEN + (1 - last) * members * n
    var e_at = DS_LEN + 2 * members * n + last * members * row
    # lane w1278: for a session on a device that keeps the answers (S_ANSWERS) x, the population and its values stay
    # where the search made them (`_evolution_kept`); the host reads the search's head and the best member's value, by
    # which it decides and reports, and no member. Not with constraints or integral variables, whose polish reads the best
    # member's numbers on the host (the function's doc says so): such a call answers in host memory, as every host call
    if call.q[unsafe_offset=S_ANSWERS] != 0 and rule_count == 0 and integral == 0:
        _evolution_kept[DEVICE](call, r, limits, n, members, best, pop_at, e_at, nfev, nit, done, notes)
        return
    var population = r.words(pop_at, members * n)
    var scores = r.words(e_at, members * row)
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
    var jac = List[Float32]()
    if call.q[unsafe_offset=S_OWN + 3] != 0 and integral < n:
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
            var answer = many_descent[DEVICE](call, p, x, 1, plan, bound, rules, rule_asked, rule_limits, rule_scheme)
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
            solve.minimize(call, call.q[unsafe_offset=S_FUN], MIN_LBFGS)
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


def _asked_generation[DEVICE: Bool](r: SearchRun[DEVICE], mut fun: ManyAsked[DEVICE], mut rules: ManyAsked[DEVICE], members: Int,
                                    span: Int) raises:
    """The first population's values, or one generation with updating='deferred', where the function or the constraint calls the library
    (lane w1264; optimize/many_asked_cells.mojo): the members' trials and the constraint asked there, their violations and the function
    asked, their values and the choice."""
    var first = 0
    while first < members:  # driver-loop: over the launch ranges (one unless the members are very many)
        var count = min(span, members - first)
        r.run[SU_DE_ASKED_TRIAL](count, 0, first)
        rules.answer(r, count)
        r.run[SU_DE_ASKED_VALUE](count, 0, first)
        fun.answer(r, count)
        r.run[SU_DE_ASKED_TAKE](count, 0, first)
        first += count


def _asked_walk[DEVICE: Bool](r: SearchRun[DEVICE], mut fun: ManyAsked[DEVICE], mut rules: ManyAsked[DEVICE], members: Int) raises:
    """One generation with updating='immediate' of such a function: the same steps a member. A trial reads the members before it in the
    same generation, so the members are a chain by definition."""
    r.run[SU_DE_ASKED_COPY](members)
    for i in range(members):  # driver-loop: over the members (each trial reads the ones before it)
        r.run[SU_DE_ASKED_STEP](1, 0, i)
        rules.answer(r, 1)
        r.run[SU_DE_ASKED_STEP_VALUE](1, 0, i)
        fun.answer(r, 1)
        r.run[SU_DE_ASKED_STEP_TAKE](1, 0, i)


@always_inline
def _unit_word(x: Float32, lo: Float32, hi: Float32, whole: Float32) -> Float32:
    """One coordinate as a word of the unit cube, clipped into it (optimize/evolve_body.mojo E1, read back)."""
    var width = _nd_add(_nd_sub(hi, lo), whole)
    var from_ = _nd_add(_nd_sub(x, lo), _nd_mul(Float32(0.5), whole))
    var u = _nd_div(from_, width) if width > Float32(0) else Float32(0)
    return min(max(u, Float32(0)), Float32(1))


def _unit_words(x: List[Float32], limits: List[Float32], whole: List[Float32], n: Int) -> List[Float32]:
    """Points (n words each) as words of the unit cube."""
    var l = List[Float32](capacity=len(x))
    for k in range(len(x)):  # admission: the caller's points
        var j = k % n
        l.append(_unit_word(x[k], limits[j], limits[n + j], whole[j]))
    return l^


def unit_words_kernel(points: PF, a: PF, s: PF, n_in: Int64, words: Int64):
    """Thread t: `_unit_word` of word t of a population (lane w922), beside the run's own bounds (DQ_LIMITS: lb, ub, then the
    integral variables' half units), into the first population."""
    var t = _gid()
    if t >= Int(words):
        return
    var n = Int(n_in)
    var j = t % n
    var limits = a.unsafe_offset(DF_LEN)
    s[unsafe_offset=DS_LEN + t] = _unit_word(points[unsafe_offset=t], limits[unsafe_offset=j], limits[unsafe_offset=n + j], limits[unsafe_offset=2 * n + j])


def _unit_there[DEVICE: Bool](r: SearchRun[DEVICE], address: Int, n: Int, members: Int) raises:
    """`_unit_words` of the population that lies at device `address`, where the run reads it: one launch, queued."""
    comptime if DEVICE:
        var count = members * n
        var points = device_view[DType.float32](r.ctx[0], address, count)
        r.ctx[0].enqueue_function[unit_words_kernel](
            points.unsafe_ptr(), r.a.at(), r.s.at(), Int64(n), Int64(count), grid_dim=(_grid(count), 1, 1),
            block_dim=(OPT_TPB, 1, 1))
        _ = points^  # a view: the caller's words outlive the call
    else:
        raise Error("RuntimeError: mojolearn core: a CPU library was lent an array on a device")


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


def _walk_function(call: SearchCall, n: Int, mut plan: List[Float32], mut bound: LentParts) raises -> AskedObjective:
    """The function of a walk, func, of n variables and then args' numbers: its plan into `plan`; or, where its program calls the
    library (lane w1264; one length word read of one that does not), the program itself, `on`. `bound`: args that lie on the device,
    their places in the plan, or none where they are the program's own."""
    var asked = AskedObjective()
    if call.q[unsafe_offset=S_FUN] != 0:
        asked = asked_objective_of(call.q[unsafe_offset=S_FUN])
    if asked.on:
        var there = LentParts()
        var args = call.args_behind(there)
        opt_one_value(asked.begin(n, args^, there, False, call.where), call.where, "func")
    else:
        plan = call.objective_laid(S_FUN, "func", n, bound)
    return asked^


def _walk_answer[OP: Int, DEVICE: Bool](var a: List[Float32], var q: List[Int32], n: Int, count: Int, scratch: Int,
                                        work: Int, parts: LentParts, mut kept: RowAnswers) raises -> List[Float32]:
    """The walks' rows. Of starts on the device (`parts`, lane w922), or for a session there that keeps the answers of a
    walk without a start (lane w1278), they are held in `kept` too, for the vectors that stay: the host then reads each
    row's own words alone (the value, the counts, the code: what it decides and reports by; `RowAnswers.told`) and no
    word of a point or a gradient (it read every row whole, the vectors that the RESULT keeps on the device among them:
    lane w1278's doubt, settled here). No reader of a kept call reads the vectors' places (`_walk_fields`)."""
    var row = hop_row(n)
    var total = count * row
    var r = SearchRun[DEVICE](a^, q^, total, scratch, count, work)
    r.lend(parts)
    r.run[OP](count)
    if kept.there:
        kept.hold(r)
        return kept.told(2 * n, row, count)
    return r.words(0, total)


def _local_request(call: SearchCall, method: Int, n: Int, plan: List[Float32], bound: LentParts, limits: List[Float32], boxed: Bool,
                   tight: Bool, tol: Float64, local: Int, searches: Int, mut a: List[Float32], mut q: List[Int32],
                   mut parts: LentParts, mut work: Int) raises -> Int:
    """The words of a walk's local method that is none of its own two, behind the walk's (optimize/hops_body.mojo
    `_local`), for basinhopping and dual_annealing alike; the walk's scratch. `work`: a walk's scalar operations, set
    where the method says them."""
    if method >= MIN_COBYLA:
        var w = free_hop_request(method, n, 2 * plan_slots(plan), plan, bound, limits, tight, tol, local, call.where)
        work = searches * w.solve_work
        var at = block_put(a, w.a)
        w.parts.onto(at, parts)  # (the plan again, in that method's own block)
        q.append(Int32(at))
        q.extend(Span(w.q))
        return 5 * n + hop_free_scratch(n, w.nf, w.points, w.per)
    hop_local_words(method, n, 2 * plan_slots(plan), boxed, tight, tol, local, call.where, a, q)
    return 5 * n + hop_local_scratch(method, n, 2 * plan_slots(plan))


def _walk_fields(words: List[Float32], n: Int, count: Int, batched: Bool, gradient: Bool, var texts: List[String],
                 mut fields: List[ResultArray], mut kept: RowAnswers) raises:
    """The fields the two walks share; the vectors of starts on the device stay there."""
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
    if kept.there:
        kept.row(fields, "x", 0, n, row, count, opt_out_shape(batched, count, n))
    else:
        fields.append(opt_put("x", x, 0, opt_out_shape(batched, count, n)))
    fields.append(opt_put("fun", f, 0, one))
    fields.append(opt_put_column("nit", words, info + HI_NIT, row, one, False))
    fields.append(opt_put_column("nfev", words, info + HI_NFEV, row, one, False))
    fields.append(opt_put_column("njev", words, info + HI_NJEV, row, one, False))
    fields.append(opt_put_column("success", words, info + HI_OK, row, one, True))
    fields.append(f5_text_field("message", texts, 1 if batched else 0))
    if gradient and kept.there:
        kept.row(fields, "jac", n, n, row, count, opt_out_shape(batched, count, n))
    elif gradient:
        fields.append(opt_put("jac", g, 0, opt_out_shape(batched, count, n)))


def basinhopping_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 x0 (one start, or (B, n)), 1 bounds; ints 77 the local method (0 'BFGS', 1 'L-BFGS-B', 2 'Nelder-Mead',
    3 'SLSQP', from 4 on optimize/words.mojo MIN_*), 84 niter,
    85 interval, 86 niter_success (-1: None), 87 tol given, 88 the local maxiter (0: the method's); floats 0 T,
    1 stepsize, 2 target_accept_rate, 3 stepwise_factor, 4 tol."""
    var batched = False
    var count = 0
    var n = call.starts(0, batched, count)
    var plan = List[Float32]()
    var bound = LentParts()
    var asked = _walk_function(call, n, plan, bound)  # lane w1264: `on`: func calls the library, and has no plan
    var niter = call.q[unsafe_offset=S_OWN]
    var interval = call.q[unsafe_offset=S_OWN + 1]
    if niter < 0 or niter > SEARCH_MOST:
        raise call.refuse("niter must be in [0, 16777216], got " + String(niter))
    if interval < 1:
        raise call.refuse("interval must be at least 1, got " + String(interval))
    var target = call.f[unsafe_offset=2]
    var factor = call.f[unsafe_offset=3]
    if not (target > 0.0 and target < 1.0):
        raise Error("ValueError: target_accept_rate has to be in range (0, 1)")
    if not (factor > 0.0 and factor < 1.0):
        raise Error("ValueError: stepwise_factor has to be in range (0, 1)")
    if not (call.f[unsafe_offset=0] >= 0.0):
        raise call.refuse("T must be nonnegative, got " + String(call.f[unsafe_offset=0]))
    var bounded = call.q[unsafe_offset=S_METHOD] == 1
    var other = call.q[unsafe_offset=S_METHOD] > 1  # lane w787: minimize's other methods (optimize/hop_local_body.mojo)
    var method = call.q[unsafe_offset=S_METHOD]
    if method == 2 or method == 3:
        method = MIN_NELDER_MEAD if method == 2 else MIN_SLSQP
    if call.given(1) and not bounded and not (other and hop_method_bounds(method)):
        raise call.refuse("Method " + (opt_method_name(method) if other else String("BFGS")) + " cannot handle bounds: "
                          + "use 'L-BFGS-B', 'TNC', 'SLSQP', 'Powell', 'Nelder-Mead', 'trust-constr', 'COBYLA' or 'COBYQA'")
    var a = List[Float32](length=HF_LEN, fill=Float32(0))
    var tol = call.f[unsafe_offset=4]
    var tight = call.q[unsafe_offset=S_OWN + 3] != 0
    if tight and not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    a[XF_GTOL] = Float32(tol if tight else 1e-5)
    a[XF_NORM] = _nd_inf()
    a[XF_C1] = Float32(1e-4)
    a[XF_C2] = Float32(0.9)
    a[HF_GTOL] = Float32(tol if tight else 1e-5)
    a[HF_FTOL] = Float32(tol if tight else 2.220446049250313e-09)
    a[HF_T] = Float32(call.f[unsafe_offset=0])
    a[HF_STEP] = Float32(call.f[unsafe_offset=1])
    a[HF_TARGET] = Float32(target)
    a[HF_FACTOR] = Float32(factor)
    var q = List[Int32](length=HQ_LEN, fill=Int32(0))
    q[HQ_N] = Int32(n)
    q[HQ_SLOTS] = Int32(0 if asked.on else plan_slots(plan))
    var parts = LentParts()
    q[HQ_X0] = Int32(call.put(0, a, parts))
    var kept = RowAnswers(parts.any() or bound.any() or asked.bound.any())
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
    bound.onto(Int(q[HQ_PLAN]), parts)
    q[HQ_ITER] = Int32(niter)
    q[HQ_SUCCESS] = Int32(call.q[unsafe_offset=S_OWN + 2] if call.q[unsafe_offset=S_OWN + 2] >= 0 else niter + 2)
    q[HQ_INTERVAL] = Int32(interval)
    var local = call.q[unsafe_offset=S_OWN + 4]
    if local < 0 or local > SEARCH_MOST:
        raise call.refuse("maxiter must be in [0, 16777216], got " + String(local))
    q[HQ_LOCAL_ITER] = Int32(local if local > 0 else (15000 if bounded else 200 * n))
    _seed_words(call, q, HQ_SEED_LO)
    var work = (niter + 1) * 50 * len(plan)
    var scratch = hop_scratch(n, Int(q[HQ_SLOTS]), not bounded)
    var words = List[Float32]()
    if asked.on:
        # (lane w1264: the local searches are minimize's, by its code of the method and its own settings)
        var search = WalkSearch(method if other else (MIN_LBFGS if bounded else MIN_BFGS), tight, tol, local, limits, call.given(1))
        words = walk_asked[SU_ASKED_HOP, DEVICE](call, a^, q, n, count, asked^, search, 50 * n, parts, kept)
    elif other:
        scratch = _local_request(call, method, n, plan, bound, limits, call.given(1), tight, tol, local, niter + 1, a, q, parts, work)
        if method == MIN_COBYLA:
            words = _walk_answer[SU_HOP_COBYLA, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        elif method > MIN_COBYLA:
            words = _walk_answer[SU_HOP_COBYQA, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        elif method >= MIN_DOGLEG:
            words = _walk_answer[SU_HOP_TRUST, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        else:
            words = _walk_answer[SU_HOP_LINE, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
    elif bounded:
        words = _walk_answer[SU_HOP_LBFGS, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
    else:
        words = _walk_answer[SU_HOP_BFGS, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
    var texts = List[String]()
    for t in range(count):  # driver-loop: over the starts (PACK of their messages)
        texts.append(String("success condition satisfied") if Int(words[t * hop_row(n) + 2 * n + HI_CODE]) == HOP_SETTLED
                     else String("requested number of basinhopping iterations completed successfully"))
    var fields = List[ResultArray]()
    _walk_fields(words, n, count, batched, not other or hop_method_gradient(method), texts^, fields, kept)
    fields.append(opt_put_column("minimization_failures", words, 2 * n + HI_FAILURES, hop_row(n),
                                 _vector(count) if batched else List[Int](), False))
    kept.give(fields)
    f5_mint(fields^, call.result)


def annealing_run[DEVICE: Bool](call: SearchCall) raises:
    """Arrays 0 bounds, 1 x0 (one start, or (B, n)); ints 77 the local method (as basinhopping's), 84 maxiter, 85
    maxfun, 86 no_local_search, 87 tol given, 88 the local maxiter (0: the method's); floats 0 initial_temp, 1
    restart_temp_ratio, 2 visit, 3 accept, 4 tol."""
    var n = 0
    var limits = _pairs(call, 0, n)
    var batched = False
    var count = 1
    if call.given(1):
        var m = call.starts(1, batched, count)
        if m != n:
            raise Error("ValueError: Bounds size does not match x0")
    var ratio = call.f[unsafe_offset=1]
    if not (ratio > 0.0 and ratio < 1.0):
        raise Error("ValueError: Restart temperature ratio has to be in range (0, 1)")
    for k in range(2 * n):  # admission: the bounds
        if not _finite(limits[k]):
            raise Error("ValueError: Some bounds values are inf values or nan values")
    for j in range(n):  # admission: the bounds, in order
        if not (limits[j] < limits[n + j]):
            raise Error("ValueError: Bounds are not consistent min < max")
    var plan = List[Float32]()
    var bound = LentParts()
    var asked = _walk_function(call, n, plan, bound)  # lane w1264: `on`: func calls the library, and has no plan
    var maxiter = call.q[unsafe_offset=S_OWN]
    var maxfun = call.q[unsafe_offset=S_OWN + 1]
    if maxiter < 0 or maxiter > SEARCH_MOST or maxfun < 1 or maxfun > SEARCH_MOST:
        raise call.refuse("maxiter must be in [0, 16777216] and maxfun in [1, 16777216]")
    var temperature = call.f[unsafe_offset=0]
    var visit = call.f[unsafe_offset=2]
    var accept = call.f[unsafe_offset=3]
    if not (temperature > 0.0):
        raise call.refuse("initial_temp must be positive, got " + String(temperature))
    if not (visit > 1.0 and visit < 3.0):
        raise call.refuse("visit must be in (1, 3), got " + String(visit))
    if not (accept <= 0.0):
        raise call.refuse("accept must be at most 0, got " + String(accept))
    # scipy's VisitingDistribution constants, once per call (H1)
    var log2 = identical_log64(2.0)
    # (lane w1415) their logarithms: near visit = 1 factor6 passes float32's largest number (from about 1.03 down), the
    # scale of a visit came out as 0 and the walk never moved; the scale itself is an ordinary number
    var log4 = (0.5723649429247001 + (4.0 - visit) * identical_log64(visit - 1.0) - (2.0 - visit) * log2 / (visit - 1.0)
                - identical_log64(3.0 - visit))  # log sqrt(pi) first
    # scipy's pi (1 - f) / sin(pi (1 - f)) / gamma(2 - f), f = 1 / (visit - 1) - 1/2, is gamma(f) (the reflection)
    var log6 = log_gamma(1.0 / (visit - 1.0) - 0.5)
    var a = List[Float32](length=HF_LEN, fill=Float32(0))
    a[HF_GTOL] = Float32(1e-5)
    a[HF_FTOL] = Float32(2.220446049250313e-09)
    a[HF_T] = Float32(temperature)
    a[HF_RESTART] = Float32(ratio)
    a[HF_VISIT] = Float32(visit)
    a[HF_ACCEPT] = Float32(accept)
    a[HF_T1] = Float32(identical_exp64((visit - 1.0) * log2) - 1.0)
    a[HF_LOG_SCALE] = Float32((visit - 1.0) / (3.0 - visit) * (log4 - log6))
    var q = List[Int32](length=HQ_LEN, fill=Int32(0))
    q[HQ_N] = Int32(n)
    q[HQ_SLOTS] = Int32(0 if asked.on else plan_slots(plan))
    var parts = LentParts()
    if call.given(1):
        q[HQ_X0] = Int32(call.put(1, a, parts))
    # (lane w1278: a walk without a start is lent nothing; a session on a device that keeps its answers says so: S_ANSWERS)
    var kept = RowAnswers(parts.any() or bound.any() or asked.bound.any() or call.q[unsafe_offset=S_ANSWERS] != 0)
    q[HQ_BOUNDS] = Int32(block_put(a, limits))
    q[HQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[HQ_PLAN]), parts)
    q[HQ_ITER] = Int32(maxiter)
    q[HQ_MAXFUN] = Int32(maxfun)
    q[HQ_NO_LOCAL] = Int32(call.q[unsafe_offset=S_OWN + 2])
    _seed_words(call, q, HQ_SEED_LO)
    # the local searches (lane w795: scipy's minimizer_kwargs): the function's own is L-BFGS-B of max(6 n, 100) iterations,
    # 1000 at most; another method has minimize's settings
    var method = call.q[unsafe_offset=S_METHOD]
    var tight = call.q[unsafe_offset=S_OWN + 3] != 0
    var tol = call.f[unsafe_offset=4]
    if tight and not (tol >= 0.0):
        raise call.refuse("tol must be nonnegative, got " + String(tol))
    var local = call.q[unsafe_offset=S_OWN + 4]
    if local < 0 or local > SEARCH_MOST:
        raise call.refuse("local_maxiter must be in [0, 16777216], got " + String(local))
    if tight:
        a[HF_GTOL] = Float32(tol)
        a[HF_FTOL] = Float32(tol)
    q[HQ_LOCAL_ITER] = Int32(local if local > 0 else (min(max(6 * n, 100), 1000) if method == 1 else 200 * n))
    var work = 2 * n * maxiter * len(plan)
    var scratch = hop_scratch(n, Int(q[HQ_SLOTS]), method == 0)
    var words = List[Float32]()
    if asked.on:
        # (lane w1264: as basinhopping's; the function's own L-BFGS-B has the limit stated above)
        var by = method
        var most = local
        if method == 0:
            by = MIN_BFGS
        elif method == 1:
            by = MIN_LBFGS
            most = Int(q[HQ_LOCAL_ITER])
        elif method == 2 or method == 3:
            by = MIN_NELDER_MEAD if method == 2 else MIN_SLSQP
        var boxed = method == 1 or (method > 1 and hop_method_bounds(by))
        words = walk_asked[SU_ASKED_ANNEAL, DEVICE](call, a^, q, n, count, asked^, WalkSearch(by, tight, tol, most, limits, boxed), 50 * n,
                                                    parts, kept)
    elif method == 1:
        words = _walk_answer[SU_ANNEAL, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
    elif method == 0:
        a[XF_GTOL] = Float32(tol if tight else 1e-5)
        a[XF_NORM] = _nd_inf()
        a[XF_C1] = Float32(1e-4)
        a[XF_C2] = Float32(0.9)
        words = _walk_answer[SU_ANNEAL_BFGS, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
    else:
        if method == 2 or method == 3:
            method = MIN_NELDER_MEAD if method == 2 else MIN_SLSQP
        var own = _local_request(call, method, n, plan, bound, limits, hop_method_bounds(method), tight, tol, local,
                                 max(maxiter // max(n, 1), 1), a, q, parts, work)
        scratch = max(scratch, own)  # (between two searches the walk evaluates the function in the same words)
        if method == MIN_COBYLA:
            words = _walk_answer[SU_ANNEAL_COBYLA, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        elif method > MIN_COBYLA:
            words = _walk_answer[SU_ANNEAL_COBYQA, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        elif method >= MIN_DOGLEG:
            words = _walk_answer[SU_ANNEAL_TRUST, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
        else:
            words = _walk_answer[SU_ANNEAL_LINE, DEVICE](a^, q^, n, count, scratch, work, parts, kept)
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
    _walk_fields(words, n, count, batched, False, texts^, fields, kept)
    kept.give(fields)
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
        if not (call.f[unsafe_offset=places[k]] >= 0.0 and call.f[unsafe_offset=places[k]] <= 1.0):
            raise Error("ValueError: " + names[k] + " must be between 0 and 1.")
    var maxfun = call.q[unsafe_offset=S_OWN] if call.q[unsafe_offset=S_OWN] != -1 else 1000 * n
    var maxiter = call.q[unsafe_offset=S_OWN + 1]
    if maxfun < 0:
        raise Error("ValueError: maxfun must be > 0.")
    if maxiter < 0:
        raise Error("ValueError: maxiter must be > 0.")
    if direct_capacity(n, maxfun) > SEARCH_MOST or maxiter > SEARCH_MOST or direct_state(n, maxfun) > (1 << 29):
        raise call.refuse("maxfun is too large: a search keeps every rectangle it makes")
    if not (call.f[unsafe_offset=0] >= 0.0):
        raise call.refuse("eps must be nonnegative, got " + String(call.f[unsafe_offset=0]))
    var bound = LentParts()  # (args that lie on the device)
    var parts = LentParts()
    var plan = many_plan(call, S_FUN, "func", n, bound)  # (lane w1264: of a function that calls the library, its asking plan)
    var a = List[Float32](length=TF_LEN, fill=Float32(0))
    a[TF_EPS] = Float32(call.f[unsafe_offset=0])
    a[TF_FMIN] = Float32(call.f[unsafe_offset=1]) if call.q[unsafe_offset=S_OWN + 3] != 0 else -_nd_inf()
    a[TF_FMIN_RTOL] = Float32(call.f[unsafe_offset=2])
    a[TF_VOL] = Float32(call.f[unsafe_offset=3])
    a[TF_SIDE] = Float32(call.f[unsafe_offset=4])
    _ = block_put(a, limits)
    var q = List[Int32](length=TQ_LEN, fill=Int32(0))
    q[TQ_PLAN] = Int32(block_put(a, plan))
    bound.onto(Int(q[TQ_PLAN]), parts)
    q[TQ_N] = Int32(n)
    q[TQ_MAXFUN] = Int32(maxfun)
    q[TQ_BIASED] = Int32(call.q[unsafe_offset=S_OWN + 2])
    var most = direct_capacity(n, maxfun)
    var state = direct_state(n, maxfun)
    var fun_asks = ManyAsked[DEVICE](plan, call.where)
    var none_asked = ManyAsked[DEVICE]()
    var span = most
    if fun_asks.on:
        span = many_lay(fun_asks, none_asked, most, 0, state, q, call.where)
    var r = SearchRun[DEVICE](a^, q^, state, direct_scratch(n, plan_slots(plan)), most, len(plan) + n)
    r.lend(parts)
    if fun_asks.on:
        many_round[SU_DIRECT_OPEN_ASK, SU_DIRECT_OPEN_TAKE](r, fun_asks, 1, span)
    else:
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
        if fun_asks.on:
            many_round[SU_DIRECT_VALUE_ASK, SU_DIRECT_VALUE_TAKE](r, fun_asks, fresh, span)
        else:
            r.run[SU_DIRECT_VALUE](fresh)
        r.run[SU_DIRECT_SPLIT](Int(now[TI_DIVIDED]), 4 * n * n)
        r.run[SU_DIRECT_END](1)
        count += fresh
    r.run[SU_DIRECT_CLOSE](1)
    # lane w1278: for a session on a device that keeps the answers (S_ANSWERS) the point stays where the search left it,
    # gathered below into the RESULT's own device words; the host reads the TI_LEN words it decides and reports by, as
    # each iteration above does, and no word of x. A host call reads the n + TI_LEN words it read. One int test a call
    var kept = RowAnswers(call.q[unsafe_offset=S_ANSWERS] != 0)
    var words = List[Float32]()
    if kept.there:
        kept.hold(r)
        words = List[Float32](length=n, fill=Float32(0))  # (x's places: not read below)
        var told = r.words(n, TI_LEN)
        for k in range(TI_LEN):  # small-loop(the search's own words)
            words.append(told[k])
    else:
        words = r.words(0, n + TI_LEN)
    _ = fun_asks.on  # (the replays' words are read by the queued launches until the wait above)
    var code = Int(words[n + TI_CODE])
    var text = String("")
    if code == DIRECT_MAXFUN:
        text = "Number of function evaluations done is larger than maxfun=" + String(maxfun)
    elif code == DIRECT_MAXITER:
        text = "Number of iterations is larger than maxiter=" + String(maxiter)
    elif code == DIRECT_FMIN:
        text = ("The best function value found is within a relative error=" + String(call.f[unsafe_offset=2])
                + " of the (known) global optimum f_min")
    elif code == DIRECT_VOLUME:
        text = ("The volume of the hyperrectangle containing the lowest function value found is below vol_tol="
                + String(call.f[unsafe_offset=3]))
    elif code == DIRECT_LEVEL:
        text = "Maximum number of levels has been reached."
    else:
        text = ("The side length measure of the hyperrectangle containing the lowest function value found is below "
                + "len_tol=" + String(call.f[unsafe_offset=4]))
    var texts = List[String]()
    texts.append(text)
    var fields = List[ResultArray]()
    if kept.there:
        kept.row(fields, "x", 0, n, n, 1, _vector(n))
    else:
        fields.append(opt_put("x", words, 0, _vector(n)))
    fields.append(opt_put_one("fun", words[n + TI_FUN]))
    fields.append(opt_put_int("status", code))
    fields.append(opt_put_flag("success", code > 2))
    fields.append(f5_text_field("message", texts, 0))
    fields.append(opt_put_int("nfev", Int(words[n + TI_NFEV])))
    fields.append(opt_put_int("nit", Int(words[n + TI_NIT])))
    kept.give(fields)
    f5_mint(fields^, call.result)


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
    var bound = LentParts()  # (args that lie on the device)
    var lent = LentParts()
    var plan = many_plan(call, S_FUN, "func", n, bound)  # (lane w1264: of a function that calls the library, its asking plan)
    var src = call.array(0)
    var ns = call.q[unsafe_offset=S_OWN]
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
    bound.onto(Int(q[BQ_PLAN]), lent)
    var full = call.q[unsafe_offset=S_FULL] != 0
    var axes = a.copy()
    var state = 2 * DE_CHUNKS + total + (n * total if full else 0)
    # lane w1278: for a session on a device that keeps the answers (S_ANSWERS) the best point is written there, n words
    # behind the grid's (optimize/evolve_body.mojo `grid_best_unit`: the entry's own rule and sums), and is the start of
    # the finishing search or the answer itself; grid and Jout stay too. The host reads the chunks' folds, as it did, for
    # fval; it makes its own x from them and reads it for a host call alone. One int test a call
    var kept = RowAnswers(call.q[unsafe_offset=S_ANSWERS] != 0)
    var best_at = state
    if kept.there:
        state += n
    var fun_asks = ManyAsked[DEVICE](plan, call.where)
    var none_asked = ManyAsked[DEVICE]()
    var span = total
    if fun_asks.on:
        span = many_lay(fun_asks, none_asked, total, 0, state, q, call.where)
    var r = SearchRun[DEVICE](a^, q^, state, n + 2 * plan_slots(plan), total, len(plan))
    r.lend(lent)
    if fun_asks.on:
        many_round[SU_GRID_ASK, SU_GRID_TAKE](r, fun_asks, total, span)
    else:
        r.run[SU_GRID_VALUE](total)
    r.run[SU_GRID_FOLD](DE_CHUNKS)
    if full:
        r.run[SU_GRID_AXIS](n * total)
    if kept.there:
        r.run[SU_GRID_BEST](1, 0, best_at)
        kept.hold(r)
    var parts = r.words(0, 2 * DE_CHUNKS)
    _ = fun_asks.on  # (the replays' words are read by the queued launches until the wait above)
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
    if call.q[unsafe_offset=S_OWN + 1] != 0:
        var solve = InnerCall()
        if kept.there:
            # (the start the grid's unit wrote: minimize reads it there and leaves x there for such a call)
            var start_at = _start_there[DEVICE](kept, best_at, n)
            solve.lend_there(start_at, _vector(n))
        else:
            solve.lend(0, x, _vector(n))
        solve.minimize(call, call.q[unsafe_offset=S_FUN], MIN_NELDER_MEAD)
        _ = len(x)  # lent until here
        fields.append(solve.field("x", "x0"))
        fval = solve.number("fun")
        solve.done(notes)
    elif kept.there:
        kept.row(fields, "x0", best_at, n, n, 1, List[Int]() if n == 1 else _vector(n))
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
        if kept.there:
            kept.row(fields, "grid", 2 * DE_CHUNKS + total, n * total, n * total, 1, grid)
            kept.row(fields, "Jout", 2 * DE_CHUNKS, total, total, 1, counts)
        else:
            fields.append(opt_put("grid", r.words(2 * DE_CHUNKS + total, n * total), 0, grid))
            fields.append(opt_put("Jout", r.words(2 * DE_CHUNKS, total), 0, counts))
    kept.give(fields)
    _ = r.span  # (the run's words: the rows the fields were gathered from)
    notes.mint(fields^, call.result)
