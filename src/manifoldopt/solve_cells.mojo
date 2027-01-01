# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE OPTIMIZERS OVER A MANIFOLD, ONE PROBLEM A THREAD: Pymanopt's steepest descent and conjugate gradients with its two line searches, its trust
regions with the truncated conjugate gradient inner solve (P.-A. Absil, C. G. Baker, K. A. Gallivan, Found. Comput. Math. 7 (2007), 303-330),
its particle swarm and its Nelder-Mead simplex.

A SOLVER IS A MACHINE OF SCALARS. `mo_next` reads and writes a problem's scalars (manifoldopt/words.mojo SC_*) and answers what is to be done next:
  a tape number   every step on vectors is a tape (manifoldopt/solve_tapes.mojo), run by the caller's one interpreter
  ACT_EVAL        an evaluation of the cost (SC_WANT); it is where a problem whose cost calls functions of the library waits for the replay
  ACT_MORE        nothing: ask again
  ACT_END         the run is over (SC_END)
So a kernel holds one interpreter and one evaluator whatever the method is, and the same machine serves both kinds of cost
(manifoldopt/unit_cells.mojo).

The inner solve is written with the manifold's own inner product; optimize's trust regions (optimize/trust_body.mojo) are the Euclidean ones in
float32 and cannot take a metric.

One thread; the caller's words only; no launch, no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_f32, dfrom_int, dge, dgt, dle, dlt, dmax, dmin,
    dmul, dneg, dpow, dsqrt, dsub,
)
from manifoldopt.words import (
    BETA_FR, BETA_HS, BETA_HZ, BETA_LS, BETA_PR, END_BROKEN, END_EVALUATIONS, END_GRADIENT, END_ITERATIONS, END_STEP, EVAL_BESIDE,
    EVAL_GRADIENT, EVAL_PRODUCT, EVAL_STANDS, EVAL_VALUE, JOB_COST_PULL, JOB_GRADIENT, JOB_GRADIENT_PULL, JOB_HESSIAN, JOB_HESSIAN_PULL, JOB_OPTIMUM_PULL, LINE_BACK,
    MH_ARGS_AT, MH_BEST, MH_BETA, MH_DIFFERS, MH_DRAWS, MH_EG, MH_EH, MH_INPUTS, MH_JOB, MH_MAXEVAL, MH_VE,
    MH_MAXINNER, MH_MAXITER, MH_MAXTRY, MH_METHOD, MH_MININNER, MH_NORMALS, MH_ONE, MH_POINT, MH_POPULATION, MH_SC, MH_SEARCH, MH_SWARM,
    MH_TANGENT, MH_TWO, MH_X, MH_XN, NU_ALL, NU_ENOUGH, NU_FIRST, NU_GRAD, NU_HOPE, NU_INWARD, NU_KAPPA, NU_ORTH, NU_REACH, NU_REGULAR, NU_RHO,
    NU_SEED, NU_SELF, NU_SHRINK, NU_STEP, NU_THETA, NU_WIDEST, PI, PW, SC_ALPHA, SC_AT, SC_BEFORE, SC_BETA, SC_COST, SC_COSTN, SC_DD, SC_DF0,
    SC_ED, SC_EE, SC_END, SC_EVALS, SC_GG, SC_GGN, SC_INNER, SC_ITER, SC_KEPT, SC_LEADER, SC_MODEL, SC_P1, SC_P2, SC_P3, SC_P4, SC_P5, SC_PHASE,
    SC_PP, SC_R0, SC_RADIUS, SC_STEP, SC_TRY, SC_TURN, SC_W1, SC_W2, SC_W3, SC_WANT, SC_WHY, SC_ZR, SG_AHEAD, SG_ALONG, SG_ANSWER, SG_AWAY,
    SG_CENTRE, SG_DRAW, SG_EDGE, SG_FLOWN, SG_FLY, SG_HALVE, SG_LINE, SG_MAIN, SG_NEXT, SG_OMEGA, SG_OPEN, SG_PRODUCT, SG_PROPOSE, SG_PULL, SG_RESET, SG_REST, SG_TAKE, SG_TRY,
    SG_TURN, SG_TURNED, SM_CONJUGATE, SM_DESCENT, SM_REGION, SM_SIMPLEX, SM_SWARM, WHY_MAX, WHY_MODEL, WHY_NEGATIVE, WHY_RADIUS, WHY_TARGET, mo,
)
from optimize.difference_reach import difference_reach
from optimize.points_asked_cells import pa_rounded
from randstreams.stream import rs_normal_at, rs_stream, rs_uniform_at

comptime ACT_EVAL = -1
comptime ACT_MORE = -2
comptime ACT_END = -3

# ---- where a problem stands (SC_PHASE)
comptime P_START = 0
comptime P_TAKE = 1
comptime P_HEAD = 2
comptime P_LINE = 3
comptime P_BEGIN = 4
comptime P_TRIED = 5
comptime P_JUDGE = 6
comptime P_TURNED = 7
comptime P_BETA = 8
comptime P_ALONG = 9
comptime P_ASK = 10
comptime P_GOT = 11
comptime P_ALPHA = 12
comptime P_MODEL = 13
comptime P_REST = 14
comptime P_PROPOSE = 15
comptime P_PROPOSED = 16
comptime P_RHO = 17
comptime P_BIRTH = 18
comptime P_SPEED = 19
comptime P_FIRST = 20
comptime P_BORN = 21
comptime P_FLOCK = 22
comptime P_BIRD = 23
comptime P_FLOWN = 24
comptime P_LANDED = 25
comptime P_SIMPLEX = 26
comptime P_SUM = 27
comptime P_CENTRE = 29
comptime P_AWAY = 30
comptime P_AWAY_ASK = 31
comptime P_REFLECTED = 32
comptime P_EXPANDED = 33
comptime P_CONTRACTED = 34
comptime P_HALVE = 35
comptime P_HALVE_ASK = 36
comptime P_HALVED = 37
comptime P_OPTIMUM = 38      # JOB_OPTIMUM_PULL: the inner solve alone, its right side in the place of the gradient
# the jobs without an optimizer
comptime P_GRADIENT = 39
comptime P_GRADIENT_MADE = 40
comptime P_DONE = 41
comptime P_HESSIAN = 42
comptime P_HESSIAN_FROM = 43
comptime P_HESSIAN_ALONG = 44
comptime P_HESSIAN_ASK = 45
comptime P_HESSIAN_MADE = 46
comptime P_PULL = 47
comptime P_PULL_ALONG = 48
comptime P_PULL_MADE = 49
comptime P_RIGHT = 50
comptime P_RIGHT_MADE = 51
comptime P_SOLVED = 52
comptime P_SOLVED_ALONG = 53
comptime P_SOLVED_MADE = 54
comptime P_SOW = 55          # an optimizer that was given no starting point draws one first

#: the fixed-point rounds of a centroid at the most
comptime _CENTRE_ROUNDS = 8
comptime _QUARTER = D64(0x3FD0000000000000)
comptime _THREE_QUARTERS = D64(0x3FE8000000000000)
comptime _HUNDREDTH = D64(0x3F847AE147AE147B)
comptime _TWO_FIFTHS = D64(0x3FD999999999999A)
comptime _SMALL = D64(0x3970000000000000)    # 2^-104: a centroid's step this short (squared) is the last

# ---- where the draws of a stream lie: four ranges that never meet
comptime DRAW_UNIFORMS = UInt64(1) << 40
comptime DRAW_SPEEDS = UInt64(1) << 41
comptime DRAW_WEIGHTS = UInt64(1) << 42


@always_inline
def _go(sc: PW, phase: Int, act: Int) -> Int:
    sc[unsafe_offset=SC_PHASE] = UInt64(phase)
    return act


@always_inline
def _ask(sc: PW, want: Int, phase: Int) -> Int:
    """An evaluation, and where its answer is read."""
    sc[unsafe_offset=SC_WANT] = UInt64(want)
    if want == EVAL_VALUE or want == EVAL_GRADIENT or want == EVAL_STANDS:
        sc[unsafe_offset=SC_EVALS] = sc[unsafe_offset=SC_EVALS] + UInt64(1)
    return _go(sc, phase, ACT_EVAL)


@always_inline
def _over(sc: PW, how: Int) -> Int:
    sc[unsafe_offset=SC_END] = UInt64(how + 1)
    return ACT_END


@always_inline
def _n(sc: PW, k: Int) -> Int:
    return Int(sc[unsafe_offset=k])


@always_inline
def _finite(x: D64) -> Bool:
    return dlt(dabs(x), D64_INF)


@always_inline
def _betters(made: D64, best: D64) -> Bool:
    """A cost under the best one, or in the place of one that is not a number."""
    return dlt(made, best) or not deq(best, best)


@always_inline
def _move(w: PW, dst: Int, src: Int, count: Int):
    for i in range(count):  # small-loop(a point)
        w[unsafe_offset=dst + i] = w[unsafe_offset=src + i]


# ---------------------------------------------------------------- the draws


@always_inline
def mo_draws(spec: PI, num: PW, w: PW, stream: UInt64):
    """The draws of a random point (normal numbers, then uniform ones) and of a random tangent into their registers."""
    var s = rs_stream(num[unsafe_offset=NU_SEED], stream)
    var at = mo(spec, MH_NORMALS)
    var count = mo(spec, MH_DRAWS)
    for i in range(count):  # small-loop(a point's draws)
        w[unsafe_offset=at + i] = dfrom_f32(rs_normal_at(s, UInt64(i), Float32(0), Float32(1)))
        w[unsafe_offset=at + count + i] = dfrom_f32(rs_uniform_at(s, DRAW_UNIFORMS + UInt64(i), Float32(0), Float32(1)))
        w[unsafe_offset=at + 2 * count + i] = dfrom_f32(rs_normal_at(s, DRAW_SPEEDS + UInt64(i), Float32(0), Float32(1)))


@always_inline
def particle_words(spec: PI) -> Int:
    """A particle: its place, its velocity, its own best place, that one's cost."""
    return 2 * mo(spec, MH_POINT) + mo(spec, MH_TANGENT) + 1


@always_inline
def _stream(problem: Int, particle: Int) -> UInt64:
    return (UInt64(problem) << UInt64(24)) + UInt64(particle)


# ---------------------------------------------------------------- the conjugate directions


@always_inline
def _beta(spec: PI, num: PW, sc: PW) -> D64:
    """Pymanopt's rules, from the products SG_TURN left: with g' the new gradient, g and d the old gradient and direction carried to the new
    point, y = g' - g: P1 = <y, g'>, P2 = <y, d>, P3 = <d, g'>, P4 = <g, g'>, P5 = <y, y>, DD = <d, d>."""
    var fresh = sc[unsafe_offset=SC_GGN]
    if dge(ddiv(dabs(sc[unsafe_offset=SC_P4]), fresh), num[unsafe_offset=NU_ORTH]):
        return D64_ZERO  # (Powell's restart)
    var rule = mo(spec, MH_BETA)
    var p1 = sc[unsafe_offset=SC_P1]
    var p2 = sc[unsafe_offset=SC_P2]
    if rule == BETA_FR:
        return ddiv(fresh, sc[unsafe_offset=SC_GG])
    if rule == BETA_PR:
        return dmax(D64_ZERO, ddiv(p1, sc[unsafe_offset=SC_GG]))
    if rule == BETA_LS:
        return dmax(D64_ZERO, ddiv(p1, dneg(sc[unsafe_offset=SC_DF0])))
    if deq(p2, D64_ZERO):
        return D64_ONE
    if rule == BETA_HS:
        return dmax(D64_ZERO, ddiv(p1, p2))
    # Hager and Zhang
    var top = dsub(p1, ddiv(dmul(dmul(D64_TWO, sc[unsafe_offset=SC_P5]), sc[unsafe_offset=SC_P3]), p2))
    var least = ddiv(dneg(D64_ONE), dmul(dsqrt(sc[unsafe_offset=SC_DD]), dmin(_HUNDREDTH, dsqrt(sc[unsafe_offset=SC_GG]))))
    return dmax(ddiv(top, p2), least)


# ---------------------------------------------------------------- the machine


@always_inline
def _descend(spec: PI, num: PW, sc: PW, phase: Int) -> Int:
    """Steepest descent, conjugate gradients and the head of every gradient method."""
    if phase == P_START:
        return _ask(sc, EVAL_GRADIENT, P_TAKE)
    if phase == P_TAKE:
        sc[unsafe_offset=SC_COST] = sc[unsafe_offset=SC_COSTN]
        return _go(sc, P_HEAD, SG_TAKE)
    var method = mo(spec, MH_METHOD)
    if phase == P_HEAD:
        var length = dsqrt(sc[unsafe_offset=SC_GG])
        if not _finite(length) or not _finite(sc[unsafe_offset=SC_COST]):
            return _over(sc, END_BROKEN)
        if dlt(length, num[unsafe_offset=NU_GRAD]):
            return _over(sc, END_GRADIENT)
        if _n(sc, SC_ITER) >= mo(spec, MH_MAXITER):
            return _over(sc, END_ITERATIONS)
        if _n(sc, SC_EVALS) >= mo(spec, MH_MAXEVAL):
            return _over(sc, END_EVALUATIONS)
        if method == SM_REGION:
            sc[unsafe_offset=SC_ZR] = sc[unsafe_offset=SC_GG]
            sc[unsafe_offset=SC_PP] = sc[unsafe_offset=SC_GG]
            sc[unsafe_offset=SC_EE] = D64_ZERO
            sc[unsafe_offset=SC_ED] = D64_ZERO
            sc[unsafe_offset=SC_MODEL] = D64_ZERO
            sc[unsafe_offset=SC_R0] = length
            sc[unsafe_offset=SC_INNER] = UInt64(0)
            sc[unsafe_offset=SC_WHY] = UInt64(WHY_MAX)
            return _go(sc, P_ALONG, SG_OPEN)
        if _n(sc, SC_ITER) > 0 and dlt(sc[unsafe_offset=SC_STEP], num[unsafe_offset=NU_STEP]):
            return _over(sc, END_STEP)
        return _go(sc, P_LINE, SG_LINE)
    if phase == P_LINE:
        if method == SM_CONJUGATE and not dlt(sc[unsafe_offset=SC_DF0], D64_ZERO):
            return _go(sc, P_BEGIN, SG_RESET)  # (no direction of descent: the gradient's own)
        return _go(sc, P_BEGIN, ACT_MORE)
    if phase == P_BEGIN:
        var length = dsqrt(sc[unsafe_offset=SC_DD])
        var alpha = ddiv(num[unsafe_offset=NU_FIRST], length)
        if _n(sc, SC_KEPT) != 0:
            var guess = sc[unsafe_offset=SC_BEFORE]
            if mo(spec, MH_SEARCH) == LINE_BACK:
                guess = ddiv(dmul(D64_TWO, dsub(sc[unsafe_offset=SC_COST], guess)), sc[unsafe_offset=SC_DF0])
                guess = dmul(guess, num[unsafe_offset=NU_HOPE])
            if dgt(guess, D64_ZERO):
                alpha = guess
        sc[unsafe_offset=SC_ALPHA] = alpha
        sc[unsafe_offset=SC_TRY] = UInt64(1)
        return _go(sc, P_TRIED, SG_TRY)
    if phase == P_TRIED:
        return _ask(sc, EVAL_VALUE, P_JUDGE)
    if phase == P_JUDGE:
        var alpha = sc[unsafe_offset=SC_ALPHA]
        var cost = sc[unsafe_offset=SC_COST]
        var made = sc[unsafe_offset=SC_COSTN]
        var most = dadd(cost, dmul(dmul(num[unsafe_offset=NU_ENOUGH], alpha), sc[unsafe_offset=SC_DF0]))
        var tries = _n(sc, SC_TRY)
        if not dle(made, most) and tries <= mo(spec, MH_MAXTRY):
            sc[unsafe_offset=SC_ALPHA] = dmul(num[unsafe_offset=NU_SHRINK], alpha)
            sc[unsafe_offset=SC_TRY] = UInt64(tries + 1)
            return _go(sc, P_TRIED, SG_TRY)
        if not dle(made, cost):
            sc[unsafe_offset=SC_STEP] = D64_ZERO
            return _over(sc, END_STEP)  # (no lower cost along the line: the point stays)
        sc[unsafe_offset=SC_STEP] = dmul(alpha, dsqrt(sc[unsafe_offset=SC_DD]))
        if mo(spec, MH_SEARCH) == LINE_BACK:
            sc[unsafe_offset=SC_BEFORE] = cost
        else:
            sc[unsafe_offset=SC_BEFORE] = alpha if tries == 2 else dmul(D64_TWO, alpha)
        sc[unsafe_offset=SC_KEPT] = UInt64(1)
        sc[unsafe_offset=SC_ITER] = UInt64(_n(sc, SC_ITER) + 1)
        return _ask(sc, EVAL_STANDS, P_TAKE if method == SM_DESCENT else P_TURNED)  # (the cost judged is XN's)
    if phase == P_TURNED:
        return _go(sc, P_BETA, SG_TURN)
    # P_BETA
    sc[unsafe_offset=SC_BETA] = _beta(spec, num, sc)
    sc[unsafe_offset=SC_GG] = sc[unsafe_offset=SC_GGN]
    sc[unsafe_offset=SC_COST] = sc[unsafe_offset=SC_COSTN]
    return _go(sc, P_HEAD, SG_NEXT)


@always_inline
def _region(spec: PI, num: PW, sc: PW, phase: Int) -> Int:
    """The truncated conjugate gradient solve of the model in the region, and the judgment of its step."""
    var alone = mo(spec, MH_JOB) == JOB_OPTIMUM_PULL
    if phase == P_OPTIMUM:  # the right side's own length is in GG
        var length = dsqrt(sc[unsafe_offset=SC_GG])
        sc[unsafe_offset=SC_ZR] = sc[unsafe_offset=SC_GG]
        sc[unsafe_offset=SC_PP] = sc[unsafe_offset=SC_GG]
        sc[unsafe_offset=SC_R0] = length
        sc[unsafe_offset=SC_RADIUS] = D64_INF
        if deq(length, D64_ZERO):
            sc[unsafe_offset=SC_WHY] = UInt64(WHY_TARGET)
            return _go(sc, P_PROPOSE, SG_OPEN)
        return _go(sc, P_ALONG, SG_OPEN)
    if phase == P_ALONG:
        sc[unsafe_offset=SC_TURN] = ddiv(num[unsafe_offset=NU_REACH], dsqrt(sc[unsafe_offset=SC_PP]))
        return _go(sc, P_ASK, SG_ALONG)
    if phase == P_ASK:
        return _ask(sc, EVAL_BESIDE if mo(spec, MH_DIFFERS) != 0 else EVAL_PRODUCT, P_GOT)
    if phase == P_GOT:
        return _go(sc, P_ALPHA, SG_PRODUCT)
    if phase == P_ALPHA:
        var curve = sc[unsafe_offset=SC_P1]
        var pp = sc[unsafe_offset=SC_PP]
        var ed = sc[unsafe_offset=SC_ED]
        var ee = sc[unsafe_offset=SC_EE]
        var alpha = ddiv(sc[unsafe_offset=SC_ZR], curve)
        var ahead = dadd(ee, dmul(alpha, dadd(dmul(D64_TWO, ed), dmul(alpha, pp))))
        var radius = sc[unsafe_offset=SC_RADIUS]
        var square = dmul(radius, radius)
        var bends = not dgt(curve, D64_ZERO)
        if alone:  # (a curvature that is nothing beside the largest met is that of a direction the cost does not see)
            var rate = ddiv(curve, pp)
            sc[unsafe_offset=SC_STEP] = dmax(sc[unsafe_offset=SC_STEP], rate)
            bends = not dgt(rate, dmul(num[unsafe_offset=NU_STEP], sc[unsafe_offset=SC_STEP]))
        if bends or dge(ahead, square):
            sc[unsafe_offset=SC_WHY] = UInt64(WHY_NEGATIVE if bends else WHY_RADIUS)
            if alone:
                return _go(sc, P_PROPOSE, ACT_MORE)
            var root = dsqrt(dadd(dmul(ed, ed), dmul(pp, dsub(square, ee))))
            sc[unsafe_offset=SC_ALPHA] = ddiv(dsub(root, ed), pp)
            return _go(sc, P_PROPOSE, SG_EDGE)
        sc[unsafe_offset=SC_ALPHA] = alpha
        sc[unsafe_offset=SC_DD] = ahead
        return _go(sc, P_MODEL, SG_AHEAD)
    if phase == P_MODEL:
        var model = dadd(sc[unsafe_offset=SC_P1], dmul(D64_HALF, sc[unsafe_offset=SC_P2]))
        if not dlt(model, sc[unsafe_offset=SC_MODEL]):
            sc[unsafe_offset=SC_WHY] = UInt64(WHY_MODEL)
            return _go(sc, P_PROPOSE, ACT_MORE)
        sc[unsafe_offset=SC_MODEL] = model
        sc[unsafe_offset=SC_EE] = sc[unsafe_offset=SC_DD]
        return _go(sc, P_REST, SG_REST)
    if phase == P_REST:
        var rest = sc[unsafe_offset=SC_P1]
        var turns = _n(sc, SC_INNER) + 1
        sc[unsafe_offset=SC_INNER] = UInt64(turns)
        if turns == 1:  # (the length aimed at, once an inner solve: W1 is the swarm's otherwise)
            var first = sc[unsafe_offset=SC_R0]
            sc[unsafe_offset=SC_W1] = dmul(first, dmin(dpow(first, num[unsafe_offset=NU_THETA]), num[unsafe_offset=NU_KAPPA]))
        if turns > mo(spec, MH_MININNER) and dle(dsqrt(rest), sc[unsafe_offset=SC_W1]):
            sc[unsafe_offset=SC_WHY] = UInt64(WHY_TARGET)
            return _go(sc, P_PROPOSE, ACT_MORE)
        if turns >= mo(spec, MH_MAXINNER):
            return _go(sc, P_PROPOSE, ACT_MORE)
        var beta = ddiv(rest, sc[unsafe_offset=SC_ZR])
        var pp = sc[unsafe_offset=SC_PP]
        sc[unsafe_offset=SC_BETA] = beta
        sc[unsafe_offset=SC_ED] = dmul(beta, dadd(sc[unsafe_offset=SC_ED], dmul(sc[unsafe_offset=SC_ALPHA], pp)))
        sc[unsafe_offset=SC_PP] = dadd(rest, dmul(dmul(beta, beta), pp))
        sc[unsafe_offset=SC_ZR] = rest
        return _go(sc, P_ALONG, SG_TURNED)
    if phase == P_PROPOSE:
        if alone:
            var why = _n(sc, SC_WHY)
            var near = dle(dsqrt(sc[unsafe_offset=SC_ZR]), dmul(dsqrt(num[unsafe_offset=NU_KAPPA]), sc[unsafe_offset=SC_R0]))
            if why != WHY_TARGET and (why == WHY_NEGATIVE or not near):
                return _over(sc, END_BROKEN)  # (no isolated minimum there, or the solve did not end: the answer is not a number)
            return _go(sc, P_SOLVED, SG_EDGE)
        return _go(sc, P_PROPOSED, SG_PROPOSE)
    if phase == P_PROPOSED:
        return _ask(sc, EVAL_VALUE, P_RHO)
    # P_RHO
    var cost = sc[unsafe_offset=SC_COST]
    var guard = dmul(dmax(D64_ONE, dabs(cost)), num[unsafe_offset=NU_REGULAR])
    var fell = dadd(dsub(cost, sc[unsafe_offset=SC_COSTN]), guard)
    var told = dadd(dneg(dadd(sc[unsafe_offset=SC_P1], dmul(D64_HALF, sc[unsafe_offset=SC_P2]))), guard)
    var down = dge(told, D64_ZERO)
    var rho = ddiv(fell, told)
    var why = _n(sc, SC_WHY)
    var radius = sc[unsafe_offset=SC_RADIUS]
    if not down or not dge(rho, _QUARTER):
        sc[unsafe_offset=SC_RADIUS] = dmul(radius, _QUARTER)
    elif dgt(rho, _THREE_QUARTERS) and (why == WHY_NEGATIVE or why == WHY_RADIUS):
        sc[unsafe_offset=SC_RADIUS] = dmin(dmul(D64_TWO, radius), num[unsafe_offset=NU_WIDEST])
    sc[unsafe_offset=SC_ITER] = UInt64(_n(sc, SC_ITER) + 1)
    if down and dgt(rho, num[unsafe_offset=NU_RHO]):
        return _ask(sc, EVAL_STANDS, P_TAKE)
    return _go(sc, P_HEAD, ACT_MORE)


@always_inline
def _swarm(spec: PI, num: PW, w: PW, sc: PW, phase: Int, problem: Int, given: Bool) -> Int:
    """The population's birth, which the simplex shares, and the particle swarm. `given`: the first particle stands in XN already."""
    var words = particle_words(spec)
    var point = mo(spec, MH_POINT)
    var tangent = mo(spec, MH_TANGENT)
    var population = mo(spec, MH_POPULATION)
    var i = _n(sc, SC_AT)
    var own = mo(spec, MH_SWARM) + i * words
    var place = mo(spec, MH_XN)
    var speed = mo(spec, MH_ONE)
    var swarms = mo(spec, MH_METHOD) == SM_SWARM
    if phase == P_BIRTH:
        if i >= population:
            return _go(sc, P_FLOCK if swarms else P_SIMPLEX, ACT_MORE)
        mo_draws(spec, num, w, _stream(problem, i))
        return _go(sc, P_SPEED, ACT_MORE if i == 0 and given else SG_DRAW)
    if phase == P_SPEED:
        return _go(sc, P_FIRST, SG_FLOWN if swarms else ACT_MORE)
    if phase == P_FIRST:
        return _ask(sc, EVAL_VALUE, P_BORN)
    if phase == P_BORN or phase == P_LANDED:
        var made = sc[unsafe_offset=SC_COSTN]
        var born = phase == P_BORN
        _move(w, own, place, point)
        _move(w, own + point, speed, tangent)
        # (a cost that is not a number is worse than any: the first number after it takes its place)
        if born or _betters(made, w[unsafe_offset=own + words - 1]):
            _move(w, own + point + tangent, place, point)
            w[unsafe_offset=own + words - 1] = made
        if (born and i == 0) or _betters(made, sc[unsafe_offset=SC_COST]):
            sc[unsafe_offset=SC_COST] = made
            sc[unsafe_offset=SC_LEADER] = UInt64(i)
            _move(w, mo(spec, MH_BEST), place, point)
        sc[unsafe_offset=SC_AT] = UInt64(i + 1)
        return _go(sc, P_BIRTH if born else P_BIRD, ACT_MORE)
    if phase == P_FLOCK:
        _move(w, mo(spec, MH_X), mo(spec, MH_BEST), point)
        var turn = _n(sc, SC_ITER)
        var most = mo(spec, MH_MAXITER)
        if turn >= most:
            return _over(sc, END_ITERATIONS)
        if _n(sc, SC_EVALS) >= mo(spec, MH_MAXEVAL):
            return _over(sc, END_EVALUATIONS)
        sc[unsafe_offset=SC_ITER] = UInt64(turn + 1)
        sc[unsafe_offset=SC_W1] = dadd(_TWO_FIFTHS, dmul(D64_HALF, ddiv(dfrom_int(most - turn - 1), dfrom_int(most))))
        sc[unsafe_offset=SC_AT] = UInt64(0)
        return _go(sc, P_BIRD, ACT_MORE)
    if phase == P_BIRD:
        if i >= population:
            return _go(sc, P_FLOCK, ACT_MORE)
        _move(w, mo(spec, MH_X), own, point)
        _move(w, speed, own + point, tangent)
        _move(w, mo(spec, MH_TWO), own + point + tangent, point)
        var s = rs_stream(num[unsafe_offset=NU_SEED], _stream(problem, i))
        var at = DRAW_WEIGHTS + UInt64(2 * _n(sc, SC_ITER))
        sc[unsafe_offset=SC_W2] = dmul(num[unsafe_offset=NU_SELF], dfrom_f32(rs_uniform_at(s, at, Float32(0), Float32(1))))
        sc[unsafe_offset=SC_W3] = dmul(num[unsafe_offset=NU_ALL], dfrom_f32(rs_uniform_at(s, at + UInt64(1), Float32(0), Float32(1))))
        return _go(sc, P_FLOWN, SG_FLY)
    # P_FLOWN
    return _ask(sc, EVAL_VALUE, P_LANDED)


@always_inline
def _simplex(spec: PI, num: PW, w: PW, sc: PW, phase: Int) -> Int:
    """Nelder and Mead's simplex of dim + 1 points. A corner's place is the first of its particle's words, its cost the last. SC_LEADER the best
    corner, SC_TRY the worst, SC_P3 its cost, SC_P4 the cost of the next to it, SC_KEPT the centroid's round."""
    var words = particle_words(spec)
    var point = mo(spec, MH_POINT)
    var tangent = mo(spec, MH_TANGENT)
    var corners = mo(spec, MH_POPULATION)
    var swarm = mo(spec, MH_SWARM)
    var worst = _n(sc, SC_TRY)
    var i = _n(sc, SC_AT)
    var centre = mo(spec, MH_BEST)
    if phase == P_SIMPLEX:
        var best = 0
        worst = 0
        for c in range(1, corners):  # small-loop(the corners; the first of equal ones)
            var cost = w[unsafe_offset=swarm + c * words + words - 1]
            if _betters(cost, w[unsafe_offset=swarm + best * words + words - 1]):
                best = c
            var most = w[unsafe_offset=swarm + worst * words + words - 1]
            if deq(most, most) and not dle(cost, most):  # (a cost that is not a number is the worst there is)
                worst = c
        var next = D64_ZERO
        var some = False
        for c in range(corners):  # small-loop(the corners)
            var cost = w[unsafe_offset=swarm + c * words + words - 1]
            if c != worst and (not some or dgt(cost, next)):
                next = cost
                some = True
        sc[unsafe_offset=SC_LEADER] = UInt64(best)
        sc[unsafe_offset=SC_TRY] = UInt64(worst)
        sc[unsafe_offset=SC_COST] = w[unsafe_offset=swarm + best * words + words - 1]
        sc[unsafe_offset=SC_P3] = w[unsafe_offset=swarm + worst * words + words - 1]
        sc[unsafe_offset=SC_P4] = next
        _move(w, mo(spec, MH_X), swarm + best * words, point)
        if _n(sc, SC_ITER) >= mo(spec, MH_MAXITER):
            return _over(sc, END_ITERATIONS)
        if _n(sc, SC_EVALS) >= mo(spec, MH_MAXEVAL):
            return _over(sc, END_EVALUATIONS)
        sc[unsafe_offset=SC_ITER] = UInt64(_n(sc, SC_ITER) + 1)
        _move(w, centre, swarm + best * words, point)
        sc[unsafe_offset=SC_KEPT] = UInt64(0)
        sc[unsafe_offset=SC_AT] = UInt64(0)
        sc[unsafe_offset=SC_P1] = ddiv(D64_ONE, dfrom_int(corners - 1))
        for t in range(tangent):  # small-loop(a tangent)
            w[unsafe_offset=mo(spec, MH_ONE) + t] = D64_ZERO
        return _go(sc, P_SUM, ACT_MORE)
    if phase == P_SUM:
        if i == worst:
            i += 1
        if i >= corners:
            return _go(sc, P_CENTRE, SG_CENTRE)
        _move(w, mo(spec, MH_TWO), swarm + i * words, point)
        sc[unsafe_offset=SC_AT] = UInt64(i + 1)
        return _go(sc, P_SUM, SG_PULL)
    if phase == P_CENTRE:  # XN is the centre moved, P2 the square of the move
        _move(w, centre, mo(spec, MH_XN), point)
        var round = _n(sc, SC_KEPT) + 1
        sc[unsafe_offset=SC_KEPT] = UInt64(round)
        if round < _CENTRE_ROUNDS and dgt(sc[unsafe_offset=SC_P2], _SMALL):
            sc[unsafe_offset=SC_AT] = UInt64(0)
            for t in range(tangent):  # small-loop(a tangent)
                w[unsafe_offset=mo(spec, MH_ONE) + t] = D64_ZERO
            return _go(sc, P_SUM, ACT_MORE)
        _move(w, mo(spec, MH_TWO), swarm + worst * words, point)
        sc[unsafe_offset=SC_ALPHA] = dneg(num[unsafe_offset=NU_SELF])
        return _go(sc, P_AWAY, SG_FLY)
    if phase == P_AWAY:
        return _go(sc, P_AWAY_ASK, SG_AWAY)
    if phase == P_AWAY_ASK:
        var after = P_REFLECTED
        if _n(sc, SC_WHY) != 0:
            after = P_EXPANDED if _n(sc, SC_WHY) == 1 else P_CONTRACTED
        return _ask(sc, EVAL_VALUE, after)
    var made = sc[unsafe_offset=SC_COSTN]
    var seat = swarm + worst * words
    if phase == P_REFLECTED:
        sc[unsafe_offset=SC_WHY] = UInt64(0)
        sc[unsafe_offset=SC_R0] = made
        if dlt(made, sc[unsafe_offset=SC_COST]):
            _move(w, mo(spec, MH_TWO), mo(spec, MH_XN), point)
            sc[unsafe_offset=SC_ALPHA] = dneg(num[unsafe_offset=NU_ALL])
            sc[unsafe_offset=SC_WHY] = UInt64(1)
            return _go(sc, P_AWAY, ACT_MORE)
        if not dlt(made, sc[unsafe_offset=SC_P4]):
            var outside = dlt(made, sc[unsafe_offset=SC_P3])
            sc[unsafe_offset=SC_ALPHA] = dneg(num[unsafe_offset=NU_INWARD]) if outside else num[unsafe_offset=NU_INWARD]
            if not outside:
                sc[unsafe_offset=SC_R0] = sc[unsafe_offset=SC_P3]
            sc[unsafe_offset=SC_WHY] = UInt64(2)
            return _go(sc, P_AWAY, ACT_MORE)
    elif phase == P_EXPANDED:
        sc[unsafe_offset=SC_WHY] = UInt64(0)
        if not dlt(made, sc[unsafe_offset=SC_R0]):
            _move(w, mo(spec, MH_XN), mo(spec, MH_TWO), point)
            made = sc[unsafe_offset=SC_R0]
    elif phase == P_CONTRACTED:
        sc[unsafe_offset=SC_WHY] = UInt64(0)
        if not dle(made, sc[unsafe_offset=SC_R0]):
            sc[unsafe_offset=SC_AT] = UInt64(0)
            return _go(sc, P_HALVE, ACT_MORE)
    elif phase == P_HALVE:
        if i == _n(sc, SC_LEADER):
            i += 1
        if i >= corners:
            return _go(sc, P_SIMPLEX, ACT_MORE)
        _move(w, mo(spec, MH_TWO), swarm + i * words, point)
        sc[unsafe_offset=SC_AT] = UInt64(i)
        return _go(sc, P_HALVE_ASK, SG_HALVE)
    elif phase == P_HALVE_ASK:
        return _ask(sc, EVAL_VALUE, P_HALVED)
    else:  # P_HALVED
        _move(w, swarm + i * words, mo(spec, MH_XN), point)
        w[unsafe_offset=swarm + i * words + words - 1] = made
        sc[unsafe_offset=SC_AT] = UInt64(i + 1)
        return _go(sc, P_HALVE, ACT_MORE)
    _move(w, seat, mo(spec, MH_XN), point)
    w[unsafe_offset=seat + words - 1] = made
    return _go(sc, P_SIMPLEX, ACT_MORE)


@always_inline
def _reach(num: PW, sc: PW):
    """The step of a difference of gradients along a direction whose square is P1."""
    var square = sc[unsafe_offset=SC_P1]
    var reach = num[unsafe_offset=NU_REACH]
    sc[unsafe_offset=SC_TURN] = ddiv(reach, dsqrt(square)) if dgt(square, D64_ZERO) else reach


@always_inline
def _once(spec: PI, num: PW, w: PW, sc: PW, phase: Int, problem: Int) -> Int:
    """The jobs that evaluate a cost once or twice: a Riemannian gradient or Hessian, a gradient's pull along one number of its arguments (SC_AT:
    which), and the two ends of the optimum's pull."""
    var differs = mo(spec, MH_DIFFERS) != 0
    var second = EVAL_BESIDE if differs else EVAL_PRODUCT
    if phase == P_GRADIENT:
        return _ask(sc, EVAL_GRADIENT, P_GRADIENT_MADE)
    if phase == P_GRADIENT_MADE:
        return _go(sc, P_DONE, SG_MAIN)
    if phase == P_HESSIAN:
        return _ask(sc, EVAL_GRADIENT, P_HESSIAN_FROM)
    if phase == P_HESSIAN_FROM:
        return _go(sc, P_HESSIAN_ALONG, SG_OMEGA)
    if phase == P_HESSIAN_ALONG:
        _reach(num, sc)
        return _go(sc, P_HESSIAN_ASK, SG_ALONG)
    if phase == P_HESSIAN_ASK:
        return _ask(sc, second, P_HESSIAN_MADE)
    if phase == P_HESSIAN_MADE:
        return _go(sc, P_DONE, SG_PRODUCT)
    if phase == P_PULL:
        return _ask(sc, EVAL_GRADIENT, P_PULL_ALONG)
    if phase == P_PULL_ALONG:
        var ve = mo(spec, MH_VE)
        var point = mo(spec, MH_POINT)
        var which = _n(sc, SC_AT)
        for i in range(mo(spec, MH_INPUTS)):  # small-loop(the program's inputs)
            var x = D64_ZERO
            if differs:
                x = w[unsafe_offset=mo(spec, MH_XN) + i] if i < point else w[unsafe_offset=mo(spec, MH_ARGS_AT) + i - point]
            if i == which:
                if differs:
                    var ahead = dadd(x, difference_reach[DType.uint64](num[unsafe_offset=NU_REACH], x))
                    sc[unsafe_offset=SC_TURN] = dsub(pa_rounded[DType.uint64](ahead), pa_rounded[DType.uint64](x))
                    x = ahead
                else:
                    x = D64_ONE
            w[unsafe_offset=ve + i] = x
        return _ask(sc, second, P_PULL_MADE)
    if phase == P_PULL_MADE:
        if differs:
            var eg = mo(spec, MH_EG)
            var eh = mo(spec, MH_EH)
            for i in range(mo(spec, MH_INPUTS)):  # small-loop(the program's inputs)
                w[unsafe_offset=eh + i] = ddiv(dsub(w[unsafe_offset=eh + i], w[unsafe_offset=eg + i]), sc[unsafe_offset=SC_TURN])
        return _go(sc, P_DONE, ACT_MORE)
    if phase == P_RIGHT:
        return _ask(sc, EVAL_GRADIENT, P_RIGHT_MADE)
    if phase == P_RIGHT_MADE:
        return _go(sc, P_OPTIMUM, SG_OMEGA)
    if phase == P_SOLVED:
        _reach(num, sc)
        return _go(sc, P_SOLVED_ALONG, SG_ANSWER)
    if phase == P_SOLVED_ALONG:
        return _ask(sc, second, P_SOLVED_MADE)
    if phase == P_SOLVED_MADE:
        return _go(sc, P_DONE, SG_PULL)
    if phase == P_SOW:
        mo_draws(spec, num, w, _stream(problem, 0))
        return _go(sc, P_START, SG_DRAW)
    return _over(sc, END_GRADIENT)  # P_DONE


@always_inline
def mo_next(spec: PI, num: PW, w: PW, problem: Int, given: Bool) -> Int:
    """What the problem does next (module note)."""
    var sc = w.unsafe_offset(mo(spec, MH_SC))
    var phase = _n(sc, SC_PHASE)
    if phase >= P_GRADIENT:
        return _once(spec, num, w, sc, phase, problem)
    if phase <= P_BETA:
        return _descend(spec, num, sc, phase)
    if phase <= P_RHO or phase == P_OPTIMUM:
        return _region(spec, num, sc, phase)
    if phase <= P_LANDED:
        return _swarm(spec, num, w, sc, phase, problem, given)
    return _simplex(spec, num, w, sc, phase)


@always_inline
def mo_first_phase(job: Int, method: Int, given: Bool) -> Int:
    if job == JOB_OPTIMUM_PULL:
        return P_RIGHT
    if job == JOB_GRADIENT or job == JOB_COST_PULL:
        return P_GRADIENT
    if job == JOB_GRADIENT_PULL:
        return P_PULL
    if job == JOB_HESSIAN or job == JOB_HESSIAN_PULL:
        return P_HESSIAN
    if method > SM_REGION:
        return P_BIRTH
    return P_START if given else P_SOW
