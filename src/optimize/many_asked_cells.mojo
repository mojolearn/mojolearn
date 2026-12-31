# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SEARCHES OVER MANY POINTS OF A FUNCTION THAT CALLS THE LIBRARY, their units (lane w1264, 2026-12-31;
docs/plans/SCIENTIFIC_COMPOSITION.md part (g)): differential_evolution, brute, direct, shgo's sample, approx_fprime and check_grad.
Such a program has no plan the point evaluator could run (usermodel/eval.mojo), so where a unit of evolve_body.mojo, direct_body.mojo,
simplicial_body.mojo or tools_body.mojo evaluates it, two units stand here: one ASKS (it leaves the point in its block and stops), one
TAKES (it goes on with the value). Between their launches the program is replayed at every point asked (optimize/many_asked.mojo).
Everything else a search keeps stays in the run's words, so nothing is computed twice. The mathematics is those files' own functions.

THE BLOCKS: a unit of a launch has one evaluation, whose words are optimize/points_asked_cells.mojo THE UNIT'S WORDS (the asking plan
stands where a plan would, the numbers of args behind it). They lie in the run's words `s`, unit t's at t modulo the launch range.

THE CALL'S INTS end, for such a call alone, in the MA_* words below. A search may hold two programs, its function and a constraint; each
is asked, or run in the kernel by its plan, on its own (MA_FUN or MA_RULES below 0: by its plan).

CARE: no unit of an ordinary program is touched. No launch, no allocation, no state."""
from checks.numerics import _nd_inf
from optimize.asked_cells import AK_LEN, asked_programs, asked_run_ends
from optimize.asked_rules import ASKED_OBJECTIVE
from optimize.direct_body import (
    PQ_LEN, PQ_N, PQ_PLAN, PQ_ROOM, PQ_RULES, PS_FIRST, TF_LEN, TQ_LEN, TQ_N, TQ_PLAN, _place, _rectangles, direct_box, direct_child,
    direct_opened, direct_worth, pool_forbid,
)
from optimize.evolve_body import (
    BQ_COUNTS, BQ_N, BQ_PLAN, DE_CHUNKS, DE_PARTNERS, DQ_E, DQ_LEN, DQ_MEMBERS, DQ_N, DQ_PLAN, DQ_RULES, DQ_RULE_COUNT, DQ_X, DS_BEST,
    DS_DONE, DS_LEAD, DS_STEP, _taken, de_position, de_trial_of, de_violations, de_worth, grid_point,
)
from optimize.linalg_body import PF, PI
from optimize.linalg_body import opt_copy as _copy
from optimize.points_asked_cells import EV_ASK, pa_begin, pa_forward, pa_unit_words
from optimize.simplicial_body import simplicial_place
from optimize.tools_body import EQ_COUNT, EQ_LEN, EQ_N, EQ_PLAN, difference_column, difference_point, search_line
from usermodel.eval import um_header, um_outputs, um_value
from usermodel.words import UH_CONST, UH_D, UH_NCONST, UH_OUTN

# ---- the last ints of the call (module note)
comptime MA_FUN = 0     # where the function's blocks begin in `s`
comptime MA_RULES = 1   # and the constraint's
comptime MA_SPAN = 2    # the units of a launch range
comptime MA_HOLD = 3    # differential_evolution, updating='immediate': the trial (n words) and its values, behind the blocks
comptime MA_LEN = 4


# ---------------------------------------------------------------- one block


@always_inline
def _block(plan: PF, s: PF, first: Int, k: Int) -> PF:
    """The words of unit k of the launch range."""
    return s.unsafe_offset(first + k * pa_unit_words(um_header(plan, UH_D), um_header(plan, UH_OUTN), 1))


@always_inline
def many_ask(plan: PF, x: PF, n: Int, block: PF):
    """The program is asked at the n variables x; args' numbers follow them (they stand behind the asking plan)."""
    var args = plan.unsafe_offset(um_header(plan, UH_CONST) + um_header(plan, UH_NCONST))
    for j in range(n):  # small-loop(over the variables)
        block[unsafe_offset=j] = x[unsafe_offset=j]
    for j in range(n, um_header(plan, UH_D)):  # small-loop(over args' numbers)
        block[unsafe_offset=j] = args[unsafe_offset=j - n]
    pa_forward[EV_ASK, DType.float32](plan, block, 0)


@always_inline
def many_none(plan: PF, block: PF):
    """The unit asks nothing in this launch."""
    pa_begin[DType.float32](plan, block, 1)


@always_inline
def many_values(plan: PF, block: PF) -> PF:
    """The program's values as the replay left them; behind them, where a gradient was asked of one value, the gradient."""
    var d = um_header(plan, UH_D)
    return block.unsafe_offset(d + um_header(plan, UH_OUTN) + 1 + d)


# ---------------------------------------------------------------- differential_evolution


@always_inline
def _ask_rules(k: Int, u: PF, a: PF, q: PI, s: PF, ws: PF):
    """The constraint asked at the member u of the unit cube, where its program calls the library."""
    var at = Int(q[unsafe_offset=DQ_LEN + MA_RULES])
    if at < 0:
        return
    var n = Int(q[unsafe_offset=DQ_N])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=DQ_RULES]))
    var x = ws.unsafe_offset(n)
    de_position(u, a, q, x)
    many_ask(plan, x, n, _block(plan, s, at, k))


@always_inline
def _ask_value(k: Int, u: PF, e: PF, ran: PF, a: PF, q: PI, s: PF, ws: PF):
    """optimize/evolve_body.mojo `_score` of the member u up to the function's value: its violations into e, and the function asked (or,
    by its plan, evaluated) where it breaks no rule; ran[0]: whether it did."""
    var n = Int(q[unsafe_offset=DQ_N])
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var x = ws.unsafe_offset(n)
    var own = ws.unsafe_offset(2 * n).unsafe_offset(2 * (DE_PARTNERS + 1))
    var plan = a.unsafe_offset(Int(q[unsafe_offset=DQ_PLAN]))
    var at = Int(q[unsafe_offset=DQ_LEN + MA_FUN])
    de_position(u, a, q, x)
    if rules > 0:
        var rule_plan = a.unsafe_offset(Int(q[unsafe_offset=DQ_RULES]))
        var rule_at = Int(q[unsafe_offset=DQ_LEN + MA_RULES])
        var c = own
        if rule_at >= 0:
            c = many_values(rule_plan, _block(rule_plan, s, rule_at, k))
        else:
            um_outputs(rule_plan, own.unsafe_offset(rules), x, own)
        if de_violations(c, a, q, e) > Float32(0):
            e[unsafe_offset=0] = _nd_inf()
            ran[unsafe_offset=0] = Float32(0)
            if at >= 0:
                many_none(plan, _block(plan, s, at, k))
            return
    ran[unsafe_offset=0] = Float32(1)
    if at >= 0:
        many_ask(plan, x, n, _block(plan, s, at, k))
    else:
        e[unsafe_offset=0] = de_worth(um_value(plan, own.unsafe_offset(rules), x))


@always_inline
def _take_value(k: Int, e: PF, ran: PF, a: PF, q: PI, s: PF):
    """The function's value where `_ask_value` asked it."""
    var at = Int(q[unsafe_offset=DQ_LEN + MA_FUN])
    if at < 0 or ran[unsafe_offset=0] == Float32(0):
        return
    var plan = a.unsafe_offset(Int(q[unsafe_offset=DQ_PLAN]))
    e[unsafe_offset=0] = de_worth(many_values(plan, _block(plan, s, at, k))[unsafe_offset=0])


@always_inline
def _ran(t: Int, q: PI, s: PF) -> PF:
    """Member t's word that the fold counts."""
    var row = 1 + Int(q[unsafe_offset=DQ_RULE_COUNT])
    return s.unsafe_offset(Int(q[unsafe_offset=DQ_E]) + 2 * Int(q[unsafe_offset=DQ_MEMBERS]) * row + t)


@always_inline
def _member(t: Int, half: Int, q: PI, s: PF) -> PF:
    """Member t of one half of the population."""
    return s.unsafe_offset(Int(q[unsafe_offset=DQ_X]) + (half * Int(q[unsafe_offset=DQ_MEMBERS]) + t) * Int(q[unsafe_offset=DQ_N]))


@always_inline
def _values_of(t: Int, half: Int, q: PI, s: PF) -> PF:
    """And its value and violations."""
    var row = 1 + Int(q[unsafe_offset=DQ_RULE_COUNT])
    return s.unsafe_offset(Int(q[unsafe_offset=DQ_E]) + (half * Int(q[unsafe_offset=DQ_MEMBERS]) + t) * row)


@always_inline
def de_asked_trial_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Member t's trial (`de_trial_unit`'s, updating='deferred') into its own place of the next population, and the constraint asked
    there. Of the first population, before any step, the members are their own trials."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var step = Int(s[unsafe_offset=DS_STEP])
    var u = _member(t, step & 1, q, s)
    if step > 0:
        de_trial_of(t, a, q, s, ws, step, _member(0, (step - 1) & 1, q, s), Int(s[unsafe_offset=DS_BEST]))
        _copy(u, ws, Int(q[unsafe_offset=DQ_N]))
    _ask_rules(t % Int(q[unsafe_offset=DQ_LEN + MA_SPAN]), u, a, q, s, ws)


@always_inline
def de_asked_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The trial's violations, and the function asked."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var half = Int(s[unsafe_offset=DS_STEP]) & 1
    _ask_value(t % Int(q[unsafe_offset=DQ_LEN + MA_SPAN]), _member(t, half, q, s), _values_of(t, half, q, s), _ran(t, q, s), a, q, s, ws)


@always_inline
def de_asked_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The trial's value, and the choice between it and the member (`de_trial_unit`'s)."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var step = Int(s[unsafe_offset=DS_STEP])
    var e = _values_of(t, step & 1, q, s)
    _take_value(t % Int(q[unsafe_offset=DQ_LEN + MA_SPAN]), e, _ran(t, q, s), a, q, s)
    if step == 0:
        return
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var mine = _values_of(t, (step - 1) & 1, q, s)
    if not _taken(e, mine, rules):
        _copy(e, mine, 1 + rules)
        _copy(_member(t, step & 1, q, s), _member(t, (step - 1) & 1, q, s), Int(q[unsafe_offset=DQ_N]))


@always_inline
def de_asked_copy_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """updating='immediate' (`de_walk_unit`): the next population begins as the one before it; unit 0, with its best member."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var step = Int(s[unsafe_offset=DS_STEP])
    _copy(_member(t, step & 1, q, s), _member(t, (step - 1) & 1, q, s), Int(q[unsafe_offset=DQ_N]))
    _copy(_values_of(t, step & 1, q, s), _values_of(t, (step - 1) & 1, q, s), 1 + Int(q[unsafe_offset=DQ_RULE_COUNT]))
    if t == 0:
        s[unsafe_offset=DS_LEAD] = s[unsafe_offset=DS_BEST]


@always_inline
def de_asked_step_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Member t's trial against the population as the members before it left it, and the constraint asked there: alone in its launch."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var step = Int(s[unsafe_offset=DS_STEP])
    var hold = s.unsafe_offset(Int(q[unsafe_offset=DQ_LEN + MA_HOLD]))
    de_trial_of(t, a, q, s, ws, step, _member(0, step & 1, q, s), Int(s[unsafe_offset=DS_LEAD]))
    _copy(hold, ws, Int(q[unsafe_offset=DQ_N]))
    _ask_rules(0, hold, a, q, s, ws)


@always_inline
def de_asked_step_value_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var hold = s.unsafe_offset(Int(q[unsafe_offset=DQ_LEN + MA_HOLD]))
    _ask_value(0, hold, hold.unsafe_offset(Int(q[unsafe_offset=DQ_N])), _ran(t, q, s), a, q, s, ws)


@always_inline
def de_asked_step_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The trial's value; the trial in the member's place where scipy takes it, and the best member so far."""
    if s[unsafe_offset=DS_DONE] != Float32(0):
        return
    var n = Int(q[unsafe_offset=DQ_N])
    var rules = Int(q[unsafe_offset=DQ_RULE_COUNT])
    var half = Int(s[unsafe_offset=DS_STEP]) & 1
    var hold = s.unsafe_offset(Int(q[unsafe_offset=DQ_LEN + MA_HOLD]))
    var fresh = hold.unsafe_offset(n)
    _take_value(0, fresh, _ran(t, q, s), a, q, s)
    var mine = _values_of(t, half, q, s)
    if not _taken(fresh, mine, rules):
        return
    _copy(_member(t, half, q, s), hold, n)
    _copy(mine, fresh, 1 + rules)
    var leader = Int(s[unsafe_offset=DS_LEAD])
    if t != leader and _taken(fresh, _values_of(leader, half, q, s), rules):
        s[unsafe_offset=DS_LEAD] = Float32(t)


# ---------------------------------------------------------------- brute


@always_inline
def grid_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Point t of the grid."""
    var n = Int(q[unsafe_offset=BQ_N])
    var own = q.unsafe_offset(BQ_COUNTS + n)
    var plan = a.unsafe_offset(Int(q[unsafe_offset=BQ_PLAN]))
    grid_point(t, a, q, ws)
    many_ask(plan, ws, n, _block(plan, s, Int(own[unsafe_offset=MA_FUN]), t % Int(own[unsafe_offset=MA_SPAN])))


@always_inline
def grid_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var own = q.unsafe_offset(BQ_COUNTS + Int(q[unsafe_offset=BQ_N]))
    var plan = a.unsafe_offset(Int(q[unsafe_offset=BQ_PLAN]))
    s[unsafe_offset=2 * DE_CHUNKS + t] = many_values(plan, _block(plan, s, Int(own[unsafe_offset=MA_FUN]), t % Int(own[unsafe_offset=MA_SPAN])))[unsafe_offset=0]


# ---------------------------------------------------------------- direct


@always_inline
def _centre_asked(k: Int, c: PF, a: PF, q: PI, s: PF, ws: PF):
    """The function asked at a rectangle's centre."""
    var n = Int(q[unsafe_offset=TQ_N])
    var plan = a.unsafe_offset(Int(q[unsafe_offset=TQ_PLAN]))
    _place(c, a.unsafe_offset(TF_LEN), a.unsafe_offset(TF_LEN).unsafe_offset(n), ws, n)
    many_ask(plan, ws, n, _block(plan, s, Int(q[unsafe_offset=TQ_LEN + MA_FUN]), k))


@always_inline
def _centre_value(k: Int, a: PF, q: PI, s: PF) -> Float32:
    var plan = a.unsafe_offset(Int(q[unsafe_offset=TQ_PLAN]))
    return direct_worth(many_values(plan, _block(plan, s, Int(q[unsafe_offset=TQ_LEN + MA_FUN]), k))[unsafe_offset=0])


@always_inline
def direct_open_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The whole box."""
    var n = Int(q[unsafe_offset=TQ_N])
    direct_box(s, n)
    _centre_asked(0, s.unsafe_offset(_rectangles(n)), a, q, s, ws)


@always_inline
def direct_open_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    direct_opened(s, Int(q[unsafe_offset=TQ_N]), _centre_value(0, a, q, s))


@always_inline
def direct_value_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """New centre t of the iteration."""
    _centre_asked(t % Int(q[unsafe_offset=TQ_LEN + MA_SPAN]), direct_child(s, Int(q[unsafe_offset=TQ_N]), t), a, q, s, ws)


@always_inline
def direct_value_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[unsafe_offset=TQ_N])
    direct_child(s, n, t)[unsafe_offset=2 * n] = _centre_value(t % Int(q[unsafe_offset=TQ_LEN + MA_SPAN]), a, q, s)


# ---------------------------------------------------------------- shgo's sample


@always_inline
def _sampled(t: Int, q: PI, s: PF) -> Int:
    """The number of the round's new point t."""
    return Int(s[unsafe_offset=Int(q[unsafe_offset=PQ_ROOM]) * (Int(q[unsafe_offset=PQ_N]) + 2) + PS_FIRST]) + t


@always_inline
def _pool_asked(t: Int, a: PF, q: PI, s: PF, ws: PF, plan: PF, at: Int):
    """A program asked at the round's new point t."""
    var n = Int(q[unsafe_offset=PQ_N])
    _place(s.unsafe_offset(_sampled(t, q, s) * n), a, a.unsafe_offset(n), ws, n)
    many_ask(plan, ws, n, _block(plan, s, at, t % Int(q[unsafe_offset=PQ_LEN + MA_SPAN])))


@always_inline
def pool_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    _pool_asked(t, a, q, s, ws, a.unsafe_offset(Int(q[unsafe_offset=PQ_PLAN])), Int(q[unsafe_offset=PQ_LEN + MA_FUN]))


@always_inline
def simplicial_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Vertex t's place, and the function asked there."""
    simplicial_place(t, q, s)
    pool_ask_unit(t, a, q, s, ws)


@always_inline
def pool_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var plan = a.unsafe_offset(Int(q[unsafe_offset=PQ_PLAN]))
    var f = many_values(plan, _block(plan, s, Int(q[unsafe_offset=PQ_LEN + MA_FUN]), t % Int(q[unsafe_offset=PQ_LEN + MA_SPAN])))[unsafe_offset=0]
    s[unsafe_offset=Int(q[unsafe_offset=PQ_ROOM]) * Int(q[unsafe_offset=PQ_N]) + _sampled(t, q, s)] = direct_worth(f)


@always_inline
def pool_rules_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The constraint asked at the round's new point t."""
    _pool_asked(t, a, q, s, ws, a.unsafe_offset(Int(q[unsafe_offset=PQ_RULES])), Int(q[unsafe_offset=PQ_LEN + MA_RULES]))


@always_inline
def pool_rules_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var plan = a.unsafe_offset(Int(q[unsafe_offset=PQ_RULES]))
    var v = many_values(plan, _block(plan, s, Int(q[unsafe_offset=PQ_LEN + MA_RULES]), t % Int(q[unsafe_offset=PQ_LEN + MA_SPAN])))
    pool_forbid(_sampled(t, q, s), v, a, q, s)


# ---------------------------------------------------------------- approx_fprime, check_grad


@always_inline
def difference_base_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The program asked at x0 (one unit)."""
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    many_ask(plan, a, Int(q[unsafe_offset=EQ_N]), _block(plan, s, Int(q[unsafe_offset=EQ_LEN + MA_FUN]), 0))


@always_inline
def difference_base_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    _copy(s, many_values(plan, _block(plan, s, Int(q[unsafe_offset=EQ_LEN + MA_FUN]), 0)), Int(q[unsafe_offset=EQ_COUNT]))


@always_inline
def difference_ask_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The program asked at the stepped point of unit t."""
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    _ = difference_point(t, a, q, ws)
    many_ask(plan, ws, Int(q[unsafe_offset=EQ_N]), _block(plan, s, Int(q[unsafe_offset=EQ_LEN + MA_FUN]), t % Int(q[unsafe_offset=EQ_LEN + MA_SPAN])))


@always_inline
def difference_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Its column (the step is the one the asking unit took: the same words of x0 and epsilon)."""
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    var h = difference_point(t, a, q, ws)
    difference_column(t, q, s, many_values(plan, _block(plan, s, Int(q[unsafe_offset=EQ_LEN + MA_FUN]), t % Int(q[unsafe_offset=EQ_LEN + MA_SPAN]))), h)


@always_inline
def slope_take_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """`slope_unit`: the program's own gradient (EQ_COUNT 1), or the values of a program of the gradient."""
    var plan = a.unsafe_offset(Int(q[unsafe_offset=EQ_PLAN]))
    var v = many_values(plan, _block(plan, s, Int(q[unsafe_offset=EQ_LEN + MA_FUN]), 0))
    _copy(s, v.unsafe_offset(1 if q[unsafe_offset=EQ_COUNT] == Int32(1) else 0), Int(q[unsafe_offset=EQ_N]))


# ---------------------------------------------------------------- line_search


@always_inline
def line_asked_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """One run of line_search (optimize/asked_cells.mojo: `q` begins with the AK_* words, the search's LQ_* behind them)."""
    var p = asked_programs(q, t)
    p.begin(s)
    search_line[True](a, q.unsafe_offset(AK_LEN), s, ws, p.tape_of(s, ASKED_OBJECTIVE), p.state_of(s, ASKED_OBJECTIVE))
    asked_run_ends(q, s, t, p)
