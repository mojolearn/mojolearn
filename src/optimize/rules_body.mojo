# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""minimize(method='SLSQP') and fmin_slsqp with constraints that are programs (lane w750, 2026-12-23): start t of the
call as one unit on both columns (optimize/search_cells.mojo), by optimize/slsqp_body.mojo `opt_slsqp_ruled`. The
objective is a program too."""
from optimize.linalg_body import PF, PI
from optimize.asked_cells import AK_LEN, asked_ended, asked_programs, asked_run_ends, asked_solve_ends  # lane w1254: `rules_asked_unit`
from optimize.asked_rules import ASKED_IQ, ASKED_OBJECTIVE, AskedPrograms, ask_rule_values
from optimize.slsqp_body import opt_slsqp_asked_scratch, opt_slsqp_rows, opt_slsqp_ruled, opt_slsqp_ruled_scratch
from optimize.usermodel_objective import OBJ_ASKED, OBJ_USER
from optimize.words import MI_LEN

# ---- the ints; `a`: acc, then what these words place
comptime CQ_N = 0
comptime CQ_PLAN = 1
comptime CQ_SLOTS = 2
comptime CQ_X0 = 3
comptime CQ_BLOCK = 4      # minimize's block: the linear rows (meq, then mineq, n + 1 words each), lb (n), ub (n)
comptime CQ_MEQ = 5
comptime CQ_MINEQ = 6
comptime CQ_EQ = 7         # the program that is 0, the values it answers (0: none)
comptime CQ_EQ_COUNT = 8
comptime CQ_IQ = 9         # the program between two limits
comptime CQ_IQ_COUNT = 10
comptime CQ_RULE_SLOTS = 11  # the larger program's
comptime CQ_MAXITER = 12
comptime CQ_MAXLS = 13
comptime CQ_LIMITS = 14    # the second program's lb, then ub (a word a value each)
comptime CQ_EQ_JAC = 15    # DIFF: the scheme of each program's Jacobian (difference_body.mojo DIFF_*)
comptime CQ_IQ_JAC = 16
comptime CQ_BOX = 17       # the words from one start's block to the next one's: 0, one for all (each its own: no linear rows)
comptime CQ_LEN = 18
# ---- one start's answer: x (n), the gradient (n), minimize's info words (MI_*)


@always_inline
def rules_row(n: Int) -> Int:
    return 2 * n + MI_LEN


@always_inline
def rules_scratch(n: Int, slots: Int, meq: Int, mineq: Int, rules: Int, rule_slots: Int) -> Int:
    """`rules`: the program rows, the first program's values and twice the second's."""
    return opt_slsqp_ruled_scratch(n, opt_slsqp_rows(n, meq, mineq) + rules, rules, rule_slots) + 2 * slots + 1


@always_inline
def rules_unit[DIFF: Bool = False](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """DIFF: a program's Jacobian is a finite difference (lane w829)."""
    var n = Int(q[unsafe_offset=CQ_N])
    var x = s.unsafe_offset(t * rules_row(n))
    var x0 = a.unsafe_offset(Int(q[unsafe_offset=CQ_X0])).unsafe_offset(t * n)
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = x0[unsafe_offset=j]
    var plan = a.unsafe_offset(Int(q[unsafe_offset=CQ_PLAN]))
    opt_slsqp_ruled[True, DIFF](x, n, OBJ_USER, plan, plan, 2 * Int(q[unsafe_offset=CQ_SLOTS]), Float32(0),
                                a.unsafe_offset(Int(q[unsafe_offset=CQ_BLOCK]) + t * Int(q[unsafe_offset=CQ_BOX])),
                                Int(q[unsafe_offset=CQ_MEQ]), Int(q[unsafe_offset=CQ_MINEQ]), Int(q[unsafe_offset=CQ_MAXITER]), Int(q[unsafe_offset=CQ_MAXLS]), a[unsafe_offset=0], ws, x.unsafe_offset(n),
                                x.unsafe_offset(2 * n), a.unsafe_offset(Int(q[unsafe_offset=CQ_EQ])), Int(q[unsafe_offset=CQ_EQ_COUNT]), a.unsafe_offset(Int(q[unsafe_offset=CQ_IQ])),
                                Int(q[unsafe_offset=CQ_IQ_COUNT]), a.unsafe_offset(Int(q[unsafe_offset=CQ_LIMITS])), Int(q[unsafe_offset=CQ_RULE_SLOTS]), Int(q[unsafe_offset=CQ_EQ_JAC]),
                                Int(q[unsafe_offset=CQ_IQ_JAC]), AskedPrograms(), a)


@always_inline
def rules_start_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The rows of an asked inequality at start t, which `a` begins with (lane w1254; optimize/rules_fn_run.mojo
    `starts_asked_held`): the words CQ_N, CQ_IQ and CQ_IQ_COUNT behind the AK_* ones."""
    var own = q.unsafe_offset(AK_LEN)
    var n = Int(own[unsafe_offset=CQ_N])
    var rows = Int(own[unsafe_offset=CQ_IQ_COUNT])
    var p = asked_programs(q, t)
    p.begin(s)
    ask_rule_values(p.tape_of(s, ASKED_IQ), p.state_of(s, ASKED_IQ), a.unsafe_offset(Int(own[unsafe_offset=CQ_IQ])), rows,
                    a.unsafe_offset(t * n), n, s.unsafe_offset(t * rows))
    asked_run_ends(q, s, t, p)


@always_inline
def rules_asked_scratch(n: Int, slots: Int, meq: Int, mineq: Int, rules: Int, rule_slots: Int) -> Int:
    """`rules_scratch` of `rules_asked_unit`."""
    return opt_slsqp_asked_scratch(n, opt_slsqp_rows(n, meq, mineq) + rules, rules, rule_slots) + 2 * slots + 1


@always_inline
def rules_asked_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Start t of a call whose objective or a constraint's program calls the library (lane w1254): one run of its solve
    (optimize/asked_cells.mojo: `q` begins with the AK_* words, `rules_unit`'s stand behind them). A program that is asked
    has its tape in `s`; a constraint's row table stands where its plan would, and an asked objective has none."""
    var own = q.unsafe_offset(AK_LEN)
    var n = Int(own[unsafe_offset=CQ_N])
    var p = asked_programs(q, t)
    if asked_ended(s, p):
        return
    var x = s.unsafe_offset(t * rules_row(n))
    var x0 = a.unsafe_offset(Int(own[unsafe_offset=CQ_X0])).unsafe_offset(t * n)
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = x0[unsafe_offset=j]
    p.begin(s)
    var kind = OBJ_USER
    var data = a.unsafe_offset(Int(own[unsafe_offset=CQ_PLAN]))
    if p.asks(ASKED_OBJECTIVE):
        kind = OBJ_ASKED
        data = p.tape_of(s, ASKED_OBJECTIVE)
    opt_slsqp_ruled[True, True, True](
        x, n, kind, data, p.state_of(s, ASKED_OBJECTIVE), 2 * Int(own[unsafe_offset=CQ_SLOTS]), Float32(0),
        a.unsafe_offset(Int(own[unsafe_offset=CQ_BLOCK]) + t * Int(own[unsafe_offset=CQ_BOX])), Int(own[unsafe_offset=CQ_MEQ]),
        Int(own[unsafe_offset=CQ_MINEQ]),
        Int(own[unsafe_offset=CQ_MAXITER]), Int(own[unsafe_offset=CQ_MAXLS]), a[unsafe_offset=0], ws, x.unsafe_offset(n),
        x.unsafe_offset(2 * n), a.unsafe_offset(Int(own[unsafe_offset=CQ_EQ])), Int(own[unsafe_offset=CQ_EQ_COUNT]),
        a.unsafe_offset(Int(own[unsafe_offset=CQ_IQ])), Int(own[unsafe_offset=CQ_IQ_COUNT]),
        a.unsafe_offset(Int(own[unsafe_offset=CQ_LIMITS])), Int(own[unsafe_offset=CQ_RULE_SLOTS]),
        Int(own[unsafe_offset=CQ_EQ_JAC]), Int(own[unsafe_offset=CQ_IQ_JAC]), p, s)
    asked_solve_ends(q, s, t, p)
