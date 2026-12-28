# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""minimize(method='trust-constr') with constraints that are programs, or with the objective's Hessian kept by BFGS or SR1
(lane w813, 2026-12-24) or a derivative that is a finite difference (DIFF, lane w829) or a constraint's Hessian kept so
(LEARN, lane w835): problem t of
the call as one unit on both columns (optimize/search_cells.mojo), by optimize/trust_constr_body.mojo
`opt_trust_constr_ruled`. The call without either stays the family table's operation 5."""
from optimize.linalg_body import PF, PI
from optimize.trust_constr_body import opt_trust_constr_ruled, opt_trust_rules_scratch
from optimize.words import XF_ALPHA, XI_LEN

# ---- the ints; `a`: the method's floats (words.mojo XF_*), then what these words place
comptime TQ_N = 0
comptime TQ_KIND = 1       # the objective (words.mojo OBJ_*, OBJ_USER)
comptime TQ_M = 2          # its data rows, or a program's 2 S words
comptime TQ_A = 3          # its data, and their words from one problem to the next
comptime TQ_SA = 4
comptime TQ_B = 5
comptime TQ_SB = 6
comptime TQ_X0 = 7
comptime TQ_SX0 = 8
comptime TQ_BLOCK = 9      # the linear rows (meq, then mineq, n + 1 words each), lb (n), ub (n)
comptime TQ_MEQ = 10
comptime TQ_MINEQ = 11
comptime TQ_MAXITER = 12
comptime TQ_EQ = 13        # the program that is 0, the values it answers (0: none)
comptime TQ_EQ_COUNT = 14
comptime TQ_IQ = 15        # the program that is at least 0
comptime TQ_IQ_COUNT = 16
comptime TQ_RULE_WORDS = 17  # 2 S of the larger
comptime TQ_QUASI = 18     # words.mojo KF_*
comptime TQ_COUNT = 19     # the problems of the call
comptime TQ_KEEP = 20      # a word a value of the second program, then a linear inequality; not 0: the iterates stay inside it
comptime TQ_SCHEMES = 21   # DIFF: the schemes of the derivatives, their marks, and LEARN's settings (difference_body.mojo DF_*)
comptime TQ_PLAN = 22      # the augmented system's plan, and where a unit's room for its factor starts (trust_system.mojo)
comptime TQ_OWN = 23
comptime TQ_LEN = 24
# ---- the answers in `s`: every problem's x (n each), then every gradient (n), then every info row (XI_*)


@always_inline
def trust_rules_scratch(n: Int, m: Int, meq: Int, mineq: Int, neq: Int, niq: Int, rule_words: Int, learned: Bool) -> Int:
    return opt_trust_rules_scratch(n, m, meq, mineq, neq, niq, rule_words, learned)


@always_inline
def trust_rules_unit[QUASI: Bool, DIFF: Bool = False, LEARN: Bool = False](t: Int, a: PF, q: PI, s: PF, ws: PF):
    var n = Int(q[unsafe_offset=TQ_N])
    var x = s.unsafe_offset(t * n)
    var g = x.unsafe_offset(Int(q[unsafe_offset=TQ_COUNT]) * n)
    var info = s.unsafe_offset(2 * Int(q[unsafe_offset=TQ_COUNT]) * n + t * XI_LEN)
    var x0 = a.unsafe_offset(Int(q[unsafe_offset=TQ_X0]) + t * Int(q[unsafe_offset=TQ_SX0]))
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = x0[unsafe_offset=j]
    opt_trust_constr_ruled[True, QUASI, DIFF, LEARN](
        x, n, Int(q[unsafe_offset=TQ_KIND]), a.unsafe_offset(Int(q[unsafe_offset=TQ_A]) + t * Int(q[unsafe_offset=TQ_SA])), a.unsafe_offset(Int(q[unsafe_offset=TQ_B]) + t * Int(q[unsafe_offset=TQ_SB])),
        Int(q[unsafe_offset=TQ_M]), a[unsafe_offset=XF_ALPHA], a.unsafe_offset(Int(q[unsafe_offset=TQ_BLOCK])), Int(q[unsafe_offset=TQ_MEQ]), Int(q[unsafe_offset=TQ_MINEQ]), Int(q[unsafe_offset=TQ_MAXITER]), a, ws,
        g, info, a.unsafe_offset(Int(q[unsafe_offset=TQ_EQ])), Int(q[unsafe_offset=TQ_EQ_COUNT]), a.unsafe_offset(Int(q[unsafe_offset=TQ_IQ])), Int(q[unsafe_offset=TQ_IQ_COUNT]),
        Int(q[unsafe_offset=TQ_RULE_WORDS]), a.unsafe_offset(Int(q[unsafe_offset=TQ_QUASI])), a.unsafe_offset(Int(q[unsafe_offset=TQ_KEEP])), a.unsafe_offset(Int(q[unsafe_offset=TQ_SCHEMES])),
        a.unsafe_offset(Int(q[unsafe_offset=TQ_PLAN])), ws.unsafe_offset(Int(q[unsafe_offset=TQ_OWN])))
